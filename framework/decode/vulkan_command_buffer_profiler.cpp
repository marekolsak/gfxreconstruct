// SPDX-License-Identifier: MIT
#include "decode/vulkan_command_buffer_profiler.h"
#include "decode/common_object_info_table.h"
#include "generated/generated_vulkan_struct_decoders.h"
#include "graphics/vulkan_struct_get_pnext.h"

#include <algorithm>
#include <iomanip>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(decode)

void VulkanCommandBufferProfiler::CheckSubmission(VkResult result, const char* operation, const char* phase)
{
    if (result != VK_SUCCESS)
    {
        throw VulkanProfilingError(std::string("Cannot profile ") + operation + " that failed during " + phase +
                                   " (VkResult " + std::to_string(result) + ")");
    }
}

void VulkanCommandBufferProfiler::Register(VkDevice                                    device,
                                           float                                       period,
                                           const std::vector<VkQueueFamilyProperties>& families,
                                           const VkDeviceCreateInfo&                   create)
{
    // A timestamp write must execute on exactly one physical device. An
    // application's device mask can change between the two writes.
    const auto* group = graphics::vulkan_struct_get_pnext<VkDeviceGroupDeviceCreateInfo>(&create);
    if (group && group->physicalDeviceCount > 1)
    {
        throw VulkanProfilingError("--profile-cmdbuf does not support multi-physical-device groups");
    }

    auto& state      = devices_[device];
    state.period     = period;
    state.families   = families;
    const auto* core = graphics::vulkan_struct_get_pnext<VkPhysicalDeviceVulkan12Features>(&create);
    const auto* ext  = graphics::vulkan_struct_get_pnext<VkPhysicalDeviceHostQueryResetFeatures>(&create);
    state.host_reset = (core && core->hostQueryReset) || (ext && ext->hostQueryReset);
}

void VulkanCommandBufferProfiler::Begin(VkDevice                                   device,
                                        uint32_t                                   family,
                                        const VulkanCommandBufferInfo&             cb,
                                        const graphics::VulkanInjectedDeviceCalls& calls)
{
    auto&       state      = devices_.at(device);
    const auto& properties = state.families.at(family);
    // Unsupported recordings can be discarded, re-recorded or used only by trim setup.
    // Don't inject any commands. Report the error only on a profiled submit.
    current_[cb.capture_id] = recordings_.size();
    auto& recording         = recordings_.emplace_back();
    recording.device        = device;
    recording.id            = cb.capture_id;
    if (!properties.timestampValidBits)
    {
        recording.unsupported = "queue family has no timestamp support";
        return;
    }
    const bool can_reset = (properties.queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0;
    if (!can_reset && !state.host_reset)
    {
        recording.unsupported = "transfer-only queue requires hostQueryReset";
        return;
    }

    // Allocate pairs in pages. Never overwrite a previous recording's timestamps.
    constexpr uint32_t page_size = 4096;
    auto               vk        = calls.Open();
    if (state.pools.empty() || state.next_query == page_size)
    {
        VkQueryPoolCreateInfo info{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        info.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = page_size;
        VkQueryPool pool;
        if (vk->CreateQueryPool(device, &info, nullptr, &pool) != VK_SUCCESS)
        {
            throw VulkanProfilingError("Failed to allocate command buffer timestamp queries");
        }
        state.pools.push_back(pool);
        state.next_query = 0;
    }
    const auto pool  = state.pools.back();
    const auto first = state.next_query;
    state.next_query += 2;
    recording.pool  = pool;
    recording.first = first;
    recording.mask  = UINT64_MAX >> (64 - properties.timestampValidBits);

    // vkCmdResetQueryPool is unavailable on transfer-only queues.
    if (can_reset)
    {
        vk->CmdResetQueryPool(cb.handle, pool, first, 2);
    }
    else if (vk->ResetQueryPool != graphics::noop::vkResetQueryPool)
    {
        vk->ResetQueryPool(device, pool, first, 2);
    }
    else
    {
        vk->ResetQueryPoolEXT(device, pool, first, 2);
    }
    vk->CmdWriteTimestamp(cb.handle, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, first);
}

void VulkanCommandBufferProfiler::End(const VulkanCommandBufferInfo&             cb,
                                      const graphics::VulkanInjectedDeviceCalls& calls)
{
    auto& r = recordings_.at(current_.at(cb.capture_id));
    if (r.unsupported)
    {
        return;
    }
    // No action commands are legal between a suspension and its matching resume.
    if (cb.rendering_boundaries.resumes || cb.rendering_boundaries.suspends)
    {
        // The application may discard this recording. AddRecording checks it on submission.
        r.unsupported = "dynamic rendering spans primary command buffers";
        return;
    }
    calls.Open()->CmdWriteTimestamp(cb.handle, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, r.pool, r.first + 1);
}

bool VulkanCommandBufferProfiler::HasCommandBufferScope(
    VkPhysicalDevice                                                    physical_device,
    PFN_vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR enumerate,
    const VkQueryPoolCreateInfo&                                        create)
{
    const auto* perf = graphics::vulkan_struct_get_pnext<VkQueryPoolPerformanceCreateInfoKHR>(&create);
    if (!perf || create.queryType != VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR)
    {
        return false;
    }
    uint32_t count = 0;
    if (enumerate(physical_device, perf->queueFamilyIndex, &count, nullptr, nullptr) != VK_SUCCESS)
    {
        throw VulkanProfilingError("Cannot enumerate performance counters for command buffer profiling");
    }
    std::vector<VkPerformanceCounterKHR> counters(count,
                                                  VkPerformanceCounterKHR{ VK_STRUCTURE_TYPE_PERFORMANCE_COUNTER_KHR });
    if (enumerate(physical_device, perf->queueFamilyIndex, &count, counters.data(), nullptr) != VK_SUCCESS)
    {
        throw VulkanProfilingError("Cannot read performance counter scopes for command buffer profiling");
    }
    for (uint32_t i = 0; i < perf->counterIndexCount; ++i)
    {
        const uint32_t index = perf->pCounterIndices[i];
        if (index >= count)
        {
            throw VulkanProfilingError("Unknown performance counter in profiled query pool");
        }
        if (counters[index].scope == VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_BUFFER_KHR)
        {
            return true;
        }
    }
    return false;
}

void VulkanCommandBufferProfiler::CheckQuery(const VulkanCommandBufferInfo& cb, bool command_buffer_scope) const
{
    // These queries must be the first and last commands in their command buffer.
    if (command_buffer_scope && cb.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
        !recordings_.at(current_.at(cb.capture_id)).unsupported)
    {
        throw VulkanProfilingError("Cannot profile command buffer " + std::to_string(cb.capture_id) +
                                   " with a command-buffer-scoped performance query");
    }
}

VulkanCommandBufferProfiler::Batch& VulkanCommandBufferProfiler::AddBatch(uint64_t frame, const VulkanQueueInfo& queue)
{
    const auto flags   = devices_.at(queue.parent).families.at(queue.family_index).queueFlags;
    auto&      batch   = batches_.emplace_back();
    batch.submit_index = submit_index_;
    batch.frame        = frame;
    batch.queue        = queue.capture_id;
    batch.queue_flags  = flags;
    return batch;
}

void VulkanCommandBufferProfiler::AddRecording(Batch& batch, Id id)
{
    auto it = current_.find(id);
    if (it == current_.end())
    {
        throw VulkanProfilingError("Missing recording for command buffer " + std::to_string(id));
    }
    const size_t node = it->second;
    auto&        r    = recordings_[node];
    if (r.unsupported)
    {
        throw VulkanProfilingError("Cannot profile command buffer " + std::to_string(id) + ": " + r.unsupported);
    }
    if (r.submitted)
    {
        throw VulkanProfilingError("Command buffer " + std::to_string(id) + " submitted twice without re-recording");
    }
    r.submitted = true;
    devices_.at(r.device).submitted.push_back(node);
    batch.nodes.push_back(node);
}

void VulkanCommandBufferProfiler::Submit(uint64_t                    frame,
                                         const VulkanQueueInfo&      queue,
                                         const Decoded_VkSubmitInfo& submit,
                                         CommonObjectInfoTable&      objects)
{
    auto& batch = AddBatch(frame, queue);
    for (auto id : submit.pCommandBuffers.GetSpan())
    {
        AddRecording(batch, id);
    }
    if (graph_enabled_)
    {
        AddSemaphores(batch, submit, objects);
    }
}

void VulkanCommandBufferProfiler::BindSparse(uint64_t                        frame,
                                             const VulkanQueueInfo&          queue,
                                             const Decoded_VkBindSparseInfo& bind,
                                             CommonObjectInfoTable&          objects)
{
    if (graph_enabled_)
    {
        auto& batch  = AddBatch(frame, queue);
        batch.sparse = true;
        AddSemaphores(batch, bind, objects);
    }
}

// VkSubmitInfo and VkBindSparseInfo both use parallel arrays for timeline values.
template <typename T>
void VulkanCommandBufferProfiler::AddSemaphores(Batch& batch, const T& submit, CommonObjectInfoTable& objects)
{
    const auto* timeline = graphics::vulkan_struct_get_pnext<VkTimelineSemaphoreSubmitInfo>(submit.decoded_value);
    auto add = [&](std::vector<Semaphore>& list, std::span<const Id> ids, uint32_t count, const uint64_t* values) {
        for (size_t i = 0; i < ids.size(); ++i)
        {
            const auto* info = objects.GetVkSemaphoreInfo(ids[i]);
            if (!info || !info->is_timeline)
            {
                list.push_back({ ids[i], 0, false });
                continue;
            }
            if (!values || i >= count)
            {
                throw VulkanProfilingError("Missing timeline value for semaphore " + std::to_string(ids[i]));
            }
            if (values[i] > info->initial_value)
            {
                list.push_back({ ids[i], values[i], true });
            }
        }
    };
    add(batch.waits,
        submit.pWaitSemaphores.GetSpan(),
        timeline ? timeline->waitSemaphoreValueCount : 0,
        timeline ? timeline->pWaitSemaphoreValues : nullptr);
    add(batch.signals,
        submit.pSignalSemaphores.GetSpan(),
        timeline ? timeline->signalSemaphoreValueCount : 0,
        timeline ? timeline->pSignalSemaphoreValues : nullptr);
}

void VulkanCommandBufferProfiler::Submit(uint64_t                     frame,
                                         const VulkanQueueInfo&       queue,
                                         const Decoded_VkSubmitInfo2& submit,
                                         CommonObjectInfoTable&       objects)
{
    auto& batch = AddBatch(frame, queue);
    if (submit.pCommandBufferInfos)
    {
        for (const auto& entry : submit.pCommandBufferInfos->GetMetaStructSpan())
        {
            AddRecording(batch, entry.commandBuffer);
        }
    }
    if (!graph_enabled_)
    {
        return;
    }
    auto add = [&](std::vector<Semaphore>& list, const auto* entries) {
        if (!entries)
        {
            return;
        }
        for (const auto& entry : entries->GetMetaStructSpan())
        {
            auto*          info  = objects.GetVkSemaphoreInfo(entry.semaphore);
            const uint64_t value = entry.decoded_value->value;
            if (!info || !info->is_timeline || value > info->initial_value)
            {
                list.push_back({ entry.semaphore, value, info && info->is_timeline });
            }
        }
    };
    add(batch.waits, submit.pWaitSemaphoreInfos);
    add(batch.signals, submit.pSignalSemaphoreInfos);
}

void VulkanCommandBufferProfiler::Collect(VkDevice device, const graphics::VulkanInjectedDeviceCalls& calls)
{
    auto it = devices_.find(device);
    if (it == devices_.end())
    {
        return;
    }
    const auto& state = it->second;
    auto        vk    = calls.Open();
    // Device is idle. Unsubmitted recordings have no available results.
    for (size_t node : state.submitted)
    {
        auto&    r = recordings_[node];
        uint64_t ticks[2];
        if (vk->GetQueryPoolResults(
                device, r.pool, r.first, 2, sizeof(ticks), ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) !=
            VK_SUCCESS)
        {
            throw VulkanProfilingError("Failed to read timestamps for command buffer " + std::to_string(r.id));
        }
        const uint64_t elapsed = (ticks[1] - ticks[0]) & r.mask;
        r.us                   = double(elapsed) * state.period / 1000.0;
    }
    Discard(device, calls);
}

void VulkanCommandBufferProfiler::Discard(VkDevice device, const graphics::VulkanInjectedDeviceCalls& calls)
{
    auto it = devices_.find(device);
    if (it == devices_.end())
    {
        return;
    }
    auto vk = calls.Open();
    for (auto pool : it->second.pools)
    {
        vk->DestroyQueryPool(device, pool, nullptr);
    }
    devices_.erase(it);
}

void VulkanCommandBufferProfiler::HostSignal(format::HandleId semaphore, uint64_t value)
{
    if (graph_enabled_)
    {
        host_signals_[semaphore].push_back(value);
    }
}

static std::string FormatMicroseconds(double us)
{
    std::ostringstream output;
    output << std::fixed << std::setprecision(2) << us;
    return output.str();
}

void VulkanCommandBufferProfiler::Report(uint64_t last_full_frame, std::ostream& output) const
{
    struct Totals
    {
        double graphics = 0.0;
        double compute  = 0.0;
        double transfer = 0.0;

        double All() const { return graphics + compute + transfer; }
    };

    std::map<uint64_t, Totals> frame_totals;
    Id                         max_queue = 0;
    Id                         max_cb    = 0;
    for (const auto& batch : batches_)
    {
        auto& totals     = frame_totals[batch.frame];
        max_queue        = std::max(max_queue, batch.queue);
        double& duration = batch.IsGraphics() ? totals.graphics : batch.IsCompute() ? totals.compute : totals.transfer;
        for (size_t node : batch.nodes)
        {
            const auto& r = recordings_[node];
            max_cb        = std::max(max_cb, r.id);
            duration += r.us;
        }
    }

    // A complete frame can contain a present without any queue submits.
    for (uint64_t frame = 1; frame <= last_full_frame; ++frame)
    {
        frame_totals.try_emplace(frame);
    }

    Totals total;
    for (const auto& entry : frame_totals)
    {
        total.graphics += entry.second.graphics;
        total.compute += entry.second.compute;
        total.transfer += entry.second.transfer;
    }

    // Allow wide capture IDs without shifting subsequent columns on individual rows.
    const auto width = [](uint64_t value, int minimum) {
        return std::max(minimum, static_cast<int>(std::to_string(value).size()));
    };
    const int  frame_width = frame_totals.empty() ? 5 : width(frame_totals.rbegin()->first, 5);
    const int  queue_width = width(max_queue, 5);
    const int  cb_width    = width(max_cb, 6);
    const auto flags       = output.flags();
    output << std::right << std::setw(frame_width) << "Frame" << "  " << std::setw(queue_width) << "Queue"
           << "  Type      " << std::setw(cb_width) << "CmdBuf" << "  " << std::setw(11) << "Time_us" << '\n';
    for (const auto& batch : batches_)
    {
        for (size_t node : batch.nodes)
        {
            const auto& r = recordings_[node];
            output << std::setw(frame_width) << batch.frame << "  " << std::setw(queue_width) << batch.queue << "  "
                   << std::left << std::setw(8) << batch.QueueType() << std::right << "  " << std::setw(cb_width)
                   << r.id << "  " << std::setw(11) << FormatMicroseconds(r.us) << '\n';
        }
    }

    // Each column's grand total is also its widest numeric value.
    const auto time_width = [](double us, int minimum) {
        return std::max(minimum, static_cast<int>(FormatMicroseconds(us).size()));
    };
    const int  graphics_width = time_width(total.graphics, 11);
    const int  compute_width  = time_width(total.compute, 10);
    const int  transfer_width = time_width(total.transfer, 11);
    const int  all_width      = time_width(total.All(), 8);
    const auto print_row      = [&](const auto&        label,
                               const std::string& graphics,
                               const std::string& compute,
                               const std::string& transfer,
                               const std::string& all) {
        output << std::setw(frame_width) << label << "  " << std::setw(graphics_width) << graphics << "  "
               << std::setw(compute_width) << compute << "  " << std::setw(transfer_width) << transfer << "  "
               << std::setw(all_width) << all << '\n';
    };
    const auto print_totals = [&](const auto& label, const Totals& totals) {
        print_row(label,
                  FormatMicroseconds(totals.graphics),
                  FormatMicroseconds(totals.compute),
                  FormatMicroseconds(totals.transfer),
                  FormatMicroseconds(totals.All()));
    };

    output << '\n';
    print_row("Frame", "Graphics_us", "Compute_us", "Transfer_us", "All_us");
    for (const auto& [frame, times] : frame_totals)
    {
        print_totals(frame, times);
    }
    print_totals("Total", total);
    output.flags(flags);
}

void VulkanCommandBufferProfiler::WriteGraph(uint64_t frame, std::ostream& out) const
{
    // Timeline waits can precede their signal in host submission order. Include earlier
    // signals when matching values, then discard dependencies outside this frame.
    std::map<Id, std::map<uint64_t, size_t>> timeline;
    for (size_t i = 0; i < batches_.size(); ++i)
    {
        for (const auto& signal : batches_[i].signals)
        {
            if (signal.timeline)
            {
                timeline[signal.id][signal.value] = i;
            }
        }
    }

    // A host signal can satisfy a wait before a higher GPU signal. It has no source node.
    for (const auto& [id, values] : host_signals_)
    {
        for (uint64_t value : values)
        {
            timeline[id][value] = batches_.size();
        }
    }

    out << "digraph frame_" << frame << " {\n";
    std::map<uint64_t, std::vector<size_t>> clusters;
    std::map<Id, size_t>                    previous;
    std::map<Id, size_t>                    binary;
    std::map<size_t, std::vector<size_t>>   waits;
    std::map<size_t, size_t>                predecessor;
    for (size_t i = 0; i < batches_.size(); ++i)
    {
        const auto& batch = batches_[i];
        if (batch.frame != frame)
        {
            continue;
        }
        // Sparse binds participate in explicit semaphore chains but have no
        // implicit order relative to command buffers on the same queue.
        if (!batch.sparse)
        {
            auto prev = previous.find(batch.queue);
            if (prev != previous.end())
            {
                predecessor[i] = prev->second;
            }
            previous[batch.queue] = i;
        }
        for (const auto& wait : batch.waits)
        {
            if (wait.timeline)
            {
                const auto& signals = timeline[wait.id];
                auto        signal  = signals.lower_bound(wait.value);
                if (signal != signals.end() && signal->second < batches_.size() &&
                    batches_[signal->second].frame == frame)
                {
                    waits[i].push_back(signal->second);
                }
            }
            else
            {
                auto signal = binary.find(wait.id);
                if (signal != binary.end())
                {
                    waits[i].push_back(signal->second);
                    binary.erase(signal);
                }
            }
        }
        for (const auto& signal : batch.signals)
        {
            if (!signal.timeline)
            {
                binary[signal.id] = i;
            }
        }
        for (size_t j = 0; j < batch.nodes.size(); ++j)
        {
            size_t      node = batch.nodes[j];
            const auto& r    = recordings_[node];
            clusters[batch.submit_index].push_back(node);
            out << "  n" << node << " [label=\"Command buffer (" << batch.queue << ", " << batch.QueueType() << ", "
                << r.id << "): " << FormatMicroseconds(r.us) << " us\"];\n";
            if (j)
            {
                out << "  n" << batch.nodes[j - 1] << " -> n" << node << " [style=dashed];\n";
            }
        }
    }

    // Group all nonempty batches from one API call. Keep edges at graph scope
    // so a dependency never pulls a node into another submission's cluster.
    for (const auto& [index, nodes] : clusters)
    {
        out << "  subgraph cluster_submit_" << index << " {\n"
            << "    label=\"Submit " << index << "\";\n"
            << "    style=\"rounded,filled\"; color=\"#cbd5e1\"; fillcolor=\"#f1f5f9\";\n";
        for (size_t node : nodes)
        {
            out << "    n" << node << ";\n";
        }
        out << "  }\n";
    }

    // Walk backwards through empty submits. A path containing any semaphore wait
    // is a solid dependency. Pure queue order is dashed.
    for (size_t i = 0; i < batches_.size(); ++i)
    {
        const auto& batch = batches_[i];
        if (batch.frame != frame || batch.nodes.empty())
        {
            continue;
        }
        std::vector<std::pair<size_t, bool>> pending{ { i, false } };
        std::set<std::pair<size_t, bool>>    visited;
        while (!pending.empty())
        {
            auto [index, semaphore] = pending.back();
            pending.pop_back();
            if (!visited.emplace(index, semaphore).second)
            {
                continue;
            }
            const auto& nodes = batches_[index].nodes;
            if (index != i && !nodes.empty())
            {
                out << "  n" << nodes.back() << " -> n" << batch.nodes.front()
                    << (semaphore ? ";\n" : " [style=dashed];\n");
                continue;
            }
            auto prev = predecessor.find(index);
            if (prev != predecessor.end())
            {
                pending.emplace_back(prev->second, semaphore);
            }
            for (size_t src : waits[index])
            {
                pending.emplace_back(src, true);
            }
        }
    }
    out << "}\n";
}

GFXRECON_END_NAMESPACE(decode)
GFXRECON_END_NAMESPACE(gfxrecon)
