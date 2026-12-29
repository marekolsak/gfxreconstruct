// SPDX-License-Identifier: MIT
#include "decode/vulkan_command_buffer_profiler.h"
#include "decode/common_object_info_table.h"
#include "generated/generated_vulkan_struct_decoders.h"
#include "decode/vulkan_replay_options.h"
#include "graphics/vulkan_feature_util.h"
#include "graphics/vulkan_struct_get_pnext.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <set>
#include <sstream>
#include <string>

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
    state.use_reset_ext = graphics::feature_util::IsSupportedExtension(
        create.ppEnabledExtensionNames, create.enabledExtensionCount, VK_EXT_HOST_QUERY_RESET_EXTENSION_NAME);
}

static VkQueryPoolPerformanceCreateInfoKHR CounterQueryInfo(uint32_t family, const std::vector<uint32_t>& indices)
{
    VkQueryPoolPerformanceCreateInfoKHR info{ VK_STRUCTURE_TYPE_QUERY_POOL_PERFORMANCE_CREATE_INFO_KHR };
    info.queueFamilyIndex  = family;
    info.counterIndexCount = static_cast<uint32_t>(indices.size());
    info.pCounterIndices   = indices.data();
    return info;
}

static std::string NormalizeCounter(std::string name)
{
    for (char& c : name)
    {
        c = c == '_' ? ' ' : static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return name;
}

static const char* UnitSuffix(VkPerformanceCounterUnitKHR unit)
{
    switch (unit)
    {
        case VK_PERFORMANCE_COUNTER_UNIT_PERCENTAGE_KHR:
            return "_%";
        case VK_PERFORMANCE_COUNTER_UNIT_NANOSECONDS_KHR:
            return "_ns";
        case VK_PERFORMANCE_COUNTER_UNIT_BYTES_KHR:
            return "_B";
        case VK_PERFORMANCE_COUNTER_UNIT_BYTES_PER_SECOND_KHR:
            return "_B/s";
        case VK_PERFORMANCE_COUNTER_UNIT_KELVIN_KHR:
            return "_K";
        case VK_PERFORMANCE_COUNTER_UNIT_WATTS_KHR:
            return "_W";
        case VK_PERFORMANCE_COUNTER_UNIT_VOLTS_KHR:
            return "_V";
        case VK_PERFORMANCE_COUNTER_UNIT_AMPS_KHR:
            return "_A";
        case VK_PERFORMANCE_COUNTER_UNIT_HERTZ_KHR:
            return "_Hz";
        case VK_PERFORMANCE_COUNTER_UNIT_CYCLES_KHR:
            return "_cycles";
        default:
            return "";
    }
}

namespace
{
// A single reading can already be UINT64_MAX. Split integer sums at 18
// decimal digits to keep carries exact on platforms without 128-bit integers.
struct CounterSum
{
    static constexpr int64_t base      = 1'000'000'000'000'000'000LL;
    int64_t                  high      = 0;
    int64_t                  low       = 0;
    long double              floating  = 0;
    bool                     has_float = false;
    bool                     available = false;

    template <typename T>
    void AddInteger(T value)
    {
        high += static_cast<int64_t>(value / base);
        low += static_cast<int64_t>(value % base);
        high += low / base;
        low %= base;
    }

    void Add(VkPerformanceCounterResultKHR value, VkPerformanceCounterStorageKHR storage)
    {
        switch (storage)
        {
            case VK_PERFORMANCE_COUNTER_STORAGE_INT32_KHR:
                AddInteger(value.int32);
                break;
            case VK_PERFORMANCE_COUNTER_STORAGE_INT64_KHR:
                AddInteger(value.int64);
                break;
            case VK_PERFORMANCE_COUNTER_STORAGE_UINT32_KHR:
                AddInteger(value.uint32);
                break;
            case VK_PERFORMANCE_COUNTER_STORAGE_UINT64_KHR:
                AddInteger(value.uint64);
                break;
            case VK_PERFORMANCE_COUNTER_STORAGE_FLOAT32_KHR:
                floating += value.float32;
                has_float = true;
                break;
            case VK_PERFORMANCE_COUNTER_STORAGE_FLOAT64_KHR:
                floating += value.float64;
                has_float = true;
                break;
            case VK_PERFORMANCE_COUNTER_STORAGE_MAX_ENUM_KHR:
                return; // Unavailable on this queue.
            default:
                throw VulkanProfilingError("Unknown performance counter storage type");
        }
        available = true;
    }

    long double Value() const { return floating + (static_cast<long double>(high) * base + low); }
    std::string Format(VkPerformanceCounterUnitKHR unit) const;
};

std::string CounterSum::Format(VkPerformanceCounterUnitKHR unit) const
{
    if (!available)
    {
        return "-";
    }
    if (!has_float)
    {
        // The two parts may have opposite signs after cancellation.
        auto whole     = high;
        auto remainder = low;
        if (whole > 0 && remainder < 0)
        {
            --whole;
            remainder += base;
        }
        else if (whole < 0 && remainder > 0)
        {
            ++whole;
            remainder -= base;
        }
        if (!whole)
        {
            return std::to_string(remainder);
        }
        std::ostringstream integer;
        integer << whole << std::setw(18) << std::setfill('0') << std::abs(remainder);
        return integer.str();
    }
    const long double  number = Value();
    std::ostringstream out;
    if (unit == VK_PERFORMANCE_COUNTER_UNIT_PERCENTAGE_KHR)
    {
        out << std::fixed << std::setprecision(2);
    }
    else if (std::trunc(number) == number)
    {
        // Drivers such as RADV return integer counts in floating-point storage.
        out << std::fixed << std::setprecision(0);
    }
    else
    {
        out << std::setprecision(10);
    }
    out << number;
    return out.str();
}

struct ColumnSum
{
    CounterSum numerator;
    CounterSum denominator;

    void Add(const auto& reading, bool ratio)
    {
        numerator.Add(reading.numerator.value, reading.numerator.storage);
        if (ratio)
        {
            denominator.Add(reading.denominator.value, reading.denominator.storage);
        }
    }

    std::string Format(const auto& column) const
    {
        if (!column.IsRatio())
        {
            return numerator.Format(column.numerator.unit);
        }
        const long double divisor = denominator.Value();
        if (!numerator.available || !denominator.available || !std::isfinite(divisor) || divisor == 0)
        {
            return "-";
        }
        const long double percent = 100.0L * numerator.Value() / divisor;
        if (!std::isfinite(percent))
        {
            return "-";
        }
        std::ostringstream out;
        out << std::fixed << std::setprecision(2) << percent << '%';
        return out.str();
    }
};

} // namespace

static std::string CounterName(const VkPerformanceCounterDescriptionKHR& desc, bool qualified)
{
    return qualified ? std::string(desc.category) + ":" + desc.name : desc.name;
}

static uint32_t FindCounter(const std::string&                                     name,
                            const std::vector<VkPerformanceCounterDescriptionKHR>& descriptions)
{
    const auto key       = NormalizeCounter(name);
    const bool qualified = key.find(':') != std::string::npos;
    uint32_t   match     = UINT32_MAX;
    for (uint32_t i = 0; i < descriptions.size(); ++i)
    {
        if (!key.empty() && NormalizeCounter(CounterName(descriptions[i], qualified)) == key)
        {
            if (match != UINT32_MAX)
            {
                throw VulkanProfilingError("Ambiguous performance counter '" + name + "'. Specify category:name.");
            }
            match = i;
        }
    }
    return match;
}

void VulkanCommandBufferProfiler::EnableCounters(VkDevice                                     device,
                                                 VkPhysicalDevice                             physical_device,
                                                 const graphics::VulkanInstanceTable&         table,
                                                 const VkDeviceCreateInfo&                    create,
                                                 const std::vector<VulkanPerfCounterRequest>& options,
                                                 const graphics::VulkanInjectedDeviceCalls&   calls)
{
    if (options.empty())
    {
        return;
    }

    auto& state = devices_.at(device);
    struct FamilyCounters
    {
        std::vector<VkPerformanceCounterKHR>            counters;
        std::vector<VkPerformanceCounterDescriptionKHR> descriptions;
    };
    std::map<uint32_t, FamilyCounters> families;
    const auto enumerate = table.EnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR;
    for (uint32_t q = 0; q < create.queueCreateInfoCount; ++q)
    {
        const uint32_t family = create.pQueueCreateInfos[q].queueFamilyIndex;
        if (families.contains(family) ||
            !(state.families.at(family).queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)))
        {
            continue;
        }
        uint32_t count = 0;
        if (enumerate(physical_device, family, &count, nullptr, nullptr) != VK_SUCCESS)
        {
            throw VulkanProfilingError("Cannot enumerate performance counters for queue family " +
                                       std::to_string(family));
        }
        if (!count)
        {
            continue;
        }
        std::vector<VkPerformanceCounterKHR>            counters(count, { VK_STRUCTURE_TYPE_PERFORMANCE_COUNTER_KHR });
        std::vector<VkPerformanceCounterDescriptionKHR> descriptions(
            count, { VK_STRUCTURE_TYPE_PERFORMANCE_COUNTER_DESCRIPTION_KHR });
        if (enumerate(physical_device, family, &count, counters.data(), descriptions.data()) != VK_SUCCESS)
        {
            throw VulkanProfilingError("Cannot read performance counters for queue family " + std::to_string(family));
        }

        descriptions.resize(count);
        families.emplace(family, FamilyCounters{ std::move(counters), std::move(descriptions) });
    }

    // Resolve the suffix once for all queues. A qualified denominator
    // (category:name) takes precedence over a custom header (name:header).
    auto                     requests = options;
    std::vector<std::string> headers(requests.size());
    std::vector<bool>        higher_is_better(requests.size());
    for (size_t col = 0; col < requests.size(); ++col)
    {
        // The marker belongs to the result column, never to a Vulkan counter name.
        auto& denominator = requests[col].denominator;
        auto& last        = denominator.empty() ? requests[col].numerator : denominator;
        if (last.ends_with('+'))
        {
            last.pop_back();
            if (last.empty())
            {
                throw VulkanProfilingError("Expected a performance counter name before '+'");
            }
            higher_is_better[col] = true;
        }

        const auto colon = denominator.rfind(':');
        if (colon == std::string::npos)
        {
            continue;
        }
        const bool qualified = std::any_of(families.begin(), families.end(), [&](const auto& family) {
            return FindCounter(denominator, family.second.descriptions) != UINT32_MAX;
        });
        if (!qualified)
        {
            if (colon == 0 || colon + 1 == denominator.size())
            {
                throw VulkanProfilingError("--add-perf-counter-ratio requires a nonempty denominator and header");
            }
            headers[col] = denominator.substr(colon + 1);
            if (headers[col].find_first_of(" \t\n\r\f\v") != std::string::npos)
            {
                throw VulkanProfilingError("--add-perf-counter-ratio header must not contain whitespace");
            }
            denominator.resize(colon);
        }
    }

    columns_.resize(requests.size());
    std::vector<bool>              found(requests.size());
    std::map<uint32_t, CounterSet> sets;
    for (const auto& [family, available] : families)
    {
        const auto&           counters     = available.counters;
        const auto&           descriptions = available.descriptions;
        CounterSet set;
        std::vector<uint32_t> raw_indices;
        auto                  bind = [&](size_t col, uint32_t index, bool denominator) {
            const auto& request = requests[col];
            const auto& name    = denominator ? request.denominator : request.numerator;
            const auto& counter = counters[index];
            const auto& desc    = descriptions[index];
            auto&       column  = columns_[col];
            auto&       operand = denominator ? column.denominator : column.numerator;
            if (operand.name.empty())
            {
                operand.name = CounterName(desc, name.find(':') != std::string::npos);
                std::erase(operand.name, ' ');
                operand.category = NormalizeCounter(desc.category);
                operand.unit     = counter.unit;
                operand.name += UnitSuffix(operand.unit);
            }
            else if (operand.category != NormalizeCounter(desc.category) || operand.unit != counter.unit)
            {
                throw VulkanProfilingError("Inconsistent category or unit for performance counter '" + name + "'");
            }

            const auto   it   = std::find(set.indices.begin(), set.indices.end(), index);
            const size_t slot = it - set.indices.begin();
            if (it == set.indices.end())
            {
                set.indices.push_back(index);
            }
            set.results.push_back({ col, slot, denominator, counter.storage });
        };

        for (size_t col = 0; col < requests.size(); ++col)
        {
            const auto&    request   = requests[col];
            const uint32_t numerator = FindCounter(request.numerator, descriptions);
            if (numerator == UINT32_MAX)
            {
                continue;
            }
            if (request.denominator.empty())
            {
                if (std::find(raw_indices.begin(), raw_indices.end(), numerator) != raw_indices.end())
                {
                    throw VulkanProfilingError("Duplicate performance counter '" + request.numerator + "'");
                }
                raw_indices.push_back(numerator);
                bind(col, numerator, false);
            }
            else
            {
                // A ratio requires both operands on the same queue family.
                const uint32_t denominator = FindCounter(request.denominator, descriptions);
                if (denominator == UINT32_MAX)
                {
                    continue;
                }
                bind(col, numerator, false);
                bind(col, denominator, true);
            }
            auto& column = columns_[col];
            column.name  = column.numerator.name;
            if (!headers[col].empty())
            {
                column.name = headers[col];
            }
            else if (column.IsRatio())
            {
                column.name += "/" + column.denominator.name;
            }
            if (higher_is_better[col])
            {
                column.name += '+';
            }
            column.width = std::max(column.width, static_cast<int>(column.name.size()));
            found[col] = true;
        }
        if (!set.indices.empty())
        {
            const auto info   = CounterQueryInfo(family, set.indices);
            uint32_t   passes = 0;
            table.GetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR(physical_device, &info, &passes);
            if (passes != 1)
            {
                throw VulkanProfilingError("Performance counters on queue family " + std::to_string(family) +
                                           " require " + std::to_string(passes) +
                                           " passes. Only one pass is supported.");
            }
            sets.emplace(family, std::move(set));
        }
    }
    for (size_t col = 0; col < requests.size(); ++col)
    {
        if (!found[col])
        {
            const auto& request = requests[col];
            if (!request.denominator.empty())
            {
                throw VulkanProfilingError("No requested queue family exposes both performance counters '" +
                                           request.numerator + "' and '" + request.denominator + "'");
            }
            throw VulkanProfilingError("Unknown performance counter '" + request.numerator +
                                       "' on requested queue families");
        }
    }

    // Acquire before vkBeginCommandBuffer, after validating all requests.
    VkAcquireProfilingLockInfoKHR lock{ VK_STRUCTURE_TYPE_ACQUIRE_PROFILING_LOCK_INFO_KHR };
    const VkResult                result = calls.Open()->AcquireProfilingLockKHR(device, &lock);
    if (result != VK_SUCCESS)
    {
        throw VulkanProfilingError("vkAcquireProfilingLockKHR failed (VkResult " + std::to_string(result) + ")");
    }
    state.counters = std::move(sets);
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
    // The loader can expose the core entry point even for a Vulkan 1.1 instance.
    const auto host_reset = state.use_reset_ext ? vk->ResetQueryPoolEXT : vk->ResetQueryPool;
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

    // Keep CmdBeginQuery first for command-buffer-scoped counters and
    // keep timestamp resets outside the performance measurement.
    auto counters = state.counters.find(family);
    if (can_reset && counters == state.counters.end())
    {
        vk->CmdResetQueryPool(cb.handle, pool, first, 2);
    }
    else
    {
        host_reset(device, pool, first, 2);
    }
    if (counters != state.counters.end())
    {
        auto& set             = counters->second;
        recording.perf_family = family;
        if (set.pools.empty() || set.next_query == page_size)
        {
            const auto            perf = CounterQueryInfo(family, set.indices);
            VkQueryPoolCreateInfo info{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, &perf };
            info.queryType  = VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR;
            info.queryCount = page_size;
            VkQueryPool perf_pool;
            if (vk->CreateQueryPool(device, &info, nullptr, &perf_pool) != VK_SUCCESS)
            {
                throw VulkanProfilingError("Failed to allocate performance queries");
            }
            // Vulkan forbids resetting a performance query in the command buffer that uses it.
            host_reset(device, perf_pool, 0, page_size);
            set.pools.push_back(perf_pool);
            set.next_query = 0;
        }
        recording.perf_pool  = set.pools.back();
        recording.perf_query = set.next_query++;
        vk->CmdBeginQuery(cb.handle, recording.perf_pool, recording.perf_query, 0);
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
    auto vk = calls.Open();
    // No action commands are legal between a suspension and its matching resume.
    if (cb.rendering_boundaries.resumes || cb.rendering_boundaries.suspends)
    {
        // The application may discard this recording. AddRecording checks it on submission.
        r.unsupported = "dynamic rendering spans primary command buffers";
    }
    else
    {
        vk->CmdWriteTimestamp(cb.handle, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, r.pool, r.first + 1);
    }
    // Even a discarded recording must have no active query at vkEndCommandBuffer.
    if (r.perf_pool)
    {
        vk->CmdEndQuery(cb.handle, r.perf_pool, r.perf_query);
    }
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
    if (queue.remapped_compute)
    {
        batch.queue_flags = VK_QUEUE_COMPUTE_BIT;
    }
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
    std::vector<VkPerformanceCounterResultKHR> results;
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
        if (r.perf_pool)
        {
            const auto& set = state.counters.at(r.perf_family);
            results.resize(set.indices.size());
            const size_t bytes = results.size() * sizeof(results[0]);
            if (vk->GetQueryPoolResults(device, r.perf_pool, r.perf_query, 1, bytes, results.data(), bytes, 0) !=
                VK_SUCCESS)
            {
                throw VulkanProfilingError("Failed to read performance counters for command buffer " +
                                           std::to_string(r.id));
            }
            r.values.resize(columns_.size());
            for (const auto& result : set.results)
            {
                auto& reading = r.values[result.column];
                auto& operand = result.denominator ? reading.denominator : reading.numerator;
                operand       = { results[result.index], result.storage };
            }
            for (size_t i = 0; i < r.values.size(); ++i)
            {
                auto&     column = columns_[i];
                ColumnSum single;
                single.Add(r.values[i], column.IsRatio());
                column.width = std::max(column.width, static_cast<int>(single.Format(column).size()));
            }
        }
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
    for (const auto& [family, set] : it->second.counters)
    {
        for (auto pool : set.pools)
        {
            vk->DestroyQueryPool(device, pool, nullptr);
        }
    }
    if (!it->second.counters.empty())
    {
        vk->ReleaseProfilingLockKHR(device);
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

bool VulkanCommandBufferProfiler::CounterReading::IsFinite() const
{
    switch (storage)
    {
        case VK_PERFORMANCE_COUNTER_STORAGE_FLOAT32_KHR:
            return std::isfinite(value.float32);
        case VK_PERFORMANCE_COUNTER_STORAGE_FLOAT64_KHR:
            return std::isfinite(value.float64);
        case VK_PERFORMANCE_COUNTER_STORAGE_MAX_ENUM_KHR:
            return false;
        default:
            return true;
    }
}

void VulkanCommandBufferProfiler::Report(uint64_t last_full_frame, std::ostream& output) const
{
    struct Totals
    {
        explicit Totals(size_t count) : counters(count) {}

        double graphics = 0.0;
        double compute  = 0.0;
        double transfer = 0.0;
        std::vector<ColumnSum> counters;

        double All() const { return graphics + compute + transfer; }
    };

    auto                       columns = columns_;
    Totals                     total(columns.size());
    std::map<uint64_t, Totals> frame_totals;
    Id                         max_queue = 0;
    Id                         max_cb    = 0;
    double                     max_us    = 0.0;
    for (const auto& batch : batches_)
    {
        auto& totals     = frame_totals.try_emplace(batch.frame, columns.size()).first->second;
        max_queue        = std::max(max_queue, batch.queue);
        double& duration = batch.IsGraphics() ? totals.graphics : batch.IsCompute() ? totals.compute : totals.transfer;
        for (size_t node : batch.nodes)
        {
            const auto& r = recordings_[node];
            max_cb        = std::max(max_cb, r.id);
            max_us        = std::max(max_us, r.us);
            duration += r.us;
            for (size_t i = 0; i < r.values.size(); ++i)
            {
                const auto& reading = r.values[i];
                // Include both readings or neither so the sums cover identical work.
                const bool ratio = columns[i].IsRatio();
                if (!reading.numerator.IsFinite() || (ratio && !reading.denominator.IsFinite()))
                {
                    continue;
                }
                totals.counters[i].Add(reading, ratio);
                total.counters[i].Add(reading, ratio);
            }
        }
    }

    // A complete frame can contain a present without any queue submits.
    for (uint64_t frame = 1; frame <= last_full_frame; ++frame)
    {
        frame_totals.try_emplace(frame, columns.size());
    }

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
    const auto time_width = [](double us, int minimum) {
        return std::max(minimum, static_cast<int>(FormatMicroseconds(us).size()));
    };
    const int  duration_width = time_width(max_us, 7);
    const int  frame_width = frame_totals.empty() ? 5 : width(frame_totals.rbegin()->first, 5);
    const int  queue_width = width(max_queue, 5);
    const int  cb_width    = width(max_cb, 6);
    const auto flags       = output.flags();
    output << std::right << std::setw(frame_width) << "Frame"
           << "  " << std::setw(queue_width) << "Queue"
           << "  Type      " << std::setw(cb_width) << "CmdBuf"
           << "  " << std::setw(duration_width) << "Time_us";
    auto print_counter_header = [&]() {
        for (const auto& column : columns)
        {
            output << "  " << std::setw(column.width) << column.name;
        }
        output << '\n';
    };
    print_counter_header();
    for (const auto& batch : batches_)
    {
        for (size_t node : batch.nodes)
        {
            const auto& r = recordings_[node];
            output << std::setw(frame_width) << batch.frame << "  " << std::setw(queue_width) << batch.queue << "  "
                   << std::left << std::setw(8) << batch.QueueType() << std::right << "  " << std::setw(cb_width)
                   << r.id << "  " << std::setw(duration_width) << FormatMicroseconds(r.us);
            for (size_t i = 0; i < columns_.size(); ++i)
            {
                ColumnSum single;
                if (!r.values.empty())
                {
                    single.Add(r.values[i], columns[i].IsRatio());
                }
                output << "  " << std::setw(columns[i].width) << single.Format(columns[i]);
            }
            output << '\n';
        }
    }

    // A signed counter can have a frame sum wider than the grand total.
    auto widen_totals = [&](const Totals& totals) {
        for (size_t i = 0; i < totals.counters.size(); ++i)
        {
            const auto value = totals.counters[i].Format(columns[i]);
            columns[i].width = std::max(columns[i].width, static_cast<int>(value.size()));
        }
    };
    for (const auto& [frame, totals] : frame_totals)
    {
        widen_totals(totals);
    }
    widen_totals(total);

    // Each timing column's grand total is its widest numeric value.
    const int  graphics_width = time_width(total.graphics, 11);
    const int  compute_width  = time_width(total.compute, 10);
    const int  transfer_width = time_width(total.transfer, 11);
    const int  all_width      = time_width(total.All(), 6);
    const auto print_row      = [&](const auto&        label,
                               const std::string& graphics,
                               const std::string& compute,
                               const std::string& transfer,
                               const std::string& all) {
        output << std::setw(frame_width) << label << "  " << std::setw(graphics_width) << graphics << "  "
               << std::setw(compute_width) << compute << "  " << std::setw(transfer_width) << transfer << "  "
               << std::setw(all_width) << all;
    };
    const auto print_totals = [&](const auto& label, const Totals& totals) {
        print_row(label,
                  FormatMicroseconds(totals.graphics),
                  FormatMicroseconds(totals.compute),
                  FormatMicroseconds(totals.transfer),
                  FormatMicroseconds(totals.All()));
        for (size_t i = 0; i < columns.size(); ++i)
        {
            const auto& column = columns[i];
            output << "  " << std::setw(column.width) << totals.counters[i].Format(column);
        }
        output << '\n';
    };

    output << '\n';
    print_row("Frame", "Graphics_us", "Compute_us", "Transfer_us", "All_us");
    print_counter_header();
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
