// SPDX-License-Identifier: MIT
#include <catch2/catch.hpp>
#include "decode/common_object_info_table.h"
#include "decode/vulkan_command_buffer_profiler.h"
#include "format/format_util.h"
#include "generated/generated_vulkan_struct_decoders.h"

#include <cstring>
#include <sstream>
#include <stdexcept>

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(decode)
namespace
{
std::vector<uint32_t> writes;
std::vector<uint32_t> reads;

VKAPI_ATTR VkResult VKAPI_CALL CreatePool(VkDevice,
                                          const VkQueryPoolCreateInfo* info,
                                          const VkAllocationCallbacks*,
                                          VkQueryPool* pool)
{
    CHECK(info->queryType == VK_QUERY_TYPE_TIMESTAMP);
    *pool = format::FromHandleId<VkQueryPool>(1);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL ResetPair(VkCommandBuffer, VkQueryPool, uint32_t first, uint32_t count)
{
    // A discarded recording can leave its second timestamp unwritten.
    CHECK(first == (writes.empty() ? 0u : (writes.back() / 2 + 1) * 2));
    CHECK(count == 2);
}

VKAPI_ATTR void VKAPI_CALL Timestamp(VkCommandBuffer, VkPipelineStageFlagBits stage, VkQueryPool, uint32_t query)
{
    CHECK(stage == VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    writes.push_back(query);
}

VKAPI_ATTR VkResult VKAPI_CALL Results(VkDevice,
                                       VkQueryPool,
                                       uint32_t first,
                                       uint32_t count,
                                       size_t,
                                       void*              data,
                                       VkDeviceSize       stride,
                                       VkQueryResultFlags flags)
{
    CHECK(count == 2);
    CHECK(stride == sizeof(uint64_t));
    CHECK(flags == VK_QUERY_RESULT_64_BIT);
    reads.push_back(first);
    auto* ticks = static_cast<uint64_t*>(data);
    ticks[0]    = 0xffffff00;
    ticks[1]    = 546;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL DestroyPool(VkDevice, VkQueryPool, const VkAllocationCallbacks*) {}

graphics::VulkanDeviceTable MakeTable()
{
    writes.clear();
    reads.clear();
    graphics::VulkanDeviceTable table{};
    table.CreateQueryPool     = CreatePool;
    table.CmdResetQueryPool   = ResetPair;
    table.CmdWriteTimestamp   = Timestamp;
    table.GetQueryPoolResults = Results;
    table.DestroyQueryPool    = DestroyPool;
    return table;
}

template <typename T>
void DecodeId(HandlePointerDecoder<T>& decoder, format::HandleId id)
{
    const uint32_t attributes = format::PointerAttributes::kHasData | format::PointerAttributes::kIsSingle;
    uint8_t        data[sizeof(attributes) + sizeof(id)];
    std::memcpy(data, &attributes, sizeof(attributes));
    std::memcpy(data + sizeof(attributes), &id, sizeof(id));
    decoder.Decode(data, sizeof(data));
}

TEST_CASE("Command buffer timestamp pairs belong to recordings", "[vulkan_profiler]")
{
    auto                                table = MakeTable();
    graphics::VulkanInjectedDeviceCalls calls(&table);
    VulkanCommandBufferProfiler         profiler;
    VulkanQueueInfo                     queue{};
    queue.parent       = format::FromHandleId<VkDevice>(2);
    queue.capture_id   = 3;
    queue.family_index = 0;
    profiler.Register(
        queue.parent,
        2.0f,
        { { VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, 1, 32, {} }, { VK_QUEUE_COMPUTE_BIT, 1, 32, {} } },
        VkDeviceCreateInfo{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO });
    VulkanCommandBufferInfo cb{};
    cb.capture_id = 42;
    auto record   = [&]() {
        profiler.Begin(queue.parent, queue.family_index, cb, calls);
        profiler.End(cb, calls);
    };

    // Decode one captured handle without mapping it to a live Vulkan object.
    CommonObjectInfoTable objects;
    Decoded_VkSubmitInfo  submit{};
    DecodeAllocator::Begin();
    DecodeId(submit.pCommandBuffers, cb.capture_id);

    record();
    profiler.Submit(1, queue, submit, objects);
    CHECK_THROWS_AS(profiler.Submit(2, queue, submit, objects), VulkanProfilingError);
    record(); // Never submitted. Reading this pair would return VK_NOT_READY.
    record();
    profiler.Submit(2, queue, submit, objects);

    queue.capture_id   = 4;
    queue.family_index = 1;
    cb.capture_id      = 43;
    Decoded_VkSubmitInfo compute_submit{};
    DecodeId(compute_submit.pCommandBuffers, cb.capture_id);
    record();
    profiler.Submit(2, queue, compute_submit, objects);
    DecodeAllocator::End();
    profiler.Collect(queue.parent, calls);
    // Each wrapped interval is 802 ticks at 2 ns per tick. Sum before rounding
    // so the two 1.604 us recordings in frame 2 give 3.21 us.
    std::ostringstream output;
    profiler.Report(2, output);
    CHECK(output.str() == R"(Frame  Queue  Type      CmdBuf      Time_us
    1      3  graphics      42         1.60
    2      3  graphics      42         1.60
    2      4  compute       43         1.60

Frame  Graphics_us  Compute_us  Transfer_us    All_us
    1         1.60        0.00         0.00      1.60
    2         1.60        1.60         0.00      3.21
Total         3.21        1.60         0.00      4.81
)");
    CHECK(writes == std::vector<uint32_t>{ 0, 1, 2, 3, 4, 5, 6, 7 });
    CHECK(reads == std::vector<uint32_t>{ 0, 4, 6 });
}
TEST_CASE("Profiling requires a single physical device per logical device", "[vulkan_profiler]")
{
    VulkanCommandBufferProfiler   profiler;
    VkDeviceGroupDeviceCreateInfo group{ VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO };
    const VkPhysicalDevice        devices[] = { format::FromHandleId<VkPhysicalDevice>(1),
                                                format::FromHandleId<VkPhysicalDevice>(2) };
    group.pPhysicalDevices                  = devices;
    group.physicalDeviceCount               = 2;
    VkDeviceCreateInfo create{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &group };
    const auto         device = format::FromHandleId<VkDevice>(3);
    CHECK_THROWS_AS(profiler.Register(device, 1.0f, {}, create), VulkanProfilingError);
    group.physicalDeviceCount = 1;
    CHECK_NOTHROW(profiler.Register(device, 1.0f, {}, create));
}

TEST_CASE("Failed queue operations invalidate a command buffer profile", "[vulkan_profiler]")
{
    for (const auto* operation : { "vkQueueSubmit", "vkQueueSubmit2", "vkQueueBindSparse" })
    {
        CHECK_NOTHROW(VulkanCommandBufferProfiler::CheckSubmission(VK_SUCCESS, operation, "capture"));
        CHECK_THROWS_AS(
            VulkanCommandBufferProfiler::CheckSubmission(VK_ERROR_OUT_OF_DEVICE_MEMORY, operation, "capture"),
            VulkanProfilingError);
        CHECK_THROWS_AS(VulkanCommandBufferProfiler::CheckSubmission(VK_ERROR_DEVICE_LOST, operation, "replay"),
                        VulkanProfilingError);
    }
}

TEST_CASE("Unsupported queue families fail only on profiled submission", "[vulkan_profiler]")
{
    auto                                table = MakeTable();
    graphics::VulkanInjectedDeviceCalls calls(&table);
    VulkanCommandBufferProfiler         profiler;
    VulkanQueueInfo                     queue{};
    queue.parent = format::FromHandleId<VkDevice>(2);
    profiler.Register(queue.parent,
                      1.0f,
                      { { VK_QUEUE_GRAPHICS_BIT, 1, 0, {} }, { VK_QUEUE_TRANSFER_BIT, 1, 32, {} } },
                      VkDeviceCreateInfo{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO });

    VulkanCommandBufferInfo cb{};
    cb.capture_id = 42;
    CommonObjectInfoTable objects;
    Decoded_VkSubmitInfo  submit{};
    DecodeAllocator::Begin();
    DecodeId(submit.pCommandBuffers, cb.capture_id);
    for (uint32_t family : { 0u, 1u })
    {
        queue.family_index = family;
        profiler.Begin(queue.parent, family, cb, calls);
        profiler.End(cb, calls);
        CHECK(writes.empty());
        CHECK_THROWS_AS(profiler.Submit(1, queue, submit, objects), std::runtime_error);
    }
    DecodeAllocator::End();
    profiler.Collect(queue.parent, calls);
    CHECK(reads.empty());
}

VKAPI_ATTR VkResult VKAPI_CALL EnumerateCounters(
    VkPhysicalDevice, uint32_t, uint32_t* count, VkPerformanceCounterKHR* counters, VkPerformanceCounterDescriptionKHR*)
{
    *count = 2;
    if (counters)
    {
        counters[0].scope = VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_KHR;
        counters[1].scope = VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_BUFFER_KHR;
    }
    return VK_SUCCESS;
}

TEST_CASE("Command buffer profiling respects rendering and query boundaries", "[vulkan_profiler]")
{
    auto                                table = MakeTable();
    graphics::VulkanInjectedDeviceCalls calls(&table);
    VulkanCommandBufferProfiler         profiler;
    const auto                          device = format::FromHandleId<VkDevice>(2);
    profiler.Register(device,
                      1.0f,
                      { { VK_QUEUE_GRAPHICS_BIT, 1, 32, {} } },
                      VkDeviceCreateInfo{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO });
    VulkanCommandBufferInfo cb{};
    cb.capture_id = 42;
    profiler.Begin(device, 0, cb, calls);
    SECTION("Matched rendering in one primary is supported")
    {
        cb.rendering_boundaries.Append(false, true);
        cb.rendering_boundaries.Append(true, true);
        cb.rendering_boundaries.Append(true, false);
        profiler.End(cb, calls);
        CHECK(writes.size() == 2);
    }
    SECTION("A resume followed by a new suspension still crosses primary boundaries")
    {
        cb.rendering_boundaries.Append(true, false);
        cb.rendering_boundaries.Append(false, true);
        CHECK_NOTHROW(profiler.End(cb, calls));
        CHECK(writes.size() == 1);

        VulkanQueueInfo queue{};
        queue.parent       = device;
        queue.family_index = 0;
        CommonObjectInfoTable objects;
        Decoded_VkSubmitInfo  submit{};
        DecodeAllocator::Begin();
        DecodeId(submit.pCommandBuffers, cb.capture_id);
        SECTION("Submitting the unsupported recording fails")
        {
            CHECK_THROWS_AS(profiler.Submit(1, queue, submit, objects), std::runtime_error);
        }
        SECTION("Re-recording the handle discards the unsupported recording")
        {
            cb.rendering_boundaries = {};
            profiler.Begin(device, 0, cb, calls);
            profiler.End(cb, calls);
            CHECK_NOTHROW(profiler.Submit(1, queue, submit, objects));
            profiler.Collect(device, calls);
            CHECK(writes == std::vector<uint32_t>{ 0, 2, 3 });
            CHECK(reads == std::vector<uint32_t>{ 2 });
        }
        DecodeAllocator::End();
    }
    SECTION("Only selected command-buffer-scoped counters conflict")
    {
        const uint32_t                      indices[] = { 0, 1 };
        VkQueryPoolPerformanceCreateInfoKHR perf{ VK_STRUCTURE_TYPE_QUERY_POOL_PERFORMANCE_CREATE_INFO_KHR };
        perf.pCounterIndices   = indices;
        perf.counterIndexCount = 1;
        VkQueryPoolCreateInfo create{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, &perf };
        create.queryType = VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR;
        CHECK_FALSE(profiler.HasCommandBufferScope(VK_NULL_HANDLE, EnumerateCounters, create));
        perf.counterIndexCount = 2;
        CHECK(profiler.HasCommandBufferScope(VK_NULL_HANDLE, EnumerateCounters, create));
        CHECK_NOTHROW(profiler.CheckQuery(cb, false));
        CHECK_THROWS_AS(profiler.CheckQuery(cb, true), std::runtime_error);
        cb.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        CHECK_NOTHROW(profiler.CheckQuery(cb, true));
    }
    profiler.Discard(device, calls);
}

TEST_CASE("Sparse binds bridge explicit semaphore dependencies only", "[vulkan_profiler]")
{
    auto                                table = MakeTable();
    graphics::VulkanInjectedDeviceCalls calls(&table);
    VulkanCommandBufferProfiler         profiler(true);
    VulkanQueueInfo                     queue{};
    queue.parent       = format::FromHandleId<VkDevice>(2);
    queue.family_index = 0;
    profiler.Register(queue.parent,
                      1.0f,
                      { { VK_QUEUE_GRAPHICS_BIT, 1, 32, {} } },
                      VkDeviceCreateInfo{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO });
    CommonObjectInfoTable objects;
    VulkanSemaphoreInfo   timeline{};
    timeline.handle      = format::FromHandleId<VkSemaphore>(12);
    timeline.capture_id  = 12;
    timeline.is_timeline = true;
    objects.AddVkSemaphoreInfo(std::move(timeline));

    for (format::HandleId id : { 10, 11 })
    {
        VulkanSemaphoreInfo binary{};
        binary.capture_id = id;
        binary.handle     = format::FromHandleId<VkSemaphore>(id);
        objects.AddVkSemaphoreInfo(std::move(binary));
    }
    DecodeAllocator::Begin();
    auto submit = [&](format::HandleId id, format::HandleId queue_id, Decoded_VkSubmitInfo& args) {
        VulkanCommandBufferInfo cb{};
        cb.capture_id = id;
        profiler.Begin(queue.parent, 0, cb, calls);
        profiler.End(cb, calls);
        DecodeId(args.pCommandBuffers, id);
        queue.capture_id = queue_id;
        profiler.AdvanceSubmitIndex();
        profiler.Submit(1, queue, args, objects);
    };

    Decoded_VkSubmitInfo source{}, independent{}, destination{};
    // Two binary signals can have a shorter, ignored timeline value array.
    const uint32_t attributes               = format::PointerAttributes::kHasData | format::PointerAttributes::kIsArray;
    const format::SizeTEncodeType count     = 2;
    const format::HandleId        signals[] = { 10, 11 };
    uint8_t                       data[sizeof(attributes) + sizeof(count) + sizeof(signals)];
    std::memcpy(data, &attributes, sizeof(attributes));
    std::memcpy(data + sizeof(attributes), &count, sizeof(count));
    std::memcpy(data + sizeof(attributes) + sizeof(count), signals, sizeof(signals));
    source.pSignalSemaphores.Decode(data, sizeof(data));
    REQUIRE(source.pSignalSemaphores.GetLength() == 2);
    const uint64_t                value = 7;
    VkTimelineSemaphoreSubmitInfo values{ VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO };
    values.signalSemaphoreValueCount = 1;
    values.pSignalSemaphoreValues    = &value;
    VkSubmitInfo info{ VK_STRUCTURE_TYPE_SUBMIT_INFO, &values };
    source.decoded_value = &info;
    submit(40, 3, source);
    submit(41, 4, independent);

    // The binary wait has no corresponding timeline value.
    VkBindSparseInfo         bind{ VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, &values };
    Decoded_VkBindSparseInfo sparse{};
    sparse.decoded_value = &bind;
    DecodeId(sparse.pWaitSemaphores, 11);
    DecodeId(sparse.pSignalSemaphores, 12);
    profiler.BindSparse(1, queue, sparse, objects);

    destination.decoded_value = &info;
    DecodeId(destination.pWaitSemaphores, 12);
    values.waitSemaphoreValueCount = 1;
    values.pWaitSemaphoreValues    = &value;
    submit(42, 5, destination);
    DecodeAllocator::End();
    profiler.Collect(queue.parent, calls);
    std::ostringstream graph;
    profiler.WriteGraph(1, graph);
    CHECK(graph.str().find("n0 -> n2;") != std::string::npos);
    CHECK(graph.str().find("n1 -> n2") == std::string::npos);
}
} // namespace
GFXRECON_END_NAMESPACE(decode)
GFXRECON_END_NAMESPACE(gfxrecon)
