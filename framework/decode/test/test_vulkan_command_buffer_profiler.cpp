// SPDX-License-Identifier: MIT
#include <catch2/catch.hpp>
#include "decode/common_object_info_table.h"
#include "decode/vulkan_command_buffer_profiler.h"
#include "format/format_util.h"
#include "generated/generated_vulkan_struct_decoders.h"
#include "decode/vulkan_replay_options.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(decode)
namespace
{
std::vector<uint32_t> writes;
std::vector<uint32_t> reads;

VKAPI_ATTR VkResult VKAPI_CALL EnumerateCounters(VkPhysicalDevice,
                                                 uint32_t                            family,
                                                 uint32_t*                           count,
                                                 VkPerformanceCounterKHR*            counters,
                                                 VkPerformanceCounterDescriptionKHR* descriptions)
{
    struct Counter
    {
        const char*                    category;
        const char*                    name;
        VkPerformanceCounterStorageKHR storage;
        VkPerformanceCounterUnitKHR    unit = VK_PERFORMANCE_COUNTER_UNIT_GENERIC_KHR;
    };
    static const Counter available[] = {
        { "Shaders",
          "Wave Cycles",
          VK_PERFORMANCE_COUNTER_STORAGE_FLOAT64_KHR,
          VK_PERFORMANCE_COUNTER_UNIT_CYCLES_KHR },
        { "Shaders", "Waves", VK_PERFORMANCE_COUNTER_STORAGE_UINT64_KHR },
        { "Shaders",
          "GPU Busy",
          VK_PERFORMANCE_COUNTER_STORAGE_FLOAT32_KHR,
          VK_PERFORMANCE_COUNTER_UNIT_PERCENTAGE_KHR },
        { "Memory", "Reads", VK_PERFORMANCE_COUNTER_STORAGE_UINT32_KHR, VK_PERFORMANCE_COUNTER_UNIT_BYTES_KHR },
        { "A", "Delta", VK_PERFORMANCE_COUNTER_STORAGE_INT32_KHR },
        { "B", "Delta", VK_PERFORMANCE_COUNTER_STORAGE_INT64_KHR }
    };
    // Compute only exposes Waves, at index zero.
    *count = family == 1 ? 1 : std::size(available);
    for (uint32_t i = 0; i < *count; ++i)
    {
        const auto& counter = available[family == 1 ? 1 : i];
        if (counters)
        {
            counters[i].scope =
                i == 1 ? VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_BUFFER_KHR : VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_KHR;
            counters[i].storage = counter.storage;
            counters[i].unit    = counter.unit;
        }
        if (descriptions)
        {
            std::memcpy(descriptions[i].category, counter.category, std::strlen(counter.category) + 1);
            std::memcpy(descriptions[i].name, counter.name, std::strlen(counter.name) + 1);
        }
    }
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL QueryPasses(VkPhysicalDevice,
                                       const VkQueryPoolPerformanceCreateInfoKHR* info,
                                       uint32_t*                                  passes)
{
    *passes = info->queueFamilyIndex == 2 && info->counterIndexCount > 1 ? 2 : 1;
}

graphics::VulkanInstanceTable MakeInstanceTable()
{
    graphics::VulkanInstanceTable table{};
    table.EnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR = EnumerateCounters;
    table.GetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR         = QueryPasses;
    return table;
}

VKAPI_ATTR VkResult VKAPI_CALL CreatePool(VkDevice,
                                          const VkQueryPoolCreateInfo* info,
                                          const VkAllocationCallbacks*,
                                          VkQueryPool* pool)
{
    if (info->queryType == VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR)
    {
        const auto* perf = static_cast<const VkQueryPoolPerformanceCreateInfoKHR*>(info->pNext);
        REQUIRE(perf);
        if (perf->counterIndexCount == 6)
        {
            CHECK(perf->queueFamilyIndex == 0);
            CHECK(std::vector<uint32_t>(perf->pCounterIndices, perf->pCounterIndices + 6) ==
                  std::vector<uint32_t>{ 1, 0, 2, 3, 4, 5 });
            *pool = format::FromHandleId<VkQueryPool>(3);
        }
        else if (perf->counterIndexCount == 2)
        {
            CHECK(perf->pCounterIndices[0] == 0);
            CHECK(perf->pCounterIndices[1] == 1);
            *pool = format::FromHandleId<VkQueryPool>(5);
        }
        else
        {
            CHECK(perf->counterIndexCount == 1);
            CHECK(perf->pCounterIndices[0] == 0);
            *pool = format::FromHandleId<VkQueryPool>(perf->queueFamilyIndex == 1 ? 4 : 2);
        }
        return VK_SUCCESS;
    }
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
                                       VkQueryPool        pool,
                                       uint32_t           first,
                                       uint32_t           count,
                                       size_t             bytes,
                                       void*              data,
                                       VkDeviceSize       stride,
                                       VkQueryResultFlags flags)
{
    if (pool != format::FromHandleId<VkQueryPool>(1))
    {
        CHECK(count == 1);
        CHECK(flags == 0);
        CHECK(stride == bytes);
        auto* values = static_cast<VkPerformanceCounterResultKHR*>(data);
        if (pool == format::FromHandleId<VkQueryPool>(3))
        {
            REQUIRE(bytes == 6 * sizeof(*values));
            values[0].uint64  = UINT64_MAX;
            values[1].float64 = first == 0 ? 5000000000.0 : std::numeric_limits<double>::quiet_NaN();
            values[2].float32 = 12.754f;
            values[3].uint32  = 123;
            values[4].int32   = -12;
            values[5].int64   = -5000000000LL;
        }
        else if (pool == format::FromHandleId<VkQueryPool>(5))
        {
            REQUIRE(bytes == 2 * sizeof(*values));
            const double   cycles[] = { 1, 0, 0, 3 };
            const uint64_t waves[]  = { 3, 0, 7, 5 };
            REQUIRE(first < std::size(cycles));
            values[0].float64 = cycles[first];
            values[1].uint64  = waves[first];
        }
        else
        {
            REQUIRE(bytes == sizeof(*values));
            if (pool == format::FromHandleId<VkQueryPool>(4))
            {
                values[0].uint64 = 42;
            }
            else
            {
                values[0].float64 = 5000000000.0 + first;
            }
        }
        return VK_SUCCESS;
    }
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

bool locked = false;

VKAPI_ATTR VkResult VKAPI_CALL Acquire(VkDevice, const VkAcquireProfilingLockInfoKHR*)
{
    locked = true;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL Release(VkDevice)
{
    CHECK(locked);
    locked = false;
}

VKAPI_ATTR void VKAPI_CALL ResetCounters(VkDevice, VkQueryPool pool, uint32_t first, uint32_t count)
{
    CHECK(locked);
    if (pool == format::FromHandleId<VkQueryPool>(1))
    {
        ResetPair(VK_NULL_HANDLE, pool, first, count);
        return;
    }
    CHECK(first == 0);
    CHECK(count >= 3);
}

VKAPI_ATTR void VKAPI_CALL BeginCounters(VkCommandBuffer, VkQueryPool pool, uint32_t index, VkQueryControlFlags)
{
    CHECK(locked);
    CHECK(index == (pool == format::FromHandleId<VkQueryPool>(4) ? 0 : writes.size() / 2));
}

VKAPI_ATTR void VKAPI_CALL EndCounters(VkCommandBuffer, VkQueryPool pool, uint32_t index)
{
    CHECK(locked);
    CHECK(index * 2 + 2 == (pool == format::FromHandleId<VkQueryPool>(4) ? 2 : writes.size()));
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
    enum class Mode
    {
        Timestamps,
        WaveCyclesExt,
        WaveCyclesCore,
        Multiple,
        Ratio,
        Mixed,
        Remapped
    };
    const auto                             mode      = GENERATE(Mode::Timestamps,
                               Mode::WaveCyclesExt,
                               Mode::WaveCyclesCore,
                               Mode::Multiple,
                               Mode::Remapped,
                               Mode::Ratio,
                               Mode::Mixed);
    const bool higher = (mode == Mode::Ratio || mode == Mode::Mixed || mode == Mode::Multiple) && GENERATE(false, true);
    const bool custom = (mode == Mode::Ratio || mode == Mode::Mixed) && GENERATE(false, true);
    const bool                             waves     = mode != Mode::Timestamps;
    const char*                            extension = VK_EXT_HOST_QUERY_RESET_EXTENSION_NAME;
    VkDeviceCreateInfo                     create{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    VkPhysicalDeviceHostQueryResetFeatures reset{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES };
    if (waves)
    {
        reset.hostQueryReset = VK_TRUE;
        create.pNext         = &reset;
    }
    if (mode == Mode::WaveCyclesExt)
    {
        create.enabledExtensionCount   = 1;
        create.ppEnabledExtensionNames = &extension;
    }
    VkDeviceQueueCreateInfo queues[2]{};
    queues[1].queueFamilyIndex  = 1;
    create.queueCreateInfoCount = 2;
    create.pQueueCreateInfos    = queues;
    profiler.Register(
        queue.parent,
        2.0f,
        { { VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, 1, 32, {} }, { VK_QUEUE_COMPUTE_BIT, 1, 32, {} } },
        create);
    VulkanCommandBufferInfo cb{};
    cb.capture_id = 42;
    if (waves)
    {
        table.AcquireProfilingLockKHR = Acquire;
        table.ReleaseProfilingLockKHR = Release;
        if (mode == Mode::WaveCyclesExt)
        {
            table.ResetQueryPoolEXT = ResetCounters;
        }
        else
        {
            table.ResetQueryPool = ResetCounters;
        }
        table.CmdBeginQuery = BeginCounters;
        table.CmdEndQuery   = EndCounters;
        std::vector<VulkanPerfCounterRequest> names{ { "wave_cycles", {} } };
        if (mode == Mode::Multiple)
        {
            names = { { "wAVes", {} }, { "Wave Cycles", {} }, { "GPU_Busy", {} },
                      { "Reads", {} }, { "a:delta", {} },     { "B:Delta", {} } };
        }
        else if (mode == Mode::Ratio || mode == Mode::Mixed)
        {
            names = { { "wave_cycles", custom ? "wAVes:WaitIFetch" : "wAVes" } };
            if (mode == Mode::Mixed)
            {
                names.push_back({ "Waves", {} });
                names.push_back({ "Shaders:Waves", custom ? "Shaders:Wave Cycles:Inverse" : "Shaders:Wave Cycles" });
            }
        }
        if (higher)
        {
            if (mode == Mode::Multiple)
            {
                names[3].numerator += '+';
            }
            else
            {
                names.back().denominator += '+';
            }
        }
        profiler.EnableCounters(queue.parent, VK_NULL_HANDLE, MakeInstanceTable(), create, names, calls);
    }
    auto record = [&]() {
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
    queue.remapped_compute = mode == Mode::Remapped || mode == Mode::Mixed;
    queue.family_index     = queue.remapped_compute ? 0 : 1;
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
    profiler.Report(mode == Mode::Multiple ? 3 : 2, output);
    CHECK_FALSE(locked);
    if (mode == Mode::Multiple || mode == Mode::Remapped || mode == Mode::Ratio || mode == Mode::Mixed)
    {
        std::istringstream lines(output.str());
        std::string        line;
        auto               fields = [&]() {
            REQUIRE(std::getline(lines, line));
            std::istringstream row(line);
            return std::vector<std::string>(std::istream_iterator<std::string>(row), {});
        };
        if (mode == Mode::Ratio || mode == Mode::Mixed)
        {
            const bool mixed = mode == Mode::Mixed;
            auto       check = [&](std::string ratio, std::string raw, std::string inverse) {
                auto row = fields();
                REQUIRE(row.size() == (mixed ? 8 : 6));
                CHECK(row[5] == ratio);
                if (mixed)
                {
                    CHECK(row[6] == raw);
                    CHECK(row[7] == inverse);
                }
            };
            auto check_header = [&]() {
                std::string ratio   = custom ? "WaitIFetch" : "WaveCycles/Waves";
                std::string inverse = custom ? "Inverse" : "Shaders:Waves/Shaders:WaveCycles";
                if (higher)
                {
                    (mixed ? inverse : ratio) += '+';
                }
                check(ratio, "Waves", inverse);
            };
            check_header();
            check("33.33%", "3", "300.00%");
            check("0.00%", "7", "-");
            check(mixed ? "60.00%" : "-", "5", "166.67%");
            CHECK(fields().empty());
            check_header();
            check("33.33%", "3", "300.00%");
            check(mixed ? "25.00%" : "0.00%", "12", "400.00%");
            check(mixed ? "26.67%" : "10.00%", "15", "375.00%");
        }
        else if (mode == Mode::Remapped)
        {
            CHECK(fields().back() == "WaveCycles");
            CHECK(fields().back() == "5000000000");
            CHECK(fields().back() == "5000000002");
            CHECK(fields() == std::vector<std::string>{ "2", "4", "compute", "43", "1.60", "5000000003" });
            CHECK(fields().empty());
            CHECK(fields().back() == "WaveCycles");
            CHECK(fields().back() == "5000000000");
            CHECK(fields().back() == "10000000005");
            CHECK(fields().back() == "15000000005");
        }
        else
        {
            const std::vector<std::string> header{ "Frame", "Queue", "Type", "CmdBuf", "Time_us", "Waves",
                                                   "WaveCycles", "GPUBusy", higher ? "Reads+" : "Reads",
                                                   "A:Delta", "B:Delta" };
            const std::vector<std::string> graphics{ "1",          "3",          "graphics",
                                                     "42",         "1.60",       "18446744073709551615",
                                                     "5000000000", "12.75",      "123",
                                                     "-12",        "-5000000000" };
            CHECK(fields() == header);
            CHECK(fields() == graphics);
            CHECK(fields().at(3) == "42");
            CHECK(fields() ==
                  std::vector<std::string>{ "2", "4", "compute", "43", "1.60", "42", "-", "-", "-", "-", "-" });
            CHECK(fields().empty());
            const auto summary = fields();
            REQUIRE(summary.size() == header.size());
            CHECK(std::equal(summary.begin() + 5, summary.end(), header.begin() + 5));
            CHECK(fields().at(5) == "18446744073709551615");
            // UINT64_MAX + 42 must not wrap. Ignore missing counters on compute.
            const auto frame = fields();
            CHECK(frame.at(5) == "18446744073709551657");
            CHECK(frame.at(6) == "-"); // Only an undefined reading and an unsupported queue.
            CHECK(fields() ==
                  std::vector<std::string>{ "3", "0.00", "0.00", "0.00", "0.00", "-", "-", "-", "-", "-", "-" });
            // Sum raw measurements, including percentages, before formatting.
            const std::vector<std::string> total{ "Total",      "3.21",        "1.60",
                                                  "0.00",       "4.81",        "36893488147419103272",
                                                  "5000000000", "25.51",       "246",
                                                  "-24",        "-10000000000" };
            CHECK(fields() == total);
        }
    }
    else
    {
        const std::string rows    = waves ? R"(Frame  Queue  Type      CmdBuf  Time_us  WaveCycles
    1      3  graphics      42     1.60  5000000000
    2      3  graphics      42     1.60  5000000002
    2      4  compute       43     1.60           -
)"
                                          : R"(Frame  Queue  Type      CmdBuf  Time_us
    1      3  graphics      42     1.60
    2      3  graphics      42     1.60
    2      4  compute       43     1.60
)";
        const std::string summary = waves ? R"(
Frame  Graphics_us  Compute_us  Transfer_us  All_us   WaveCycles
    1         1.60        0.00         0.00    1.60   5000000000
    2         1.60        1.60         0.00    3.21   5000000002
Total         3.21        1.60         0.00    4.81  10000000002
)"
                                          : R"(
Frame  Graphics_us  Compute_us  Transfer_us  All_us
    1         1.60        0.00         0.00    1.60
    2         1.60        1.60         0.00    3.21
Total         3.21        1.60         0.00    4.81
)";
        CHECK(output.str() == rows + summary);
    }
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

TEST_CASE("Counter selection errors are reported before acquiring the profiling lock", "[vulkan_profiler]")
{
    auto table                    = MakeTable();
    table.AcquireProfilingLockKHR = Acquire;
    graphics::VulkanInjectedDeviceCalls calls(&table);
    VulkanCommandBufferProfiler         profiler;
    const auto                          device = format::FromHandleId<VkDevice>(2);
    VkDeviceQueueCreateInfo             queue{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    queue.queueFamilyIndex = 2;
    VkDeviceCreateInfo create{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    create.queueCreateInfoCount = 1;
    create.pQueueCreateInfos    = &queue;
    std::vector<VkQueueFamilyProperties> families(3);
    families[2].queueFlags = VK_QUEUE_GRAPHICS_BIT;
    profiler.Register(device, 1.0f, families, create);
    auto enable = [&](const std::vector<VulkanPerfCounterRequest>& names) {
        profiler.EnableCounters(device, VK_NULL_HANDLE, MakeInstanceTable(), create, names, calls);
    };
    SECTION("Unknown")
    {
        CHECK_THROWS_AS(enable({ { "Waves", "NoSuchCounter" } }), VulkanProfilingError);
        CHECK_THROWS_AS(enable({ { "NoSuchCounter", {} } }), VulkanProfilingError);
    }
    SECTION("Whitespace in a custom ratio header")
    {
        const char* error = "--add-perf-counter-ratio header must not contain whitespace";
        CHECK_THROWS_WITH(enable({ { "Waves", "Wave Cycles:Wait IFetch" } }), error);
        CHECK_THROWS_WITH(enable({ { "Waves", "Shaders:Wave Cycles:Wait\tIFetch" } }), error);
    }
    SECTION("A direction marker cannot replace a name")
    {
        CHECK_THROWS_AS(enable({ { "+", {} } }), VulkanProfilingError);
        CHECK_THROWS_AS(enable({ { "Waves", "+" } }), VulkanProfilingError);
        CHECK_THROWS_AS(enable({ { "Waves", "Waves:+" } }), VulkanProfilingError);
    }
    SECTION("Empty ratio header or denominator")
    {
        CHECK_THROWS_AS(enable({ { "Waves", "Waves:" } }), VulkanProfilingError);
        CHECK_THROWS_AS(enable({ { "Waves", ":Header" } }), VulkanProfilingError);
    }
    SECTION("Ambiguous")
    {
        CHECK_THROWS_AS(enable({ { "Delta", {} } }), VulkanProfilingError);
    }
    SECTION("Duplicate")
    {
        CHECK_THROWS_AS(enable({ { "Waves", {} }, { "Shaders:Waves", {} } }), VulkanProfilingError);
    }
    SECTION("Multiple passes")
    {
        CHECK_THROWS_AS(enable({ { "Waves", {} }, { "Wave Cycles", {} } }), VulkanProfilingError);
    }
    SECTION("No counters")
    {
        CHECK_NOTHROW(enable({}));
    }
    CHECK_FALSE(locked);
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
