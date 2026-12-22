// SPDX-License-Identifier: MIT
#include <catch2/catch.hpp>

#include "decode/vulkan_command_buffer_profiler.h"
#include "decode/vulkan_compute_queue_remap.h"

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(decode)

namespace
{
constexpr VkQueueFlags general = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;

struct Queues
{
    std::vector<VkQueueFamilyProperties> capture{ { general, 1 },
                                                  { VK_QUEUE_COMPUTE_BIT, 4 },
                                                  { VK_QUEUE_TRANSFER_BIT, 1 } };
    std::vector<VkQueueFamilyProperties> replay{ { general, 8 },
                                                 { VK_QUEUE_COMPUTE_BIT, 1 },
                                                 { VK_QUEUE_TRANSFER_BIT, 1 } };
    float                                priorities[6] = { 1.0f, 0.25f, 0.5f, 0.75f, 1.0f, 0.0f };
    std::vector<VkDeviceQueueCreateInfo> requests{
        { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 1, 4, priorities + 1 },
        { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, priorities },
        { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 2, 1, priorities + 5 }
    };
    std::vector<float>      merged;
    VulkanComputeQueueRemap remap;

    void Configure() { remap.Configure(capture, replay, requests, merged); }
};

TEST_CASE("Compute queue remapping preserves independent logical queues", "[vulkan_profiler]")
{
    Queues q;
    SECTION("Reserve the existing graphics slots before appending compute priorities")
    {
        q.Configure();
        REQUIRE(q.requests.size() == 2);
        CHECK(q.requests[0].queueFamilyIndex == 0);
        CHECK(q.requests[0].queueCount == 5);
        CHECK(q.requests[0].pQueuePriorities == q.merged.data());
        CHECK(q.merged == std::vector<float>{ 1.0f, 0.25f, 0.5f, 0.75f, 1.0f });
        CHECK(q.requests[1].queueFamilyIndex == 2);
        CHECK(q.requests[1].pQueuePriorities == q.priorities + 5);
        CHECK(q.remap.Index(0, 0) == 0);
        CHECK(q.remap.Family(1) == 0);
        CHECK(q.remap.Index(1, 0) == 1);
        CHECK(q.remap.Index(1, 3) == 4);
        CHECK(q.remap.Family(2) == 2);
        CHECK(q.remap.Index(2, 0) == 0);
    }
    SECTION("A compute-only capture can request a new graphics family")
    {
        q.requests.resize(1);
        q.Configure();
        REQUIRE(q.requests.size() == 1);
        CHECK(q.requests[0].queueFamilyIndex == 0);
        CHECK(q.requests[0].queueCount == 4);
        CHECK(q.remap.Index(1, 3) == 3);
    }
    SECTION("Never clamp independent queues onto the same index")
    {
        q.replay[0].queueCount = 4;
        CHECK_THROWS_AS(q.Configure(), VulkanProfilingError);
    }
    SECTION("Do not discard protected queue flags")
    {
        q.requests[0].flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT;
        CHECK_THROWS_AS(q.Configure(), VulkanProfilingError);
    }
    SECTION("No compute queues leaves the requests untouched")
    {
        q.requests.erase(q.requests.begin());
        q.Configure();
        CHECK_FALSE(q.remap.Active());
        CHECK(q.requests[0].queueCount == 1);
    }
}

TEST_CASE("Remapped sharing lists contain unique families", "[vulkan_profiler]")
{
    Queues q;
    q.Configure();
    const uint32_t        original[] = { 1, 0, 2 };
    const uint32_t*       indices    = original;
    VkSharingMode         mode       = VK_SHARING_MODE_CONCURRENT;
    std::vector<uint32_t> storage;
    SECTION("Sharing within one family becomes exclusive")
    {
        uint32_t count = 2;
        q.remap.RemapSharing(mode, count, indices, storage);
        CHECK(mode == VK_SHARING_MODE_EXCLUSIVE);
        CHECK(count == 0);
        CHECK(indices == nullptr);
    }
    SECTION("Sharing with a transfer family stays concurrent")
    {
        uint32_t count = 3;
        q.remap.RemapSharing(mode, count, indices, storage);
        CHECK(mode == VK_SHARING_MODE_CONCURRENT);
        REQUIRE(count == 2);
        CHECK(indices[0] == 0);
        CHECK(indices[1] == 2);
        CHECK(original[0] == 1);
    }
}

TEST_CASE("Collapsed ownership transfers perform one image layout transition", "[vulkan_profiler]")
{
    Queues q;
    q.Configure();
    VkImageMemoryBarrier2 release{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
    release.srcQueueFamilyIndex = 1;
    release.dstQueueFamilyIndex = 0;
    release.oldLayout           = VK_IMAGE_LAYOUT_GENERAL;
    release.newLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    release.srcAccessMask       = VK_ACCESS_2_SHADER_WRITE_BIT;
    release.dstAccessMask       = VK_ACCESS_2_SHADER_READ_BIT;
    auto acquire                = release;
    auto concurrent             = release;
    q.remap.RemapBarrier(release, 1, false);
    q.remap.RemapBarrier(acquire, 0, false);
    q.remap.RemapBarrier(concurrent, 0, true);
    CHECK(release.srcQueueFamilyIndex == VK_QUEUE_FAMILY_IGNORED);
    CHECK(acquire.dstQueueFamilyIndex == VK_QUEUE_FAMILY_IGNORED);
    CHECK(release.oldLayout == VK_IMAGE_LAYOUT_GENERAL);
    CHECK(acquire.oldLayout == release.newLayout);
    CHECK(release.srcAccessMask == VK_ACCESS_2_SHADER_WRITE_BIT);
    CHECK(acquire.dstAccessMask == VK_ACCESS_2_SHADER_READ_BIT);
    CHECK(concurrent.oldLayout == VK_IMAGE_LAYOUT_GENERAL);
    CHECK(concurrent.srcAccessMask == VK_ACCESS_2_SHADER_WRITE_BIT);

    VkBufferMemoryBarrier buffer{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
    buffer.srcQueueFamilyIndex = 1;
    buffer.dstQueueFamilyIndex = 2;
    q.remap.RemapBarrier(buffer, 1, false);
    CHECK(buffer.srcQueueFamilyIndex == 0);
    CHECK(buffer.dstQueueFamilyIndex == 2);
    buffer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    buffer.dstQueueFamilyIndex = 1;
    q.remap.RemapBarrier(buffer, 1, false);
    CHECK(buffer.srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL);
    CHECK(buffer.dstQueueFamilyIndex == 0);
}
} // namespace
GFXRECON_END_NAMESPACE(decode)
GFXRECON_END_NAMESPACE(gfxrecon)
