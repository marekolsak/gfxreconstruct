// SPDX-License-Identifier: MIT
#include "decode/vulkan_compute_queue_remap.h"
#include "decode/vulkan_command_buffer_profiler.h"

#include <algorithm>
#include <string>

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(decode)

void VulkanComputeQueueRemap::Configure(std::span<const VkQueueFamilyProperties> capture,
                                        std::span<const VkQueueFamilyProperties> replay,
                                        std::vector<VkDeviceQueueCreateInfo>&    requests,
                                        std::vector<float>&                      priorities)
{
    constexpr VkQueueFlags general = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    auto                   flags   = [&](uint32_t family) {
        if (family >= capture.size())
        {
            throw VulkanProfilingError("--remap-compute-on-gfx requires captured queue family properties");
        }
        return capture[family].queueFlags;
    };
    auto compute = [&](const VkDeviceQueueCreateInfo& request) {
        return (flags(request.queueFamilyIndex) & general) == VK_QUEUE_COMPUTE_BIT;
    };
    if (std::none_of(requests.begin(), requests.end(), compute))
    {
        return;
    }

    // Prefer the graphics family already used by the application. Compute-only
    // captures need a new graphics queue request.
    auto gfx = std::find_if(requests.begin(), requests.end(), [&](const auto& request) {
        return (flags(request.queueFamilyIndex) & VK_QUEUE_GRAPHICS_BIT) != 0;
    });
    if (gfx != requests.end())
    {
        graphics_family_ = gfx->queueFamilyIndex;
    }
    else
    {
        for (uint32_t i = 0; i < replay.size(); ++i)
        {
            if ((replay[i].queueFlags & general) == general)
            {
                graphics_family_ = i;
                break;
            }
        }
    }
    if (graphics_family_ >= replay.size() || (replay[graphics_family_].queueFlags & general) != general)
    {
        throw VulkanProfilingError("--remap-compute-on-gfx needs a graphics family supporting compute");
    }

    // Reserve existing graphics indices first, regardless of the order of the requests.
    auto append = [&](const VkDeviceQueueCreateInfo& request) {
        if (request.flags || request.pNext)
        {
            throw VulkanProfilingError("--remap-compute-on-gfx cannot merge queue create flags or pNext chains");
        }
        priorities.insert(priorities.end(), request.pQueuePriorities, request.pQueuePriorities + request.queueCount);
    };
    if (gfx != requests.end())
    {
        append(*gfx);
    }
    for (const auto& request : requests)
    {
        const auto family = request.queueFamilyIndex;
        if (compute(request))
        {
            if ((flags(family) & VK_QUEUE_SPARSE_BINDING_BIT) &&
                !(replay[graphics_family_].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT))
            {
                throw VulkanProfilingError("--remap-compute-on-gfx would lose sparse binding support");
            }
            offsets_.emplace(family, static_cast<uint32_t>(priorities.size()));
            append(request);
        }
        else if (family == graphics_family_ && (gfx == requests.end() || &request != &*gfx))
        {
            throw VulkanProfilingError("--remap-compute-on-gfx found conflicting graphics queue requests");
        }
    }
    const auto available = replay[graphics_family_].queueCount;
    if (priorities.size() > available)
    {
        throw VulkanProfilingError("--remap-compute-on-gfx needs " + std::to_string(priorities.size()) +
                                   " graphics queues, but the device exposes " + std::to_string(available) +
                                   ". On RADV try radv_emulate_gfx_queue_count=8");
    }

    VkDeviceQueueCreateInfo merged{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    merged.queueFamilyIndex = graphics_family_;
    merged.queueCount       = static_cast<uint32_t>(priorities.size());
    merged.pQueuePriorities = priorities.data();
    const bool add_graphics = gfx == requests.end();
    if (!add_graphics)
    {
        *gfx = merged;
    }
    std::erase_if(requests, compute);
    if (add_graphics)
    {
        requests.push_back(merged);
    }
}

uint32_t VulkanComputeQueueRemap::Index(uint32_t family, uint32_t index) const
{
    auto it = offsets_.find(family);
    return it == offsets_.end() ? index : it->second + index;
}

void VulkanComputeQueueRemap::RemapSharing(VkSharingMode&         mode,
                                           uint32_t&              count,
                                           const uint32_t*&       indices,
                                           std::vector<uint32_t>& storage) const
{
    if (!Active() || mode != VK_SHARING_MODE_CONCURRENT)
    {
        return;
    }
    for (uint32_t i = 0; i < count; ++i)
    {
        const auto family = Family(indices[i]);
        if (std::find(storage.begin(), storage.end(), family) == storage.end())
        {
            storage.push_back(family);
        }
    }
    if (storage.size() == 1)
    {
        mode    = VK_SHARING_MODE_EXCLUSIVE;
        count   = 0;
        indices = nullptr;
    }
    else
    {
        count   = static_cast<uint32_t>(storage.size());
        indices = storage.data();
    }
}

GFXRECON_END_NAMESPACE(decode)
GFXRECON_END_NAMESPACE(gfxrecon)
