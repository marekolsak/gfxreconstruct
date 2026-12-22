// SPDX-License-Identifier: MIT
#ifndef GFXRECON_DECODE_VULKAN_COMPUTE_QUEUE_REMAP_H
#define GFXRECON_DECODE_VULKAN_COMPUTE_QUEUE_REMAP_H

#include "util/defines.h"
#include "vulkan/vulkan.h"

#include <map>
#include <span>
#include <vector>

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(decode)

// Keep separate logical queues even when the driver runs them on one engine.
class VulkanComputeQueueRemap
{
  public:
    void Configure(std::span<const VkQueueFamilyProperties> capture,
                   std::span<const VkQueueFamilyProperties> replay,
                   std::vector<VkDeviceQueueCreateInfo>&    requests,
                   std::vector<float>&                      priorities);

    bool     Active() const { return !offsets_.empty(); }
    bool     IsCompute(uint32_t family) const { return offsets_.contains(family); }
    uint32_t Family(uint32_t family) const { return IsCompute(family) ? graphics_family_ : family; }
    uint32_t Index(uint32_t family, uint32_t index) const;

    // The caller owns the replacement index array through the Vulkan call.
    void
    RemapSharing(VkSharingMode& mode, uint32_t& count, const uint32_t*& indices, std::vector<uint32_t>& storage) const;

    template <typename Barrier>
    void RemapBarrier(Barrier& barrier, uint32_t recording_family, bool concurrent) const
    {
        const uint32_t src          = barrier.srcQueueFamilyIndex;
        const uint32_t dst          = barrier.dstQueueFamilyIndex;
        barrier.srcQueueFamilyIndex = Family(src);
        barrier.dstQueueFamilyIndex = Family(dst);

        if (src == dst || barrier.srcQueueFamilyIndex != barrier.dstQueueFamilyIndex)
        {
            return;
        }

        // An ordinary same-family barrier replaces each half of the transfer.
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        if (concurrent)
        {
            return;
        }
        if (recording_family == src)
        {
            barrier.dstAccessMask = 0;
        }
        else if (recording_family == dst)
        {
            barrier.srcAccessMask = 0;
            if constexpr (requires { barrier.oldLayout; })
            {
                // The release already performed the paired layout transition.
                barrier.oldLayout = barrier.newLayout;
            }
        }
    }

  private:
    uint32_t                     graphics_family_ = VK_QUEUE_FAMILY_IGNORED;
    std::map<uint32_t, uint32_t> offsets_;
};

GFXRECON_END_NAMESPACE(decode)
GFXRECON_END_NAMESPACE(gfxrecon)
#endif
