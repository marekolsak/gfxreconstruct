// SPDX-License-Identifier: MIT
#ifndef GFXRECON_DECODE_VULKAN_COMMAND_BUFFER_PROFILER_H
#define GFXRECON_DECODE_VULKAN_COMMAND_BUFFER_PROFILER_H

#include "graphics/vulkan_injected_calls.h"
#include "format/format.h"
#include <iosfwd>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(decode)

class CommonObjectInfoTable;
struct VulkanQueueInfo;
struct VulkanCommandBufferInfo;
struct Decoded_VkBindSparseInfo;
struct Decoded_VkSubmitInfo;
struct Decoded_VkSubmitInfo2;

// Aborting dispatch can strand a queue waiting on a later timeline signal.
class VulkanProfilingError : public std::runtime_error
{
  public:
    using std::runtime_error::runtime_error;
};

class VulkanCommandBufferProfiler
{
  public:
    explicit VulkanCommandBufferProfiler(bool graph_enabled = false) : graph_enabled_(graph_enabled) {}

    static void CheckSubmission(VkResult result, const char* operation, const char* phase);

    void Register(VkDevice                                    device,
                  float                                       period,
                  const std::vector<VkQueueFamilyProperties>& families,
                  const VkDeviceCreateInfo&                   create);
    void Begin(VkDevice                                   device,
               uint32_t                                   family,
               const VulkanCommandBufferInfo&             cb,
               const graphics::VulkanInjectedDeviceCalls& calls);
    void End(const VulkanCommandBufferInfo& cb, const graphics::VulkanInjectedDeviceCalls& calls);
    // Match gfxrecon-convert's sub_index, including presents and trim setup calls.
    void AdvanceSubmitIndex() { ++submit_index_; }

    void Submit(uint64_t                    frame,
                const VulkanQueueInfo&      queue,
                const Decoded_VkSubmitInfo& submit,
                CommonObjectInfoTable&      objects);
    void Submit(uint64_t                     frame,
                const VulkanQueueInfo&       queue,
                const Decoded_VkSubmitInfo2& submit,
                CommonObjectInfoTable&       objects);
    void BindSparse(uint64_t                        frame,
                    const VulkanQueueInfo&          queue,
                    const Decoded_VkBindSparseInfo& bind,
                    CommonObjectInfoTable&          objects);
    void CheckQuery(const VulkanCommandBufferInfo& cb, bool command_buffer_scope) const;

    static bool HasCommandBufferScope(VkPhysicalDevice physical_device,
                                      PFN_vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR enumerate,
                                      const VkQueryPoolCreateInfo&                                        create);

    void Collect(VkDevice device, const graphics::VulkanInjectedDeviceCalls& calls);
    void Discard(VkDevice device, const graphics::VulkanInjectedDeviceCalls& calls);
    void HostSignal(format::HandleId semaphore, uint64_t value);
    void Report(uint64_t last_full_frame, std::ostream& output) const;
    void WriteGraph(uint64_t frame, std::ostream& out) const;

  private:
    using Id = format::HandleId;
    struct Device
    {
        float                                period;
        std::vector<VkQueueFamilyProperties> families;
        bool                                 host_reset;
        std::vector<VkQueryPool>             pools;
        uint32_t                             next_query = 0;
        std::vector<size_t>                  submitted;
    };
    struct Recording
    {
        VkDevice    device;
        Id          id;
        VkQueryPool pool;
        uint32_t    first;
        uint64_t    mask;
        const char* unsupported = nullptr;
        bool        submitted   = false;
        double      us          = 0.0;
    };
    struct Semaphore
    {
        Id       id;
        uint64_t value;
        bool     timeline;
    };
    struct Batch
    {
        uint64_t               frame;
        uint64_t               submit_index;
        Id                     queue;
        VkQueueFlags           queue_flags;
        bool                   sparse = false;
        std::vector<size_t>    nodes;
        std::vector<Semaphore> waits;
        std::vector<Semaphore> signals;

        bool        IsGraphics() const { return (queue_flags & VK_QUEUE_GRAPHICS_BIT) != 0; }
        bool        IsCompute() const { return !IsGraphics() && (queue_flags & VK_QUEUE_COMPUTE_BIT) != 0; }
        const char* QueueType() const { return IsGraphics() ? "graphics" : IsCompute() ? "compute" : "transfer"; }
    };
    template <typename T>
    void   AddSemaphores(Batch& batch, const T& submit, CommonObjectInfoTable& objects);
    Batch& AddBatch(uint64_t frame, const VulkanQueueInfo& queue);
    void   AddRecording(Batch& batch, Id id);

    std::map<Id, std::vector<uint64_t>> host_signals_;
    bool                                graph_enabled_;
    std::map<VkDevice, Device>          devices_;
    // Node IDs are recording indices. A handle can be re-recorded before results are read.
    std::map<Id, size_t>   current_;
    std::vector<Recording> recordings_;
    std::vector<Batch>     batches_;
    uint64_t               submit_index_{ 0 };
};

GFXRECON_END_NAMESPACE(decode)
GFXRECON_END_NAMESPACE(gfxrecon)
#endif
