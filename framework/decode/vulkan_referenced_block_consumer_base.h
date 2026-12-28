/*
** Copyright (c) 2026 LunarG, Inc.
**
** Permission is hereby granted, free of charge, to any person obtaining a
** copy of this software and associated documentation files (the "Software"),
** to deal in the Software without restriction, including without limitation
** the rights to use, copy, modify, merge, publish, distribute, sublicense,
** and/or sell copies of the Software, and to permit persons to whom the
** Software is furnished to do so, subject to the following conditions:
**
** The above copyright notice and this permission notice shall be included in
** all copies or substantial portions of the Software.
**
** THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
** IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
** FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
** AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
** LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
** FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
** DEALINGS IN THE SOFTWARE.
*/

#ifndef GFXRECON_TOOLS_OPTIMIZE_VULKAN_REFERENCED_BLOCK_CONSUMER_H
#define GFXRECON_TOOLS_OPTIMIZE_VULKAN_REFERENCED_BLOCK_CONSUMER_H

#include "generated/generated_vulkan_consumer.h"
#include <unordered_set>
#include <algorithm>
#include <span>

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(decode)

/**
 * @brief   VulkanReferencedBlockConsumerBase can be used to generate a list of unused blocks in a capture-file.
 *          This is done by comparing all referenced handle-ids inside a block
 *          against a provided list of unused handle-ids.
 */
class VulkanReferencedBlockConsumerBase : public VulkanConsumer
{
  public:
    explicit VulkanReferencedBlockConsumerBase(const std::unordered_set<format::HandleId>& unreferenced_ids);

    const std::unordered_set<uint64_t>& GetUnreferencedBlocks() const { return unreferenced_blocks_; }

    void Process_vkCreateShaderModule(const ApiCallInfo&, args::CreateShaderModule& args) override;
    void Process_vkDestroyShaderModule(const ApiCallInfo&, args::DestroyShaderModule& args) override;
    void Process_vkCreateRayTracingPipelinesNV(const ApiCallInfo&, args::CreateRayTracingPipelinesNV& args) override;
    void Process_vkDebugMarkerSetObjectNameEXT(const ApiCallInfo&, args::DebugMarkerSetObjectNameEXT& args) override;
    void Process_vkDebugMarkerSetObjectTagEXT(const ApiCallInfo&, args::DebugMarkerSetObjectTagEXT& args) override;
    void Process_vkSetPrivateData(const ApiCallInfo&, args::SetPrivateData& args) override;
    void Process_vkGetPrivateData(const ApiCallInfo&, args::GetPrivateData& args) override;
    void Process_vkSetPrivateDataEXT(const ApiCallInfo&, args::SetPrivateDataEXT& args) override;
    void Process_vkGetPrivateDataEXT(const ApiCallInfo&, args::GetPrivateDataEXT& args) override;

    void Process_vkCreateGraphicsPipelines(const ApiCallInfo& call_info, args::CreateGraphicsPipelines& args) override;

    void Process_vkCreateComputePipelines(const ApiCallInfo& call_info, args::CreateComputePipelines& args) override;

    void Process_vkCreateRayTracingPipelinesKHR(const ApiCallInfo&                  call_info,
                                                args::CreateRayTracingPipelinesKHR& args) override;

    void Process_vkDestroyPipeline(const ApiCallInfo& call_info, args::DestroyPipeline& args) override;

    void Process_vkGetRayTracingShaderGroupHandlesKHR(const ApiCallInfo&                        call_info,
                                                      args::GetRayTracingShaderGroupHandlesKHR& args) override;

    void Process_vkSetDebugUtilsObjectNameEXT(const ApiCallInfo&                call_info,
                                              args::SetDebugUtilsObjectNameEXT& args) override;

    void Process_vkSetDebugUtilsObjectTagEXT(const ApiCallInfo&               call_info,
                                             args::SetDebugUtilsObjectTagEXT& args) override;

  protected:
    // check if a handle_id is not used throughout the entire capture
    bool check_handle_id_unused(format::HandleId handle_id) const { return unreferenced_ids_.contains(handle_id); }

    bool AllPipelinesUnused(std::span<const format::HandleId> pipelines) const
    {
        return !pipelines.empty() && std::ranges::all_of(pipelines, [this](format::HandleId id) {
            return check_handle_id_unused(id);
        });
    }

    void CheckPrivateData(const ApiCallInfo& call_info, VkObjectType type, format::HandleId id);

    void set_block_index_unused(uint64_t block_index) { unreferenced_blocks_.insert(block_index); }

  private:
    const std::unordered_set<format::HandleId>& unreferenced_ids_;
    std::unordered_set<uint64_t>                unreferenced_blocks_;
};

GFXRECON_END_NAMESPACE(decode)
GFXRECON_END_NAMESPACE(gfxrecon)

#endif // GFXRECON_TOOLS_OPTIMIZE_VULKAN_REFERENCED_BLOCK_CONSUMER_H
