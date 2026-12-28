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

#include "vulkan_referenced_block_consumer_base.h"

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(decode)

VulkanReferencedBlockConsumerBase::VulkanReferencedBlockConsumerBase(
    const std::unordered_set<format::HandleId>& unreferenced_ids) :
    unreferenced_ids_(std::move(unreferenced_ids))
{}

void VulkanReferencedBlockConsumerBase::Process_vkCreateShaderModule(
    const ApiCallInfo& call_info, args::CreateShaderModule& args)
{
    if (!args.pShaderModule.GetSpan().empty() && check_handle_id_unused(args.pShaderModule.GetSpan().front()))
    {
        set_block_index_unused(call_info.index);
    }
}

void VulkanReferencedBlockConsumerBase::Process_vkDestroyShaderModule(
    const ApiCallInfo& call_info, args::DestroyShaderModule& args)
{
    if (check_handle_id_unused(args.shaderModule))
    {
        set_block_index_unused(call_info.index);
    }
}

void VulkanReferencedBlockConsumerBase::Process_vkCreateRayTracingPipelinesNV(
    const ApiCallInfo& call_info, args::CreateRayTracingPipelinesNV& args)
{
    if (AllPipelinesUnused(args.pPipelines.GetSpan()))
    {
        set_block_index_unused(call_info.index);
    }
}

void VulkanReferencedBlockConsumerBase::Process_vkDebugMarkerSetObjectNameEXT(
    const ApiCallInfo& call_info, args::DebugMarkerSetObjectNameEXT& args)
{
    if (const auto* info = args.pNameInfo.GetMetaStructPointer(); info != nullptr &&
        (info->decoded_value->objectType == VK_DEBUG_REPORT_OBJECT_TYPE_PIPELINE_EXT ||
         info->decoded_value->objectType == VK_DEBUG_REPORT_OBJECT_TYPE_SHADER_MODULE_EXT) &&
        check_handle_id_unused(info->object))
    {
        set_block_index_unused(call_info.index);
    }
}

void VulkanReferencedBlockConsumerBase::Process_vkDebugMarkerSetObjectTagEXT(
    const ApiCallInfo& call_info, args::DebugMarkerSetObjectTagEXT& args)
{
    if (const auto* info = args.pTagInfo.GetMetaStructPointer(); info != nullptr &&
        (info->decoded_value->objectType == VK_DEBUG_REPORT_OBJECT_TYPE_PIPELINE_EXT ||
         info->decoded_value->objectType == VK_DEBUG_REPORT_OBJECT_TYPE_SHADER_MODULE_EXT) &&
        check_handle_id_unused(info->object))
    {
        set_block_index_unused(call_info.index);
    }
}

void VulkanReferencedBlockConsumerBase::CheckPrivateData(const ApiCallInfo& call_info,
                                                         VkObjectType       type,
                                                         format::HandleId   id)
{
    if ((type == VK_OBJECT_TYPE_PIPELINE || type == VK_OBJECT_TYPE_SHADER_MODULE) && check_handle_id_unused(id))
    {
        set_block_index_unused(call_info.index);
    }
}

void VulkanReferencedBlockConsumerBase::Process_vkSetPrivateData(
    const ApiCallInfo& call_info, args::SetPrivateData& args)
{
    CheckPrivateData(call_info, args.objectType, args.objectHandle);
}

void VulkanReferencedBlockConsumerBase::Process_vkGetPrivateData(
    const ApiCallInfo& call_info, args::GetPrivateData& args)
{
    CheckPrivateData(call_info, args.objectType, args.objectHandle);
}

void VulkanReferencedBlockConsumerBase::Process_vkSetPrivateDataEXT(
    const ApiCallInfo& call_info, args::SetPrivateDataEXT& args)
{
    CheckPrivateData(call_info, args.objectType, args.objectHandle);
}

void VulkanReferencedBlockConsumerBase::Process_vkGetPrivateDataEXT(
    const ApiCallInfo& call_info, args::GetPrivateDataEXT& args)
{
    CheckPrivateData(call_info, args.objectType, args.objectHandle);
}

void VulkanReferencedBlockConsumerBase::Process_vkCreateGraphicsPipelines(const ApiCallInfo&             call_info,
                                                                          args::CreateGraphicsPipelines& args)
{
    if (AllPipelinesUnused(args.pPipelines.GetSpan()))
    {
        set_block_index_unused(call_info.index);
    }
}

void VulkanReferencedBlockConsumerBase::Process_vkCreateComputePipelines(const ApiCallInfo&            call_info,
                                                                         args::CreateComputePipelines& args)
{
    if (AllPipelinesUnused(args.pPipelines.GetSpan()))
    {
        set_block_index_unused(call_info.index);
    }
}

void VulkanReferencedBlockConsumerBase::Process_vkCreateRayTracingPipelinesKHR(const ApiCallInfo& call_info,
                                                                               args::CreateRayTracingPipelinesKHR& args)
{
    if (AllPipelinesUnused(args.pPipelines.GetSpan()))
    {
        set_block_index_unused(call_info.index);
    }
}

void VulkanReferencedBlockConsumerBase::Process_vkDestroyPipeline(const ApiCallInfo&     call_info,
                                                                  args::DestroyPipeline& args)
{
    if (check_handle_id_unused(args.pipeline))
    {
        set_block_index_unused(call_info.index);
    }
}

void VulkanReferencedBlockConsumerBase::Process_vkGetRayTracingShaderGroupHandlesKHR(
    const ApiCallInfo& call_info, args::GetRayTracingShaderGroupHandlesKHR& args)
{
    if (check_handle_id_unused(args.pipeline))
    {
        set_block_index_unused(call_info.index);
    }
}

void VulkanReferencedBlockConsumerBase::Process_vkSetDebugUtilsObjectNameEXT(const ApiCallInfo& call_info,
                                                                             args::SetDebugUtilsObjectNameEXT& args)
{
    if (check_handle_id_unused(args.pNameInfo.GetMetaStructPointer()->objectHandle))
    {
        set_block_index_unused(call_info.index);
    }
}

void VulkanReferencedBlockConsumerBase::Process_vkSetDebugUtilsObjectTagEXT(const ApiCallInfo&               call_info,
                                                                            args::SetDebugUtilsObjectTagEXT& args)
{
    if (check_handle_id_unused(args.pTagInfo.GetMetaStructPointer()->objectHandle))
    {
        set_block_index_unused(call_info.index);
    }
}

GFXRECON_END_NAMESPACE(decode)
GFXRECON_END_NAMESPACE(gfxrecon)