/*
 * framebuffer.c — Per-framebuffer multiview selection + render pass substitution
 *
 * stereo_CreateFramebuffer: if ALL attachment views are upgraded (2-layer
 *   2D_ARRAY from stereo_CreateImage at swapchain extent), create the
 *   framebuffer using rpi->mv_handle so multiview rendering is enabled
 *   only for main-scene passes (G-buffer, lighting, swapchain).
 *   Shadow maps, environment probes, and other auxiliary passes use
 *   the original (non-MV) render pass since their images are not upgraded.
 *
 * stereo_CmdBeginRenderPass: if the framebuffer was created with an mv_rp,
 *   substitute the render pass in VkRenderPassBeginInfo.
 */

#include <string.h>
#include <stdlib.h>
#include "stereo_icd.h"

StereoDevice* stereo_device_from_command_buffer(VkCommandBuffer cb);

void remember_begin_renderpass(
    StereoDevice* sd,
    VkCommandBuffer cb,
    VkRenderPass rp,
    uint32_t flags);

StereoDevice *
stereo_device_from_command_buffer(
    VkCommandBuffer cb);

VkRenderPass lookup_bound_renderpass(
    StereoDevice* sd,
    VkCommandBuffer cb);

VkFramebuffer lookup_bound_framebuffer(
    StereoDevice* sd,
    VkCommandBuffer cb);

VkPipeline lookup_bound_pipeline(
    StereoDevice* sd,
    VkCommandBuffer cb);

static void stereo_overwrite_projection_binding(
    StereoDevice *sd,
    VkDescriptorSet ds,
    uint32_t binding);
static bool stereo_descriptor_view_is_upgraded(StereoDevice *sd, VkImageView view);

VKAPI_ATTR VkResult VKAPI_CALL
stereo_AllocateCommandBuffers(
    VkDevice device,
    const VkCommandBufferAllocateInfo *pAllocateInfo,
    VkCommandBuffer *pCommandBuffers)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.AllocateCommandBuffers)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkResult result = sd->real.AllocateCommandBuffers(sd->real_device, pAllocateInfo, pCommandBuffers);
    if (result == VK_SUCCESS && pAllocateInfo && pCommandBuffers)
    {
        stereo_mutex_lock(&sd->lock);
        for (uint32_t i = 0; i < pAllocateInfo->commandBufferCount; i++)
        {
            VkCommandBuffer cb = pCommandBuffers[i];
            bool found = false;
            for (uint32_t j = 0; j < sd->allocated_command_buffer_count; j++)
                if (sd->allocated_command_buffers[j].cb == cb) { found = true; break; }
            if (!found && sd->allocated_command_buffer_count < MAX_CB_TRACK)
            {
                uint32_t index = sd->allocated_command_buffer_count++;
                sd->allocated_command_buffers[index].cb = cb;
                sd->allocated_command_buffers[index].pool = pAllocateInfo->commandPool;
            }
            STEREO_LOG("CMD_BUFFER_ALLOC cb=%p level=%u pool=%p tracked=%u",
                (void *)cb, (unsigned)pAllocateInfo->level,
                (void *)(uintptr_t)pAllocateInfo->commandPool, (unsigned)!found);
        }
        stereo_mutex_unlock(&sd->lock);
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL
stereo_FreeCommandBuffers(
    VkDevice device,
    VkCommandPool commandPool,
    uint32_t commandBufferCount,
    const VkCommandBuffer *pCommandBuffers)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.FreeCommandBuffers)
        return;
    sd->real.FreeCommandBuffers(sd->real_device, commandPool, commandBufferCount, pCommandBuffers);
    if (!pCommandBuffers)
        return;
    stereo_mutex_lock(&sd->lock);
    for (uint32_t i = 0; i < commandBufferCount; i++)
    {
        VkCommandBuffer cb = pCommandBuffers[i];
        for (uint32_t j = 0; j < sd->allocated_command_buffer_count; j++)
        {
            if (sd->allocated_command_buffers[j].cb == cb)
            {
                sd->allocated_command_buffers[j] = sd->allocated_command_buffers[--sd->allocated_command_buffer_count];
                break;
            }
        }
        for (uint32_t j = 0; j < sd->cb_track_count; )
        {
            if (sd->cb_track[j].cb == cb)
                sd->cb_track[j] = sd->cb_track[--sd->cb_track_count];
            else
                j++;
        }
        for (uint32_t j = 0; j < sd->desc_command_buffer_count; )
        {
            if (sd->desc_command_buffers[j].cb == cb) sd->desc_command_buffers[j] = sd->desc_command_buffers[--sd->desc_command_buffer_count];
            else j++;
        }
        STEREO_LOG("CMD_BUFFER_FREE cb=%p pool=%p", (void *)cb, (void *)(uintptr_t)commandPool);
    }
    stereo_mutex_unlock(&sd->lock);
}

VKAPI_ATTR void VKAPI_CALL
stereo_DestroyCommandPool(
    VkDevice device,
    VkCommandPool commandPool,
    const VkAllocationCallbacks *pAllocator)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.DestroyCommandPool)
        return;
    sd->real.DestroyCommandPool(sd->real_device, commandPool, pAllocator);
    stereo_mutex_lock(&sd->lock);
    for (uint32_t i = 0; i < sd->allocated_command_buffer_count; )
    {
        if (sd->allocated_command_buffers[i].pool == commandPool)
        {
            VkCommandBuffer cb = sd->allocated_command_buffers[i].cb;
            sd->allocated_command_buffers[i] = sd->allocated_command_buffers[--sd->allocated_command_buffer_count];
            for (uint32_t j = 0; j < sd->cb_track_count; )
            {
                if (sd->cb_track[j].cb == cb)
                    sd->cb_track[j] = sd->cb_track[--sd->cb_track_count];
                else
                    j++;
            }
            for (uint32_t j = 0; j < sd->desc_command_buffer_count; )
            {
                if (sd->desc_command_buffers[j].cb == cb) sd->desc_command_buffers[j] = sd->desc_command_buffers[--sd->desc_command_buffer_count];
                else j++;
            }
            STEREO_LOG("CMD_BUFFER_POOL_DESTROY cb=%p pool=%p", (void *)cb, (void *)(uintptr_t)commandPool);
        }
        else
            i++;
    }
    stereo_mutex_unlock(&sd->lock);
}


static StereoDescBufferTrack *
stereo_desc_find_buffer(StereoDevice *sd, VkBuffer buffer)
{
    for (uint32_t i = 0; i < sd->desc_buffer_count; i++)
        if (sd->desc_buffers[i].buffer == buffer) return &sd->desc_buffers[i];
    return NULL;
}

static StereoDescMemoryTrack *
stereo_desc_find_memory(StereoDevice *sd, VkDeviceMemory memory)
{
    for (uint32_t i = 0; i < sd->desc_memory_count; i++)
        if (sd->desc_memories[i].memory == memory) return &sd->desc_memories[i];
    return NULL;
}

#ifdef VK_EXT_descriptor_buffer
static StereoDescCommandBufferTrack *
stereo_desc_find_command_buffer(StereoDevice *sd, VkCommandBuffer cb, bool create)
{
    for (uint32_t i = 0; i < sd->desc_command_buffer_count; i++)
        if (sd->desc_command_buffers[i].cb == cb) return &sd->desc_command_buffers[i];
    if (!create || sd->desc_command_buffer_count >= MAX_DESC_CB_BUFFER_BIND_TRACK) return NULL;
    StereoDescCommandBufferTrack *track = &sd->desc_command_buffers[sd->desc_command_buffer_count++];
    memset(track, 0, sizeof(*track));
    track->cb = cb;
    return track;
}

static VkDescriptorSetLayout
stereo_desc_pipeline_set_layout(StereoDevice *sd, VkPipelineLayout layout, uint32_t set)
{
    for (uint32_t i = 0; i < sd->desc_pipeline_layout_set_count; i++)
        if (sd->desc_pipeline_layout_sets[i].layout == layout && sd->desc_pipeline_layout_sets[i].set == set)
            return sd->desc_pipeline_layout_sets[i].descriptor_layout;
    return VK_NULL_HANDLE;
}

static VkDeviceSize
stereo_desc_layout_size(StereoDevice *sd, VkDescriptorSetLayout layout)
{
    for (uint32_t i = 0; i < sd->desc_layout_count; i++)
        if (sd->desc_layouts[i].layout == layout) return sd->desc_layouts[i].size;
    return 0;
}

static uint32_t
stereo_desc_binding_for_offset(StereoDevice *sd, VkDescriptorSetLayout layout, VkDeviceSize offset)
{
    VkDeviceSize best_offset = 0;
    uint32_t best_binding = UINT32_MAX;
    for (uint32_t i = 0; i < sd->desc_binding_offset_count; i++)
    {
        StereoDescBindingOffsetTrack *entry = &sd->desc_binding_offsets[i];
        if (entry->layout == layout && entry->offset <= offset && (best_binding == UINT32_MAX || entry->offset >= best_offset))
        {
            best_offset = entry->offset;
            best_binding = entry->binding;
        }
    }
    return best_binding;
}

static void
stereo_desc_scan_set(StereoDevice *sd, VkCommandBuffer cb, VkPipelineLayout pipeline_layout, uint32_t set, uint32_t buffer_index, VkDeviceSize set_offset)
{
    if (buffer_index >= MAX_DESC_CB_BUFFER_BINDINGS) return;
    stereo_mutex_lock(&sd->lock);
    StereoDescCommandBufferTrack *cb_track = stereo_desc_find_command_buffer(sd, cb, false);
    if (!cb_track || buffer_index >= cb_track->count || !(cb_track->usages[buffer_index] & VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT)) { stereo_mutex_unlock(&sd->lock); return; }
    VkDescriptorSetLayout descriptor_layout = stereo_desc_pipeline_set_layout(sd, pipeline_layout, set);
    VkDeviceSize layout_size = stereo_desc_layout_size(sd, descriptor_layout);
    if (descriptor_layout == VK_NULL_HANDLE || !layout_size) { stereo_mutex_unlock(&sd->lock); return; }
    VkDeviceAddress address = cb_track->addresses[buffer_index];
    StereoDescBufferTrack *buffer = NULL;
    VkDeviceSize buffer_offset = 0;
    for (uint32_t i = 0; i < sd->desc_buffer_count; i++)
    {
        StereoDescBufferTrack *candidate = &sd->desc_buffers[i];
        if (!candidate->address || address < candidate->address || address - candidate->address >= candidate->size) continue;
        VkDeviceSize base = address - candidate->address;
        if (set_offset > candidate->size - base || layout_size > candidate->size - base - set_offset) continue;
        buffer = candidate;
        buffer_offset = base + set_offset;
        break;
    }
    if (!buffer || !buffer->memory) { stereo_mutex_unlock(&sd->lock); return; }
    StereoDescMemoryTrack *memory = stereo_desc_find_memory(sd, buffer->memory);
    if (!memory || !memory->mapped || buffer->memory_offset + buffer_offset < memory->map_offset) { stereo_mutex_unlock(&sd->lock); return; }
    VkDeviceSize map_delta = buffer->memory_offset + buffer_offset - memory->map_offset;
    if (map_delta > memory->map_size || layout_size > memory->map_size - map_delta || layout_size > (VkDeviceSize)SIZE_MAX) { stereo_mutex_unlock(&sd->lock); return; }
    const uint8_t *set_data = (const uint8_t *)memory->mapped + (size_t)map_delta;
    uint32_t matches = 0;
    int32_t heads[2048];
    int32_t next[MAX_DESC_BLOB_TRACK];
    uint32_t keys[2048];
    for (uint32_t i = 0; i < 2048; i++) heads[i] = -1;
    for (uint32_t b = 0; b < sd->desc_blob_count; b++)
    {
        StereoDescBlobTrack *blob = &sd->desc_blobs[b];
        next[b] = -1;
        if (blob->size != 4) continue;
        uint32_t key;
        memcpy(&key, blob->bytes, sizeof(key));
        uint32_t slot = (key * 2654435761u) & 2047u;
        while (heads[slot] >= 0 && keys[slot] != key) slot = (slot + 1) & 2047u;
        if (heads[slot] < 0) keys[slot] = key;
        next[b] = heads[slot];
        heads[slot] = (int32_t)b;
    }
    if (layout_size >= 4)
        for (VkDeviceSize pos = 0; pos <= layout_size - 4 && matches < 64; pos += 4)
        {
            uint32_t key;
            memcpy(&key, set_data + (size_t)pos, sizeof(key));
            uint32_t slot = (key * 2654435761u) & 2047u;
            while (heads[slot] >= 0 && keys[slot] != key) slot = (slot + 1) & 2047u;
            if (heads[slot] >= 0)
                for (int32_t b = heads[slot]; b >= 0 && matches < 64; b = next[b])
                {
                    StereoDescBlobTrack *blob = &sd->desc_blobs[b];
                    uint32_t binding = stereo_desc_binding_for_offset(sd, descriptor_layout, pos);
                    STEREO_LOG("DESC_BUFFER_MATCH cb=%p set=%u bufferIndex=%u buffer=%p setOffset=%016llx descriptorOffset=%016llx binding=%u type=%u view=%p hash=%016llx",
                        (void *)cb, set, buffer_index, (void *)(uintptr_t)buffer->buffer,
                        (unsigned long long)set_offset, (unsigned long long)pos, binding,
                        (unsigned)blob->type, (void *)(uintptr_t)blob->view, (unsigned long long)blob->hash);
                    matches++;
                }
        }
    for (uint32_t b = 0; b < sd->desc_blob_count && matches < 64; b++)
    {
        StereoDescBlobTrack *blob = &sd->desc_blobs[b];
        if (blob->size <= 4 || blob->size > sizeof(blob->bytes) || blob->size > layout_size) continue;
        for (VkDeviceSize pos = 0; pos <= layout_size - blob->size && matches < 64; pos++)
            if (memcmp(set_data + (size_t)pos, blob->bytes, blob->size) == 0)
            {
                uint32_t binding = stereo_desc_binding_for_offset(sd, descriptor_layout, pos);
                STEREO_LOG("DESC_BUFFER_MATCH cb=%p set=%u bufferIndex=%u buffer=%p setOffset=%016llx descriptorOffset=%016llx binding=%u type=%u view=%p hash=%016llx",
                    (void *)cb, set, buffer_index, (void *)(uintptr_t)buffer->buffer,
                    (unsigned long long)set_offset, (unsigned long long)pos, binding,
                    (unsigned)blob->type, (void *)(uintptr_t)blob->view, (unsigned long long)blob->hash);
                matches++;
            }
    }
    stereo_mutex_unlock(&sd->lock);
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL
stereo_CreateBuffer(VkDevice device, const VkBufferCreateInfo *ci, const VkAllocationCallbacks *allocator, VkBuffer *out)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.CreateBuffer) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = sd->real.CreateBuffer(sd->real_device, ci, allocator, out);
    if (r == VK_SUCCESS && ci && out)
    {
        stereo_mutex_lock(&sd->lock);
        StereoDescBufferTrack *track = stereo_desc_find_buffer(sd, *out);
        if (!track && sd->desc_buffer_count < MAX_DESC_BUFFER_TRACK) track = &sd->desc_buffers[sd->desc_buffer_count++];
        if (track) { memset(track, 0, sizeof(*track)); track->buffer = *out; track->size = ci->size; track->usage = ci->usage; }
        stereo_mutex_unlock(&sd->lock);
        STEREO_LOG("DESC_MEM_BUFFER_CREATE buffer=%p size=%016llx usage=0x%llx flags=0x%x", (void *)(uintptr_t)*out, (unsigned long long)ci->size, (unsigned long long)ci->usage, ci->flags);
    }
    return r;
}

VKAPI_ATTR void VKAPI_CALL
stereo_DestroyBuffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks *allocator)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.DestroyBuffer) return;
    STEREO_LOG("DESC_MEM_BUFFER_DESTROY buffer=%p", (void *)(uintptr_t)buffer);
    stereo_mutex_lock(&sd->lock);
    for (uint32_t i = 0; i < sd->desc_buffer_count; i++)
        if (sd->desc_buffers[i].buffer == buffer) { sd->desc_buffers[i] = sd->desc_buffers[--sd->desc_buffer_count]; break; }
    stereo_mutex_unlock(&sd->lock);
    sd->real.DestroyBuffer(sd->real_device, buffer, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL
stereo_BindBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.BindBufferMemory) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = sd->real.BindBufferMemory(sd->real_device, buffer, memory, offset);
    if (r == VK_SUCCESS)
    {
        stereo_mutex_lock(&sd->lock);
        StereoDescBufferTrack *track = stereo_desc_find_buffer(sd, buffer);
        if (track) { track->memory = memory; track->memory_offset = offset; }
        stereo_mutex_unlock(&sd->lock);
        STEREO_LOG("DESC_MEM_BUFFER_BIND buffer=%p memory=%p offset=%016llx", (void *)(uintptr_t)buffer, (void *)(uintptr_t)memory, (unsigned long long)offset);
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL
stereo_BindBufferMemory2(VkDevice device, uint32_t count, const VkBindBufferMemoryInfo *infos)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.BindBufferMemory2) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = sd->real.BindBufferMemory2(sd->real_device, count, infos);
    if (r == VK_SUCCESS)
        for (uint32_t i = 0; infos && i < count; i++)
        {
            stereo_mutex_lock(&sd->lock);
            StereoDescBufferTrack *track = stereo_desc_find_buffer(sd, infos[i].buffer);
            if (track) { track->memory = infos[i].memory; track->memory_offset = infos[i].memoryOffset; }
            stereo_mutex_unlock(&sd->lock);
            STEREO_LOG("DESC_MEM_BUFFER_BIND2 buffer=%p memory=%p offset=%016llx", (void *)(uintptr_t)infos[i].buffer, (void *)(uintptr_t)infos[i].memory, (unsigned long long)infos[i].memoryOffset);
        }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL
stereo_MapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size, VkMemoryMapFlags flags, void **data)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.MapMemory) return VK_ERROR_MEMORY_MAP_FAILED;
    VkResult r = sd->real.MapMemory(sd->real_device, memory, offset, size, flags, data);
    if (r == VK_SUCCESS)
    {
        stereo_mutex_lock(&sd->lock);
        StereoDescMemoryTrack *track = stereo_desc_find_memory(sd, memory);
        if (!track && sd->desc_memory_count < MAX_DESC_MEMORY_TRACK) track = &sd->desc_memories[sd->desc_memory_count++];
        if (track) { track->memory = memory; track->mapped = data ? *data : NULL; track->map_offset = offset; track->map_size = size; }
        stereo_mutex_unlock(&sd->lock);
        STEREO_LOG("DESC_MEM_MAP memory=%p offset=%016llx size=%016llx flags=0x%x data=%p", (void *)(uintptr_t)memory, (unsigned long long)offset, (unsigned long long)size, (unsigned)flags, data ? *data : NULL);
    }
    return r;
}

VKAPI_ATTR void VKAPI_CALL
stereo_UnmapMemory(VkDevice device, VkDeviceMemory memory)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.UnmapMemory) return;
    STEREO_LOG("DESC_MEM_UNMAP memory=%p", (void *)(uintptr_t)memory);
    stereo_mutex_lock(&sd->lock);
    for (uint32_t i = 0; i < sd->desc_memory_count; i++)
        if (sd->desc_memories[i].memory == memory) { sd->desc_memories[i] = sd->desc_memories[--sd->desc_memory_count]; break; }
    stereo_mutex_unlock(&sd->lock);
    sd->real.UnmapMemory(sd->real_device, memory);
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL
stereo_GetBufferDeviceAddress(VkDevice device, const VkBufferDeviceAddressInfo *info)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.GetBufferDeviceAddress) return 0;
    VkDeviceAddress address = sd->real.GetBufferDeviceAddress(sd->real_device, info);
    if (info)
    {
        stereo_mutex_lock(&sd->lock);
        StereoDescBufferTrack *track = stereo_desc_find_buffer(sd, info->buffer);
        if (track) track->address = address;
        stereo_mutex_unlock(&sd->lock);
    }
    STEREO_LOG("DESC_MEM_BUFFER_ADDRESS buffer=%p address=%016llx", info ? (void *)(uintptr_t)info->buffer : NULL, (unsigned long long)address);
    return address;
}

#ifdef VK_EXT_descriptor_buffer
VKAPI_ATTR void VKAPI_CALL
stereo_GetDescriptorEXT(
    VkDevice device,
    const VkDescriptorGetInfoEXT *pDescriptorInfo,
    size_t dataSize,
    void *pDescriptor)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.GetDescriptorEXT)
        return;
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    const VkDescriptorImageInfo *imageInfo = NULL;
    if (pDescriptorInfo)
    {
        switch (pDescriptorInfo->type)
        {
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            imageInfo = pDescriptorInfo->data.pCombinedImageSampler;
            break;
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            imageInfo = pDescriptorInfo->data.pSampledImage;
            break;
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            imageInfo = pDescriptorInfo->data.pStorageImage;
            break;
        case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
            imageInfo = pDescriptorInfo->data.pInputAttachmentImage;
            break;
        default:
            break;
        }
    }
    if (imageInfo)
    {
        view = imageInfo->imageView;
        layout = imageInfo->imageLayout;
    }
    bool upgraded = view != VK_NULL_HANDLE && stereo_descriptor_view_is_upgraded(sd, view);
    sd->real.GetDescriptorEXT(sd->real_device, pDescriptorInfo, dataSize, pDescriptor);
    uint64_t descriptor_hash = 1469598103934665603ull;
    const uint8_t *descriptor_bytes = (const uint8_t *)pDescriptor;
    if (descriptor_bytes)
        for (size_t i = 0; i < dataSize; i++)
        {
            descriptor_hash ^= descriptor_bytes[i];
            descriptor_hash *= 1099511628211ull;
        }
    uint64_t descriptor_word0 = 0;
    uint64_t descriptor_word1 = 0;
    if (descriptor_bytes && dataSize >= sizeof(descriptor_word0))
        memcpy(&descriptor_word0, descriptor_bytes, sizeof(descriptor_word0));
    else if (descriptor_bytes && dataSize)
        memcpy(&descriptor_word0, descriptor_bytes, dataSize);
    if (descriptor_bytes && dataSize > sizeof(descriptor_word0))
    {
        size_t copy_size = dataSize - sizeof(descriptor_word0);
        if (copy_size > sizeof(descriptor_word1)) copy_size = sizeof(descriptor_word1);
        memcpy(&descriptor_word1, descriptor_bytes + sizeof(descriptor_word0), copy_size);
    }
    if (upgraded && descriptor_bytes && dataSize && dataSize <= 16)
    {
        stereo_mutex_lock(&sd->lock);
        if (sd->desc_blob_count < MAX_DESC_BLOB_TRACK)
        {
            StereoDescBlobTrack *blob = &sd->desc_blobs[sd->desc_blob_count++];
            memset(blob, 0, sizeof(*blob));
            memcpy(blob->bytes, descriptor_bytes, dataSize);
            blob->size = (uint32_t)dataSize;
            blob->view = view;
            blob->type = pDescriptorInfo->type;
            blob->layout = layout;
            blob->hash = descriptor_hash;
        }
        stereo_mutex_unlock(&sd->lock);
    }
    STEREO_LOG("DESC_BUFFER_GET type=%u size=%zu view=%p layout=%u upgraded=%u output=%p hash=%016llx bytes=%016llx%016llx",
        pDescriptorInfo ? (unsigned)pDescriptorInfo->type : UINT32_MAX,
        dataSize, (void *)(uintptr_t)view, (unsigned)layout, (unsigned)upgraded, pDescriptor,
        (unsigned long long)descriptor_hash,
        (unsigned long long)descriptor_word1,
        (unsigned long long)descriptor_word0);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdBindDescriptorBuffersEXT(
    VkCommandBuffer commandBuffer,
    uint32_t bufferCount,
    const VkDescriptorBufferBindingInfoEXT *pBindingInfos)
{
    StereoDevice *sd = stereo_device_from_command_buffer(commandBuffer);
    if (!sd || !sd->real.CmdBindDescriptorBuffersEXT)
        return;
    STEREO_LOG("DESC_BUFFER_BIND cb=%p count=%u", (void *)commandBuffer, bufferCount);
    stereo_mutex_lock(&sd->lock);
    StereoDescCommandBufferTrack *cb_track = stereo_desc_find_command_buffer(sd, commandBuffer, true);
    if (cb_track)
    {
        cb_track->count = bufferCount < MAX_DESC_CB_BUFFER_BINDINGS ? bufferCount : MAX_DESC_CB_BUFFER_BINDINGS;
        for (uint32_t i = 0; i < cb_track->count; i++)
        {
            cb_track->addresses[i] = pBindingInfos ? pBindingInfos[i].address : 0;
            cb_track->usages[i] = pBindingInfos ? pBindingInfos[i].usage : 0;
        }
    }
    stereo_mutex_unlock(&sd->lock);
    for (uint32_t i = 0; pBindingInfos && i < bufferCount; i++)
        STEREO_LOG("DESC_BUFFER_BIND_INFO cb=%p index=%u address=%016llx usage=0x%llx",
            (void *)commandBuffer, i,
            (unsigned long long)pBindingInfos[i].address,
            (unsigned long long)pBindingInfos[i].usage);
    sd->real.CmdBindDescriptorBuffersEXT(commandBuffer, bufferCount, pBindingInfos);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetDescriptorBufferOffsetsEXT(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t firstSet,
    uint32_t setCount,
    const uint32_t *pBufferIndices,
    const VkDeviceSize *pOffsets)
{
    StereoDevice *sd = stereo_device_from_command_buffer(commandBuffer);
    if (!sd || !sd->real.CmdSetDescriptorBufferOffsetsEXT)
        return;
    STEREO_LOG("DESC_BUFFER_OFFSETS cb=%p bindPoint=%u layout=%p firstSet=%u count=%u",
        (void *)commandBuffer, (unsigned)pipelineBindPoint, (void *)(uintptr_t)layout, firstSet, setCount);
    for (uint32_t i = 0; i < setCount; i++)
    {
        uint32_t buffer_index = pBufferIndices ? pBufferIndices[i] : UINT32_MAX;
        VkDeviceSize set_offset = pOffsets ? pOffsets[i] : 0;
        STEREO_LOG("DESC_BUFFER_OFFSET cb=%p set=%u bufferIndex=%u offset=%016llx",
            (void *)commandBuffer, firstSet + i, buffer_index,
            (unsigned long long)set_offset);
        if (pBufferIndices && pOffsets) stereo_desc_scan_set(sd, commandBuffer, layout, firstSet + i, buffer_index, set_offset);
    }
    sd->real.CmdSetDescriptorBufferOffsetsEXT(commandBuffer, pipelineBindPoint, layout,
        firstSet, setCount, pBufferIndices, pOffsets);
}

#if defined(VK_KHR_maintenance6)
VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetDescriptorBufferOffsets2EXT(
    VkCommandBuffer commandBuffer,
    const VkSetDescriptorBufferOffsetsInfoEXT *pSetDescriptorBufferOffsetsInfo)
{
    StereoDevice *sd = stereo_device_from_command_buffer(commandBuffer);
    if (!sd || !sd->real.CmdSetDescriptorBufferOffsets2EXT)
        return;
    if (pSetDescriptorBufferOffsetsInfo)
    {
        const VkSetDescriptorBufferOffsetsInfoEXT *info = pSetDescriptorBufferOffsetsInfo;
        STEREO_LOG("DESC_BUFFER_OFFSETS2 cb=%p stageFlags=0x%x layout=%p firstSet=%u count=%u",
            (void *)commandBuffer, (unsigned)info->stageFlags,
            (void *)(uintptr_t)info->layout, info->firstSet, info->setCount);
        for (uint32_t i = 0; i < info->setCount; i++)
        {
            uint32_t buffer_index = info->pBufferIndices ? info->pBufferIndices[i] : UINT32_MAX;
            VkDeviceSize set_offset = info->pOffsets ? info->pOffsets[i] : 0;
            STEREO_LOG("DESC_BUFFER_OFFSET2 cb=%p set=%u bufferIndex=%u offset=%016llx",
                (void *)commandBuffer, info->firstSet + i, buffer_index,
                (unsigned long long)set_offset);
            if (info->pBufferIndices && info->pOffsets) stereo_desc_scan_set(sd, commandBuffer, info->layout, info->firstSet + i, buffer_index, set_offset);
        }
    }
    else
        STEREO_LOG("DESC_BUFFER_OFFSETS2 cb=%p info=NULL", (void *)commandBuffer);
    sd->real.CmdSetDescriptorBufferOffsets2EXT(commandBuffer, pSetDescriptorBufferOffsetsInfo);
}
#endif

VKAPI_ATTR void VKAPI_CALL
stereo_CmdBindDescriptorBufferEmbeddedSamplersEXT(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t set)
{
    StereoDevice *sd = stereo_device_from_command_buffer(commandBuffer);
    if (!sd || !sd->real.CmdBindDescriptorBufferEmbeddedSamplersEXT)
        return;
    STEREO_LOG("DESC_BUFFER_EMBEDDED_SAMPLERS cb=%p bindPoint=%u layout=%p set=%u",
        (void *)commandBuffer, (unsigned)pipelineBindPoint, (void *)(uintptr_t)layout, set);
    sd->real.CmdBindDescriptorBufferEmbeddedSamplersEXT(commandBuffer, pipelineBindPoint, layout, set);
}
#endif


VKAPI_ATTR VkResult VKAPI_CALL
stereo_CreateDescriptorSetLayout(VkDevice device, const VkDescriptorSetLayoutCreateInfo *ci, const VkAllocationCallbacks *allocator, VkDescriptorSetLayout *out)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.CreateDescriptorSetLayout) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = sd->real.CreateDescriptorSetLayout(device, ci, allocator, out);
    if (r == VK_SUCCESS && ci && out)
    {
        const VkDescriptorSetLayoutBindingFlagsCreateInfo *bf = NULL;
        for (const VkBaseInStructure *p = (const VkBaseInStructure *)ci->pNext; p; p = p->pNext)
            if (p->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO) bf = (const VkDescriptorSetLayoutBindingFlagsCreateInfo *)p;
        STEREO_LOG("DESC_LAYOUT_CREATE layout=%p flags=0x%x bindings=%u", (void *)(uintptr_t)*out, ci->flags, ci->bindingCount);
        for (uint32_t i = 0; i < ci->bindingCount; i++)
            STEREO_LOG("DESC_LAYOUT_BINDING layout=%p binding=%u type=%u count=%u stages=0x%x bindingFlags=0x%x", (void *)(uintptr_t)*out, ci->pBindings[i].binding, (unsigned)ci->pBindings[i].descriptorType, ci->pBindings[i].descriptorCount, ci->pBindings[i].stageFlags, bf && bf->pBindingFlags ? bf->pBindingFlags[i] : 0);
    }
    return r;
}

VKAPI_ATTR void VKAPI_CALL
stereo_DestroyDescriptorSetLayout(VkDevice device, VkDescriptorSetLayout layout, const VkAllocationCallbacks *allocator)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.DestroyDescriptorSetLayout) return;
    STEREO_LOG("DESC_LAYOUT_DESTROY layout=%p", (void *)(uintptr_t)layout);
    stereo_mutex_lock(&sd->lock);
    for (uint32_t i = 0; i < sd->desc_layout_count; )
        if (sd->desc_layouts[i].layout == layout) sd->desc_layouts[i] = sd->desc_layouts[--sd->desc_layout_count]; else i++;
    for (uint32_t i = 0; i < sd->desc_binding_offset_count; )
        if (sd->desc_binding_offsets[i].layout == layout) sd->desc_binding_offsets[i] = sd->desc_binding_offsets[--sd->desc_binding_offset_count]; else i++;
    stereo_mutex_unlock(&sd->lock);
    sd->real.DestroyDescriptorSetLayout(device, layout, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL
stereo_CreatePipelineLayout(VkDevice device, const VkPipelineLayoutCreateInfo *ci, const VkAllocationCallbacks *allocator, VkPipelineLayout *out)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.CreatePipelineLayout) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = sd->real.CreatePipelineLayout(device, ci, allocator, out);
    if (r == VK_SUCCESS && ci && out)
    {
        STEREO_LOG("PIPELINE_LAYOUT_CREATE layout=%p setLayouts=%u pushConstants=%u", (void *)(uintptr_t)*out, ci->setLayoutCount, ci->pushConstantRangeCount);
        stereo_mutex_lock(&sd->lock);
        if (sd->desc_pipeline_layout_count < MAX_DESC_PIPELINE_LAYOUT_TRACK)
        {
            StereoDescPipelineLayoutTrack *track = &sd->desc_pipeline_layouts[sd->desc_pipeline_layout_count++];
            track->layout = *out; track->first_set = 0; track->set_count = ci->setLayoutCount;
        }
        for (uint32_t i = 0; i < ci->setLayoutCount && sd->desc_pipeline_layout_set_count < MAX_DESC_PIPELINE_LAYOUT_SETS; i++)
        {
            StereoDescPipelineLayoutSetTrack *set_track = &sd->desc_pipeline_layout_sets[sd->desc_pipeline_layout_set_count++];
            set_track->layout = *out; set_track->set = i; set_track->descriptor_layout = ci->pSetLayouts[i];
        }
        stereo_mutex_unlock(&sd->lock);
        for (uint32_t i = 0; i < ci->setLayoutCount; i++) STEREO_LOG("PIPELINE_LAYOUT_SET layout=%p set=%u descriptorLayout=%p", (void *)(uintptr_t)*out, i, (void *)(uintptr_t)ci->pSetLayouts[i]);
    }
    return r;
}

VKAPI_ATTR void VKAPI_CALL
stereo_DestroyPipelineLayout(VkDevice device, VkPipelineLayout layout, const VkAllocationCallbacks *allocator)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.DestroyPipelineLayout) return;
    STEREO_LOG("PIPELINE_LAYOUT_DESTROY layout=%p", (void *)(uintptr_t)layout);
    stereo_mutex_lock(&sd->lock);
    for (uint32_t i = 0; i < sd->desc_pipeline_layout_set_count; )
        if (sd->desc_pipeline_layout_sets[i].layout == layout) sd->desc_pipeline_layout_sets[i] = sd->desc_pipeline_layout_sets[--sd->desc_pipeline_layout_set_count]; else i++;
    for (uint32_t i = 0; i < sd->desc_pipeline_layout_count; )
        if (sd->desc_pipeline_layouts[i].layout == layout) sd->desc_pipeline_layouts[i] = sd->desc_pipeline_layouts[--sd->desc_pipeline_layout_count]; else i++;
    stereo_mutex_unlock(&sd->lock);
    sd->real.DestroyPipelineLayout(device, layout, allocator);
}

#ifdef VK_EXT_descriptor_buffer
VKAPI_ATTR void VKAPI_CALL
stereo_GetDescriptorSetLayoutSizeEXT(VkDevice device, VkDescriptorSetLayout layout, VkDeviceSize *size)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.GetDescriptorSetLayoutSizeEXT) return;
    sd->real.GetDescriptorSetLayoutSizeEXT(device, layout, size);
    if (size)
    {
        stereo_mutex_lock(&sd->lock);
        uint32_t i = 0;
        for (; i < sd->desc_layout_count; i++) if (sd->desc_layouts[i].layout == layout) break;
        if (i == sd->desc_layout_count && i < MAX_DESC_LAYOUT_TRACK) sd->desc_layout_count++;
        if (i < MAX_DESC_LAYOUT_TRACK) { sd->desc_layouts[i].layout = layout; sd->desc_layouts[i].size = *size; }
        stereo_mutex_unlock(&sd->lock);
    }
    STEREO_LOG("DESC_LAYOUT_SIZE layout=%p size=%016llx", (void *)(uintptr_t)layout, (unsigned long long)(size ? *size : 0));
}

VKAPI_ATTR void VKAPI_CALL
stereo_GetDescriptorSetLayoutBindingOffsetEXT(VkDevice device, VkDescriptorSetLayout layout, uint32_t binding, VkDeviceSize *offset)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.GetDescriptorSetLayoutBindingOffsetEXT) return;
    sd->real.GetDescriptorSetLayoutBindingOffsetEXT(device, layout, binding, offset);
    if (offset)
    {
        stereo_mutex_lock(&sd->lock);
        uint32_t i = 0;
        for (; i < sd->desc_binding_offset_count; i++) if (sd->desc_binding_offsets[i].layout == layout && sd->desc_binding_offsets[i].binding == binding) break;
        if (i == sd->desc_binding_offset_count && i < MAX_DESC_BINDING_OFFSET_TRACK) sd->desc_binding_offset_count++;
        if (i < MAX_DESC_BINDING_OFFSET_TRACK) { sd->desc_binding_offsets[i].layout = layout; sd->desc_binding_offsets[i].binding = binding; sd->desc_binding_offsets[i].offset = *offset; }
        stereo_mutex_unlock(&sd->lock);
    }
    STEREO_LOG("DESC_LAYOUT_OFFSET layout=%p binding=%u offset=%016llx", (void *)(uintptr_t)layout, binding, (unsigned long long)(offset ? *offset : 0));
}
#endif

/* ── vkCreateFramebuffer ────────────────────────────────────────────────── */
VKAPI_ATTR VkResult VKAPI_CALL
stereo_CreateFramebuffer(
    VkDevice                        device,
    const VkFramebufferCreateInfo  *pCreateInfo,
    const VkAllocationCallbacks    *pAllocator,
    VkFramebuffer                  *pFramebuffer)
{
    STEREO_LOG("CALLED stereo_CreateFramebuffer");
    STEREO_LOG("[FB ENTRY RAW] tid=%lu pFramebuffer=%p rp=%p attachmentCount=%u",
        GetCurrentThreadId(),
        pFramebuffer,
        pCreateInfo->renderPass,
        pCreateInfo->attachmentCount);
    StereoDevice *sd = stereo_device_from_handle(device);
    STEREO_LOG(
        "FB_DEVICE sd=%p real_device=%p fb_track_count(before)=%u",
        sd,
        sd ? sd->real_device : NULL,
        sd ? sd->fb_track_count : 0);
    if (!sd) return VK_ERROR_DEVICE_LOST;

    VkFramebufferCreateInfo fci = *pCreateInfo;
    VkRenderPass debug_original = pCreateInfo->renderPass;
    
    STEREO_LOG(
        "FB_CREATE_INFO fb=%p rp=%p width=%u height=%u layers=%u attachments=%u",
        (void*)pFramebuffer,
        (void*)pCreateInfo->renderPass,
        pCreateInfo->width,
        pCreateInfo->height,
        pCreateInfo->layers,
        pCreateInfo->attachmentCount);
    for (uint32_t i = 0; i < pCreateInfo->attachmentCount; i++) {
        STEREO_LOG(
            "FB_CREATE_ATTACHMENT i=%u view=%p",
            i,
            (void*)pCreateInfo->pAttachments[i]);
    }
    if (debug_original == VK_NULL_HANDLE) {
        STEREO_LOG("[FATAL] upstream pCreateInfo->renderPass already NULL!");
    }

    /* CRITICAL: snapshot ORIGINAL RP before any modification */
    VkRenderPass original_rp = pCreateInfo->renderPass;
    VkRenderPass use_mv      = VK_NULL_HANDLE;
    StereoRenderPassInfo *fb_rpi = stereo_rp_lookup(sd, original_rp);
    STEREO_LOG("FB_RP_DIAG fb=%p rp=%p rpi=%p tracked_rp=%p tracked_mv=%p has_mv=%u view_mask=%u subpasses=%u attachments=%u", (void*)pFramebuffer, (void*)original_rp, (void*)fb_rpi, fb_rpi ? (void*)fb_rpi->handle : NULL, fb_rpi ? (void*)fb_rpi->mv_handle : NULL, fb_rpi ? (unsigned)fb_rpi->has_multiview : 0, fb_rpi ? fb_rpi->view_mask : 0, fb_rpi ? fb_rpi->subpass_count : 0, pCreateInfo->attachmentCount);
    
    /* HARD ASSERT: framebuffer created without renderPass */
    if (original_rp == VK_NULL_HANDLE) {
        STEREO_LOG("[HARD ASSERT] CreateFramebuffer received NULL renderPass fb=%p",
                   pFramebuffer);
    }

    if (sd->stereo.enabled && sd->stereo.multiview && pCreateInfo->attachmentCount > 0) {
        bool all = true;
        bool any = false;
        bool only_shading_rate_non_upgraded = true;
        StereoRenderPassInfo *rpi =
        stereo_rp_lookup(sd, pCreateInfo->renderPass);
        uint32_t shading_rate_attachment =
        rpi ? rpi->shading_rate_attachment : VK_ATTACHMENT_UNUSED;
        bool has_shading_rate_attachment =
        rpi ? rpi->has_shading_rate_attachment : false;
        STEREO_LOG(
            "FB_ATTACHMENT_CLASSIFY_BEGIN rp=%p attachments=%u upgraded_views=%u "
            "shading_rate_attachment=%u has_shading_rate=%u",
            (void*)pCreateInfo->renderPass,
            pCreateInfo->attachmentCount,
            sd->upgraded_view_count,
            shading_rate_attachment,
            (unsigned)has_shading_rate_attachment);
        for (uint32_t i = 0; i < pCreateInfo->attachmentCount; i++) 
        {
            VkImageView view = pCreateInfo->pAttachments[i];
            bool found = false;
            uint32_t found_index = UINT32_MAX;
            for (uint32_t k = 0; k < sd->upgraded_view_count; k++) {
                if (sd->upgraded_views[k] == view) {
                    found = true;
                    found_index = k;
                    break;
                }
            }
            if (found) {
                any = true;
            } else {
                all = false;
                if (!(has_shading_rate_attachment &&
                    shading_rate_attachment == i))
                {
                    only_shading_rate_non_upgraded = false;
                }
            }
            STEREO_LOG(
                "FB_ATTACHMENT_CLASSIFY att=%u view=%p class=%s upgraded_index=%u "
                "shading_rate=%u mv_eligible_so_far=%u",
                i,
                (void*)view,
                found ? "UPGRADED" : "NORMAL",
                found ? found_index : UINT32_MAX,
                (has_shading_rate_attachment &&
                    shading_rate_attachment == i) ? 1u : 0u,
                (unsigned)(all || (has_shading_rate_attachment && any && only_shading_rate_non_upgraded)));
        }
        STEREO_LOG(
            "FB_RP_RESOLVE request=%p rpi=%p handle=%p mv=%p has_mv=%u "
            "all=%u any=%u shading_rate_attachment=%u has_shading_rate=%u "
            "only_shading_rate_non_upgraded=%u",
            (void*)pCreateInfo->renderPass,
            (void*)rpi,
            rpi ? (void*)rpi->handle : NULL,
            rpi ? (void*)rpi->mv_handle : NULL,
            rpi ? (unsigned)rpi->has_multiview : 0,
            (unsigned)all,
            (unsigned)any,
            shading_rate_attachment,
            (unsigned)has_shading_rate_attachment,
            (unsigned)only_shading_rate_non_upgraded);
        /*
        * CRITICAL:
        * A framebuffer may use the multiview render pass when:
        *
        * 1. Every framebuffer attachment is upgraded, OR
        *
        * 2. Every non-upgraded framebuffer attachment is exactly the
        *    fragment shading-rate attachment recorded by the render pass.
        *
        * The second case is required for VRS because the shading-rate
        * attachment itself is not an ordinary stereo color/depth view.
        *
        * "any" alone must never select the MV render pass.
        */
        bool mv_attachment_eligible =
        all ||
        (
            has_shading_rate_attachment &&
            any &&
            only_shading_rate_non_upgraded
            );
        if (rpi &&
            mv_attachment_eligible &&
            rpi->mv_handle &&
            rpi->has_multiview &&
            rpi->handle == pCreateInfo->renderPass)
        {
            fci.renderPass = rpi->mv_handle;
            use_mv = rpi->mv_handle;
            STEREO_LOG(
                "FB_SET renderPass=%p all=%u any=%u shading_rate=%u "
                "only_shading_rate_non_upgraded=%u attachments=%u",
                (void*)fci.renderPass,
                (unsigned)all,
                (unsigned)any,
                (unsigned)has_shading_rate_attachment,
                (unsigned)only_shading_rate_non_upgraded,
                pCreateInfo->attachmentCount);
        }
        else
        {
            STEREO_LOG(
                "FB_MV_NOT_SELECTED rp=%p rpi=%p has_mv=%u mv=%p "
                "all_upgraded=%u any_upgraded=%u shading_rate_attachment=%u "
                "has_shading_rate=%u only_shading_rate_non_upgraded=%u "
                "mv_attachment_eligible=%u",
                (void*)pCreateInfo->renderPass,
                (void*)rpi,
                rpi ? (unsigned)rpi->has_multiview : 0,
                rpi ? (void*)rpi->mv_handle : NULL,
                (unsigned)all,
                (unsigned)any,
                shading_rate_attachment,
                (unsigned)has_shading_rate_attachment,
                (unsigned)only_shading_rate_non_upgraded,
                (unsigned)mv_attachment_eligible);
        }
        if (!all) 
        {
            for (uint32_t i = 0; i < pCreateInfo->attachmentCount; i++)
            {
                bool found = false;
                for (uint32_t k = 0; k < sd->upgraded_view_count; k++) 
                {
                    if (sd->upgraded_views[k] ==
                        pCreateInfo->pAttachments[i])
                    {
                        found = true;
                        break;
                    }
                }
                if (!found)
                {
                    STEREO_LOG(
                        "[FB NON-UPGRADED] att=%u view=%p tracked=%u "
                        "shading_rate=%u",
                        i,
                        (void*)pCreateInfo->pAttachments[i],
                        sd->upgraded_view_count,
                        (has_shading_rate_attachment &&
                            shading_rate_attachment == i) ? 1u : 0u);
                }
            }
        }
    }
    STEREO_LOG(
        "FB_CREATE rp_in=%p rp_used=%p mv_candidate=%p",
        (void*)pCreateInfo->renderPass,
        (void*)fci.renderPass,
        (void*)use_mv);
    STEREO_LOG(
        "FB_FINAL rp_in=%p fci.renderPass=%p use_mv=%p",
        (void*)pCreateInfo->renderPass,
        (void*)fci.renderPass,
        (void*)use_mv);
    if (fci.renderPass == VK_NULL_HANDLE && use_mv != VK_NULL_HANDLE) {
        STEREO_LOG(
            "[FATAL] renderPass was LOST during patching path original=%p mv=%p",
            (void*)debug_original,
            (void*)use_mv);
    }
    VkRenderPass before = fci.renderPass;
    STEREO_LOG(
        "FB_CALL renderPass=%p use_mv=%p original=%p",
        (void*)fci.renderPass,
        (void*)use_mv,
        (void*)original_rp);
    STEREO_LOG(
        "FB_CREATE_REAL fbCI_rp=%p orig_rp=%p",
        (void*)fci.renderPass,
        (void*)pCreateInfo->renderPass);
    VkResult res = sd->real.CreateFramebuffer(sd->real_device, &fci, pAllocator, pFramebuffer);
    if (res == VK_SUCCESS)
    {
        STEREO_LOG(
            "FB_CREATED fb=%p rp_used=%p mv=%p",
            (void*)*pFramebuffer,
            (void*)fci.renderPass,
            (void*)use_mv);
    }
    if (before != fci.renderPass) {
        STEREO_LOG(
            "[CRITICAL MUTATION] fci.renderPass changed during CreateFramebuffer: %p -> %p",
            (void*)before,
            (void*)fci.renderPass);
    }
    if (fci.renderPass == VK_NULL_HANDLE) {
        STEREO_LOG(
            "[FB_TRACK_FATAL] fci.renderPass == NULL after patching fb=%p use_mv=%p",
            (void*)*pFramebuffer,
            (void*)use_mv);
    }
    if (pCreateInfo->renderPass == VK_NULL_HANDLE) {
        STEREO_LOG(
            "[FB_TRACK_FATAL] pCreateInfo->renderPass == NULL fb=%p",
            (void*)*pFramebuffer);
    }
    if (res == VK_SUCCESS)
    {
        StereoFramebufferTrack *t;
        uint32_t idx;
        stereo_mutex_lock(&sd->lock);
        if (sd->fb_track_count >= MAX_FB_TRACK)
        {
            uint32_t count = sd->fb_track_count;
            stereo_mutex_unlock(&sd->lock);
            STEREO_LOG(
                "[FB TRACK FULL] fb=%p count=%u max=%u",
                (void*)*pFramebuffer,
                count,
                MAX_FB_TRACK);
            return res;
        }
        CHECK_ARRAY_COUNT(sd->fb_track_count, MAX_FB_TRACK, "fb_track_count");
        idx = sd->fb_track_count++;
        STEREO_LOG(
            "FB_COUNT_RESERVE idx=%u next=%u",
            idx,
            sd->fb_track_count);
        t = &sd->fb_tracks[idx];
        memset(t, 0, sizeof(*t));
        STEREO_LOG(
            "FB_LAYOUT t=%p &fb=%p &rp=%p &rp_used=%p &mv_rp=%p &has_mv=%p sizeof=%u",
            t,
            &t->fb,
            &t->rp,
            &t->rp_used_at_create,
            &t->mv_rp,
            &t->has_mv,
            (unsigned)sizeof(*t));
        t->fb = *pFramebuffer;
        t->rp = original_rp;
        if (t->rp == VK_NULL_HANDLE)
            t->rp = fci.renderPass;
        t->rp_used_at_create = fci.renderPass;
        t->mv_rp = use_mv;
        t->has_mv = (use_mv != VK_NULL_HANDLE) &&
        sd->stereo.multiview;
        STEREO_LOG(
            "FB_FIELDS rp=%p rp_used=%p mv_rp=%p has_mv=%u",
            (void*)t->rp,
            (void*)t->rp_used_at_create,
            (void*)t->mv_rp,
            (unsigned)t->has_mv);
        if (sd->stereo.enabled && sd->stereo.multiview && use_mv == VK_NULL_HANDLE)
        {
            STEREO_LOG(
                "[FB INFO] multiview enabled but use_mv == NULL fb=%p rp=%p",
                (void*)t->fb,
                (void*)t->rp);
    }
    if (use_mv != VK_NULL_HANDLE &&
        fci.renderPass == VK_NULL_HANDLE) 
    {
        STEREO_LOG(
            "[HARD ASSERT] mv_rp valid but fci.renderPass NULL fb=%p",
            (void*)t->fb);
    }
    if (use_mv != VK_NULL_HANDLE &&
        !sd->stereo.multiview)
    {
        STEREO_LOG(
            "[HARD ASSERT] mv_rp exists but stereo.multiview OFF fb=%p",
            (void*)t->fb);
    }
    STEREO_LOG(
        "FB_TRACK_CREATE idx=%u fb=%p rp=%p mv_rp=%p has_mv=%u mv_enabled=%u",
        idx,
        (void*)t->fb,
        (void*)t->rp,
        (void*)t->mv_rp,
        (unsigned)t->has_mv,
        (unsigned)sd->stereo.multiview);
    if (use_mv == VK_NULL_HANDLE) 
    {
        STEREO_LOG(
            "[FB_TRACK_WARN] MV NOT STORED fb=%p rp=%p reason=use_mv_null",
            (void*)*pFramebuffer,
            (void*)pCreateInfo->renderPass);
    }
    StereoFramebufferTrack *verify = &sd->fb_tracks[idx];
    STEREO_LOG(
        "FB_TRACK_VERIFY idx=%u fb=%p rp=%p mv_rp=%p has_mv=%u",
        idx,
        (void*)verify->fb,
        (void*)verify->rp,
        (void*)verify->mv_rp,
        (unsigned)verify->has_mv);
    stereo_mutex_unlock(&sd->lock);
    }
    return res;
}

/* ── vkDestroyFramebuffer ───────────────────────────────────────────────── */
VKAPI_ATTR void VKAPI_CALL
stereo_DestroyFramebuffer(
    VkDevice                       device,
    VkFramebuffer                  framebuffer,
    const VkAllocationCallbacks   *pAllocator)
{
    STEREO_LOG("CALLED stereo_DestroyFramebuffer");
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd) return;
    stereo_mutex_lock(&sd->lock);
    for (uint32_t i = 0; i < sd->fb_track_count; i++)
    {
        if (sd->fb_tracks[i].fb == framebuffer)
        {
            uint32_t last = --sd->fb_track_count;
            if (i != last)
                sd->fb_tracks[i] = sd->fb_tracks[last];
            memset(&sd->fb_tracks[last], 0, sizeof(sd->fb_tracks[last]));
            STEREO_LOG(
                "FB_TRACK_DESTROY fb=%p idx=%u new_count=%u",
                (void*)framebuffer,
                i,
                sd->fb_track_count);
            break;
        }
    }
    stereo_mutex_unlock(&sd->lock);
    sd->real.DestroyFramebuffer(
        sd->real_device,
        framebuffer,
        pAllocator);
}

static StereoDevice *
find_any_device(void)
{
    extern StereoDevice g_devices[];
    extern uint32_t g_device_count;

    for (uint32_t i = 0; i < g_device_count; i++)
    {
        if (g_devices[i].real_device)
            return &g_devices[i];
    }

    return NULL;
}

/* ── vkCmdBeginRenderPass ───────────────────────────────────────────────── */
VKAPI_ATTR void VKAPI_CALL
stereo_CmdBeginRenderPass(
    VkCommandBuffer              commandBuffer,
    const VkRenderPassBeginInfo *pRenderPassBegin,
    VkSubpassContents            contents)
{
    STEREO_LOG("CALLED stereo_CmdBeginRenderPass");
    extern StereoDevice g_devices[];
    extern uint32_t     g_device_count;
    StereoDevice *sd   = NULL;
    VkRenderPass mv_rp = VK_NULL_HANDLE;
    bool fb_found = false;
    bool fb_has_mv = false;
    uint32_t fb_track_index = UINT32_MAX;
    STEREO_LOG(
        "CB_BEGIN cb=%p rp=%p fb=%p",
        commandBuffer,
        pRenderPassBegin->renderPass,
        pRenderPassBegin->framebuffer);
    STEREO_LOG(
        "RP_BEGIN_ORIGINAL rp=%p fb=%p",
        (void*)pRenderPassBegin->renderPass,
        (void*)pRenderPassBegin->framebuffer);
    STEREO_LOG(
        "RP_BEGIN_SCAN device_count=%u",
        g_device_count);

    for (uint32_t d = 0; d < g_device_count; d++)
    {
        StereoDevice *dev = &g_devices[d];
        STEREO_LOG(
            "DEVICE[%u] dev=%p real_device=%p fb_track_count=%u",
            d,
            dev,
            dev->real_device,
            dev->fb_track_count);
    }
    for (uint32_t d = 0; d < g_device_count && !sd; d++) {
        StereoDevice *dev = &g_devices[d];
        STEREO_LOG(
            "FB_TRACK_SCAN dev=%p count=%u",
            dev,
            dev->fb_track_count);
        for (uint32_t i = 0; i < dev->fb_track_count; i++) {
            bool fb_match =
                (dev->fb_tracks[i].fb == pRenderPassBegin->framebuffer);
            STEREO_LOG(
                "FB_SCAN i=%u "
                "begin_fb=%p tracked_fb=%p "
                "begin_rp=%p tracked_rp=%p "
                "tracked_used=%p tracked_mv=%p "
                "has_mv=%u fb_match=%u",
                i,
                (void*)pRenderPassBegin->framebuffer,
                (void*)dev->fb_tracks[i].fb,
                (void*)pRenderPassBegin->renderPass,
                (void*)dev->fb_tracks[i].rp,
                (void*)dev->fb_tracks[i].rp_used_at_create,
                (void*)dev->fb_tracks[i].mv_rp,
                (unsigned)dev->fb_tracks[i].has_mv,
                (unsigned)fb_match);
            if (fb_match)
            {
                bool rp_match =
                (
                    dev->fb_tracks[i].rp &&
                    pRenderPassBegin->renderPass &&
                    dev->fb_tracks[i].rp == pRenderPassBegin->renderPass
                    )
                ||
                (
                    dev->fb_tracks[i].mv_rp &&
                    pRenderPassBegin->renderPass &&
                    dev->fb_tracks[i].mv_rp == pRenderPassBegin->renderPass
                    );
                fb_found = true;
                sd = dev;
                fb_track_index = i;
                fb_has_mv =
                dev->fb_tracks[i].has_mv &&
                dev->fb_tracks[i].mv_rp != VK_NULL_HANDLE;
                STEREO_LOG(
                    "FB_MATCH_CANDIDATE d=%u i=%u fb=%08x rp_begin=%08x tracked_rp=%08x mv_rp=%08x has_mv=%u rp_match=%u",
                    d,
                    i,
                    (unsigned)(uintptr_t)pRenderPassBegin->framebuffer,
                    (unsigned)(uintptr_t)pRenderPassBegin->renderPass,
                    (unsigned)(uintptr_t)dev->fb_tracks[i].rp,
                    (unsigned)(uintptr_t)dev->fb_tracks[i].mv_rp,
                    (unsigned)dev->fb_tracks[i].has_mv,
                    (unsigned)rp_match);
                STEREO_LOG(
                    "FB_TRACK_MATCH fb=%p tracked_rp=%p tracked_used=%p tracked_mv=%p has_mv=%u",
                    (void*)dev->fb_tracks[i].fb,
                    (void*)dev->fb_tracks[i].rp,
                    (void*)dev->fb_tracks[i].rp_used_at_create,
                    (void*)dev->fb_tracks[i].mv_rp,
                    (unsigned)dev->fb_tracks[i].has_mv);
                STEREO_LOG(
                    "FB_MATCH requested=%p fb_original=%p fb_used=%p fb_mv=%p",
                    (void*)pRenderPassBegin->renderPass,
                    (void*)dev->fb_tracks[i].rp,
                    (void*)dev->fb_tracks[i].rp_used_at_create,
                    (void*)dev->fb_tracks[i].mv_rp);
                if (fb_has_mv)
                {
                    mv_rp = dev->fb_tracks[i].mv_rp;
                    STEREO_LOG(
                        "MV_SELECT_FROM_FB fb=%p original_rp=%p used_rp=%p mv_rp=%p",
                        (void*)pRenderPassBegin->framebuffer,
                        (void*)dev->fb_tracks[i].rp,
                        (void*)dev->fb_tracks[i].rp_used_at_create,
                        (void*)dev->fb_tracks[i].mv_rp);
                }
                else
                {
                    STEREO_LOG(
                        "MV_NOT_SELECTED_FROM_FB fb=%p original_rp=%p used_rp=%p mv_rp=%p has_mv=%u",
                        (void*)pRenderPassBegin->framebuffer,
                        (void*)dev->fb_tracks[i].rp,
                        (void*)dev->fb_tracks[i].rp_used_at_create,
                        (void*)dev->fb_tracks[i].mv_rp,
                        (unsigned)dev->fb_tracks[i].has_mv);
                }
                break;
            }
        }
    }
    STEREO_LOG(
        "MV_AFTER_SCAN sd=%p fb_found=%u fb_has_mv=%u mv_rp=%p",
        sd,
        (unsigned)fb_found,
        (unsigned)fb_has_mv,
        (void*)mv_rp);
    if (!sd)
    {
        for (uint32_t d = 0; d < g_device_count; d++)
        {
            if (g_devices[d].real_device)
            {
                sd = &g_devices[d];
                break;
            }
        }
    }
    if (!sd) return;
    StereoRenderPassInfo *lookup =
        stereo_rp_lookup(sd, pRenderPassBegin->renderPass);
    STEREO_LOG(
        "BEGIN_RP cb=%p rp=%p mv=%u mv_handle=%p",
        (void *)commandBuffer,
        (void *)(mv_rp ? mv_rp : pRenderPassBegin->renderPass),
        lookup ? lookup->has_multiview : 0,
        lookup ? (void*)lookup->mv_handle : NULL);
    /*
    * IMPORTANT:
    * The framebuffer association and the render pass being begun must
    * both participate in MV selection.
    *
    * A tracked MV framebuffer may use its tracked MV render pass when
    * the current original render pass matches the render pass recorded
    * with the framebuffer.
    *
    * If the application begins a tracked MV framebuffer with a different
    * compatible render pass, resolve the MV variant from that requested
    * render pass.
    *
    * A tracked NON-MV framebuffer is authoritative: it must NEVER be
    * promoted to an MV render pass merely because the requested render
    * pass has an MV variant.
    *
    * RP lookup fallback is therefore permitted only for:
    *   1. a tracked framebuffer that is itself MV-capable and whose
    *      requested render pass differs from its originally tracked RP;
    *   2. an entirely untracked framebuffer.
    */
    if (fb_found)
    {
        VkRenderPass tracked_rp = sd->fb_tracks[fb_track_index].rp;
        VkRenderPass tracked_mv_rp = sd->fb_tracks[fb_track_index].mv_rp;
        bool tracked_rp_match =
        tracked_rp &&
        pRenderPassBegin->renderPass &&
        tracked_rp == pRenderPassBegin->renderPass;
        STEREO_LOG(
            "MV_TRACKED_FB_RP_CHECK fb=%p begin_rp=%p tracked_rp=%p tracked_mv=%p "
            "has_mv=%u match=%u",
            (void*)pRenderPassBegin->framebuffer,
            (void*)pRenderPassBegin->renderPass,
            (void*)tracked_rp,
            (void*)tracked_mv_rp,
            (unsigned)fb_has_mv,
            (unsigned)tracked_rp_match);
        STEREO_LOG(
            "MV_DECISION fb=%p tracked=1 tracked_rp=%p tracked_used=%p tracked_mv=%p "
            "tracked_has_mv=%u begin_rp=%p lookup_mv=%p",
            (void*)pRenderPassBegin->framebuffer,
            (void*)tracked_rp,
            (void*)sd->fb_tracks[fb_track_index].rp_used_at_create,
            (void*)tracked_mv_rp,
            (unsigned)fb_has_mv,
            (void*)pRenderPassBegin->renderPass,
            lookup ? (void*)lookup->mv_handle : NULL);
        if (fb_has_mv && tracked_rp_match)
        {
            mv_rp = (lookup &&
                     lookup->has_multiview &&
                     lookup->mv_handle != VK_NULL_HANDLE) ?
                    lookup->mv_handle : tracked_mv_rp;
            STEREO_LOG(
                "MV_USE_TRACKED_FB fb=%p original_rp=%p mv_rp=%p",
                (void*)pRenderPassBegin->framebuffer,
                (void*)pRenderPassBegin->renderPass,
                (void*)mv_rp);
        }
        else if (fb_has_mv)
        {
            STEREO_LOG(
                "MV_TRACKED_FB_RP_MISMATCH fb=%p begin_rp=%p tracked_rp=%p tracked_mv=%p "
                "lookup_mv=%p",
                (void*)pRenderPassBegin->framebuffer,
                (void*)pRenderPassBegin->renderPass,
                (void*)tracked_rp,
                (void*)tracked_mv_rp,
                lookup ? (void*)lookup->mv_handle : NULL);
            if (lookup &&
                lookup->has_multiview &&
                lookup->mv_handle != VK_NULL_HANDLE)
            {
                mv_rp = lookup->mv_handle;
                STEREO_LOG(
                    "MV_USE_RP_LOOKUP_FOR_TRACKED_FB_MISMATCH fb=%p original_rp=%p lookup_mv=%p",
                    (void*)pRenderPassBegin->framebuffer,
                    (void*)pRenderPassBegin->renderPass,
                    (void*)lookup->mv_handle);
            }
            else
            {
                mv_rp = VK_NULL_HANDLE;
                STEREO_LOG(
                    "MV_BLOCKED_TRACKED_FB_RP_MISMATCH fb=%p original_rp=%p tracked_rp=%p",
                    (void*)pRenderPassBegin->framebuffer,
                    (void*)pRenderPassBegin->renderPass,
                    (void*)tracked_rp);
            }
        }
        else
        {
            mv_rp = VK_NULL_HANDLE;
            STEREO_LOG(
                "MV_BLOCKED_TRACKED_NONMV_FB fb=%p original_rp=%p tracked_rp=%p "
                "tracked_mv=%p lookup_mv=%p rp_match=%u",
                (void*)pRenderPassBegin->framebuffer,
                (void*)pRenderPassBegin->renderPass,
                (void*)tracked_rp,
                (void*)tracked_mv_rp,
                lookup ? (void*)lookup->mv_handle : NULL,
                (unsigned)tracked_rp_match);
            STEREO_LOG(
                "MV_BLOCKED_DIAG fb=%p begin_rp=%p tracked_rp=%p "
                "tracked_used=%p lookup=%p lookup_orig=%p lookup_mv=%p "
                "lookup_has_mv=%u",
                (void*)pRenderPassBegin->framebuffer,
                (void*)pRenderPassBegin->renderPass,
                (void*)tracked_rp,
                (void*)sd->fb_tracks[fb_track_index].rp_used_at_create,
                (void*)lookup,
                lookup ? (void*)lookup->handle : NULL,
                lookup ? (void*)lookup->mv_handle : NULL,
                lookup ? (unsigned)lookup->has_multiview : 0);
        }
    }
    else if (lookup &&
        lookup->has_multiview &&
        lookup->mv_handle != VK_NULL_HANDLE)
    {
        mv_rp = lookup->mv_handle;
        STEREO_LOG(
            "MV_RP_FALLBACK_FROM_RP cb=%p original=%p mv=%p",
            (void *)commandBuffer,
            (void *)pRenderPassBegin->renderPass,
            (void *)mv_rp);
    }
    /* CRITICAL DIAGNOSTIC: MV expected but not resolved */
    if (mv_rp == VK_NULL_HANDLE)
    {
        STEREO_LOG(
            "MV RP NOT SELECTED fb=%p rp=%p fb_found=%u fb_has_mv=%u",
            (void*)pRenderPassBegin->framebuffer,
            (void*)pRenderPassBegin->renderPass,
            (unsigned)fb_found,
            (unsigned)fb_has_mv);
    }
    STEREO_LOG(
        "RP_BEGIN fb=%p mv_rp=%p active=%d",
        (void*)pRenderPassBegin->framebuffer,
        (void*)mv_rp,
        mv_rp != VK_NULL_HANDLE);
    if (mv_rp)
    {
        VkRenderPassBeginInfo modified = *pRenderPassBegin;
        modified.renderPass = mv_rp;
        STEREO_LOG(
            "BEGIN_PASS_DRIVER original=%p mv=%p framebuffer=%p",
            (void*)pRenderPassBegin->renderPass,
            (void*)modified.renderPass,
            (void*)modified.framebuffer);
        STEREO_LOG(
            "DXVK_RP_CORRELATE original=%p driver=%p framebuffer=%p lookup=%p lookup_orig=%p lookup_mv=%p has_mv=%u",
            (void*)pRenderPassBegin->renderPass,
            (void*)modified.renderPass,
            (void*)modified.framebuffer,
            (void*)lookup,
            lookup ? (void*)lookup->handle : NULL,
            lookup ? (void*)lookup->mv_handle : NULL,
            lookup ? lookup->has_multiview : 0);
        STEREO_LOG(
            "RP_BEGIN_DRIVER rp=%p fb=%p",
            (void*)modified.renderPass,
            (void*)modified.framebuffer);
        STEREO_LOG(
            "[RP BEGIN MV] fb=%p rp=%p mv_rp=%p",
            (void*)pRenderPassBegin->framebuffer,
            (void*)pRenderPassBegin->renderPass,
            (void*)mv_rp);
        STEREO_LOG(
            "RP_BEGIN_CORRELATE cb=%p original_rp=%p driver_rp=%p fb=%p lookup=%p "
            "lookup_orig=%p lookup_mv=%p lookup_has_mv=%u",
            (void*)commandBuffer,
            (void*)pRenderPassBegin->renderPass,
            (void*)modified.renderPass,
            (void*)modified.framebuffer,
            (void*)lookup,
            lookup ? (void*)lookup->handle : NULL,
            lookup ? (void*)lookup->mv_handle : NULL,
            lookup ? lookup->has_multiview : 0);
        for (uint32_t i = 0; i < sd->fb_track_count; i++)
        {
            if (sd->fb_tracks[i].fb == modified.framebuffer)
            {
                STEREO_LOG(
                    "RP_BEGIN_FB_TRACK cb=%p fb=%p fb_rp=%p fb_used=%p fb_mv=%p "
                    "has_mv=%u begin_orig=%p begin_driver=%p",
                    (void*)commandBuffer,
                    (void*)modified.framebuffer,
                    (void*)sd->fb_tracks[i].rp,
                    (void*)sd->fb_tracks[i].rp_used_at_create,
                    (void*)sd->fb_tracks[i].mv_rp,
                    (unsigned)sd->fb_tracks[i].has_mv,
                    (void*)pRenderPassBegin->renderPass,
                    (void*)modified.renderPass);
                break;
            }
        }
        STEREO_LOG(
            "CB_DISPATCH cb=%p sd=%p real_dev=%p",
            (void*)commandBuffer,
            (void*)sd,
            (void*)sd->real_device);
        bool cb_found = false;
        for (uint32_t i = 0; i < sd->cb_track_count; i++)
        {
            if (sd->cb_track[i].cb == commandBuffer)
            {
                sd->cb_track[i].render_pass = modified.renderPass;
                sd->cb_track[i].framebuffer = modified.framebuffer;
                cb_found = true;
                STEREO_LOG(
                    "CB_TRACK_UPDATE cb=%p rp=%p fb=%p",
                    (void*)commandBuffer,
                    (void*)modified.renderPass,
                    (void*)modified.framebuffer);
                break;
            }
        }
        if (!cb_found && sd->cb_track_count < MAX_CB_TRACK)
        {
            uint32_t idx = sd->cb_track_count++;
            sd->cb_track[idx].cb = commandBuffer;
            sd->cb_track[idx].render_pass = modified.renderPass;
            sd->cb_track[idx].framebuffer = modified.framebuffer;
            STEREO_LOG(
                "CB_TRACK_CREATE cb=%p idx=%u rp=%p fb=%p",
                (void*)commandBuffer,
                idx,
                (void*)modified.renderPass,
                (void*)modified.framebuffer);
        }
        else if (!cb_found)
        {
            STEREO_LOG(
                "CB_TRACK_OVERFLOW cb=%p count=%u max=%u",
                (void*)commandBuffer,
                sd->cb_track_count,
                MAX_CB_TRACK);
        }
        sd->real.CmdBeginRenderPass(commandBuffer, &modified, contents);
    } else {
        STEREO_LOG(
            "RP_BEGIN_DRIVER rp=%p fb=%p",
            (void*)pRenderPassBegin->renderPass,
            (void*)pRenderPassBegin->framebuffer);
        STEREO_LOG(
            "BEGIN_PASS_DRIVER original=%p framebuffer=%p",
            (void*)pRenderPassBegin->renderPass,
            (void*)pRenderPassBegin->framebuffer);
        STEREO_LOG(
            "CB_DISPATCH cb=%p sd=%p real_dev=%p",
            (void*)commandBuffer,
            (void*)sd,
            (void*)sd->real_device);
        for (uint32_t i = 0; i < sd->cb_track_count; i++)
        {
            if (sd->cb_track[i].cb == commandBuffer)
            {
                sd->cb_track[i].render_pass = pRenderPassBegin->renderPass;
                sd->cb_track[i].framebuffer = pRenderPassBegin->framebuffer;
                break;
            }
        }
        STEREO_LOG(
            "BEGIN_PASS_DRIVER original=%p framebuffer=%p",
            (void*)pRenderPassBegin->renderPass,
            (void*)pRenderPassBegin->framebuffer);
        STEREO_LOG(
            "[RP BEGIN MONO] fb=%p rp=%p",
            (void*)pRenderPassBegin->framebuffer,
            (void*)pRenderPassBegin->renderPass);
        sd->real.CmdBeginRenderPass(commandBuffer, pRenderPassBegin, contents);
    }
}

/* -- vkCmdBeginRenderPass2 / vkCmdBeginRenderPass2KHR ---------------------
 *
 * VKD3D-Proton begins every render pass through vkCmdBeginRenderPass2(KHR),
 * never vkCmdBeginRenderPass.  Without this intercept the app's ORIGINAL
 * (non-multiview) render pass is begun on a framebuffer that
 * stereo_CreateFramebuffer built against the MULTIVIEW render pass, and the
 * pipelines were compiled for the multiview pass too.  Result: incompatible
 * render pass / framebuffer / pipeline, gl_ViewIndex always 0, layer 1 never
 * written.
 *
 * Same substitution rules as stereo_CmdBeginRenderPass:
 *   - tracked MV framebuffer  -> its mv_rp (or the begin rp's mv_handle if
 *                                the app begins it with a different rp)
 *   - tracked non-MV fb       -> never promoted
 *   - untracked fb            -> mv_handle of the begin rp, if any
 * pNext chain (imageless attachments etc.) and VkSubpassBeginInfo are kept.
 */
VKAPI_ATTR void VKAPI_CALL
stereo_CmdBeginRenderPass2(
    VkCommandBuffer              commandBuffer,
    const VkRenderPassBeginInfo *pRenderPassBegin,
    const VkSubpassBeginInfo    *pSubpassBeginInfo)
{
    STEREO_LOG("CALLED stereo_CmdBeginRenderPass2");
    extern StereoDevice g_devices[];
    extern uint32_t     g_device_count;
    StereoDevice *sd       = NULL;
    VkRenderPass  mv_rp    = VK_NULL_HANDLE;
    bool          fb_found = false;

    for (uint32_t d = 0; d < g_device_count && !sd; d++)
    {
        StereoDevice *dev = &g_devices[d];
        for (uint32_t i = 0; i < dev->fb_track_count; i++)
        {
            const StereoFramebufferTrack *t = &dev->fb_tracks[i];
            if (t->fb != pRenderPassBegin->framebuffer)
                continue;
            sd       = dev;
            fb_found = true;
            if (t->has_mv && t->mv_rp != VK_NULL_HANDLE)
            {
                /* Prefer the begin rp's own live MV pass: the pass the fb was
                 * created with may since have been destroyed by the app
                 * (stereo_DestroyRenderPass destroys the pair).  Compatible
                 * passes are interchangeable. */
                StereoRenderPassInfo *lk =
                    stereo_rp_lookup(dev, pRenderPassBegin->renderPass);
                if (lk && lk->has_multiview &&
                    lk->mv_handle != VK_NULL_HANDLE)
                    mv_rp = lk->mv_handle;
                else if (t->rp == pRenderPassBegin->renderPass ||
                         t->mv_rp == pRenderPassBegin->renderPass)
                    mv_rp = t->mv_rp;
            }
            break;
        }
    }
    if (!sd)
    {
        for (uint32_t d = 0; d < g_device_count; d++)
        {
            if (g_devices[d].real_device)
            {
                sd = &g_devices[d];
                break;
            }
        }
    }
    if (!sd)
        return;
    if (!fb_found)
    {
        StereoRenderPassInfo *lk =
            stereo_rp_lookup(sd, pRenderPassBegin->renderPass);
        if (lk && lk->has_multiview && lk->mv_handle != VK_NULL_HANDLE)
            mv_rp = lk->mv_handle;
    }

    VkRenderPassBeginInfo modified = *pRenderPassBegin;
    if (mv_rp)
        modified.renderPass = mv_rp;

    STEREO_LOG(
        "RP2_BEGIN cb=%p fb=%p orig_rp=%p used_rp=%p fb_found=%u mv=%u",
        (void *)commandBuffer,
        (void *)pRenderPassBegin->framebuffer,
        (void *)pRenderPassBegin->renderPass,
        (void *)modified.renderPass,
        (unsigned)fb_found,
        (unsigned)(mv_rp != VK_NULL_HANDLE));

    {
        bool cb_found = false;
        for (uint32_t i = 0; i < sd->cb_track_count; i++)
        {
            if (sd->cb_track[i].cb == commandBuffer)
            {
                sd->cb_track[i].render_pass = modified.renderPass;
                sd->cb_track[i].framebuffer = modified.framebuffer;
                cb_found = true;
                break;
            }
        }
        if (!cb_found && sd->cb_track_count < MAX_CB_TRACK)
        {
            uint32_t idx = sd->cb_track_count++;
            memset(&sd->cb_track[idx], 0, sizeof(sd->cb_track[idx]));
            sd->cb_track[idx].cb          = commandBuffer;
            sd->cb_track[idx].render_pass = modified.renderPass;
            sd->cb_track[idx].framebuffer = modified.framebuffer;
        }
    }

    if (sd->real.CmdBeginRenderPass2)
    {
        sd->real.CmdBeginRenderPass2(commandBuffer, &modified, pSubpassBeginInfo);
    }
    else if (sd->real.CmdBeginRenderPass)
    {
        sd->real.CmdBeginRenderPass(
            commandBuffer,
            &modified,
            pSubpassBeginInfo ? pSubpassBeginInfo->contents
                              : VK_SUBPASS_CONTENTS_INLINE);
    }
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdEndRenderPass(VkCommandBuffer commandBuffer)
{
    StereoDevice *sd = find_any_device();
    if (!sd) return;
    for (uint32_t i = 0; i < sd->cb_track_count; i++)
    {
        if (sd->cb_track[i].cb == commandBuffer)
        {
            STEREO_LOG("CB_END_RENDER_PASS cb=%p old_rp=%p old_fb=%p",(void*)commandBuffer,(void*)sd->cb_track[i].render_pass,(void*)sd->cb_track[i].framebuffer);
            sd->cb_track[i].render_pass = VK_NULL_HANDLE;
            sd->cb_track[i].framebuffer = VK_NULL_HANDLE;
            break;
        }
    }
    sd->real.CmdEndRenderPass(commandBuffer);
}

/* -- copy/blit into stereo swapchain images ----------------------------------
 *
 * VKD3D-Proton >= 3.0.1 presents with vkCmdCopyImage/vkCmdBlitImage from its
 * back buffer straight into the swapchain image (no blit render pass any more).
 * Those commands only touch layer 0, so the right eye (layer 1) stayed black.
 * For every region that writes layer 0 of a stereo swapchain image, add the same
 * region for layer 1 (source layer 1 too when the source is an upgraded
 * 2-layer image, otherwise the mono source is duplicated). */
static bool stereo_img_in(const VkImage *arr, uint32_t n, VkImage img)
{
    for (uint32_t i = 0; i < n; i++)
        if (arr[i] == img)
            return true;
    return false;
}

static bool stereo_is_swapchain_image(StereoDevice *sd, VkImage img)
{
    for (uint32_t s = 0; s < sd->swapchain_count; s++)
    {
        StereoSwapchain *sc = &sd->swapchains[s];
        if (!sc->stereo_active || !sc->stereo_images)
            continue;
        for (uint32_t i = 0; i < sc->image_count; i++)
            if (sc->stereo_images[i] == img)
                return true;
    }
    return false;
}

static bool stereo_is_layered_image(StereoDevice *sd, VkImage img)
{
    return stereo_is_swapchain_image(sd, img) ||
           stereo_img_in(sd->intercepted_color, sd->intercepted_color_count, img) ||
           stereo_img_in(sd->upgraded_images, sd->upgraded_image_count, img);
}

static void stereo_copy_barrier(StereoDevice *sd, VkCommandBuffer cb, bool before)
{
    VkMemoryBarrier mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = before ? VK_ACCESS_MEMORY_WRITE_BIT : VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = before ? (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT)
                                : (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT),
    };
    sd->real.CmdPipelineBarrier(
        cb,
        before ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT,
        before ? VK_PIPELINE_STAGE_TRANSFER_BIT     : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        0, 1, &mb, 0, NULL, 0, NULL);
}

static bool stereo_dup_layer1(bool layered,
    const VkImageSubresourceLayers *src, const VkImageSubresourceLayers *dst)
{
    return dst->baseArrayLayer == 0 && dst->layerCount == 1 &&
           src->layerCount == 1 && (!layered || src->baseArrayLayer == 0);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdCopyImage(
    VkCommandBuffer commandBuffer,
    VkImage srcImage, VkImageLayout srcImageLayout,
    VkImage dstImage, VkImageLayout dstImageLayout,
    uint32_t regionCount, const VkImageCopy *pRegions)
{
    STEREO_LOG("CALLED stereo_CmdCopyImage");
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdCopyImage)
        return;
    VkImageCopy *r = NULL;
    uint32_t n = 0;
    if (sd->stereo.enabled && regionCount && pRegions &&
        stereo_is_swapchain_image(sd, dstImage) &&
        (r = malloc((size_t)regionCount * 2 * sizeof(*r))) != NULL)
    {
        bool layered = stereo_is_layered_image(sd, srcImage);
        for (uint32_t i = 0; i < regionCount; i++)
        {
            r[n++] = pRegions[i];
            if (stereo_dup_layer1(layered, &pRegions[i].srcSubresource, &pRegions[i].dstSubresource))
            {
                VkImageCopy e = pRegions[i];
                e.dstSubresource.baseArrayLayer = 1;
                if (layered)
                    e.srcSubresource.baseArrayLayer = 1;
                r[n++] = e;
            }
        }
        STEREO_LOG("COPY_STEREO src=%p dst=%p layered=%u regions=%u->%u",
                   (void *)(uintptr_t)srcImage, (void *)(uintptr_t)dstImage,
                   (unsigned)layered, regionCount, n);
        stereo_copy_barrier(sd, commandBuffer, true);
        sd->real.CmdCopyImage(commandBuffer, srcImage, srcImageLayout,
                              dstImage, dstImageLayout, n, r);
        stereo_copy_barrier(sd, commandBuffer, false);
        free(r);
        return;
    }
    sd->real.CmdCopyImage(commandBuffer, srcImage, srcImageLayout,
                          dstImage, dstImageLayout, regionCount, pRegions);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdBlitImage(
    VkCommandBuffer commandBuffer,
    VkImage srcImage, VkImageLayout srcImageLayout,
    VkImage dstImage, VkImageLayout dstImageLayout,
    uint32_t regionCount, const VkImageBlit *pRegions, VkFilter filter)
{
    STEREO_LOG("CALLED stereo_CmdBlitImage");
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdBlitImage)
        return;
    VkImageBlit *r = NULL;
    uint32_t n = 0;
    if (sd->stereo.enabled && regionCount && pRegions &&
        stereo_is_swapchain_image(sd, dstImage) &&
        (r = malloc((size_t)regionCount * 2 * sizeof(*r))) != NULL)
    {
        bool layered = stereo_is_layered_image(sd, srcImage);
        for (uint32_t i = 0; i < regionCount; i++)
        {
            r[n++] = pRegions[i];
            if (stereo_dup_layer1(layered, &pRegions[i].srcSubresource, &pRegions[i].dstSubresource))
            {
                VkImageBlit e = pRegions[i];
                e.dstSubresource.baseArrayLayer = 1;
                if (layered)
                    e.srcSubresource.baseArrayLayer = 1;
                r[n++] = e;
            }
        }
        STEREO_LOG("BLIT_STEREO src=%p dst=%p layered=%u regions=%u->%u",
                   (void *)(uintptr_t)srcImage, (void *)(uintptr_t)dstImage,
                   (unsigned)layered, regionCount, n);
        stereo_copy_barrier(sd, commandBuffer, true);
        sd->real.CmdBlitImage(commandBuffer, srcImage, srcImageLayout,
                              dstImage, dstImageLayout, n, r, filter);
        stereo_copy_barrier(sd, commandBuffer, false);
        free(r);
        return;
    }
    sd->real.CmdBlitImage(commandBuffer, srcImage, srcImageLayout,
                          dstImage, dstImageLayout, regionCount, pRegions, filter);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdCopyImage2(VkCommandBuffer commandBuffer, const VkCopyImageInfo2 *pInfo)
{
    STEREO_LOG("CALLED stereo_CmdCopyImage2");
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdCopyImage2 || !pInfo)
        return;
    VkImageCopy2 *r = NULL;
    uint32_t n = 0;
    if (sd->stereo.enabled && pInfo->regionCount && pInfo->pRegions &&
        stereo_is_swapchain_image(sd, pInfo->dstImage) &&
        (r = malloc((size_t)pInfo->regionCount * 2 * sizeof(*r))) != NULL)
    {
        bool layered = stereo_is_layered_image(sd, pInfo->srcImage);
        for (uint32_t i = 0; i < pInfo->regionCount; i++)
        {
            r[n++] = pInfo->pRegions[i];
            if (stereo_dup_layer1(layered, &pInfo->pRegions[i].srcSubresource, &pInfo->pRegions[i].dstSubresource))
            {
                VkImageCopy2 e = pInfo->pRegions[i];
                e.dstSubresource.baseArrayLayer = 1;
                if (layered)
                    e.srcSubresource.baseArrayLayer = 1;
                r[n++] = e;
            }
        }
        STEREO_LOG("COPY2_STEREO src=%p dst=%p layered=%u regions=%u->%u",
                   (void *)(uintptr_t)pInfo->srcImage, (void *)(uintptr_t)pInfo->dstImage,
                   (unsigned)layered, pInfo->regionCount, n);
        VkCopyImageInfo2 mod = *pInfo;
        mod.regionCount = n;
        mod.pRegions    = r;
        stereo_copy_barrier(sd, commandBuffer, true);
        sd->real.CmdCopyImage2(commandBuffer, &mod);
        stereo_copy_barrier(sd, commandBuffer, false);
        free(r);
        return;
    }
    sd->real.CmdCopyImage2(commandBuffer, pInfo);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdBlitImage2(VkCommandBuffer commandBuffer, const VkBlitImageInfo2 *pInfo)
{
    STEREO_LOG("CALLED stereo_CmdBlitImage2");
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdBlitImage2 || !pInfo)
        return;
    VkImageBlit2 *r = NULL;
    uint32_t n = 0;
    if (sd->stereo.enabled && pInfo->regionCount && pInfo->pRegions &&
        stereo_is_swapchain_image(sd, pInfo->dstImage) &&
        (r = malloc((size_t)pInfo->regionCount * 2 * sizeof(*r))) != NULL)
    {
        bool layered = stereo_is_layered_image(sd, pInfo->srcImage);
        for (uint32_t i = 0; i < pInfo->regionCount; i++)
        {
            r[n++] = pInfo->pRegions[i];
            if (stereo_dup_layer1(layered, &pInfo->pRegions[i].srcSubresource, &pInfo->pRegions[i].dstSubresource))
            {
                VkImageBlit2 e = pInfo->pRegions[i];
                e.dstSubresource.baseArrayLayer = 1;
                if (layered)
                    e.srcSubresource.baseArrayLayer = 1;
                r[n++] = e;
            }
        }
        STEREO_LOG("BLIT2_STEREO src=%p dst=%p layered=%u regions=%u->%u",
                   (void *)(uintptr_t)pInfo->srcImage, (void *)(uintptr_t)pInfo->dstImage,
                   (unsigned)layered, pInfo->regionCount, n);
        VkBlitImageInfo2 mod = *pInfo;
        mod.regionCount = n;
        mod.pRegions    = r;
        stereo_copy_barrier(sd, commandBuffer, true);
        sd->real.CmdBlitImage2(commandBuffer, &mod);
        stereo_copy_barrier(sd, commandBuffer, false);
        free(r);
        return;
    }
    sd->real.CmdBlitImage2(commandBuffer, pInfo);
}

/* -- Dynamic rendering multiview eligibility ------------------------------- */

static bool
dr_view_upgraded(
    const StereoDevice *sd,
    VkImageView view)
{
    for (uint32_t i = sd->upgraded_view_count; i > 0; i--)
    {
        if (sd->upgraded_views[i - 1] == view)
            return true;
    }
    return false;
}

static bool
dr_attachment_stereo_ok(
    const StereoDevice *sd,
    const VkRenderingAttachmentInfo *a,
    uint32_t *attachment_count)
{
    if (!a || a->imageView == VK_NULL_HANDLE)
        return true;
    (*attachment_count)++;
    if (!dr_view_upgraded(sd, a->imageView))
        return false;
    if (a->resolveMode != VK_RESOLVE_MODE_NONE &&
        a->resolveImageView != VK_NULL_HANDLE &&
        !dr_view_upgraded(sd, a->resolveImageView))
        return false;
    return true;
}

static bool
dr_stereo_eligible(
    const StereoDevice *sd,
    const VkRenderingInfo *ri)
{
    uint32_t n = 0;
    if (ri->layerCount > 1)
        return false;
    for (uint32_t i = 0; i < ri->colorAttachmentCount && ri->pColorAttachments; i++)
    {
        if (!dr_attachment_stereo_ok(sd, &ri->pColorAttachments[i], &n))
            return false;
    }
    if (!dr_attachment_stereo_ok(sd, ri->pDepthAttachment, &n))
        return false;
    if (!dr_attachment_stereo_ok(sd, ri->pStencilAttachment, &n))
        return false;
    return n > 0;
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdBeginRendering(
    VkCommandBuffer commandBuffer,
    const VkRenderingInfo *pRenderingInfo)
{
    STEREO_LOG("CALLED stereo_CmdBeginRendering cb=%p info=%p",
        (void*)commandBuffer,
        (void*)pRenderingInfo);
    //STEREO_LOG("BEGIN_RENDERING STEP=1");
    extern StereoDevice g_devices[];
    extern uint32_t g_device_count;
    //STEREO_LOG("BEGIN_RENDERING STEP=2 device_count=%u", g_device_count);
    StereoDevice *sd = NULL;
    for (uint32_t i = 0; i < g_device_count; i++)
    {
        //STEREO_LOG("BEGIN_RENDERING STEP=3 i=%u real_device=%p",
        //    i,
        //    (void*)g_devices[i].real_device);
        if (g_devices[i].real_device)
        {
            sd = &g_devices[i];
            break;
        }
    }
    //STEREO_LOG("BEGIN_RENDERING STEP=4 sd=%p", (void*)sd);
    if (!sd)
    {
        STEREO_LOG("BEGIN_RENDERING RETURN reason=no_device");
        return;
    }
    //STEREO_LOG("BEGIN_RENDERING STEP=5 real_CmdBeginRendering=%p",
    //    (void*)sd->real.CmdBeginRendering);
    if (!sd->real.CmdBeginRendering)
    {
        STEREO_LOG("BEGIN_RENDERING RETURN reason=no_real_function");
        return;
    }
    //STEREO_LOG("BEGIN_RENDERING STEP=6 viewMask=%u layerCount=%u colorCount=%u depthView=%p",
    //    pRenderingInfo->viewMask,
    //    pRenderingInfo->layerCount,
    //    pRenderingInfo->colorAttachmentCount,
    //    pRenderingInfo->pDepthAttachment ?
    //    (void *)(uintptr_t)pRenderingInfo->pDepthAttachment->imageView : NULL);
    //if (pRenderingInfo->colorAttachmentCount &&
    //    pRenderingInfo->pColorAttachments)
    //{
    //    for (uint32_t ci = 0; ci < pRenderingInfo->colorAttachmentCount; ci++)
    //    {
    //        STEREO_LOG(
    //            "BEGIN_RENDERING_COLOR ci=%u view=%p layout=%u loadOp=%u storeOp=%u",
    //            ci,
    //            (void *)(uintptr_t)pRenderingInfo->pColorAttachments[ci].imageView,
    //            pRenderingInfo->pColorAttachments[ci].imageLayout,
    //            pRenderingInfo->pColorAttachments[ci].loadOp,
    //            pRenderingInfo->pColorAttachments[ci].storeOp);
    //    }
    //}
    //if (pRenderingInfo->pDepthAttachment)
    //{
    //    STEREO_LOG(
    //        "BEGIN_RENDERING_DEPTH view=%p layout=%u loadOp=%u storeOp=%u",
    //        (void *)(uintptr_t)pRenderingInfo->pDepthAttachment->imageView,
    //        pRenderingInfo->pDepthAttachment->imageLayout,
    //        pRenderingInfo->pDepthAttachment->loadOp,
    //        pRenderingInfo->pDepthAttachment->storeOp);
    //}
    VkRenderingInfo modified = *pRenderingInfo;
    if (sd->stereo.multiview &&
        sd->stereo.enabled &&        
        !sd->stereo.shader_objects_mono &&
        modified.viewMask == 0 &&
        dr_stereo_eligible(sd, pRenderingInfo))
    {
        modified.viewMask = 0x3;
        //STEREO_LOG(
        //    "BEGIN_RENDERING_UPGRADE viewMask 0x0->0x3 layerCount=%u colors=%u",
        //    modified.layerCount,
        //    modified.colorAttachmentCount);
    }
    //STEREO_LOG(
    //    "BEGIN_RENDERING viewMask=0x%x layerCount=%u colors=%u flags=0x%x",
    //    modified.viewMask,
    //    modified.layerCount,
    //    modified.colorAttachmentCount,
    //    modified.flags);
    //STEREO_LOG(
    //    "BEGIN_RENDERING FORWARD real=%p viewMask=0x%x layers=%u",
    //    sd->real.CmdBeginRendering,
    //    modified.viewMask,
    //    modified.layerCount);
    sd->real.CmdBeginRendering(
        commandBuffer,
        &modified);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdEndRendering(
    VkCommandBuffer commandBuffer)
{
    STEREO_LOG("CALLED stereo_CmdEndRendering");
    extern StereoDevice g_devices[];
    extern uint32_t g_device_count;
    
    StereoDevice *sd = NULL;
    
    for (uint32_t i = 0; i < g_device_count; i++)
    {
        if (g_devices[i].real_device)
        {
            sd = &g_devices[i];
            break;
        }
    }
    //STEREO_LOG(
    //    "END_RENDERING LOOKUP sd=%p real=%p",
    //    (void*)sd,
    //    sd ? (void*)sd->real.CmdEndRendering : NULL);
    if (!sd || !sd->real.CmdEndRendering)
        return;
    //STEREO_LOG("END_RENDERING");
    //STEREO_LOG(
    //    "END_RENDERING FORWARD real=%p",
    //    sd->real.CmdEndRendering);
    sd->real.CmdEndRendering(commandBuffer);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdBindPipeline(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipeline pipeline)
{
    STEREO_LOG("CALLED stereo_CmdBindPipeline");
    extern StereoDevice g_devices[];
    extern uint32_t g_device_count;

    StereoDevice *sd = NULL;

    VkRenderPass active_rp = VK_NULL_HANDLE;
    VkFramebuffer active_fb = VK_NULL_HANDLE;

    for (uint32_t i = 0; i < g_device_count; i++)
    {
        if (g_devices[i].real_device)
        {
            sd = &g_devices[i];
            break;
        }
    }
    if (!sd)
    return;

    for (uint32_t i = 0; i < sd->cb_track_count; i++)
    {
        if (sd->cb_track[i].cb == commandBuffer)
        {
            active_rp = sd->cb_track[i].render_pass;
            active_fb = sd->cb_track[i].framebuffer;
            break;
        }
    }
    StereoPipelineInfo *info =
        find_pipeline_info(sd, pipeline);
    remember_bound_pipeline(
        sd,
        commandBuffer,
        pipeline);
    //STEREO_LOG(
    //    "PIPE_BIND pipe=%p current_rp=%p pipeline_mv_rp=%p pipeline_orig_rp=%p",
    //    (void *)pipeline,
    //    (void *)active_rp,
    //    info ? (void *)info->mv_renderpass : NULL,
    //    info ? (void *)info->original_renderpass : NULL);
    //if (info)
    //{
    //    STEREO_LOG(
    //        "PIPE_BIND pipe=%p fb=%p rp=%p mv_rp=%p "
    //        "orig_rp=%p patched_vs=%u patched_fs=%u "
    //        "quad=%u bindings=%u",
    //        (void*)pipeline,
    //        (void*)active_fb,
    //        (void*)active_rp,
    //        (void*)info->mv_renderpass,
    //        (void*)info->original_renderpass,
    //        info->patched_vs,
    //        info->patched_fs,
    //        info->is_quad,
    //        info->vertex_binding_count);
    //}
    //else
    //{
    //    STEREO_LOG(
    //        "PIPE_BIND pipe=%p UNKNOWN fb=%p rp=%p",
    //        (void*)pipeline,
    //        (void*)active_fb,
    //        (void*)active_rp);
    //}
    sd->real.CmdBindPipeline(
        commandBuffer,
        pipelineBindPoint,
        pipeline);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdTraceRaysKHR(
    VkCommandBuffer commandBuffer,
    const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
    const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
    const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
    const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
    uint32_t width,
    uint32_t height,
    uint32_t depth)
{
    STEREO_LOG(
        "RT_TRACE_BEGIN cb=%p width=%u height=%u depth=%u",
        (void*)commandBuffer,
        width,
        height,
        depth);
    extern StereoDevice g_devices[];
    extern uint32_t g_device_count;
    StereoDevice *sd = NULL;
    for (uint32_t i = 0; i < g_device_count; i++)
    {
        if (g_devices[i].real_device)
        {
            sd = &g_devices[i];
            break;
        }
    }
    if (!sd || !sd->real.CmdTraceRaysKHR)
    {
        STEREO_ERR(
            "RT_TRACE missing dispatch sd=%p real=%p",
            (void*)sd,
            sd ? (void*)sd->real.CmdTraceRaysKHR : NULL);
        return;
    }
    if (pRaygenShaderBindingTable)
    {
        STEREO_LOG(
            "RT_SBT raygen addr=0x%llx size=%llu stride=%llu",
            (unsigned long long)pRaygenShaderBindingTable->deviceAddress,
            (unsigned long long)pRaygenShaderBindingTable->size,
            (unsigned long long)pRaygenShaderBindingTable->stride);
    }
    if (pMissShaderBindingTable)
    {
        STEREO_LOG(
            "RT_SBT miss addr=0x%llx size=%llu stride=%llu",
            (unsigned long long)pMissShaderBindingTable->deviceAddress,
            (unsigned long long)pMissShaderBindingTable->size,
            (unsigned long long)pMissShaderBindingTable->stride);
    }
    if (pHitShaderBindingTable)
    {
        STEREO_LOG(
            "RT_SBT hit addr=0x%llx size=%llu stride=%llu",
            (unsigned long long)pHitShaderBindingTable->deviceAddress,
            (unsigned long long)pHitShaderBindingTable->size,
            (unsigned long long)pHitShaderBindingTable->stride);
    }
    if (pCallableShaderBindingTable)
    {
        STEREO_LOG(
            "RT_SBT callable addr=0x%llx size=%llu stride=%llu",
            (unsigned long long)pCallableShaderBindingTable->deviceAddress,
            (unsigned long long)pCallableShaderBindingTable->size,
            (unsigned long long)pCallableShaderBindingTable->stride);
    }
    uint32_t rt_depth = depth;
    if (sd->stereo.enabled && depth == 1)
        rt_depth = 2;
    STEREO_LOG(
        "RT_TRACE_STEREO width=%u height=%u depth_in=%u depth_out=%u enabled=%u launch_layers=%u",
        width,
        height,
        depth,
        rt_depth,
        sd->stereo.enabled ? 1u : 0u,
        rt_depth);
    STEREO_LOG(
        "RT_TRACE_FORWARD real=%p width=%u height=%u depth=%u",
        (void*)sd->real.CmdTraceRaysKHR,
        width,
        height,
        rt_depth);
    sd->real.CmdTraceRaysKHR(
        commandBuffer,
        pRaygenShaderBindingTable,
        pMissShaderBindingTable,
        pHitShaderBindingTable,
        pCallableShaderBindingTable,
        width,
        height,
        rt_depth);
    if (!sd->stereo.enabled || rt_depth < 2)
    {
        STEREO_LOG("RT_TRACE_COPY_SKIP stereo=%u depth=%u", sd->stereo.enabled ? 1u : 0u, rt_depth);
        STEREO_LOG("RT_TRACE_END");
        return;
    }
    VkImage rt_image = VK_NULL_HANDLE;
    if (sd->intercepted_storage_count > 0)
        rt_image = sd->intercepted_storage[sd->intercepted_storage_count - 1];
    if (rt_image == VK_NULL_HANDLE)
    {
        STEREO_LOG("RT_TRACE_COPY_SKIP reason=no_storage_image");
        STEREO_LOG("RT_TRACE_END");
        return;
    }
    StereoSwapchain *sc = NULL;
    for (uint32_t si = 0; si < sd->swapchain_count; si++)
    {
        if (sd->swapchains[si].stereo_active &&
            sd->swapchains[si].stereo_images &&
            sd->swapchains[si].image_count > 0)
        {
            sc = &sd->swapchains[si];
            break;
        }
    }
    if (!sc)
    {
        STEREO_LOG("RT_TRACE_COPY_SKIP reason=no_stereo_swapchain");
        STEREO_LOG("RT_TRACE_END");
        return;
    }
    VkImage dst_image = sc->stereo_images[sc->cur_idx % sc->image_count];
    STEREO_LOG(
        "RT_TRACE_COPY_BEGIN src=%p dst=%p width=%u height=%u layers=%u",
        (void *)(uintptr_t)rt_image,
        (void *)(uintptr_t)dst_image,
        width,
        height,
        rt_depth);
    VkImageMemoryBarrier src_barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = rt_image,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 2
        }
    };
    sd->real.CmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        0,
        NULL,
        0,
        NULL,
        1,
        &src_barrier);
    VkImageMemoryBarrier dst_barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = dst_image,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 2
        }
    };
    sd->real.CmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        0,
        NULL,
        0,
        NULL,
        1,
        &dst_barrier);
    VkImageCopy copy = {
        .srcSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 2
        },
        .srcOffset = { 0, 0, 0 },
        .dstSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 2
        },
        .dstOffset = { 0, 0, 0 },
        .extent = { width, height, 1 }
    };
    sd->real.CmdCopyImage(
        commandBuffer,
        rt_image,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        dst_image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1,
        &copy);
    VkImageMemoryBarrier src_restore = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = rt_image,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 2
        }
    };
    sd->real.CmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
        0,
        0,
        NULL,
        0,
        NULL,
        1,
        &src_restore);
    VkImageMemoryBarrier dst_restore = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = dst_image,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 2
        }
    };
    sd->real.CmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        0,
        0,
        NULL,
        0,
        NULL,
        1,
        &dst_restore);
    STEREO_LOG(
        "RT_TRACE_COPY_END src=%p dst=%p",
        (void *)(uintptr_t)rt_image,
        (void *)(uintptr_t)dst_image);
    STEREO_LOG("RT_TRACE_END");
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdDrawIndexed(
    VkCommandBuffer commandBuffer,
    uint32_t indexCount,
    uint32_t instanceCount,
    uint32_t firstIndex,
    int32_t vertexOffset,
    uint32_t firstInstance)
{
    STEREO_LOG("CALLED stereo_CmdDrawIndexed");
    STEREO_LOG(
        "DRAW_INDEXED_ARGS cb=%p indexCount=%u instanceCount=%u "
        "firstIndex=%u vertexOffset=%d firstInstance=%u",
        (void*)commandBuffer,
        indexCount,
        instanceCount,
        firstIndex,
        vertexOffset,
        firstInstance);
    StereoDevice *sd = find_any_device();
    if (!sd)
        return;
    VkPipeline pipe =
        lookup_bound_pipeline(sd, commandBuffer);
    VkRenderPass rp =
        lookup_bound_renderpass(sd, commandBuffer);
    VkFramebuffer fb =
        lookup_bound_framebuffer(sd, commandBuffer);
    StereoPipelineInfo *info =
        find_pipeline_info(sd, pipe);
    if (info)
    {
        STEREO_LOG(
            "DRAW_INDEXED pipe=%p rp=%p fb=%p quad=%u patched_vs=%u patched_fs=%u cb=%p "
            "indexCount=%u instanceCount=%u firstIndex=%u vertexOffset=%d firstInstance=%u",
            (void *)pipe,
            (void *)rp,
            (void *)fb,
            info->is_quad,
            info->patched_vs,
            info->patched_fs,
            (void *)commandBuffer,
            indexCount,
            instanceCount,
            firstIndex,
            vertexOffset,
            firstInstance);
    }
    else
    {
        STEREO_LOG(
            "DRAW_INDEXED pipe=%p UNKNOWN cb=%p "
            "indexCount=%u instanceCount=%u firstIndex=%u vertexOffset=%d firstInstance=%u",
            (void *)pipe,
            (void *)commandBuffer,
            indexCount,
            instanceCount,
            firstIndex,
            vertexOffset,
            firstInstance);
    }
    uint32_t rp_view_mask = 0;
    uint32_t rp_has_multiview = 0;
    for (uint32_t i = 0; i < sd->render_pass_count; i++)
    {
        StereoRenderPassInfo *rpi = &sd->render_passes[i];
        if (rpi->handle == rp || rpi->mv_handle == rp)
        {
            rp_view_mask = rpi->view_mask;
            rp_has_multiview = rpi->has_multiview;
            break;
        }
    }
    STEREO_LOG("DRAW_TRACE type=INDEXED cb=%p pipe=%p rp=%p fb=%p known=%u quad=%u vs_hash=%016llx patched_vs=%u patched_fs=%u depth_test=%u depth_write=%u depth_compare=%u blend=%u view_mask=0x%X has_multiview=%u index_count=%u instance_count=%u first_index=%u vertex_offset=%d first_instance=%u",(void*)commandBuffer,(void*)pipe,(void*)rp,(void*)fb,info!=NULL,info?info->is_quad:0,(unsigned long long)(info?info->vs_hash:0),info?info->patched_vs:0,info?info->patched_fs:0,info?info->depth_test_enable:0,info?info->depth_write_enable:0,info?info->depth_compare_op:0,info?info->blend_enable:0,rp_view_mask,rp_has_multiview,indexCount,instanceCount,firstIndex,vertexOffset,firstInstance);
    sd->real.CmdDrawIndexed(
        commandBuffer,
        indexCount,
        instanceCount,
        firstIndex,
        vertexOffset,
        firstInstance);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdDraw(
    VkCommandBuffer commandBuffer,
    uint32_t vertexCount,
    uint32_t instanceCount,
    uint32_t firstVertex,
    uint32_t firstInstance)
{
    STEREO_LOG("CALLED stereo_CmdDraw");
    StereoDevice *sd = find_any_device();
    if (!sd)
        return;
    VkPipeline pipe =
        lookup_bound_pipeline(sd, commandBuffer);
    VkRenderPass rp =
        lookup_bound_renderpass(sd, commandBuffer);
    VkFramebuffer fb =
        lookup_bound_framebuffer(sd, commandBuffer);
    StereoPipelineInfo *info =
        find_pipeline_info(sd, pipe);
    if (info)
    {
        STEREO_LOG(
            "DRAW pipe=%p rp=%p fb=%p quad=%u patched_vs=%u patched_fs=%u "
            "verts=%u inst=%u",
            (void *)pipe,
            (void *)rp,
            (void *)fb,
            info->is_quad,
            info->patched_vs,
            info->patched_fs,
            vertexCount,
            instanceCount);
    }
    else
    {
        STEREO_LOG(
            "DRAW pipe=%p UNKNOWN",
            (void *)pipe);
    }
    STEREO_LOG(
        "DRAW_STEREO cmd=%p",
        (void*)commandBuffer);
    uint32_t rp_view_mask = 0;
    uint32_t rp_has_multiview = 0;
    for (uint32_t i = 0; i < sd->render_pass_count; i++)
    {
        StereoRenderPassInfo *rpi = &sd->render_passes[i];
        if (rpi->handle == rp || rpi->mv_handle == rp)
        {
            rp_view_mask = rpi->view_mask;
            rp_has_multiview = rpi->has_multiview;
            break;
        }
    }
    STEREO_LOG("DRAW_TRACE type=DIRECT cb=%p pipe=%p rp=%p fb=%p known=%u quad=%u vs_hash=%016llx patched_vs=%u patched_fs=%u depth_test=%u depth_write=%u depth_compare=%u blend=%u view_mask=0x%X has_multiview=%u vertex_count=%u instance_count=%u first_vertex=%u first_instance=%u",(void*)commandBuffer,(void*)pipe,(void*)rp,(void*)fb,info!=NULL,info?info->is_quad:0,(unsigned long long)(info?info->vs_hash:0),info?info->patched_vs:0,info?info->patched_fs:0,info?info->depth_test_enable:0,info?info->depth_write_enable:0,info?info->depth_compare_op:0,info?info->blend_enable:0,rp_view_mask,rp_has_multiview,vertexCount,instanceCount,firstVertex,firstInstance);
    sd->real.CmdDraw(
        commandBuffer,
        vertexCount,
        instanceCount,
        firstVertex,
        firstInstance);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdDrawIndirect(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset,
    uint32_t drawCount,
    uint32_t stride)
{
    STEREO_LOG("CALLED stereo_CmdDrawIndirect");
    StereoDevice *sd = find_any_device();
    if (!sd)
        return;
    VkPipeline pipe =
        lookup_bound_pipeline(sd, commandBuffer);
    VkRenderPass rp =
        lookup_bound_renderpass(sd, commandBuffer);
    VkFramebuffer fb =
        lookup_bound_framebuffer(sd, commandBuffer);
    StereoPipelineInfo *info =
        find_pipeline_info(sd, pipe);
    if (info)
    {
        STEREO_LOG(
            "DRAW_INDIRECT pipe=%p rp=%p fb=%p quad=%u patched_vs=%u patched_fs=%u "
            "draws=%u",
            (void *)pipe,
            (void *)rp,
            (void *)fb,
            info->is_quad,
            info->patched_vs,
            info->patched_fs,
            drawCount);
    }
    else
    {
        STEREO_LOG(
            "DRAW_INDIRECT pipe=%p UNKNOWN",
            (void *)pipe);
    }
    uint32_t rp_view_mask = 0;
    uint32_t rp_has_multiview = 0;
    for (uint32_t i = 0; i < sd->render_pass_count; i++)
    {
        StereoRenderPassInfo *rpi = &sd->render_passes[i];
        if (rpi->handle == rp || rpi->mv_handle == rp)
        {
            rp_view_mask = rpi->view_mask;
            rp_has_multiview = rpi->has_multiview;
            break;
        }
    }
    STEREO_LOG("DRAW_TRACE type=INDIRECT cb=%p pipe=%p rp=%p fb=%p known=%u quad=%u vs_hash=%016llx patched_vs=%u patched_fs=%u depth_test=%u depth_write=%u depth_compare=%u blend=%u buffer=%p view_mask=0x%X has_multiview=%u offset=%llu draw_count=%u stride=%u",(void*)commandBuffer,(void*)pipe,(void*)rp,(void*)fb,info!=NULL,info?info->is_quad:0,(unsigned long long)(info?info->vs_hash:0),info?info->patched_vs:0,info?info->patched_fs:0,info?info->depth_test_enable:0,info?info->depth_write_enable:0,info?info->depth_compare_op:0,info?info->blend_enable:0,rp_view_mask,rp_has_multiview,(void*)buffer,(unsigned long long)offset,drawCount,stride);
    sd->real.CmdDrawIndirect(
        commandBuffer,
        buffer,
        offset,
        drawCount,
        stride);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdDrawIndexedIndirect(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset,
    uint32_t drawCount,
    uint32_t stride)
{
    STEREO_LOG("CALLED stereo_CmdDrawIndexedIndirect");
    StereoDevice *sd = find_any_device();
    if (!sd)
        return;
    VkPipeline pipe =
        lookup_bound_pipeline(sd, commandBuffer);
    VkRenderPass rp =
        lookup_bound_renderpass(sd, commandBuffer);
    VkFramebuffer fb =
        lookup_bound_framebuffer(sd, commandBuffer);
    StereoPipelineInfo *info =
        find_pipeline_info(sd, pipe);
    if (info)
    {
    STEREO_LOG(
        "DRAW_INDEXED_INDIRECT pipe=%p rp=%p fb=%p quad=%u patched_vs=%u patched_fs=%u "
        "draws=%u",
        (void *)pipe,
        (void *)rp,
        (void *)fb,
        info->is_quad,
        info->patched_vs,
        info->patched_fs,
        drawCount);
    }
    else
    {
        STEREO_LOG(
            "DRAW_INDEXED_INDIRECT pipe=%p UNKNOWN",
            (void *)pipe);
    }
    uint32_t rp_view_mask = 0;
    uint32_t rp_has_multiview = 0;
    for (uint32_t i = 0; i < sd->render_pass_count; i++)
    {
        StereoRenderPassInfo *rpi = &sd->render_passes[i];
        if (rpi->handle == rp || rpi->mv_handle == rp)
        {
            rp_view_mask = rpi->view_mask;
            rp_has_multiview = rpi->has_multiview;
            break;
        }
    }
    STEREO_LOG("DRAW_TRACE type=INDEXED_INDIRECT cb=%p pipe=%p rp=%p fb=%p known=%u quad=%u vs_hash=%016llx patched_vs=%u patched_fs=%u depth_test=%u depth_write=%u depth_compare=%u blend=%u view_mask=0x%X has_multiview=%u buffer=%p offset=%llu draw_count=%u stride=%u",(void*)commandBuffer,(void*)pipe,(void*)rp,(void*)fb,info!=NULL,info?info->is_quad:0,(unsigned long long)(info?info->vs_hash:0),info?info->patched_vs:0,info?info->patched_fs:0,info?info->depth_test_enable:0,info?info->depth_write_enable:0,info?info->depth_compare_op:0,info?info->blend_enable:0,rp_view_mask,rp_has_multiview,(void*)buffer,(unsigned long long)offset,drawCount,stride);
    sd->real.CmdDrawIndexedIndirect(
        commandBuffer,
        buffer,
        offset,
        drawCount,
        stride);
}


static void stereo_overwrite_projection_binding(
    StereoDevice *sd,
    VkDescriptorSet set,
    uint32_t binding)
{
    if (!sd || !sd->stereo.enabled || !sd->stereo_ubo_map || set == VK_NULL_HANDLE)
        return;
    StereoUBO *ubo = (StereoUBO *)sd->stereo_ubo_map;
    if (!ubo)
        return;
    STEREO_LOG(
        "DESC_REWRITE_BEGIN "
        "set=%p "
        "binding=%u "
        "ubo=%p",
        (void *)(uintptr_t)set,
        binding,
        (void *)(uintptr_t)sd->stereo_ubo);
    VkDescriptorBufferInfo bi = {
        .buffer = sd->stereo_ubo,
        .offset = 0,
        .range  = sizeof(StereoUBO),
    };
    VkWriteDescriptorSet w = {
        .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet          = set,
        .dstBinding      = binding,
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .pBufferInfo     = &bi,
    };
    sd->real.UpdateDescriptorSets(sd->real_device, 1, &w, 0, NULL);
    STEREO_LOG(
        "DESC_REWRITE_DONE "
        "set=%p "
        "binding=%u "
        "buffer=%p",
        (void *)(uintptr_t)set,
        binding,
        (void *)(uintptr_t)sd->stereo_ubo);
}

static bool
stereo_descriptor_is_image_type(
    VkDescriptorType type)
{
    return type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
        type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
        type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
        type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
}
static bool
stereo_descriptor_view_is_upgraded(
    StereoDevice *sd,
    VkImageView view)
{
    if (view == VK_NULL_HANDLE)
        return false;
    for (uint32_t i = 0; i < sd->upgraded_view_count; i++)
    {
        if (sd->upgraded_views[i] == view)
            return true;
    }
    return false;
}
static StereoDescriptorResourceTrack **
stereo_descriptor_find_resource(
    StereoDevice *sd,
    VkDescriptorSet set,
    uint32_t binding,
    uint32_t element)
{
    StereoDescriptorResourceTrack **p = &sd->descriptor_resources;
    while (*p)
    {
        if ((*p)->set == set &&
            (*p)->binding == binding &&
            (*p)->array_element == element)
            break;
        p = &(*p)->next;
    }
    return p;
}
static void
stereo_descriptor_store_locked(
    StereoDevice *sd,
    VkDescriptorSet set,
    uint32_t binding,
    uint32_t element,
    VkDescriptorType type,
    VkImageView view,
    VkImageLayout layout)
{
    StereoDescriptorResourceTrack **slot =
        stereo_descriptor_find_resource(sd, set, binding, element);
    if (!stereo_descriptor_is_image_type(type))
    {
        if (*slot)
        {
            StereoDescriptorResourceTrack *old = *slot;
            *slot = old->next;
            free(old);
        }
        return;
    }
    if (!*slot)
    {
        *slot = calloc(1, sizeof(**slot));
        if (!*slot)
        {
            STEREO_LOG("DESC_TRACK_OOM set=%p binding=%u element=%u",
                (void *)(uintptr_t)set, binding, element);
            return;
        }
    }
    (*slot)->set = set;
    (*slot)->binding = binding;
    (*slot)->array_element = element;
    (*slot)->descriptor_type = type;
    (*slot)->image_view = view;
    (*slot)->image_layout = layout;
    (*slot)->upgraded = stereo_descriptor_view_is_upgraded(sd, view);
}
static bool
stereo_descriptor_read_locked(
    StereoDevice *sd,
    VkDescriptorSet set,
    uint32_t binding,
    uint32_t element,
    VkDescriptorType *type,
    VkImageView *view,
    VkImageLayout *layout,
    VkBool32 *upgraded)
{
    StereoDescriptorResourceTrack **slot =
        stereo_descriptor_find_resource(sd, set, binding, element);
    if (!*slot)
        return false;
    if (type) *type = (*slot)->descriptor_type;
    if (view) *view = (*slot)->image_view;
    if (layout) *layout = (*slot)->image_layout;
    if (upgraded) *upgraded = (*slot)->upgraded;
    return true;
}
static void
stereo_descriptor_remove_set_locked(
    StereoDevice *sd,
    VkDescriptorSet set)
{
    StereoDescriptorResourceTrack **rp = &sd->descriptor_resources;
    while (*rp)
    {
        if ((*rp)->set == set)
        {
            StereoDescriptorResourceTrack *old = *rp;
            *rp = old->next;
            free(old);
        }
        else
            rp = &(*rp)->next;
    }
    StereoDescriptorSetTrack **sp = &sd->descriptor_sets;
    while (*sp)
    {
        if ((*sp)->set == set)
        {
            StereoDescriptorSetTrack *old = *sp;
            *sp = old->next;
            free(old);
            break;
        }
        sp = &(*sp)->next;
    }
}
static void
stereo_descriptor_remove_pool_locked(
    StereoDevice *sd,
    VkDescriptorPool pool)
{
    StereoDescriptorSetTrack *set = sd->descriptor_sets;
    while (set)
    {
        StereoDescriptorSetTrack *next = set->next;
        if (set->pool == pool)
            stereo_descriptor_remove_set_locked(sd, set->set);
        set = next;
    }
}
static void
stereo_descriptor_register_set_locked(
    StereoDevice *sd,
    VkDescriptorSet set,
    VkDescriptorPool pool)
{
    for (StereoDescriptorSetTrack *p = sd->descriptor_sets; p; p = p->next)
    {
        if (p->set == set)
        {
            p->pool = pool;
            return;
        }
    }
    StereoDescriptorSetTrack *track = calloc(1, sizeof(*track));
    if (!track)
    {
        STEREO_LOG("DESC_TRACK_SET_OOM set=%p pool=%p",
            (void *)(uintptr_t)set, (void *)(uintptr_t)pool);
        return;
    }
    track->set = set;
    track->pool = pool;
    track->next = sd->descriptor_sets;
    sd->descriptor_sets = track;
}
void
stereo_descriptor_forget_image_view(
    StereoDevice *sd,
    VkImageView imageView)
{
    if (!sd || imageView == VK_NULL_HANDLE)
        return;
    stereo_mutex_lock(&sd->lock);
    for (StereoDescriptorResourceTrack *p = sd->descriptor_resources; p; p = p->next)
    {
        if (p->image_view == imageView)
        {
            STEREO_LOG("DESC_TRACK_VIEW_DESTROY set=%p binding=%u element=%u view=%p",
                (void *)(uintptr_t)p->set, p->binding, p->array_element,
                (void *)(uintptr_t)imageView);
            p->image_view = VK_NULL_HANDLE;
            p->image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            p->upgraded = VK_FALSE;
        }
    }
    stereo_mutex_unlock(&sd->lock);
}
void
stereo_descriptor_tracking_cleanup(
    StereoDevice *sd)
{
    if (!sd)
        return;
    stereo_mutex_lock(&sd->lock);
    while (sd->descriptor_resources)
    {
        StereoDescriptorResourceTrack *next = sd->descriptor_resources->next;
        free(sd->descriptor_resources);
        sd->descriptor_resources = next;
    }
    while (sd->descriptor_sets)
    {
        StereoDescriptorSetTrack *next = sd->descriptor_sets->next;
        free(sd->descriptor_sets);
        sd->descriptor_sets = next;
    }
    while (sd->descriptor_templates)
    {
        StereoDescriptorTemplateTrack *next = sd->descriptor_templates->next;
        free(sd->descriptor_templates->entries);
        free(sd->descriptor_templates);
        sd->descriptor_templates = next;
    }
    stereo_mutex_unlock(&sd->lock);
}
VKAPI_ATTR VkResult VKAPI_CALL
stereo_AllocateDescriptorSets(
    VkDevice device,
    const VkDescriptorSetAllocateInfo *pAllocateInfo,
    VkDescriptorSet *pDescriptorSets)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.AllocateDescriptorSets)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkResult result = sd->real.AllocateDescriptorSets(
        sd->real_device, pAllocateInfo, pDescriptorSets);
    if (result == VK_SUCCESS && pDescriptorSets)
    {
        stereo_mutex_lock(&sd->lock);
        for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; i++)
        {
            stereo_descriptor_register_set_locked(
                sd, pDescriptorSets[i], pAllocateInfo->descriptorPool);
            STEREO_LOG("DESC_TRACK_SET_ALLOC pool=%p set=%p",
                (void *)(uintptr_t)pAllocateInfo->descriptorPool,
                (void *)(uintptr_t)pDescriptorSets[i]);
        }
        stereo_mutex_unlock(&sd->lock);
    }
    return result;
}
VKAPI_ATTR VkResult VKAPI_CALL
stereo_FreeDescriptorSets(
    VkDevice device,
    VkDescriptorPool descriptorPool,
    uint32_t descriptorSetCount,
    const VkDescriptorSet *pDescriptorSets)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.FreeDescriptorSets)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkResult result = sd->real.FreeDescriptorSets(
        sd->real_device, descriptorPool, descriptorSetCount, pDescriptorSets);
    if (result == VK_SUCCESS && pDescriptorSets)
    {
        stereo_mutex_lock(&sd->lock);
        for (uint32_t i = 0; i < descriptorSetCount; i++)
        {
            STEREO_LOG("DESC_TRACK_SET_FREE pool=%p set=%p",
                (void *)(uintptr_t)descriptorPool,
                (void *)(uintptr_t)pDescriptorSets[i]);
            stereo_descriptor_remove_set_locked(sd, pDescriptorSets[i]);
        }
        stereo_mutex_unlock(&sd->lock);
    }
    return result;
}
VKAPI_ATTR VkResult VKAPI_CALL
stereo_ResetDescriptorPool(
    VkDevice device,
    VkDescriptorPool descriptorPool,
    VkDescriptorPoolResetFlags flags)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.ResetDescriptorPool)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkResult result = sd->real.ResetDescriptorPool(
        sd->real_device, descriptorPool, flags);
    if (result == VK_SUCCESS)
    {
        stereo_mutex_lock(&sd->lock);
        stereo_descriptor_remove_pool_locked(sd, descriptorPool);
        stereo_mutex_unlock(&sd->lock);
        STEREO_LOG("DESC_TRACK_POOL_RESET pool=%p",
            (void *)(uintptr_t)descriptorPool);
    }
    return result;
}
VKAPI_ATTR void VKAPI_CALL
stereo_DestroyDescriptorPool(
    VkDevice device,
    VkDescriptorPool descriptorPool,
    const VkAllocationCallbacks *pAllocator)
{
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.DestroyDescriptorPool)
        return;
    sd->real.DestroyDescriptorPool(sd->real_device, descriptorPool, pAllocator);
    stereo_mutex_lock(&sd->lock);
    stereo_descriptor_remove_pool_locked(sd, descriptorPool);
    stereo_mutex_unlock(&sd->lock);
    STEREO_LOG("DESC_TRACK_POOL_DESTROY pool=%p",
        (void *)(uintptr_t)descriptorPool);
}
VKAPI_ATTR void VKAPI_CALL
stereo_UpdateDescriptorSets(
    VkDevice device,
    uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet *pDescriptorWrites,
    uint32_t descriptorCopyCount,
    const VkCopyDescriptorSet *pDescriptorCopies)
{
    STEREO_LOG("CALLED stereo_UpdateDescriptorSets");
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.UpdateDescriptorSets)
        return;
    sd->real.UpdateDescriptorSets(
        sd->real_device,
        descriptorWriteCount,
        pDescriptorWrites,
        descriptorCopyCount,
        pDescriptorCopies);
    stereo_mutex_lock(&sd->lock);
    for (uint32_t i = 0; i < descriptorWriteCount; i++)
    {
        const VkWriteDescriptorSet *w = &pDescriptorWrites[i];
        if ((w->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
            w->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) &&
            w->pBufferInfo)
        {
            for (uint32_t j = 0; j < w->descriptorCount; j++)
            {
                STEREO_LOG("RT_CAM_WRITE binding=%u dstSet=%p buffer=%p offset=%llu range=%llu type=%u",
                    w->dstBinding,
                    (void *)(uintptr_t)w->dstSet,
                    (void *)(uintptr_t)w->pBufferInfo[j].buffer,
                    (unsigned long long)w->pBufferInfo[j].offset,
                    (unsigned long long)w->pBufferInfo[j].range,
                    (unsigned)w->descriptorType);
            }
        }
        for (uint32_t j = 0; j < w->descriptorCount; j++)
        {
            VkImageView view = VK_NULL_HANDLE;
            VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (stereo_descriptor_is_image_type(w->descriptorType) && w->pImageInfo)
            {
                view = w->pImageInfo[j].imageView;
                layout = w->pImageInfo[j].imageLayout;
            }
            stereo_descriptor_store_locked(
                sd, w->dstSet, w->dstBinding, w->dstArrayElement + j,
                w->descriptorType, view, layout);
            if (stereo_descriptor_is_image_type(w->descriptorType))
            {
                bool upgraded = stereo_descriptor_view_is_upgraded(sd, view);
                STEREO_LOG("DESC_TRACK_WRITE set=%p binding=%u element=%u type=%u view=%p layout=%u upgraded=%u",
                    (void *)(uintptr_t)w->dstSet, w->dstBinding,
                    w->dstArrayElement + j, w->descriptorType,
                    (void *)(uintptr_t)view, layout, (unsigned)upgraded);
            }
        }
    }
    for (uint32_t i = 0; i < descriptorCopyCount; i++)
    {
        const VkCopyDescriptorSet *c = &pDescriptorCopies[i];
        for (uint32_t j = 0; j < c->descriptorCount; j++)
        {
            VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
            VkImageView view = VK_NULL_HANDLE;
            VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkBool32 upgraded = VK_FALSE;
            bool found = stereo_descriptor_read_locked(
                sd, c->srcSet, c->srcBinding, c->srcArrayElement + j,
                &type, &view, &layout, &upgraded);
            if (found)
                stereo_descriptor_store_locked(
                    sd, c->dstSet, c->dstBinding, c->dstArrayElement + j,
                    type, view, layout);
            else
                stereo_descriptor_store_locked(
                    sd, c->dstSet, c->dstBinding, c->dstArrayElement + j,
                    VK_DESCRIPTOR_TYPE_MAX_ENUM, VK_NULL_HANDLE,
                    VK_IMAGE_LAYOUT_UNDEFINED);
            STEREO_LOG("DESC_TRACK_COPY src=%p:%u[%u] dst=%p:%u[%u] tracked=%u view=%p upgraded=%u",
                (void *)(uintptr_t)c->srcSet, c->srcBinding, c->srcArrayElement + j,
                (void *)(uintptr_t)c->dstSet, c->dstBinding, c->dstArrayElement + j,
                (unsigned)found, (void *)(uintptr_t)view, (unsigned)upgraded);
        }
    }
    stereo_mutex_unlock(&sd->lock);
}
VKAPI_ATTR VkResult VKAPI_CALL
stereo_CreateDescriptorUpdateTemplate(
    VkDevice device,
    const VkDescriptorUpdateTemplateCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkDescriptorUpdateTemplate *pDescriptorUpdateTemplate)
{
    STEREO_LOG("CALLED stereo_CreateDescriptorUpdateTemplate");
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.CreateDescriptorUpdateTemplate)
        return VK_ERROR_INITIALIZATION_FAILED;
    STEREO_LOG("DESC_TEMPLATE_CREATE type=%u setLayout=%p pipelineLayout=%p set=%u entries=%u",
        (unsigned)pCreateInfo->templateType,
        (void *)(uintptr_t)pCreateInfo->descriptorSetLayout,
        (void *)(uintptr_t)pCreateInfo->pipelineLayout,
        pCreateInfo->set,
        pCreateInfo->descriptorUpdateEntryCount);
    for (uint32_t i = 0; i < pCreateInfo->descriptorUpdateEntryCount; i++)
    {
        const VkDescriptorUpdateTemplateEntry *e = &pCreateInfo->pDescriptorUpdateEntries[i];
        STEREO_LOG("DESC_TEMPLATE_ENTRY index=%u binding=%u arrayElement=%u count=%u type=%u offset=%zu stride=%zu",
            i, e->dstBinding, e->dstArrayElement, e->descriptorCount,
            (unsigned)e->descriptorType, e->offset, e->stride);
    }
    VkResult result = sd->real.CreateDescriptorUpdateTemplate(
        sd->real_device, pCreateInfo, pAllocator, pDescriptorUpdateTemplate);
    STEREO_LOG("DESC_TEMPLATE_CREATED result=%d template=%p",
        result, result == VK_SUCCESS && pDescriptorUpdateTemplate
            ? (void *)(uintptr_t)*pDescriptorUpdateTemplate : NULL);
    if (result != VK_SUCCESS || !pDescriptorUpdateTemplate ||
        pCreateInfo->templateType != VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET)
        return result;
    StereoDescriptorTemplateTrack *track = calloc(1, sizeof(*track));
    if (!track)
    {
        STEREO_LOG("DESC_TRACK_TEMPLATE_OOM template=%p",
            (void *)(uintptr_t)*pDescriptorUpdateTemplate);
        return result;
    }
    if (pCreateInfo->descriptorUpdateEntryCount)
    {
        track->entries = malloc(sizeof(*track->entries) *
            pCreateInfo->descriptorUpdateEntryCount);
        if (!track->entries)
        {
            free(track);
            STEREO_LOG("DESC_TRACK_TEMPLATE_ENTRIES_OOM template=%p",
                (void *)(uintptr_t)*pDescriptorUpdateTemplate);
            return result;
        }
        memcpy(track->entries, pCreateInfo->pDescriptorUpdateEntries,
            sizeof(*track->entries) * pCreateInfo->descriptorUpdateEntryCount);
    }
    track->handle = *pDescriptorUpdateTemplate;
    track->template_type = pCreateInfo->templateType;
    track->entry_count = pCreateInfo->descriptorUpdateEntryCount;
    stereo_mutex_lock(&sd->lock);
    track->next = sd->descriptor_templates;
    sd->descriptor_templates = track;
    stereo_mutex_unlock(&sd->lock);
    STEREO_LOG("DESC_TRACK_TEMPLATE_CREATE template=%p entries=%u",
        (void *)(uintptr_t)track->handle, track->entry_count);
    return result;
}
VKAPI_ATTR void VKAPI_CALL
stereo_DestroyDescriptorUpdateTemplate(
    VkDevice device,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    const VkAllocationCallbacks *pAllocator)
{
    STEREO_LOG("CALLED stereo_DestroyDescriptorUpdateTemplate template=%p",
        (void *)(uintptr_t)descriptorUpdateTemplate);
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.DestroyDescriptorUpdateTemplate)
        return;
    stereo_mutex_lock(&sd->lock);
    StereoDescriptorTemplateTrack **p = &sd->descriptor_templates;
    while (*p)
    {
        if ((*p)->handle == descriptorUpdateTemplate)
        {
            StereoDescriptorTemplateTrack *old = *p;
            *p = old->next;
            free(old->entries);
            free(old);
            break;
        }
        p = &(*p)->next;
    }
    stereo_mutex_unlock(&sd->lock);
    sd->real.DestroyDescriptorUpdateTemplate(
        sd->real_device, descriptorUpdateTemplate, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL
stereo_UpdateDescriptorSetWithTemplate(
    VkDevice device,
    VkDescriptorSet descriptorSet,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    const void *pData)
{
    STEREO_LOG("CALLED stereo_UpdateDescriptorSetWithTemplate set=%p template=%p data=%p",
        (void *)(uintptr_t)descriptorSet,
        (void *)(uintptr_t)descriptorUpdateTemplate,
        pData);
    StereoDevice *sd = stereo_device_from_handle(device);
    if (!sd || !sd->real.UpdateDescriptorSetWithTemplate)
        return;
    sd->real.UpdateDescriptorSetWithTemplate(
        sd->real_device, descriptorSet, descriptorUpdateTemplate, pData);
    if (!pData)
        return;
    stereo_mutex_lock(&sd->lock);
    StereoDescriptorTemplateTrack *track = sd->descriptor_templates;
    while (track && track->handle != descriptorUpdateTemplate)
        track = track->next;
    if (track && track->template_type == VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET)
    {
        for (uint32_t i = 0; i < track->entry_count; i++)
        {
            const VkDescriptorUpdateTemplateEntry *e = &track->entries[i];
            if (e->descriptorCount > 1 && e->stride < sizeof(VkDescriptorImageInfo) &&
                stereo_descriptor_is_image_type(e->descriptorType))
            {
                STEREO_LOG("DESC_TRACK_TEMPLATE_BAD_STRIDE template=%p entry=%u stride=%zu",
                    (void *)(uintptr_t)descriptorUpdateTemplate, i, e->stride);
                continue;
            }
            for (uint32_t j = 0; j < e->descriptorCount; j++)
            {
                VkImageView view = VK_NULL_HANDLE;
                VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
                if (stereo_descriptor_is_image_type(e->descriptorType))
                {
                    VkDescriptorImageInfo imageInfo;
                    if (j && e->stride > ((size_t)-1 - e->offset) / j)
                    {
                        STEREO_LOG("DESC_TRACK_TEMPLATE_OFFSET_OVERFLOW template=%p entry=%u element=%u",
                            (void *)(uintptr_t)descriptorUpdateTemplate, i, j);
                        continue;
                    }
                    size_t offset = e->offset + (size_t)j * e->stride;
                    memcpy(&imageInfo, (const uint8_t *)pData + offset,
                        sizeof(imageInfo));
                    view = imageInfo.imageView;
                    layout = imageInfo.imageLayout;
                }
                stereo_descriptor_store_locked(
                    sd, descriptorSet, e->dstBinding, e->dstArrayElement + j,
                    e->descriptorType, view, layout);
                if (stereo_descriptor_is_image_type(e->descriptorType))
                {
                    bool upgraded = stereo_descriptor_view_is_upgraded(sd, view);
                    STEREO_LOG("DESC_TRACK_TEMPLATE_WRITE set=%p template=%p binding=%u element=%u type=%u view=%p upgraded=%u",
                        (void *)(uintptr_t)descriptorSet,
                        (void *)(uintptr_t)descriptorUpdateTemplate,
                        e->dstBinding, e->dstArrayElement + j,
                        e->descriptorType, (void *)(uintptr_t)view, (unsigned)upgraded);
                }
            }
        }
    }
    else
    {
        STEREO_LOG("DESC_TRACK_TEMPLATE_MISS template=%p",
            (void *)(uintptr_t)descriptorUpdateTemplate);
    }
    stereo_mutex_unlock(&sd->lock);
}
VKAPI_ATTR void VKAPI_CALL
stereo_CmdBindDescriptorSets(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t firstSet,
    uint32_t descriptorSetCount,
    const VkDescriptorSet *pDescriptorSets,
    uint32_t dynamicOffsetCount,
    const uint32_t *pDynamicOffsets)
{
    STEREO_LOG("CALLED stereo_CmdBindDescriptorSets");
    STEREO_LOG(
        "RT_DESC_BIND cb=%p bind_point=%u layout=%p first_set=%u count=%u dynamic_count=%u",
        (void*)commandBuffer,
        (unsigned)pipelineBindPoint,
        (void*)layout,
        firstSet,
        descriptorSetCount,
        dynamicOffsetCount);
    for (uint32_t i = 0; i < descriptorSetCount; i++)
    {
        STEREO_LOG(
            "RT_DESC_SET cb=%p set_index=%u set=%p",
            (void*)commandBuffer,
            firstSet + i,
            (void*)(uintptr_t)pDescriptorSets[i]);
    }
    StereoDevice *sd = find_any_device();
    if (!sd)
        return;
    if (sd->stereo.enabled &&
        pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS &&
        pDescriptorSets &&
        descriptorSetCount > 0)
    {
        VkPipeline pipe = lookup_bound_pipeline(sd, commandBuffer);
        StereoPipelineInfo *info = find_pipeline_info(sd, pipe);
        if (info &&
            info->has_proj_ubo &&
            info->proj_set != UINT32_MAX &&
            info->proj_binding != UINT32_MAX &&
            info->proj_member_mask != UINT32_MAX &&
            info->proj_var != UINT32_MAX)
        {
            uint32_t target_set = info->proj_set;
            STEREO_LOG(
                "PROJ_PIPE pipe=%p set=%u binding=%u mask=0x%X var=%u",
                (void *)pipe,
                info->proj_set,
                info->proj_binding,
                info->proj_member_mask,
                info->proj_var);
            if (target_set >= firstSet &&
                target_set < firstSet + descriptorSetCount)
            {
                uint32_t rel = target_set - firstSet;
                VkDescriptorSet ds = pDescriptorSets[rel];
                STEREO_LOG(
                    "PIPE_PROJ_DS pipe=%p targetSet=%u rel=%u ds=%p",
                    (void*)pipe,
                    target_set,
                    rel,
                    (void*)ds);
                if (ds != VK_NULL_HANDLE)
                {
                    STEREO_LOG(
                        "PROJ_BIND_CANDIDATE pipe=%p firstSet=%u setCount=%u targetSet=%u "
                        "binding=%u member_mask=0x%x dynamicOffsetCount=%u",
                        (void *)pipe,
                        firstSet,
                        descriptorSetCount,
                        target_set,
                        info->proj_binding,
                        info->proj_member_mask,
                        dynamicOffsetCount);
                    if (dynamicOffsetCount > 0 && pDynamicOffsets)
                    {
                        STEREO_LOG(
                            "PROJ_BIND_DYNAMIC_OFFSETS pipe=%p first=%u count=%u",
                            (void *)pipe,
                            pDynamicOffsets[0],
                            dynamicOffsetCount);
                    }
                    STEREO_LOG(
                        "PROJ_REWRITE_CHECK pipe=%p has=%u set=%u binding=%u mask=0x%X var=%u",
                        (void *)pipe,
                        info->has_proj_ubo,
                        info->proj_set,
                        info->proj_binding,
                        info->proj_member_mask,
                        info->proj_var);
                    bool rewrite_proj = false;
                    STEREO_LOG(
                        "PROJ_REWRITE_DECISION pipe=%p rewrite=%u binding=%u mask=0x%X set=%u",
                        (void *)pipe,
                        rewrite_proj ? 1 : 0,
                        info->proj_binding,
                        info->proj_member_mask,
                        info->proj_set);
                    if (rewrite_proj)
                    {
                        stereo_write_ubo(sd);
                        STEREO_LOG(
                            "PIPE_PROJ_REWRITE_BEGIN binding=%u ds=%p",
                            info->proj_binding,
                            (void*)ds);
                        stereo_overwrite_projection_binding(
                            sd,
                            ds,
                            info->proj_binding);
                        STEREO_LOG(
                            "PROJ_BIND_REWRITE set=%p binding=%u buffer=%p member_mask=0x%x",
                            (void *)(uintptr_t)ds,
                            info->proj_binding,
                            (void *)sd->stereo_ubo,
                            info->proj_member_mask);
                        STEREO_LOG(
                            "PIPE_PROJ_REWRITE_END pipe=%p set=%u binding=%u ds=%p mask=0x%X",
                            (void *)pipe,
                            target_set,
                            info->proj_binding,
                            (void *)ds,
                            info->proj_member_mask);
                    }
                    else
                    {
                        STEREO_LOG(
                            "PROJ_DESC_SKIP pipe=%p set=%u binding=%u ds=%p mask=0x%X",
                            (void *)pipe,
                            target_set,
                            info->proj_binding,
                            (void *)ds,
                            info->proj_member_mask);
                    }
                }
            }
        }
        else if (info)
        {
            STEREO_LOG(
                "PIPE_PROJ_META pipe=%p has_proj=%u set=%u binding=%u mask=0x%X var=%u",
                (void*)pipe,
                info->has_proj_ubo,
                info->proj_set,
                info->proj_binding,
                info->proj_member_mask,
                info->proj_var);
            STEREO_LOG(
                "PROJ_REWRITE_SKIP pipe=%p has=%u set=%u binding=%u mask=0x%X var=%u",
                (void *)pipe,
                info->has_proj_ubo,
                info->proj_set,
                info->proj_binding,
                info->proj_member_mask,
                info->proj_var);
        }
    }
    STEREO_LOG(
        "BIND_DESC cmd=%p pipe=%p info=%p firstSet=%u setCount=%u set0=%p",
        (void*)commandBuffer,
        (void*)(uintptr_t)layout,
        (void*)pDescriptorSets,
        firstSet,
        descriptorSetCount,
        descriptorSetCount && pDescriptorSets
            ? (void*)(uintptr_t)pDescriptorSets[0]
            : NULL);
    sd->real.CmdBindDescriptorSets(
        commandBuffer,
        pipelineBindPoint,
        layout,
        firstSet,
        descriptorSetCount,
        pDescriptorSets,
        dynamicOffsetCount,
        pDynamicOffsets);
}

#ifdef VK_KHR_maintenance6
VKAPI_ATTR void VKAPI_CALL
stereo_CmdBindDescriptorSets2KHR(
    VkCommandBuffer commandBuffer,
    const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
    STEREO_LOG("CALLED stereo_CmdBindDescriptorSets2KHR cb=%p layout=%p firstSet=%u setCount=%u stageFlags=0x%X",
        (void *)commandBuffer,
        (void *)(uintptr_t)pBindDescriptorSetsInfo->layout,
        pBindDescriptorSetsInfo->firstSet,
        pBindDescriptorSetsInfo->descriptorSetCount,
        pBindDescriptorSetsInfo->stageFlags);
    for (uint32_t i = 0; i < pBindDescriptorSetsInfo->descriptorSetCount; i++)
    {
        STEREO_LOG("RT_DESC_SET2 cb=%p setIndex=%u set=%p",
            (void *)commandBuffer,
            pBindDescriptorSetsInfo->firstSet + i,
            (void *)(uintptr_t)pBindDescriptorSetsInfo->pDescriptorSets[i]);
    }
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdBindDescriptorSets2KHR)
        return;
    sd->real.CmdBindDescriptorSets2KHR(
        commandBuffer,
        pBindDescriptorSetsInfo);
}
#endif

VKAPI_ATTR void VKAPI_CALL
stereo_CmdBindShadersEXT(
    VkCommandBuffer commandBuffer,
    uint32_t stageCount,
    const VkShaderStageFlagBits *pStages,
    const VkShaderEXT *pShaders)
{
    STEREO_LOG("CALLED stereo_CmdBindShadersEXT cb=%p count=%u",
        (void*)commandBuffer,
        stageCount);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdBindShadersEXT)
        return;
    for (uint32_t i = 0; i < stageCount; i++)
    {
        STEREO_LOG(
            "SHADER_OBJECT_BIND i=%u cb=%p stage=0x%x shader=%p",
            i,
            (void*)commandBuffer,
            pStages ? pStages[i] : 0,
            pShaders ? (void*)(uintptr_t)pShaders[i] : NULL);
    }
    STEREO_LOG(
        "SHADER_OBJECT_BIND_FORWARD cb=%p real=%p count=%u",
        (void*)commandBuffer,
        (void*)sd->real.CmdBindShadersEXT,
        stageCount);
    sd->real.CmdBindShadersEXT(
        commandBuffer,
        stageCount,
        pStages,
        pShaders);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetViewport(
    VkCommandBuffer commandBuffer,
    uint32_t firstViewport,
    uint32_t viewportCount,
    const VkViewport *pViewports)
{
    STEREO_LOG("CMD_SET_VIEWPORT cb=%p first=%u count=%u",
        (void*)commandBuffer,
        firstViewport,
        viewportCount);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetViewport)
        return;
    sd->real.CmdSetViewport(
        commandBuffer,
        firstViewport,
        viewportCount,
        pViewports);
}
VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetScissor(
    VkCommandBuffer commandBuffer,
    uint32_t firstScissor,
    uint32_t scissorCount,
    const VkRect2D *pScissors)
{
    STEREO_LOG("CMD_SET_SCISSOR cb=%p first=%u count=%u",
        (void*)commandBuffer,
        firstScissor,
        scissorCount);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetScissor)
        return;
    sd->real.CmdSetScissor(
        commandBuffer,
        firstScissor,
        scissorCount,
        pScissors);
}
VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetCullMode(
    VkCommandBuffer commandBuffer,
    VkCullModeFlags cullMode)
{
    STEREO_LOG("CMD_SET_CULL_MODE cb=%p mode=0x%x",
        (void*)commandBuffer,
        cullMode);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetCullMode)
        return;
    sd->real.CmdSetCullMode(commandBuffer, cullMode);
}
VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetFrontFace(
    VkCommandBuffer commandBuffer,
    VkFrontFace frontFace)
{
    STEREO_LOG("CMD_SET_FRONT_FACE cb=%p frontFace=%u",
        (void*)commandBuffer,
        frontFace);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetFrontFace)
        return;
    sd->real.CmdSetFrontFace(commandBuffer, frontFace);
}
VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetPrimitiveTopology(
    VkCommandBuffer commandBuffer,
    VkPrimitiveTopology primitiveTopology)
{
    STEREO_LOG("CMD_SET_PRIMITIVE_TOPOLOGY cb=%p topology=%u",
        (void*)commandBuffer,
        primitiveTopology);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetPrimitiveTopology)
        return;
    sd->real.CmdSetPrimitiveTopology(commandBuffer, primitiveTopology);
}
VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetViewportWithCountEXT(
    VkCommandBuffer commandBuffer,
    uint32_t viewportCount,
    const VkViewport *pViewports)
{
    STEREO_LOG("CMD_SET_VIEWPORT_WITH_COUNT_EXT cb=%p count=%u",
        (void*)commandBuffer,
        viewportCount);
    for (uint32_t i = 0; i < viewportCount; i++)
    {
        STEREO_LOG(
            "CMD_SET_VIEWPORT_WITH_COUNT_EXT_VALUE cb=%p i=%u "
            "x=%f y=%f w=%f h=%f minDepth=%f maxDepth=%f",
            (void*)commandBuffer,
            i,
            pViewports[i].x,
            pViewports[i].y,
            pViewports[i].width,
            pViewports[i].height,
            pViewports[i].minDepth,
            pViewports[i].maxDepth);
    }
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetViewportWithCountEXT)
        return;
    sd->real.CmdSetViewportWithCountEXT(
        commandBuffer,
        viewportCount,
        pViewports);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetScissorWithCountEXT(
    VkCommandBuffer commandBuffer,
    uint32_t scissorCount,
    const VkRect2D *pScissors)
{
    STEREO_LOG("CMD_SET_SCISSOR_WITH_COUNT_EXT cb=%p count=%u",
        (void*)commandBuffer,
        scissorCount);
    for (uint32_t i = 0; i < scissorCount; i++)
    {
        STEREO_LOG(
            "CMD_SET_SCISSOR_WITH_COUNT_EXT_VALUE cb=%p i=%u "
            "x=%d y=%d width=%u height=%u",
            (void*)commandBuffer,
            i,
            pScissors[i].offset.x,
            pScissors[i].offset.y,
            pScissors[i].extent.width,
            pScissors[i].extent.height);
    }
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetScissorWithCountEXT)
        return;
    sd->real.CmdSetScissorWithCountEXT(
        commandBuffer,
        scissorCount,
        pScissors);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetDepthTestEnableEXT(
    VkCommandBuffer commandBuffer,
    VkBool32 depthTestEnable)
{
    STEREO_LOG("CMD_SET_DEPTH_TEST_ENABLE_EXT cb=%p enable=%u",
        (void*)commandBuffer,
        depthTestEnable);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetDepthTestEnableEXT)
        return;
    sd->real.CmdSetDepthTestEnableEXT(
        commandBuffer,
        depthTestEnable);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetDepthWriteEnableEXT(
    VkCommandBuffer commandBuffer,
    VkBool32 depthWriteEnable)
{
    STEREO_LOG("CMD_SET_DEPTH_WRITE_ENABLE_EXT cb=%p enable=%u",
        (void*)commandBuffer,
        depthWriteEnable);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetDepthWriteEnableEXT)
        return;
    sd->real.CmdSetDepthWriteEnableEXT(
        commandBuffer,
        depthWriteEnable);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetDepthCompareOpEXT(
    VkCommandBuffer commandBuffer,
    VkCompareOp depthCompareOp)
{
    STEREO_LOG("CMD_SET_DEPTH_COMPARE_OP_EXT cb=%p op=%u",
        (void*)commandBuffer,
        depthCompareOp);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetDepthCompareOpEXT)
        return;
    sd->real.CmdSetDepthCompareOpEXT(
        commandBuffer,
        depthCompareOp);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetRasterizerDiscardEnableEXT(
    VkCommandBuffer commandBuffer,
    VkBool32 rasterizerDiscardEnable)
{
    STEREO_LOG("CMD_SET_RASTERIZER_DISCARD_ENABLE_EXT cb=%p enable=%u",
        (void*)commandBuffer,
        rasterizerDiscardEnable);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetRasterizerDiscardEnableEXT)
        return;
    sd->real.CmdSetRasterizerDiscardEnableEXT(
        commandBuffer,
        rasterizerDiscardEnable);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetPolygonModeEXT(
    VkCommandBuffer commandBuffer,
    VkPolygonMode polygonMode)
{
    STEREO_LOG("CMD_SET_POLYGON_MODE_EXT cb=%p mode=%u",
        (void*)commandBuffer,
        polygonMode);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetPolygonModeEXT)
        return;
    sd->real.CmdSetPolygonModeEXT(
        commandBuffer,
        polygonMode);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetRasterizationSamplesEXT(
    VkCommandBuffer commandBuffer,
    VkSampleCountFlagBits rasterizationSamples)
{
    STEREO_LOG("CMD_SET_RASTERIZATION_SAMPLES_EXT cb=%p samples=%u",
        (void*)commandBuffer,
        rasterizationSamples);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetRasterizationSamplesEXT)
        return;
    sd->real.CmdSetRasterizationSamplesEXT(
        commandBuffer,
        rasterizationSamples);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetAlphaToCoverageEnableEXT(
    VkCommandBuffer commandBuffer,
    VkBool32 alphaToCoverageEnable)
{
    STEREO_LOG("CMD_SET_ALPHA_TO_COVERAGE_ENABLE_EXT cb=%p enable=%u",
        (void*)commandBuffer,
        alphaToCoverageEnable);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetAlphaToCoverageEnableEXT)
        return;
    sd->real.CmdSetAlphaToCoverageEnableEXT(
        commandBuffer,
        alphaToCoverageEnable);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetDepthBiasEnableEXT(
    VkCommandBuffer commandBuffer,
    VkBool32 depthBiasEnable)
{
    STEREO_LOG("CMD_SET_DEPTH_BIAS_ENABLE_EXT cb=%p enable=%u",
        (void*)commandBuffer,
        depthBiasEnable);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetDepthBiasEnableEXT)
        return;
    sd->real.CmdSetDepthBiasEnableEXT(
        commandBuffer,
        depthBiasEnable);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetStencilTestEnableEXT(
    VkCommandBuffer commandBuffer,
    VkBool32 stencilTestEnable)
{
    STEREO_LOG("CMD_SET_STENCIL_TEST_ENABLE_EXT cb=%p enable=%u",
        (void*)commandBuffer,
        stencilTestEnable);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetStencilTestEnableEXT)
        return;
    sd->real.CmdSetStencilTestEnableEXT(
        commandBuffer,
        stencilTestEnable);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetPrimitiveRestartEnableEXT(
    VkCommandBuffer commandBuffer,
    VkBool32 primitiveRestartEnable)
{
    STEREO_LOG("CMD_SET_PRIMITIVE_RESTART_ENABLE_EXT cb=%p enable=%u",
        (void*)commandBuffer,
        primitiveRestartEnable);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetPrimitiveRestartEnableEXT)
        return;
    sd->real.CmdSetPrimitiveRestartEnableEXT(
        commandBuffer,
        primitiveRestartEnable);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetSampleMaskEXT(
    VkCommandBuffer commandBuffer,
    VkSampleCountFlagBits samples,
    const VkSampleMask *pSampleMask)
{
    STEREO_LOG("CMD_SET_SAMPLE_MASK_EXT cb=%p samples=%u",
        (void*)commandBuffer,
        samples);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetSampleMaskEXT)
        return;
    sd->real.CmdSetSampleMaskEXT(
        commandBuffer,
        samples,
        pSampleMask);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetColorBlendEnableEXT(
    VkCommandBuffer commandBuffer,
    uint32_t firstAttachment,
    uint32_t attachmentCount,
    const VkBool32 *pColorBlendEnables)
{
    STEREO_LOG("CMD_SET_COLOR_BLEND_ENABLE_EXT cb=%p first=%u count=%u",
        (void*)commandBuffer,
        firstAttachment,
        attachmentCount);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetColorBlendEnableEXT)
        return;
    sd->real.CmdSetColorBlendEnableEXT(
        commandBuffer,
        firstAttachment,
        attachmentCount,
        pColorBlendEnables);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetColorWriteMaskEXT(
    VkCommandBuffer commandBuffer,
    uint32_t firstAttachment,
    uint32_t attachmentCount,
    const VkColorComponentFlags *pColorWriteMasks)
{
    STEREO_LOG("CMD_SET_COLOR_WRITE_MASK_EXT cb=%p first=%u count=%u",
        (void*)commandBuffer,
        firstAttachment,
        attachmentCount);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetColorWriteMaskEXT)
        return;
    sd->real.CmdSetColorWriteMaskEXT(
        commandBuffer,
        firstAttachment,
        attachmentCount,
        pColorWriteMasks);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdSetVertexInputEXT(
    VkCommandBuffer commandBuffer,
    uint32_t vertexBindingDescriptionCount,
    const VkVertexInputBindingDescription2EXT *pVertexBindingDescriptions,
    uint32_t vertexAttributeDescriptionCount,
    const VkVertexInputAttributeDescription2EXT *pVertexAttributeDescriptions)
{
    STEREO_LOG("CMD_SET_VERTEX_INPUT_EXT cb=%p bindings=%u attributes=%u",
        (void*)commandBuffer,
        vertexBindingDescriptionCount,
        vertexAttributeDescriptionCount);
    StereoDevice *sd = find_any_device();
    if (!sd || !sd->real.CmdSetVertexInputEXT)
        return;
    sd->real.CmdSetVertexInputEXT(
        commandBuffer,
        vertexBindingDescriptionCount,
        pVertexBindingDescriptions,
        vertexAttributeDescriptionCount,
        pVertexAttributeDescriptions);
}