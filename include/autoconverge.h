#pragma once
/* autoconverge.h - depth-buffer driven auto-convergence */
#include "stereo_icd.h"

void autoconv_image(StereoDevice *sd, VkImage image, const VkImageCreateInfo *ci, uint32_t layers);
void autoconv_view(StereoDevice *sd, VkImageView view, const VkImageViewCreateInfo *ci);
void autoconv_renderpass(StereoDevice *sd, VkRenderPass rp, const VkRenderPassCreateInfo *ci);
void autoconv_renderpass2(StereoDevice *sd, VkRenderPass rp, const VkRenderPassCreateInfo2 *ci);
void autoconv_framebuffer(StereoDevice *sd, VkFramebuffer fb, const VkFramebufferCreateInfo *ci);

bool autoconv_is_depth_format(VkFormat f);

void autoconv_begin_pass(StereoDevice *sd, VkCommandBuffer cb, const VkRenderPassBeginInfo *bi);
void autoconv_begin_rendering(StereoDevice *sd, VkCommandBuffer cb, VkRenderingInfo *ri,
                              VkRenderingAttachmentInfo *depth_storage);
void autoconv_end_pass(StereoDevice *sd, VkCommandBuffer cb);

bool autoconv_depth_available(StereoDevice *sd);
/* once per present, before the eye images are composed */
void autoconv_frame(StereoDevice *sd, VkQueue queue, StereoSwapchain *sc);
void autoconv_destroy(StereoDevice *sd);

VKAPI_ATTR VkResult VKAPI_CALL stereo_BeginCommandBuffer(VkCommandBuffer, const VkCommandBufferBeginInfo *);
VKAPI_ATTR void VKAPI_CALL stereo_CmdEndRenderPass2(VkCommandBuffer, const VkSubpassEndInfo *);
