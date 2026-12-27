/*
 * autoconverge.c - depth-buffer driven auto-convergence
 *
 * The shader patch applies  clip.x += eye * (w - convergence), so convergence is
 * the view distance of the screen plane.  For a perspective projection 1/w is
 * proportional to d (reversed-Z) or (1 - d) (standard Z), hence:
 *     convergence = autoconvergence_multiplier / nearest_closeness
 * (the multiplier is roughly the game's near-plane distance).
 *
 * Flow (all reduction happens on the GPU; only ~1 KB returns to the CPU):
 *   app command buffer: after the last full-resolution scene depth pass, copy
 *     depth into a device-local buffer (no app pipeline state is touched).
 *   present: a small command buffer of our own runs shaders/depth_reduce.comp
 *     on that buffer (and optionally draws it into the eye images).
 *   a later present reads the result once its fence has signaled (never stalls).
 *
 * Not covered: multisampled depth, devices without buffer device address.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "stereo_icd.h"
#include "autoconverge.h"
#include "depth_reduce_spv.h"

#define AC_MAX_IMG   256
#define AC_MAX_VIEW  1024
#define AC_MAX_RP    4096
#define AC_MAX_FB    1024
#define AC_MAX_CB    256
#define AC_MAX_OLD   16
#define AC_SIG       256
#define AC_SLOTS     3

typedef struct { VkImage image; VkFormat format; uint32_t w, h, layers; VkSampleCountFlagBits samples; } AcImage;
typedef struct { VkImageView view; VkImage image; uint32_t base_layer; } AcView;
typedef struct { VkRenderPass rp; int att; VkImageLayout final_layout; bool clears; } AcPass;
typedef struct { VkFramebuffer fb; uint32_t count; VkImageView views[16]; } AcFb;
typedef struct {
    VkCommandBuffer cb;
    VkImage         scene_image;   /* depth image first cleared in this CB */
    bool            locked;        /* cleared again (UI / viewmodel): stop copying */
    bool            pending;
    VkImage         image;
    VkImageLayout   layout;
    uint32_t        base_layer;
} AcCb;

typedef struct { uint32_t best, valid; float sig[AC_SIG]; } AcResult;   /* = shader */
typedef struct {
    uint32_t mode, w, h, fmt, reversed, eyes, stride, marker, pack, out_layer;
    float    scale;
} AcPush;                                                                /* = shader */

typedef struct { VkBuffer buf; VkDeviceMemory mem; VkDeviceSize size; void *map; } AcBuf;
typedef struct {
    VkCommandBuffer cmd;
    VkFence         fence;
    VkDescriptorSet set;
    AcBuf           result;
    bool            pending, hard;
    uint32_t        seq, key;
} AcSlot;

static struct {
    VkDevice        dev;
    AcImage         img[AC_MAX_IMG];   uint32_t img_n;
    AcView          view[AC_MAX_VIEW]; uint32_t view_n;
    AcPass          rp[AC_MAX_RP];     uint32_t rp_n;
    AcFb            fb[AC_MAX_FB];     uint32_t fb_n;
    AcCb            cb[AC_MAX_CB];     uint32_t cb_n;

    /* depth copy written by the app's command buffers */
    AcBuf           depth;
    AcBuf           old[AC_MAX_OLD];   uint32_t old_n;
    uint32_t        w, h, layers, stride, marker;
    VkFormat        format;
    bool            reversed;
    uint32_t        seen_w, seen_h;            /* swapchain size a scene depth was seen at */
    uint32_t        pass_count, expected_pass; /* passes since clear: this / previous      */

    /* compute */
    bool                  gpu_ok, gpu_failed;
    VkShaderModule        shader;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      layout;
    VkPipeline            pipeline;
    VkDescriptorPool      pool;
    VkCommandPool         cmd_pool;
    AcSlot                slot[AC_SLOTS];
    AcBuf                 vis;
    uint32_t              seq;

    float           current, target;   /* closeness: applied (before multiplier) / goal */
    bool            has_current, moving;
    uint32_t        key;               /* mode + eye: results of older settings are dropped */
    float           sig[AC_SIG];
    bool            has_sig;
    LARGE_INTEGER   last_time;
    float           written;
    bool            warned;
} g_ac;

static void ac_reset_device(StereoDevice *sd)
{
    if (g_ac.dev == sd->real_device) return;
    memset(&g_ac, 0, sizeof(g_ac));
    g_ac.dev = sd->real_device;
}

bool autoconv_is_depth_format(VkFormat f)
{
    return f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_X8_D24_UNORM_PACK32 ||
           f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D16_UNORM_S8_UINT ||
           f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

static uint32_t ac_texel(VkFormat f)
{
    return (f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D16_UNORM_S8_UINT) ? 2u : 4u;
}

/* ── Object tracking ─────────────────────────────────────────────────────── */
#define AC_UPSERT(arr, n, max, key, handle, out)                       \
    do {                                                               \
        uint32_t _i, _used = (n) < (max) ? (n) : (max);                \
        for (_i = 0; _i < _used; _i++)                                 \
            if ((arr)[_i].key == (handle)) break;                      \
        if (_i == _used) { _i = (n) % (max); (n)++; }                  \
        (out) = &(arr)[_i];                                            \
        memset((out), 0, sizeof(*(out)));                              \
        (out)->key = (handle);                                         \
    } while (0)

#define AC_FIND(arr, n, max, key, handle, out)                         \
    do {                                                               \
        uint32_t _i, _used = (n) < (max) ? (n) : (max);                \
        (out) = NULL;                                                  \
        for (_i = 0; _i < _used; _i++)                                 \
            if ((arr)[_i].key == (handle)) { (out) = &(arr)[_i]; break; } \
    } while (0)

void autoconv_image(StereoDevice *sd, VkImage image, const VkImageCreateInfo *ci, uint32_t layers)
{
    stereo_mutex_lock(&sd->lock);
    ac_reset_device(sd);
    AcImage *e;
    AC_FIND(g_ac.img, g_ac.img_n, AC_MAX_IMG, image, image, e);
    bool depth = autoconv_is_depth_format(ci->format) &&
                 (ci->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
                 ci->imageType == VK_IMAGE_TYPE_2D;
    if (depth) {
        AC_UPSERT(g_ac.img, g_ac.img_n, AC_MAX_IMG, image, image, e);
        e->format = ci->format; e->w = ci->extent.width; e->h = ci->extent.height;
        e->layers = layers; e->samples = ci->samples;
    } else if (e) {
        e->image = VK_NULL_HANDLE; /* recycled handle */
    }
    stereo_mutex_unlock(&sd->lock);
}

void autoconv_view(StereoDevice *sd, VkImageView view, const VkImageViewCreateInfo *ci)
{
    stereo_mutex_lock(&sd->lock);
    ac_reset_device(sd);
    AcImage *img;
    AcView *v;
    AC_FIND(g_ac.img, g_ac.img_n, AC_MAX_IMG, image, ci->image, img);
    if (img) {
        AC_UPSERT(g_ac.view, g_ac.view_n, AC_MAX_VIEW, view, view, v);
        v->image = ci->image;
        v->base_layer = ci->subresourceRange.baseArrayLayer;
    } else {
        AC_FIND(g_ac.view, g_ac.view_n, AC_MAX_VIEW, view, view, v);
        if (v) v->view = VK_NULL_HANDLE;
    }
    stereo_mutex_unlock(&sd->lock);
}

static void ac_add_pass(StereoDevice *sd, VkRenderPass rp, int att, VkImageLayout layout, bool clears)
{
    stereo_mutex_lock(&sd->lock);
    ac_reset_device(sd);
    AcPass *p;
    AC_UPSERT(g_ac.rp, g_ac.rp_n, AC_MAX_RP, rp, rp, p);
    p->att = att; p->final_layout = layout; p->clears = clears;
    stereo_mutex_unlock(&sd->lock);
}

void autoconv_renderpass(StereoDevice *sd, VkRenderPass rp, const VkRenderPassCreateInfo *ci)
{
    for (uint32_t i = 0; i < ci->attachmentCount; i++) {
        const VkAttachmentDescription *a = &ci->pAttachments[i];
        if (!autoconv_is_depth_format(a->format)) continue;
        ac_add_pass(sd, rp, (int)i, a->finalLayout, a->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
        return;
    }
    ac_add_pass(sd, rp, -1, VK_IMAGE_LAYOUT_UNDEFINED, false);
}

void autoconv_renderpass2(StereoDevice *sd, VkRenderPass rp, const VkRenderPassCreateInfo2 *ci)
{
    for (uint32_t i = 0; i < ci->attachmentCount; i++) {
        const VkAttachmentDescription2 *a = &ci->pAttachments[i];
        if (!autoconv_is_depth_format(a->format)) continue;
        ac_add_pass(sd, rp, (int)i, a->finalLayout, a->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
        return;
    }
    ac_add_pass(sd, rp, -1, VK_IMAGE_LAYOUT_UNDEFINED, false);
}

void autoconv_framebuffer(StereoDevice *sd, VkFramebuffer fb, const VkFramebufferCreateInfo *ci)
{
    stereo_mutex_lock(&sd->lock);
    ac_reset_device(sd);
    AcFb *f;
    AC_UPSERT(g_ac.fb, g_ac.fb_n, AC_MAX_FB, fb, fb, f);
    if (!(ci->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) && ci->pAttachments) {
        f->count = ci->attachmentCount < 16 ? ci->attachmentCount : 16;
        for (uint32_t i = 0; i < f->count; i++) f->views[i] = ci->pAttachments[i];
    }
    stereo_mutex_unlock(&sd->lock);
}

/* ── Command buffer recording ────────────────────────────────────────────── */
static AcCb *ac_cb(VkCommandBuffer cb)
{
    AcCb *c;
    AC_FIND(g_ac.cb, g_ac.cb_n, AC_MAX_CB, cb, cb, c);
    if (!c) AC_UPSERT(g_ac.cb, g_ac.cb_n, AC_MAX_CB, cb, cb, c);
    return c;
}

static bool ac_swapchain_size(StereoDevice *sd, uint32_t *w, uint32_t *h)
{
    for (uint32_t i = 0; i < sd->swapchain_count; i++)
        if (sd->swapchains[i].stereo_active) {
            *w = sd->swapchains[i].app_width;
            *h = sd->swapchains[i].app_height;
            return *w && *h;
        }
    return false;
}

/* Scene depth: single-sampled and exactly the swapchain (window) resolution. */
static bool ac_qualifies(StereoDevice *sd, const AcImage *img)
{
    uint32_t sw, sh;
    if (!img || img->samples != VK_SAMPLE_COUNT_1_BIT || img->layers > 2) return false;
    if (!ac_swapchain_size(sd, &sw, &sh)) return false;
    if (img->w != sw || img->h != sh) return false;
    g_ac.seen_w = sw; g_ac.seen_h = sh;
    return true;
}

/* Is there a usable depth buffer right now? (also valid while mode is off) */
bool autoconv_depth_available(StereoDevice *sd)
{
    uint32_t sw, sh;
    stereo_mutex_lock(&sd->lock);
    bool ok = g_ac.dev == sd->real_device && sd->stereo.dyn_addr &&
              ac_swapchain_size(sd, &sw, &sh) && g_ac.seen_w == sw && g_ac.seen_h == sh;
    stereo_mutex_unlock(&sd->lock);
    return ok;
}

static bool ac_active(StereoDevice *sd)
{
    return sd->stereo.auto_mode != STEREO_AUTOCONV_OFF || sd->stereo.depth_view;
}

/* While inactive, passes only need inspecting until a depth buffer has been seen. */
static bool ac_idle(StereoDevice *sd)
{
    uint32_t sw, sh;
    return !ac_active(sd) &&
           ac_swapchain_size(sd, &sw, &sh) && g_ac.seen_w == sw && g_ac.seen_h == sh;
}

static void ac_pass_begins(StereoDevice *sd, AcCb *c, VkImageView view, VkImageLayout layout,
                           bool clears, float clear_depth)
{
    AcView *v;
    AcImage *img;
    AC_FIND(g_ac.view, g_ac.view_n, AC_MAX_VIEW, view, view, v);
    if (!v) return;
    AC_FIND(g_ac.img, g_ac.img_n, AC_MAX_IMG, image, v->image, img);
    if (!ac_qualifies(sd, img)) return;
    if (clears) {
        if (!c->scene_image) {
            c->scene_image = img->image;
            g_ac.reversed = clear_depth < 0.5f;
            g_ac.expected_pass = g_ac.pass_count;   /* passes in the previous frame */
            g_ac.pass_count = 0;
        } else {
            if (c->scene_image == img->image) c->locked = true;
            return;
        }
    }
    if (c->locked || (c->scene_image && c->scene_image != img->image)) return;
    g_ac.pass_count++;
    if (!ac_active(sd)) return;
    /* copy after the final pass (count unknown -> every pass) */
    if (g_ac.expected_pass && g_ac.pass_count < g_ac.expected_pass) return;
    c->pending = true;
    c->image = img->image;
    c->layout = layout;
    c->base_layer = v->base_layer;
}

void autoconv_begin_pass(StereoDevice *sd, VkCommandBuffer cb, const VkRenderPassBeginInfo *bi)
{
    if (!sd || ac_idle(sd)) return;
    stereo_mutex_lock(&sd->lock);
    ac_reset_device(sd);
    AcCb *c = ac_cb(cb);
    c->pending = false;
    AcPass *p;
    AcFb *f;
    AC_FIND(g_ac.rp, g_ac.rp_n, AC_MAX_RP, rp, bi->renderPass, p);
    AC_FIND(g_ac.fb, g_ac.fb_n, AC_MAX_FB, fb, bi->framebuffer, f);
    if (p && f && p->att >= 0) {
        VkImageView view = (uint32_t)p->att < f->count ? f->views[p->att] : VK_NULL_HANDLE;
        for (const VkBaseInStructure *n = (const VkBaseInStructure *)bi->pNext; n; n = n->pNext)
            if (n->sType == VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO) {
                const VkRenderPassAttachmentBeginInfo *ab = (const VkRenderPassAttachmentBeginInfo *)n;
                if ((uint32_t)p->att < ab->attachmentCount) view = ab->pAttachments[p->att];
            }
        float clear = 1.0f;
        if (p->clears && bi->pClearValues && (uint32_t)p->att < bi->clearValueCount)
            clear = bi->pClearValues[p->att].depthStencil.depth;
        ac_pass_begins(sd, c, view, p->final_layout, p->clears, clear);
    }
    stereo_mutex_unlock(&sd->lock);
}

void autoconv_begin_rendering(StereoDevice *sd, VkCommandBuffer cb, VkRenderingInfo *ri,
                              VkRenderingAttachmentInfo *depth_storage)
{
    if (!sd || !ri->pDepthAttachment || !ri->pDepthAttachment->imageView) return;
    /* keep depth contents so they can be read (mode can be toggled at runtime) */
    *depth_storage = *ri->pDepthAttachment;
    if (depth_storage->storeOp != VK_ATTACHMENT_STORE_OP_STORE)
        depth_storage->storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ri->pDepthAttachment = depth_storage;
    if (ac_idle(sd)) return;
    stereo_mutex_lock(&sd->lock);
    ac_reset_device(sd);
    AcCb *c = ac_cb(cb);
    c->pending = false;
    if (!(ri->flags & VK_RENDERING_SUSPENDING_BIT))
        ac_pass_begins(sd, c, depth_storage->imageView, depth_storage->imageLayout,
                       depth_storage->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR,
                       depth_storage->clearValue.depthStencil.depth);
    stereo_mutex_unlock(&sd->lock);
}

/* ── Buffers ─────────────────────────────────────────────────────────────── */
static void ac_buf_free(StereoDevice *sd, AcBuf *b)
{
    if (b->buf) sd->real.DestroyBuffer(sd->real_device, b->buf, NULL);
    if (b->mem) sd->real.FreeMemory(sd->real_device, b->mem, NULL);
    memset(b, 0, sizeof(*b));
}

static bool ac_buf_create(StereoDevice *sd, AcBuf *b, VkDeviceSize size, bool host)
{
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    memset(b, 0, sizeof(*b));
    if (sd->real.CreateBuffer(sd->real_device, &bci, NULL, &b->buf) != VK_SUCCESS) return false;
    VkMemoryRequirements mr;
    sd->real.GetBufferMemoryRequirements(sd->real_device, b->buf, &mr);
    VkPhysicalDeviceMemoryProperties mp;
    sd->si->real.GetPhysicalDeviceMemoryProperties(sd->real_physdev, &mp);
    VkMemoryPropertyFlags want = host
        ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount && type == UINT32_MAX; i++)
        if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
            type = i;
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size, .memoryTypeIndex = type,
    };
    if (type == UINT32_MAX ||
        sd->real.AllocateMemory(sd->real_device, &mai, NULL, &b->mem) != VK_SUCCESS ||
        sd->real.BindBufferMemory(sd->real_device, b->buf, b->mem, 0) != VK_SUCCESS ||
        (host && sd->real.MapMemory(sd->real_device, b->mem, 0, size, 0, &b->map) != VK_SUCCESS)) {
        ac_buf_free(sd, b);
        return false;
    }
    b->size = size;
    return true;
}

static bool ac_ensure_depth(StereoDevice *sd, VkDeviceSize need)
{
    if (g_ac.depth.buf && g_ac.depth.size >= need) return true;
    if (g_ac.depth.buf) {
        /* recorded command buffers may still reference it: retire, free later */
        if (g_ac.old_n >= AC_MAX_OLD) return false;
        g_ac.old[g_ac.old_n++] = g_ac.depth;
        memset(&g_ac.depth, 0, sizeof(g_ac.depth));
    }
    return ac_buf_create(sd, &g_ac.depth, need, false);
}

/* ── Copy, recorded into the app's command buffer ────────────────────────── */
static void ac_memory_barrier(StereoDevice *sd, VkCommandBuffer cb,
                              VkPipelineStageFlags ss, VkAccessFlags sa,
                              VkPipelineStageFlags ds, VkAccessFlags da)
{
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                           .srcAccessMask = sa, .dstAccessMask = da };
    sd->real.CmdPipelineBarrier(cb, ss, ds, 0, 1, &mb, 0, NULL, 0, NULL);
}

static void ac_image_barrier(StereoDevice *sd, VkCommandBuffer cb, VkImage image,
                             VkImageAspectFlags aspect, uint32_t base, uint32_t layers,
                             VkImageLayout from, VkImageLayout to,
                             VkPipelineStageFlags ss, VkAccessFlags sa,
                             VkPipelineStageFlags ds, VkAccessFlags da)
{
    VkImageMemoryBarrier ib = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = sa, .dstAccessMask = da,
        .oldLayout = from, .newLayout = to,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = { aspect, 0, 1, base, layers },
    };
    sd->real.CmdPipelineBarrier(cb, ss, ds, 0, 0, NULL, 0, NULL, 1, &ib);
}

static void ac_record_copy(StereoDevice *sd, AcCb *c)
{
    AcImage *img;
    AC_FIND(g_ac.img, g_ac.img_n, AC_MAX_IMG, image, c->image, img);
    if (!img || c->base_layer >= img->layers) return;

    uint32_t eyes = img->layers - c->base_layer;
    if (eyes > 2) eyes = 2;
    uint32_t stride = (img->w * img->h * ac_texel(img->format) + 3u) / 4u;   /* words */
    if (!ac_ensure_depth(sd, (VkDeviceSize)stride * 4 * 2 + 4)) return;

    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    if (img->format == VK_FORMAT_D16_UNORM_S8_UINT || img->format == VK_FORMAT_D24_UNORM_S8_UINT ||
        img->format == VK_FORMAT_D32_SFLOAT_S8_UINT)
        aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;

    ac_image_barrier(sd, c->cb, img->image, aspect, c->base_layer, eyes,
                     c->layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferImageCopy r[2];
    for (uint32_t e = 0; e < eyes; e++) {
        VkBufferImageCopy copy = {
            .bufferOffset = (VkDeviceSize)e * stride * 4,
            .imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, c->base_layer + e, 1 },
            .imageExtent = { img->w, img->h, 1 },
        };
        r[e] = copy;
    }
    sd->real.CmdCopyImageToBuffer(c->cb, img->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                  g_ac.depth.buf, eyes, r);
    uint32_t marker = (uint32_t)(g_ac.depth.size / 4) - 1;
    sd->real.CmdFillBuffer(c->cb, g_ac.depth.buf, (VkDeviceSize)marker * 4, 4, 1u);
    ac_memory_barrier(sd, c->cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    ac_image_barrier(sd, c->cb, img->image, aspect, c->base_layer, eyes,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, c->layout,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                     VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);

    g_ac.w = img->w; g_ac.h = img->h; g_ac.layers = eyes; g_ac.format = img->format;
    g_ac.stride = stride; g_ac.marker = marker;
}

void autoconv_end_pass(StereoDevice *sd, VkCommandBuffer cb)
{
    if (!sd) return;
    stereo_mutex_lock(&sd->lock);
    ac_reset_device(sd);
    AcCb *c;
    AC_FIND(g_ac.cb, g_ac.cb_n, AC_MAX_CB, cb, cb, c);
    if (c && c->pending) {
        c->pending = false;
        if (ac_active(sd))
            ac_record_copy(sd, c);
    }
    stereo_mutex_unlock(&sd->lock);
}

/* ── Compute objects ─────────────────────────────────────────────────────── */
static bool ac_gpu_init(StereoDevice *sd)
{
    if (g_ac.gpu_ok || g_ac.gpu_failed) return g_ac.gpu_ok;
    g_ac.gpu_failed = true;          /* cleared on success: only one attempt */
    VkDevice d = sd->real_device;

    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(depth_reduce_spv), .pCode = depth_reduce_spv };
    if (sd->real.CreateShaderModule(d, &smci, NULL, &g_ac.shader) != VK_SUCCESS) return false;

    VkDescriptorSetLayoutBinding bind[3];
    memset(bind, 0, sizeof(bind));
    for (uint32_t i = 0; i < 3; i++) {
        bind[i].binding = i;
        bind[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bind[i].descriptorCount = 1;
        bind[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3, .pBindings = bind };
    if (sd->real.CreateDescriptorSetLayout(d, &dslci, NULL, &g_ac.dsl) != VK_SUCCESS) return false;

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(AcPush) };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &g_ac.dsl,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    if (sd->real.CreatePipelineLayout(d, &plci, NULL, &g_ac.layout) != VK_SUCCESS) return false;

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = g_ac.shader, .pName = "main" },
        .layout = g_ac.layout };
    if (sd->real.CreateComputePipelines(d, VK_NULL_HANDLE, 1, &cpci, NULL, &g_ac.pipeline)
            != VK_SUCCESS) return false;

    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * AC_SLOTS };
    VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = AC_SLOTS, .poolSizeCount = 1, .pPoolSizes = &ps };
    if (sd->real.CreateDescriptorPool(d, &dpci, NULL, &g_ac.pool) != VK_SUCCESS) return false;

    VkCommandPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = sd->gfx_qf };
    if (sd->real.CreateCommandPool(d, &pci, NULL, &g_ac.cmd_pool) != VK_SUCCESS) return false;

    for (int i = 0; i < AC_SLOTS; i++) {
        AcSlot *sl = &g_ac.slot[i];
        VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = g_ac.cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1 };
        VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = g_ac.pool, .descriptorSetCount = 1, .pSetLayouts = &g_ac.dsl };
        if (sd->real.AllocateCommandBuffers(d, &cbai, &sl->cmd) != VK_SUCCESS ||
            sd->real.CreateFence(d, &fci, NULL, &sl->fence) != VK_SUCCESS ||
            sd->real.AllocateDescriptorSets(d, &dsai, &sl->set) != VK_SUCCESS ||
            !ac_buf_create(sd, &sl->result, sizeof(AcResult), true))
            return false;
    }
    g_ac.gpu_failed = false;
    g_ac.gpu_ok = true;
    return true;
}

/* depth_buffer_eye -> layers analysed.  Layer 0 is the left view unless flipped. */
static uint32_t ac_eye_mask(StereoDevice *sd, uint32_t layers)
{
    if (layers < 2) return 1u;
    int eye = sd->stereo.depth_eye;
    if (eye == STEREO_DEPTH_EYE_BOTH || eye == STEREO_DEPTH_EYE_MERGED) return 3u;
    return 1u << ((eye == STEREO_DEPTH_EYE_RIGHT) != sd->stereo.flip_eyes);
}

static void ac_dispatch(StereoDevice *sd, VkCommandBuffer cmd, const AcPush *pc,
                        uint32_t gx, uint32_t gy)
{
    sd->real.CmdPushConstants(cmd, g_ac.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(*pc), pc);
    sd->real.CmdDispatch(cmd, gx, gy, 1);
}

/* Replace the eye images' RGB with the depth being analysed. */
static void ac_record_view(StereoDevice *sd, VkCommandBuffer cmd, StereoSwapchain *sc, AcPush pc)
{
    VkImage image = sc->stereo_images[0];
    ac_image_barrier(sd, cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 2,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    uint32_t mask = ac_eye_mask(sd, g_ac.layers);
    for (uint32_t out = 0; out < 2; out++) {
        pc.mode = 3;
        pc.out_layer = out;
        pc.eyes = (sd->stereo.depth_eye == STEREO_DEPTH_EYE_BOTH && g_ac.layers > 1)
                  ? 1u << out : mask;
        ac_dispatch(sd, cmd, &pc, (pc.w + 7) / 8, (pc.h + 7) / 8);
        ac_memory_barrier(sd, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy r = {
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, out, 1 },
            .imageExtent = { pc.w, pc.h, 1 },
        };
        sd->real.CmdCopyBufferToImage(cmd, g_ac.vis.buf, image,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        ac_memory_barrier(sd, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }
    ac_image_barrier(sd, cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 2,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
}

static void ac_submit(StereoDevice *sd, VkQueue queue, StereoSwapchain *sc)
{
    if (!g_ac.depth.buf || !g_ac.w || !ac_gpu_init(sd)) return;
    AcSlot *sl = NULL;
    for (int i = 0; i < AC_SLOTS && !sl; i++)
        if (!g_ac.slot[i].pending) sl = &g_ac.slot[i];
    if (!sl) return;                      /* GPU is behind: skip, never wait */

    AcPush pc = {
        .w = g_ac.w, .h = g_ac.h,
        .fmt = ac_texel(g_ac.format) == 2 ? 2u :
               (g_ac.format == VK_FORMAT_X8_D24_UNORM_PACK32 ||
                g_ac.format == VK_FORMAT_D24_UNORM_S8_UINT) ? 1u : 0u,
        .reversed = g_ac.reversed, .eyes = ac_eye_mask(sd, g_ac.layers),
        .stride = g_ac.stride, .marker = g_ac.marker,
        .scale = g_ac.target > 0.0f ? g_ac.target : 0.1f,
    };

    bool view = sd->stereo.depth_view && sc && sc->stereo_images &&
                sc->app_width == pc.w && sc->app_height == pc.h;
    uint32_t bpp = 4;
    if (view) {
        switch (sc->format) {
        case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB:     pc.pack = 0; break;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32:                         pc.pack = 1; break;
        case VK_FORMAT_R16G16B16A16_SFLOAT:                  pc.pack = 2; bpp = 8; break;
        default: view = false; break;
        }
    }
    if (view) {
        VkDeviceSize need = (VkDeviceSize)pc.w * pc.h * bpp;
        if (g_ac.vis.size < need) {
            for (int i = 0; i < AC_SLOTS; i++)
                if (g_ac.slot[i].pending) return;      /* resize once idle */
            ac_buf_free(sd, &g_ac.vis);
            if (!ac_buf_create(sd, &g_ac.vis, need, false)) view = false;
        }
    }

    VkDescriptorBufferInfo bi[3] = {
        { g_ac.depth.buf, 0, VK_WHOLE_SIZE },
        { sl->result.buf, 0, VK_WHOLE_SIZE },
        { view ? g_ac.vis.buf : sl->result.buf, 0, VK_WHOLE_SIZE },
    };
    VkWriteDescriptorSet wr[3];
    memset(wr, 0, sizeof(wr));
    for (uint32_t i = 0; i < 3; i++) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = sl->set; wr[i].dstBinding = i; wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &bi[i];
    }
    sd->real.UpdateDescriptorSets(sd->real_device, 3, wr, 0, NULL);

    VkCommandBuffer cmd = sl->cmd;
    VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    sd->real.ResetCommandBuffer(cmd, 0);
    if (sd->real.BeginCommandBuffer(cmd, &begin) != VK_SUCCESS) return;
    ac_memory_barrier(sd, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
    sd->real.CmdFillBuffer(cmd, sl->result.buf, 0, 8, 0u);
    ac_memory_barrier(sd, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    sd->real.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_ac.pipeline);
    sd->real.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_ac.layout,
                                   0, 1, &sl->set, 0, NULL);

    sl->hard = sd->stereo.auto_mode != STEREO_AUTOCONV_SOFT;   /* off + view: full frame */
    if (sl->hard) {
        pc.mode = 0;
        ac_dispatch(sd, cmd, &pc, (pc.w + 7) / 8, (pc.h + 7) / 8);
    } else {
        pc.mode = 1;
        ac_dispatch(sd, cmd, &pc, (2 * (pc.w + pc.h) + 63) / 64, 1);
    }
    pc.mode = 2;                                     /* cut signature + valid flag */
    ac_dispatch(sd, cmd, &pc, AC_SIG / 64, 1);
    if (view) ac_record_view(sd, cmd, sc, pc);

    /* host reads the result; the next depth copy must wait for our reads */
    ac_memory_barrier(sd, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                      VK_ACCESS_HOST_READ_BIT);
    if (sd->real.EndCommandBuffer(cmd) != VK_SUCCESS) return;

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1, .pCommandBuffers = &cmd };
    sd->real.ResetFences(sd->real_device, 1, &sl->fence);
    if (sd->real.QueueSubmit(queue, 1, &si, sl->fence) != VK_SUCCESS) return;
    sl->pending = true;
    sl->seq = ++g_ac.seq;
    sl->key = g_ac.key;
}

/* True when most sampled interior texels changed depth at once. */
static bool ac_camera_cut(const float *sig)
{
    uint32_t valid = 0, changed = 0;
    for (int i = 0; i < AC_SIG && g_ac.has_sig; i++) {
        float a = sig[i], b = g_ac.sig[i];
        if (a <= 0.0f && b <= 0.0f) continue;
        valid++;
        if (fabsf(a - b) > 0.25f * fmaxf(a, b)) changed++;
    }
    memcpy(g_ac.sig, sig, sizeof(g_ac.sig));
    g_ac.has_sig = true;
    return valid >= AC_SIG / 4 && changed * 10 > valid * 6;
}

/* Take finished results, oldest first, without waiting. */
static void ac_collect(StereoDevice *sd)
{
    for (;;) {
        AcSlot *sl = NULL;
        for (int i = 0; i < AC_SLOTS; i++)
            if (g_ac.slot[i].pending && (!sl || g_ac.slot[i].seq < sl->seq)) sl = &g_ac.slot[i];
        if (!sl || sd->real.GetFenceStatus(sd->real_device, sl->fence) != VK_SUCCESS) return;
        sl->pending = false;
        if (sl->key != g_ac.key) continue;
        AcResult res;
        memcpy(&res, sl->result.map, sizeof(res));
        float best;
        memcpy(&best, &res.best, sizeof(best));
        if (res.valid != 1u) continue;               /* no depth copied yet */
        bool cut = !sl->hard && ac_camera_cut(res.sig);
        if (!(best > 0.0f)) continue;
        if (sl->hard || cut || !g_ac.has_current) {
            g_ac.current = best;
            g_ac.moving = false;
        }
        g_ac.target = best;
        g_ac.has_current = true;
    }
}

static void ac_apply(StereoDevice *sd)
{
    StereoConfig *cfg = &sd->stereo;
    float value = cfg->auto_multiplier / fmaxf(g_ac.current, 1.0e-7f);
    if (value < 0.0f) value = 0.0f;
    if (cfg->auto_valid && fabsf(value - g_ac.written) <= 1.0e-4f * fmaxf(value, 1.0e-4f))
        return;
    cfg->auto_value = value;
    cfg->auto_valid = true;
    g_ac.written = value;
    stereo_write_ubo(sd);
}

void autoconv_frame(StereoDevice *sd, VkQueue queue, StereoSwapchain *sc)
{
    if (!sd) return;
    stereo_mutex_lock(&sd->lock);
    ac_reset_device(sd);
    StereoConfig *cfg = &sd->stereo;
    LARGE_INTEGER now, freq;
    QueryPerformanceCounter(&now);
    QueryPerformanceFrequency(&freq);
    float dt = g_ac.last_time.QuadPart
        ? (float)((double)(now.QuadPart - g_ac.last_time.QuadPart) / (double)freq.QuadPart) : 0.016f;
    g_ac.last_time = now;

    uint32_t key = (uint32_t)cfg->auto_mode * 4u + (uint32_t)cfg->depth_eye;
    if (key != g_ac.key) {
        g_ac.key = key;
        g_ac.has_current = g_ac.moving = g_ac.has_sig = false;
    }
    if (cfg->auto_mode == STEREO_AUTOCONV_OFF && cfg->auto_valid) {
        cfg->auto_valid = false;
        stereo_write_ubo(sd);
    }

    ac_collect(sd);

    if (ac_active(sd)) {
        /* our command pool belongs to the graphics family */
        if (queue == sd->gfx_queue) {
            ac_submit(sd, queue, sc);
        } else if (!g_ac.warned) {
            STEREO_ERR("[AutoConv] present queue is not the graphics queue - unavailable");
            g_ac.warned = true;
        }
    }

    if (cfg->auto_mode != STEREO_AUTOCONV_OFF && cfg->dyn_addr && g_ac.has_current) {
        if (cfg->auto_mode == STEREO_AUTOCONV_SOFT) {
            /* hysteresis: start moving past the threshold, ease until close */
            float diff = fabsf(g_ac.target - g_ac.current) / fmaxf(g_ac.current, 1.0e-7f);
            if (diff > cfg->auto_threshold) g_ac.moving = true;
            if (g_ac.moving) {
                float alpha = cfg->auto_smoothing > 0.0f ? 1.0f - expf(-dt / cfg->auto_smoothing) : 1.0f;
                g_ac.current += (g_ac.target - g_ac.current) * alpha;
                if (diff < 0.01f) g_ac.moving = false;
            }
        }
        ac_apply(sd);
    }
    stereo_mutex_unlock(&sd->lock);
}

void autoconv_destroy(StereoDevice *sd)
{
    if (!sd || g_ac.dev != sd->real_device) return;
    VkDevice d = sd->real_device;
    sd->real.DeviceWaitIdle(d);
    for (int i = 0; i < AC_SLOTS; i++) {
        if (g_ac.slot[i].fence) sd->real.DestroyFence(d, g_ac.slot[i].fence, NULL);
        ac_buf_free(sd, &g_ac.slot[i].result);
    }
    if (g_ac.cmd_pool) sd->real.DestroyCommandPool(d, g_ac.cmd_pool, NULL);
    if (g_ac.pool)     sd->real.DestroyDescriptorPool(d, g_ac.pool, NULL);
    if (g_ac.pipeline) sd->real.DestroyPipeline(d, g_ac.pipeline, NULL);
    if (g_ac.layout)   sd->real.DestroyPipelineLayout(d, g_ac.layout, NULL);
    if (g_ac.dsl)      sd->real.DestroyDescriptorSetLayout(d, g_ac.dsl, NULL);
    if (g_ac.shader)   sd->real.DestroyShaderModule(d, g_ac.shader, NULL);
    ac_buf_free(sd, &g_ac.vis);
    ac_buf_free(sd, &g_ac.depth);
    for (uint32_t i = 0; i < g_ac.old_n; i++) ac_buf_free(sd, &g_ac.old[i]);
    memset(&g_ac, 0, sizeof(g_ac));
}

/* ── Intercepts ──────────────────────────────────────────────────────────── */
static StereoDevice *ac_any_device(void)
{
    extern StereoDevice g_devices[];
    extern uint32_t g_device_count;
    for (uint32_t i = 0; i < g_device_count; i++)
        if (g_devices[i].real_device) return &g_devices[i];
    return NULL;
}

VKAPI_ATTR VkResult VKAPI_CALL
stereo_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo *bi)
{
    StereoDevice *sd = ac_any_device();
    if (!sd) return VK_ERROR_DEVICE_LOST;
    stereo_mutex_lock(&sd->lock);
    AcCb *c;
    AC_FIND(g_ac.cb, g_ac.cb_n, AC_MAX_CB, cb, cb, c);
    if (c) { c->scene_image = VK_NULL_HANDLE; c->locked = c->pending = false; }
    stereo_mutex_unlock(&sd->lock);
    return sd->real.BeginCommandBuffer(cb, bi);
}

VKAPI_ATTR void VKAPI_CALL
stereo_CmdEndRenderPass2(VkCommandBuffer cb, const VkSubpassEndInfo *info)
{
    StereoDevice *sd = ac_any_device();
    if (!sd) return;
    PFN_vkCmdEndRenderPass2 fn = (PFN_vkCmdEndRenderPass2)
        sd->real.GetDeviceProcAddr(sd->real_device, "vkCmdEndRenderPass2");
    if (!fn)
        fn = (PFN_vkCmdEndRenderPass2)
            sd->real.GetDeviceProcAddr(sd->real_device, "vkCmdEndRenderPass2KHR");
    if (!fn) return;
    fn(cb, info);
    autoconv_end_pass(sd, cb);
}
