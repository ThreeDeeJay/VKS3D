/*
 * autoconverge.c - depth-buffer driven auto-convergence
 *
 * The shader patch applies  clip.x += eye * (w - convergence), so convergence is
 * the view distance of the screen plane.  For a perspective projection 1/w is
 * proportional to d (reversed-Z) or (1 - d) (standard Z), hence:
 *     convergence = autoconvergence_multiplier / nearest_closeness
 * (the multiplier is roughly the game's near-plane distance).
 *
 * Flow: after the LAST full-resolution scene depth pass of a frame (predicted from
 * the previous frame), copy its depth into a host-visible buffer (inside the
 * app's own command buffer) followed by a "complete" marker.  A worker thread
 * scans the buffer; the result is applied at the next present, i.e. one or two
 * frames after the depth was drawn.
 *
 * Not covered: multisampled depth, devices without buffer device address.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <emmintrin.h>
#include "stereo_icd.h"
#include "autoconverge.h"

#define AC_MAX_IMG   256
#define AC_MAX_VIEW  1024
#define AC_MAX_RP    4096
#define AC_MAX_FB    1024
#define AC_MAX_CB    256
#define AC_MAX_OLD   16
#define AC_SIG_ROWS  8
#define AC_SIG_COLS  32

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

static struct {
    VkDevice        dev;
    AcImage         img[AC_MAX_IMG];   uint32_t img_n;
    AcView          view[AC_MAX_VIEW]; uint32_t view_n;
    AcPass          rp[AC_MAX_RP];     uint32_t rp_n;
    AcFb            fb[AC_MAX_FB];     uint32_t fb_n;
    AcCb            cb[AC_MAX_CB];     uint32_t cb_n;

    VkBuffer        buf;    VkDeviceMemory mem;    uint8_t *map;    VkDeviceSize cap;
    VkBuffer        old_buf[AC_MAX_OLD]; VkDeviceMemory old_mem[AC_MAX_OLD]; uint32_t old_n;

    uint32_t        w, h, layers;
    uint32_t        seen_w, seen_h;            /* swapchain size a scene depth was seen at */
    uint32_t        pass_count, expected_pass; /* qualifying passes: this / last frame     */
    uint32_t        result_seq, generation;
    float           target;
    VkFormat        format;
    bool            reversed;
    uint32_t        idle_frames;

    float           current;        /* closeness currently applied (before multiplier) */
    bool            has_current, moving;
    int             last_mode;
    LARGE_INTEGER   last_time;
    float           written;
    bool            warned;
} g_ac;

typedef struct {
    const uint8_t *map;          /* NULL = nothing to do */
    size_t         cap;
    uint32_t       w, h, layers, eye_mask, generation;
    VkFormat       format;
    bool           reversed, hard;
} AcJob;

static struct {
    HANDLE           thread, wake, stop;
    CRITICAL_SECTION cs;
    bool             busy_init;
    AcJob            job;
    float            best;       /* result: nearest closeness, <= 0 = none */
    bool             cut;
    uint32_t         seq, generation;
} g_wk;

static void ac_worker_stop(void)
{
    if (!g_wk.thread) return;
    SetEvent(g_wk.stop);
    WaitForSingleObject(g_wk.thread, INFINITE);
    CloseHandle(g_wk.thread); CloseHandle(g_wk.wake); CloseHandle(g_wk.stop);
    DeleteCriticalSection(&g_wk.cs);
    memset(&g_wk, 0, sizeof(g_wk));
}

static void ac_reset_device(StereoDevice *sd)
{
    if (g_ac.dev == sd->real_device) return;
    ac_worker_stop();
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
    if (ac_texel(img->format) == 2 && (img->w & 1)) return false;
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

/* While off, passes only need inspecting until a depth buffer has been seen. */
static bool ac_idle(StereoDevice *sd)
{
    uint32_t sw, sh;
    return sd->stereo.auto_mode == STEREO_AUTOCONV_OFF &&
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
        } else {
            if (c->scene_image == img->image) c->locked = true;
            return;
        }
    }
    if (c->locked || (c->scene_image && c->scene_image != img->image)) return;
    g_ac.pass_count++;
    if (sd->stereo.auto_mode == STEREO_AUTOCONV_OFF) return;
    /* copy once: after the final pass (unknown on the first frame -> every pass) */
    if (g_ac.expected_pass && g_ac.pass_count != g_ac.expected_pass) return;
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

/* ── Readback buffer ─────────────────────────────────────────────────────── */
static bool ac_ensure_buffer(StereoDevice *sd, VkDeviceSize need)
{
    if (g_ac.buf && g_ac.cap >= need) return true;
    if (g_ac.buf) {
        /* recorded command buffers may still reference it: retire, free later */
        if (g_ac.old_n >= AC_MAX_OLD) return false;
        g_ac.old_buf[g_ac.old_n] = g_ac.buf;
        g_ac.old_mem[g_ac.old_n++] = g_ac.mem;
        g_ac.buf = VK_NULL_HANDLE; g_ac.mem = VK_NULL_HANDLE; g_ac.map = NULL; g_ac.cap = 0;
    }
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = need,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (sd->real.CreateBuffer(sd->real_device, &bci, NULL, &buf) != VK_SUCCESS) return false;
    VkMemoryRequirements mr;
    sd->real.GetBufferMemoryRequirements(sd->real_device, buf, &mr);
    VkPhysicalDeviceMemoryProperties mp;
    sd->si->real.GetPhysicalDeviceMemoryProperties(sd->real_physdev, &mp);
    VkMemoryPropertyFlags base = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryPropertyFlags want[2] = { base | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, base };
    uint32_t type = UINT32_MAX;
    for (int k = 0; k < 2 && type == UINT32_MAX; k++)
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want[k]) == want[k]) {
                type = i; break;
            }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size, .memoryTypeIndex = type,
    };
    void *map = NULL;
    if (type == UINT32_MAX ||
        sd->real.AllocateMemory(sd->real_device, &mai, NULL, &mem) != VK_SUCCESS ||
        sd->real.BindBufferMemory(sd->real_device, buf, mem, 0) != VK_SUCCESS ||
        sd->real.MapMemory(sd->real_device, mem, 0, need, 0, &map) != VK_SUCCESS) {
        sd->real.DestroyBuffer(sd->real_device, buf, NULL);
        if (mem) sd->real.FreeMemory(sd->real_device, mem, NULL);
        return false;
    }
    memset(map, 0xFF, (size_t)need);                 /* 0xFF = "no depth"    */
    memset((uint8_t *)map + need - 4, 0, 4);         /* completion marker     */
    g_ac.buf = buf; g_ac.mem = mem; g_ac.map = map; g_ac.cap = need;
    return true;
}

static void ac_add_region(VkBufferImageCopy *r, uint32_t *n, const AcImage *img, uint32_t layer,
                          uint32_t eye, uint32_t x, uint32_t y, uint32_t w, uint32_t h)
{
    uint32_t texel = ac_texel(img->format);
    VkBufferImageCopy c = {
        .bufferOffset = ((VkDeviceSize)eye * img->w * img->h + (VkDeviceSize)y * img->w + x) * texel,
        .bufferRowLength = img->w,
        .bufferImageHeight = img->h,
        .imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, layer, 1 },
        .imageOffset = { (int32_t)x, (int32_t)y, 0 },
        .imageExtent = { w, h, 1 },
    };
    r[(*n)++] = c;
}

/* depth_buffer_eye -> layers to read.  Layer 0 is the left view unless flipped. */
static uint32_t ac_eye_mask(StereoDevice *sd, uint32_t layers)
{
    if (layers < 2) return 1u;
    int eye = sd->stereo.depth_eye;          /* 0 both, 1 left, 2 right */
    if (!eye) return 3u;
    return 1u << ((eye == 2) != sd->stereo.flip_eyes);
}

static void ac_record_copy(StereoDevice *sd, AcCb *c)
{
    AcImage *img;
    AC_FIND(g_ac.img, g_ac.img_n, AC_MAX_IMG, image, c->image, img);
    if (!img || c->base_layer >= img->layers) return;
    VkDeviceSize need = (VkDeviceSize)img->w * img->h * 4 * 2 + 4;
    if (!ac_ensure_buffer(sd, need)) return;

    uint32_t eyes = img->layers - c->base_layer;
    if (eyes > 2) eyes = 2;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    if (img->format == VK_FORMAT_D16_UNORM_S8_UINT || img->format == VK_FORMAT_D24_UNORM_S8_UINT ||
        img->format == VK_FORMAT_D32_SFLOAT_S8_UINT)
        aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;

    VkImageMemoryBarrier ib = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = c->layout,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img->image,
        .subresourceRange = { aspect, 0, 1, c->base_layer, eyes },
    };
    sd->real.CmdPipelineBarrier(c->cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &ib);

    VkBufferImageCopy r[2 * (4 + AC_SIG_ROWS)];
    uint32_t n = 0;
    uint32_t mask = ac_eye_mask(sd, eyes);
    uint32_t first = (mask & 1u) ? 0u : 1u;
    for (uint32_t e = 0; e < eyes; e++) {
        if (!(mask & (1u << e))) continue;
        uint32_t layer = c->base_layer + e;
        if (sd->stereo.auto_mode == STEREO_AUTOCONV_HARD) {
            ac_add_region(r, &n, img, layer, e, 0, 0, img->w, img->h);
        } else {
            ac_add_region(r, &n, img, layer, e, 0, 0, img->w, 1);
            ac_add_region(r, &n, img, layer, e, 0, img->h - 1, img->w, 1);
            /* 2 px wide columns keep D16 buffer offsets 4-byte aligned */
            ac_add_region(r, &n, img, layer, e, 0, 0, 2, img->h);
            ac_add_region(r, &n, img, layer, e, (img->w - 2) & ~1u, 0, 2, img->h);
            if (e == first) /* interior rows: camera-cut detection */
                for (uint32_t k = 0; k < AC_SIG_ROWS; k++)
                    ac_add_region(r, &n, img, layer, e, 0, (k + 1) * img->h / (AC_SIG_ROWS + 1), img->w, 1);
        }
    }
    sd->real.CmdCopyImageToBuffer(c->cb, img->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                  g_ac.buf, n, r);

    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
    };
    sd->real.CmdPipelineBarrier(c->cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    sd->real.CmdFillBuffer(c->cb, g_ac.buf, g_ac.cap - 4, 4, 1u);
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    sd->real.CmdPipelineBarrier(c->cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);

    ib.srcAccessMask = 0;
    ib.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    ib.newLayout = c->layout;
    sd->real.CmdPipelineBarrier(c->cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &ib);

    g_ac.w = img->w; g_ac.h = img->h; g_ac.layers = eyes; g_ac.format = img->format;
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
        if (sd->stereo.auto_mode != STEREO_AUTOCONV_OFF)
            ac_record_copy(sd, c);
    }
    stereo_mutex_unlock(&sd->lock);
}

/* ── Analysis (worker thread) ────────────────────────────────────────────── */
/* Closeness (proportional to 1/w) of one texel; -1 = sky / unwritten / UI. */
static inline float ac_closeness(const AcJob *j, const uint8_t *p)
{
    float d;
    if (ac_texel(j->format) == 2) {
        uint16_t v; memcpy(&v, p, 2); d = (float)v / 65535.0f;
    } else if (j->format == VK_FORMAT_X8_D24_UNORM_PACK32 || j->format == VK_FORMAT_D24_UNORM_S8_UINT) {
        uint32_t v; memcpy(&v, p, 4); d = (float)(v & 0xFFFFFFu) / 16777215.0f;
    } else {
        memcpy(&d, p, 4);
    }
    float c = j->reversed ? d : 1.0f - d;
    return (c > 1.0e-7f && c < 0.999999f) ? c : -1.0f; /* NaN fails both */
}

/* Max closeness over a contiguous run of texels, 4 at a time for 32-bit formats. */
static float ac_scan_run(const AcJob *j, const uint8_t *p, size_t n, float best)
{
    uint32_t texel = ac_texel(j->format);
    size_t i = 0;
    if (texel == 4) {
        bool d24 = j->format == VK_FORMAT_X8_D24_UNORM_PACK32 || j->format == VK_FORMAT_D24_UNORM_S8_UINT;
        const __m128  lo = _mm_set1_ps(1.0e-7f), hi = _mm_set1_ps(0.999999f);
        const __m128  one = _mm_set1_ps(1.0f), scale = _mm_set1_ps(1.0f / 16777215.0f);
        const __m128i m24 = _mm_set1_epi32(0xFFFFFF);
        __m128 acc = _mm_set1_ps(best);
        for (; i + 4 <= n; i += 4) {
            __m128i raw = _mm_loadu_si128((const __m128i *)(p + i * 4));
            __m128 d = d24 ? _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(raw, m24)), scale)
                           : _mm_castsi128_ps(raw);
            __m128 c = j->reversed ? d : _mm_sub_ps(one, d);
            __m128 ok = _mm_and_ps(_mm_cmpgt_ps(c, lo), _mm_cmplt_ps(c, hi));
            acc = _mm_max_ps(acc, _mm_and_ps(c, ok));
        }
        float t[4];
        _mm_storeu_ps(t, acc);
        for (int k = 0; k < 4; k++) if (t[k] > best) best = t[k];
    }
    for (; i < n; i++) {
        float c = ac_closeness(j, p + i * texel);
        if (c > best) best = c;
    }
    return best;
}

static float ac_scan(const AcJob *j)
{
    uint32_t texel = ac_texel(j->format), w = j->w, h = j->h;
    float best = -1.0f;
    for (uint32_t e = 0; e < j->layers; e++) {
        if (!(j->eye_mask & (1u << e))) continue;
        const uint8_t *base = j->map + (size_t)e * w * h * texel;
        if (j->hard) {
            best = ac_scan_run(j, base, (size_t)w * h, best);
        } else {
            best = ac_scan_run(j, base, w, best);
            best = ac_scan_run(j, base + (size_t)(h - 1) * w * texel, w, best);
            for (uint32_t y = 0; y < h; y++) {
                const uint8_t *row = base + (size_t)y * w * texel;
                best = ac_scan_run(j, row, 1, best);
                best = ac_scan_run(j, row + (size_t)(w - 1) * texel, 1, best);
            }
        }
    }
    return best;
}

/* True when most sampled interior texels changed depth at once. */
static bool ac_camera_cut(const AcJob *j, float *prev, bool *has_prev)
{
    uint32_t texel = ac_texel(j->format), valid = 0, changed = 0;
    size_t eye_off = (j->eye_mask & 1u) ? 0 : (size_t)j->w * j->h * texel;
    for (uint32_t k = 0; k < AC_SIG_ROWS; k++) {
        uint32_t y = (k + 1) * j->h / (AC_SIG_ROWS + 1);
        for (uint32_t i = 0; i < AC_SIG_COLS; i++) {
            uint32_t x = (2 * i + 1) * j->w / (2 * AC_SIG_COLS);
            float c = ac_closeness(j, j->map + eye_off + ((size_t)y * j->w + x) * texel);
            float old = prev[k * AC_SIG_COLS + i];
            prev[k * AC_SIG_COLS + i] = c;
            if (!*has_prev || (c < 0.0f && old < 0.0f)) continue;
            valid++;
            float a = c < 0.0f ? 0.0f : c, b = old < 0.0f ? 0.0f : old;
            if (fabsf(a - b) > 0.25f * fmaxf(a, b)) changed++;
        }
    }
    *has_prev = true;
    return valid >= AC_SIG_ROWS * AC_SIG_COLS / 4 && changed * 10 > valid * 6;
}

static DWORD WINAPI ac_worker(LPVOID unused)
{
    (void)unused;
    float sig[AC_SIG_ROWS * AC_SIG_COLS] = {0};
    bool has_sig = false;
    uint32_t generation = 0;
    HANDLE ev[2] = { g_wk.stop, g_wk.wake };
    for (;;) {
        if (WaitForMultipleObjects(2, ev, FALSE, 1) == WAIT_OBJECT_0) break;
        EnterCriticalSection(&g_wk.cs);
        AcJob j = g_wk.job;
        LeaveCriticalSection(&g_wk.cs);
        if (!j.map) continue;
        volatile LONG *marker = (volatile LONG *)(j.map + j.cap - 4);
        /* clear before scanning, so a copy landing meanwhile is not lost */
        if (InterlockedExchange(marker, 0) != 1) continue;
        if (j.generation != generation) { generation = j.generation; has_sig = false; }
        float best = ac_scan(&j);
        bool cut = !j.hard && ac_camera_cut(&j, sig, &has_sig);
        EnterCriticalSection(&g_wk.cs);
        g_wk.best = best; g_wk.cut = cut; g_wk.generation = j.generation; g_wk.seq++;
        LeaveCriticalSection(&g_wk.cs);
    }
    return 0;
}

static bool ac_worker_start(void)
{
    if (g_wk.thread) return true;
    InitializeCriticalSection(&g_wk.cs);
    g_wk.wake = CreateEventA(NULL, FALSE, FALSE, NULL);
    g_wk.stop = CreateEventA(NULL, TRUE, FALSE, NULL);
    g_wk.thread = CreateThread(NULL, 0, ac_worker, NULL, 0, NULL);
    if (g_wk.thread) return true;
    CloseHandle(g_wk.wake); CloseHandle(g_wk.stop);
    DeleteCriticalSection(&g_wk.cs);
    return false;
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

void autoconv_frame(StereoDevice *sd)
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

    g_ac.expected_pass = g_ac.pass_count;
    g_ac.pass_count = 0;

    if ((int)cfg->auto_mode != g_ac.last_mode) {
        g_ac.last_mode = (int)cfg->auto_mode;
        g_ac.has_current = g_ac.moving = false;
        g_ac.generation++;                 /* discard results of the old mode */
    }
    if (cfg->auto_mode == STEREO_AUTOCONV_OFF) {
        if (g_wk.thread) {
            EnterCriticalSection(&g_wk.cs);
            g_wk.job.map = NULL;
            LeaveCriticalSection(&g_wk.cs);
        }
        if (cfg->auto_valid) { cfg->auto_valid = false; stereo_write_ubo(sd); }
        goto done;
    }
    if (!cfg->dyn_addr) {
        if (!g_ac.warned) STEREO_ERR("[AutoConv] needs buffer device address - unavailable");
        g_ac.warned = true;
        goto done;
    }
    if (!g_ac.map || !g_ac.w || !ac_worker_start()) goto done;

    AcJob job = {
        .map = g_ac.map, .cap = (size_t)g_ac.cap,
        .w = g_ac.w, .h = g_ac.h, .layers = g_ac.layers,
        .eye_mask = ac_eye_mask(sd, g_ac.layers), .generation = g_ac.generation,
        .format = g_ac.format, .reversed = g_ac.reversed,
        .hard = cfg->auto_mode == STEREO_AUTOCONV_HARD,
    };
    EnterCriticalSection(&g_wk.cs);
    g_wk.job = job;
    float best = g_wk.best;
    bool cut = g_wk.cut;
    bool fresh = g_wk.seq != g_ac.result_seq && g_wk.generation == g_ac.generation;
    g_ac.result_seq = g_wk.seq;
    LeaveCriticalSection(&g_wk.cs);
    SetEvent(g_wk.wake);

    if (fresh && best > 0.0f) {
        if (job.hard || cut || !g_ac.has_current) {
            g_ac.current = best;
            g_ac.moving = false;
        }
        g_ac.target = best;
        g_ac.has_current = true;
    }
    if (g_ac.has_current && !job.hard) {
        /* hysteresis: start moving past the threshold, ease until close */
        float diff = fabsf(g_ac.target - g_ac.current) / fmaxf(g_ac.current, 1.0e-7f);
        if (diff > cfg->auto_threshold) g_ac.moving = true;
        if (g_ac.moving) {
            float alpha = cfg->auto_smoothing > 0.0f ? 1.0f - expf(-dt / cfg->auto_smoothing) : 1.0f;
            g_ac.current += (g_ac.target - g_ac.current) * alpha;
            if (diff < 0.01f) g_ac.moving = false;
        }
    }
    if (g_ac.has_current) ac_apply(sd);
done:
    stereo_mutex_unlock(&sd->lock);
}

void autoconv_destroy(StereoDevice *sd)
{
    if (!sd || g_ac.dev != sd->real_device) return;
    ac_worker_stop();          /* before the mapped memory goes away */
    if (g_ac.buf) {
        sd->real.DestroyBuffer(sd->real_device, g_ac.buf, NULL);
        sd->real.FreeMemory(sd->real_device, g_ac.mem, NULL);
    }
    for (uint32_t i = 0; i < g_ac.old_n; i++) {
        sd->real.DestroyBuffer(sd->real_device, g_ac.old_buf[i], NULL);
        sd->real.FreeMemory(sd->real_device, g_ac.old_mem[i], NULL);
    }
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
