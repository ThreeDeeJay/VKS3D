/*
 * present_alt.c — Alternative stereo presentation modes + hotkeys
 *
 * Image-space stereo (SBS / TAB / Interlaced)
 * ────────────────────────────────────────────
 * gl_ViewIndex injection is non-functional on NVIDIA 426.06 for all shader
 * stages tested (VS, GS, synthesized TES).  Both rendered layers are
 * therefore identical.  Instead of relying on per-vertex binocular offsets,
 * compose_present applies a horizontal pixel shift to layer 0:
 *
 *   Left  eye (left  SBS half): sample from src[x + shift_px]
 *                                → content appears shifted left  (camera moved right)
 *   Right eye (right SBS half): sample from src[x - shift_px]
 *                                → content appears shifted right (camera moved left)
 *
 * shift_px = separation * scene_width / 2
 *
 * This creates genuine binocular disparity (both eyes see different images)
 * at uniform depth (screen-plane stereo, no per-depth variation).
 * The separation hotkeys (Ctrl+F3/F4) adjust shift_px in real time.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "stereo_icd.h"
#include "present_alt.h"
#include "autoconverge.h"
#include <mmsystem.h>
#pragma comment(lib, "winmm.lib")
#include "ini.h"

/* ═══════════════════════════════════════════════════════════════════════════
 * Minimal D3D9 interface definitions (no d3d9.h required)
 * ═══════════════════════════════════════════════════════════════════════════ */

#define D3DFMT_X8R8G8B8      22
#define D3DFMT_A8R8G8B8      21
#define D3DSWAPEFFECT_DISCARD 1
#define D3DPOOL_DEFAULT       0
#define D3DPOOL_SYSTEMMEM     2
#define D3DCREATE_HARDWARE_VERTEXPROCESSING 0x40
#define D3DCREATE_MULTITHREADED             0x4
#define D3DADAPTER_DEFAULT    0
#define D3DDEVTYPE_HAL        1
#define D3DPRESENT_INTERVAL_IMMEDIATE 0x80000000

typedef struct D3DPRESENT_PARAMETERS_ {
    UINT    BackBufferWidth, BackBufferHeight;
    UINT    BackBufferFormat;
    UINT    BackBufferCount;
    UINT    MultiSampleType;
    DWORD   MultiSampleQuality;
    UINT    SwapEffect;
    HWND    hDeviceWindow;
    BOOL    Windowed;
    BOOL    EnableAutoDepthStencil;
    UINT    AutoDepthStencilFormat;
    DWORD   Flags;
    UINT    FullScreen_RefreshRateInHz;
    UINT    PresentationInterval;
} D3DPP;

typedef struct { int left, top, right, bottom; } D3DRECT_;
typedef struct { UINT Width, Height; } D3DSURFACE_DESC_;
typedef struct { void *pBits; INT Pitch; } D3DLOCKED_RECT_;

#define D3D9EX_CreateDeviceEx    20
#define D3DDEV9_Release              2
#define D3DDEV9_Reset               16
#define D3DDEV9_Present             17
#define D3DDEV9_GetBackBuffer       18
#define D3DDEV9_StretchRect         34
#define D3DDEV9_CreateOffscreenPlainSurface 36
#define D3DSURF_QueryInterface  0
#define D3DSURF_Release         2
#define D3DSURF_LockRect       13
#define D3DSURF_UnlockRect     14

/* ═══════════════════════════════════════════════════════════════════════════
 * NVAPI additions for DX9 direct mode
 * ═══════════════════════════════════════════════════════════════════════════ */

#define NvID_StereoSetDriverMode  0x5E8F1974u
#define NvID_StereoSetActiveEye   0x96EEA9F8u
#define NvID_StereoIsActivated    0x1FB0BC30u

#define NV_STEREO_MODE_AUTOMATIC  0
#define NV_STEREO_MODE_DIRECT     2
#define NV_STEREO_EYE_RIGHT       1
#define NV_STEREO_EYE_LEFT        2

typedef void* (*PFN_NvQI_t)(unsigned);
static PFN_NvQI_t s_nvQI_alt = NULL;
static inline void* nv_q(unsigned id)
{ return s_nvQI_alt ? s_nvQI_alt(id) : NULL; }

typedef int (*PFN_NvInt)(int);
typedef int (*PFN_NvHandleEye)(void*, int);

/* ═══════════════════════════════════════════════════════════════════════════
 * DXGI / D3D11 minimal definitions for compose mode
 * ═══════════════════════════════════════════════════════════════════════════ */

#ifndef DXGI_FORMAT_B8G8R8A8_UNORM
#define DXGI_FORMAT_B8G8R8A8_UNORM 87
#define DXGI_FORMAT_R8G8B8A8_UNORM 28
#endif
#define DXGI_USAGE_RENDER_TARGET_OUTPUT 0x20

static const GUID kIID_IDXGIDevice =
    {0x54EC77FA,0x1377,0x44E6,{0x8C,0x32,0x88,0xFD,0x5F,0x44,0xC8,0x4C}};
static const GUID kIID_IDXGIFactory2 =
    {0x50C83A1C,0xE072,0x4C48,{0x87,0xB0,0x36,0x30,0xFA,0x36,0xA6,0xD0}};
static const GUID kIID_ID3D11Tex2D =
    {0x6F15AAF2,0xD208,0x4E89,{0x9A,0xB4,0x48,0x95,0x35,0xD3,0x4F,0x9C}};

#define DXGI2_CREATESWAP_HWND_IDX  15
#define D3D11CTX_UpdateSubresource 48

typedef struct DXGI_SWAP_CHAIN_DESC1_ {
    UINT   Width, Height;
    UINT   Format;
    BOOL   Stereo;
    struct { UINT Count, Quality; } SampleDesc;
    UINT   BufferUsage;
    UINT   BufferCount;
    UINT   Scaling;
    UINT   SwapEffect;
    UINT   AlphaMode;
    UINT   Flags;
} DXGI_SCD1_;

/* ═══════════════════════════════════════════════════════════════════════════
 * Vulkan CPU staging helpers
 * ═══════════════════════════════════════════════════════════════════════════ */

static uint32_t find_mem_type(StereoDevice *sd, uint32_t bits, VkMemoryPropertyFlags props)
{
    VkPhysicalDeviceMemoryProperties mp;
    sd->si->real.GetPhysicalDeviceMemoryProperties(sd->real_physdev, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & props) == props)
            return i;
    return UINT32_MAX;
}

VkResult alt_alloc_stereo_image(StereoDevice *sd, StereoSwapchain *sc,
                                VkImage *out_image, VkDeviceMemory *out_mem)
{
    VkImageCreateInfo ici = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = sc->format,
        .extent        = { sc->app_width, sc->app_height, 1 },
        .mipLevels     = 1,
        .arrayLayers   = 2,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                         VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkResult res = sd->real.CreateImage(sd->real_device, &ici, NULL, out_image);
    if (res != VK_SUCCESS) return res;

    VkMemoryRequirements mr;
    sd->real.GetImageMemoryRequirements(sd->real_device, *out_image, &mr);
    uint32_t mt = find_mem_type(sd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        sd->real.DestroyImage(
            sd->real_device,
            *out_image,
            NULL);
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    VkMemoryAllocateInfo mai = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = mr.size,
        .memoryTypeIndex = mt,
    };
    res = sd->real.AllocateMemory(sd->real_device, &mai, NULL, out_mem);
    if (res != VK_SUCCESS) {
        sd->real.DestroyImage(
            sd->real_device,
            *out_image,
            NULL);
        return res;
    }
    res = sd->real.BindImageMemory(sd->real_device, *out_image, *out_mem, 0);
    if (res != VK_SUCCESS) {
        sd->real.FreeMemory(sd->real_device, *out_mem, NULL);
        sd->real.DestroyImage(
            sd->real_device,
            *out_image,
            NULL);
    }
    return res;
}

VkResult alt_cpu_staging_init(StereoDevice *sd, StereoSwapchain *sc)
{
    if (sc->cpu_ok) return VK_SUCCESS;

    uint32_t eye_bytes = sc->app_width * sc->app_height * 4;
    sc->cpu_eye_bytes  = eye_bytes;
    VkDeviceSize total = (VkDeviceSize)eye_bytes * 2;

    VkBufferCreateInfo bci = {
        .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size        = total,
        .usage       = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult res = sd->real.CreateBuffer(sd->real_device, &bci, NULL, &sc->cpu_buf);
    if (res != VK_SUCCESS) return res;

    VkMemoryRequirements mr;
    sd->real.GetBufferMemoryRequirements(sd->real_device, sc->cpu_buf, &mr);
    uint32_t mt = find_mem_type(sd, mr.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX) {
        sd->real.DestroyBuffer(sd->real_device, sc->cpu_buf, NULL);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size, .memoryTypeIndex = mt,
    };
    res = sd->real.AllocateMemory(sd->real_device, &mai, NULL, &sc->cpu_mem);
    if (res != VK_SUCCESS) {
        sd->real.DestroyBuffer(sd->real_device, sc->cpu_buf, NULL);
        return res;
    }

    sd->real.BindBufferMemory(sd->real_device, sc->cpu_buf, sc->cpu_mem, 0);
    sd->real.MapMemory(sd->real_device, sc->cpu_mem, 0, total, 0, &sc->cpu_map);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = sd->gfx_qf,
    };
    sd->real.CreateCommandPool(sd->real_device, &cpci, NULL, &sc->cpu_pool);
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = sc->cpu_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    sd->real.AllocateCommandBuffers(sd->real_device, &cbai, &sc->cpu_cmd);

    VkFenceCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT,
    };
    sd->real.CreateFence(sd->real_device, &fci, NULL, &sc->cpu_fence);

    sc->cpu_ok = true;
    STEREO_LOG("CPU staging init: %u bytes/eye (%ux%u)", eye_bytes,
               sc->app_width, sc->app_height);
    return VK_SUCCESS;
}

void alt_cpu_staging_destroy(StereoDevice *sd, StereoSwapchain *sc)
{
    if (!sc->cpu_ok) return;
    if (sc->cpu_fence) sd->real.DestroyFence(sd->real_device, sc->cpu_fence, NULL);
    if (sc->cpu_pool)  sd->real.DestroyCommandPool(sd->real_device, sc->cpu_pool, NULL);
    if (sc->cpu_map)   sd->real.UnmapMemory(sd->real_device, sc->cpu_mem);
    if (sc->cpu_buf)   sd->real.DestroyBuffer(sd->real_device, sc->cpu_buf, NULL);
    if (sc->cpu_mem)   sd->real.FreeMemory(sd->real_device, sc->cpu_mem, NULL);
    sc->cpu_ok = false;
}

VkResult alt_cpu_readback(StereoDevice *sd, StereoSwapchain *sc,
                          VkQueue queue,
                          uint32_t wait_sem_count,
                          const VkSemaphore *wait_sems,
                          VkImageLayout layout_in)
{
    if (!sc->cpu_ok) return VK_ERROR_INITIALIZATION_FAILED;

    /* gl_ViewIndex is broken on 426.06 — both layers are identical.
     * Read only layer 0; compose_present applies image-space stereo shift. */
    uint32_t layer_count =
        (sd->stereo.multiview &&
         sd->multiview_pass_exists &&
         !sd->stereo.shader_objects_mono) ? 2 : 1;

    sd->real.ResetFences(sd->real_device, 1, &sc->cpu_fence);
    sd->real.ResetCommandBuffer(sc->cpu_cmd, 0);

    VkCommandBufferBeginInfo begin = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    sd->real.BeginCommandBuffer(sc->cpu_cmd, &begin);

    VkImageMemoryBarrier b0 = {
        .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask       = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .dstAccessMask       = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout           = layout_in,
        .newLayout           = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image               = sc->stereo_images[0],
        .subresourceRange    = {
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layer_count
        },
    };
    sd->real.CmdPipelineBarrier(sc->cpu_cmd,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, NULL, 0, NULL, 1, &b0);

    VkBufferImageCopy regions[2] = {
        {
            .bufferOffset      = 0,
            .bufferRowLength   = sc->app_width,
            .bufferImageHeight = sc->app_height,
            .imageSubresource  = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageOffset       = {0, 0, 0},
            .imageExtent       = { sc->app_width, sc->app_height, 1 },
        },
        {
            .bufferOffset      = sc->cpu_eye_bytes,
            .bufferRowLength   = sc->app_width,
            .bufferImageHeight = sc->app_height,
            .imageSubresource  = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1 },
            .imageOffset       = {0, 0, 0},
            .imageExtent       = { sc->app_width, sc->app_height, 1 },
        },
    };
    sd->real.CmdCopyImageToBuffer(sc->cpu_cmd, sc->stereo_images[0],
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sc->cpu_buf,
        layer_count, regions);

    VkImageMemoryBarrier b1 = b0;
    b1.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b1.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    b1.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b1.newLayout     = layout_in;
    b1.subresourceRange.layerCount = layer_count;
    sd->real.CmdPipelineBarrier(sc->cpu_cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        0, 0, NULL, 0, NULL, 1, &b1);

    sd->real.EndCommandBuffer(sc->cpu_cmd);

    VkPipelineStageFlags *masks = NULL;
    if (wait_sem_count > 0) {
        masks = malloc(wait_sem_count * sizeof(VkPipelineStageFlags));
        if (!masks) return VK_ERROR_OUT_OF_HOST_MEMORY;
        for (uint32_t i = 0; i < wait_sem_count; i++)
            masks[i] = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    }
    VkSubmitInfo si = {
        .sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount   = wait_sem_count,
        .pWaitSemaphores      = wait_sems,
        .pWaitDstStageMask    = masks,
        .commandBufferCount   = 1,
        .pCommandBuffers      = &sc->cpu_cmd,
    };
    /* ---- QueueSubmit diagnostics ---- */
    STEREO_LOG(
        "CPU_READBACK_SUBMIT queue=%p waits=%u cmds=%u signals=%u fence=%p",
        (void *)queue,
        si.waitSemaphoreCount,
        si.commandBufferCount,
        si.signalSemaphoreCount,
        (void *)sc->cpu_fence);
    if (si.commandBufferCount)
    {
        STEREO_LOG(
            "CPU_READBACK_CMD[0]=%p",
            (void *)si.pCommandBuffers[0]);
    }
    VkResult res = sd->real.QueueSubmit(queue, 1, &si, sc->cpu_fence);
    STEREO_LOG(
        "CPU_READBACK_SUBMIT_RESULT res=%d",
        res);
    free(masks);
    if (res != VK_SUCCESS) return res;

    return sd->real.WaitForFences(
        sd->real_device, 1, &sc->cpu_fence, VK_TRUE, UINT64_MAX);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * DX9 Direct Mode
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef HRESULT (WINAPI *PFN_Direct3DCreate9Ex)(UINT sdkVersion, void **ppD3D);

bool dx9_init(StereoDevice *sd, StereoSwapchain *sc)
{
    if (sd->dx9_ok) return true;
    if (!sc->hwnd)  return false;

    HMODULE hD3D9 = LoadLibraryA("d3d9.dll");
    if (!hD3D9) { STEREO_ERR("[DX9] d3d9.dll not found"); return false; }

    PFN_Direct3DCreate9Ex fnCreate =
        (PFN_Direct3DCreate9Ex)GetProcAddress(hD3D9, "Direct3DCreate9Ex");
    if (!fnCreate) {
        STEREO_ERR("[DX9] Direct3DCreate9Ex not found");
        FreeLibrary(hD3D9);
        return false;
    }

    if (!s_nvQI_alt && sd->nvapi_lib) {
        s_nvQI_alt = (PFN_NvQI_t)GetProcAddress((HMODULE)sd->nvapi_lib,
                                                   "nvapi_QueryInterface");
    }

    void *pD3D = NULL;
    HRESULT hr = fnCreate(32, &pD3D);
    if (FAILED(hr) || !pD3D) {
        STEREO_ERR("[DX9] Direct3DCreate9Ex failed: 0x%x", (unsigned)hr);
        FreeLibrary(hD3D9);
        return false;
    }

    uint32_t w = sc->app_width, h = sc->app_height;
    if (sd->stereo.override_width)  w = sd->stereo.override_width;
    if (sd->stereo.override_height) h = sd->stereo.override_height;
    uint32_t rr = sd->stereo.refresh_rate ? sd->stereo.refresh_rate : 120;

    D3DPP pp;
    memset(&pp, 0, sizeof(pp));
    pp.BackBufferWidth             = w;
    pp.BackBufferHeight            = h;
    pp.BackBufferFormat            = D3DFMT_X8R8G8B8;
    pp.BackBufferCount             = 1;
    pp.SwapEffect                  = D3DSWAPEFFECT_DISCARD;
    pp.hDeviceWindow               = sc->hwnd;
    pp.Windowed                    = FALSE;
    pp.FullScreen_RefreshRateInHz  = rr;
    pp.PresentationInterval        = D3DPRESENT_INTERVAL_IMMEDIATE;

    void *pDev = NULL;
    typedef HRESULT (WINAPI *PFN_CDE)(void*, UINT, UINT, HWND, DWORD, D3DPP*, void*, void**);
    PFN_CDE fnCDE = (PFN_CDE)(*(void***)pD3D)[D3D9EX_CreateDeviceEx];
    hr = fnCDE(pD3D, D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, sc->hwnd,
               D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED,
               &pp, NULL, &pDev);
    if (FAILED(hr) || !pDev) {
        STEREO_ERR("[DX9] CreateDeviceEx FSE failed: 0x%x, trying windowed", (unsigned)hr);
        pp.Windowed = TRUE;
        pp.FullScreen_RefreshRateInHz = 0;
        hr = fnCDE(pD3D, D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, sc->hwnd,
                   D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_MULTITHREADED,
                   &pp, NULL, &pDev);
        if (FAILED(hr) || !pDev) {
            STEREO_ERR("[DX9] CreateDeviceEx windowed failed: 0x%x", (unsigned)hr);
            ((void(WINAPI*)(void*))(*(void***)pD3D)[2])(pD3D);
            FreeLibrary(hD3D9);
            return false;
        }
    }
    STEREO_LOG("[DX9] Device: %p  %ux%u @ %uHz  windowed=%d", pDev, w, h, rr, pp.Windowed);

    void *hStereo = NULL;
    if (s_nvQI_alt) {
        typedef int (*PFN_NvFromIUnk)(void*, void**);
        PFN_NvFromIUnk fnCr = (PFN_NvFromIUnk)nv_q(0xAC7E37F4u);
        if (fnCr && fnCr(pDev, &hStereo) == 0) {
            typedef int (*PFN_NvH)(void*);
            PFN_NvH fnAct = (PFN_NvH)nv_q(0xF6A1AD68u);
            if (fnAct) { int r = fnAct(hStereo); STEREO_LOG("[DX9] NvAPI_Stereo_Activate=%d",r); }
        }
    }

    sd->dx9_lib      = hD3D9;
    sd->dx9_d3d      = pD3D;
    sd->dx9_dev      = pDev;
    sd->dx9_surf     = NULL;
    sd->dx9_nvstereo = hStereo;
    sd->dx9_ok       = true;
    return true;
}

void dx9_destroy(StereoDevice *sd)
{
    if (!sd->dx9_ok) return;
    if (sd->dx9_nvstereo && s_nvQI_alt) {
        typedef int (*PFN_NvH)(void*);
        PFN_NvH fn = (PFN_NvH)nv_q(0x3A153134u);
        if (fn) fn(sd->dx9_nvstereo);
    }
    if (sd->dx9_surf) ((void(WINAPI*)(void*))(*(void***)sd->dx9_surf)[D3DSURF_Release])(sd->dx9_surf);
    if (sd->dx9_dev)  ((void(WINAPI*)(void*))(*(void***)sd->dx9_dev)[D3DDEV9_Release])(sd->dx9_dev);
    if (sd->dx9_d3d)  ((void(WINAPI*)(void*))(*(void***)sd->dx9_d3d)[2])(sd->dx9_d3d);
    if (sd->dx9_lib)  FreeLibrary((HMODULE)sd->dx9_lib);
    sd->dx9_ok = false;
    sd->dx9_lib = sd->dx9_d3d = sd->dx9_dev = sd->dx9_surf = sd->dx9_nvstereo = NULL;
}

#define NVSTEREO_IMAGE_SIGNATURE 0x4433564eu
#define SIH_SWAP_EYES            0x00000001u
#define SIH_SCALE_TO_FIT         0x00000002u

typedef struct {
    unsigned int dwSignature;
    unsigned int dwWidth;
    unsigned int dwHeight;
    unsigned int dwBPP;
    unsigned int dwFlags;
} NVSTEREOIMAGEHEADER_;

static bool dx9_create_stereo_surface(StereoDevice *sd, uint32_t w, uint32_t h)
{
    typedef HRESULT (WINAPI *PFN_CRT)(void*, UINT, UINT, UINT,
                                      UINT, UINT, BOOL, void**, HANDLE*);
    PFN_CRT fnCRT = (PFN_CRT)(*(void***)sd->dx9_dev)[28];
    void *pSurf = NULL;
    HRESULT hr = fnCRT(sd->dx9_dev, w * 2, h + 1, D3DFMT_A8R8G8B8,
                       0, 0, TRUE, &pSurf, NULL);
    if (FAILED(hr) || !pSurf) {
        STEREO_ERR("[DX9] CreateRenderTarget(NV stereo,%ux%u) failed: 0x%x",
                   w*2,h+1,(unsigned)hr);
        return false;
    }

    STEREO_LOG(
        "[DX9] CreateRenderTarget OK surf=%p size=%ux%u",
        pSurf,
        w * 2,
        h + 1);

    D3DLOCKED_RECT_ lr;
    typedef HRESULT (WINAPI *PFN_LR)(void*, D3DLOCKED_RECT_*, const RECT*, DWORD);
    typedef HRESULT (WINAPI *PFN_ULR)(void*);
    PFN_LR  fnLock   = (PFN_LR) (*(void***)pSurf)[D3DSURF_LockRect];
    PFN_ULR fnUnlock = (PFN_ULR)(*(void***)pSurf)[D3DSURF_UnlockRect];

    HRESULT hrLock = fnLock(pSurf, &lr, NULL, 0);

    STEREO_LOG(
        "[DX9] create-surface LockRect hr=0x%08x",
        (unsigned)hrLock);

    if (SUCCEEDED(hrLock)) {
        uint8_t *data = (uint8_t *)lr.pBits;
        memset(data, 0, (size_t)lr.Pitch * h);
        NVSTEREOIMAGEHEADER_ *hdr =
            (NVSTEREOIMAGEHEADER_ *)(data + (size_t)lr.Pitch * h);
        hdr->dwSignature = NVSTEREO_IMAGE_SIGNATURE;
        hdr->dwWidth     = w * 2;
        hdr->dwHeight    = h;
        hdr->dwBPP       = 32;
        hdr->dwFlags     = 0;
        STEREO_LOG(
            "[DX9] NV header written sig=0x%08x w=%u h=%u",
            hdr->dwSignature,
            hdr->dwWidth,
            hdr->dwHeight);
        fnUnlock(pSurf);
    }

    sd->dx9_surf = pSurf;
    STEREO_LOG("[DX9] NV stereo surface: %ux%u", w*2, h+1);
    return true;
}

VkResult dx9_present(StereoDevice *sd, StereoSwapchain *sc,
                     VkQueue queue,
                     uint32_t wait_sem_count,
                     const VkSemaphore *wait_sems)
{
    if (!sd->dx9_ok) return VK_ERROR_INITIALIZATION_FAILED;

    if (!sd->dx9_surf) {
        if (!dx9_create_stereo_surface(sd, sc->app_width, sc->app_height))
            return VK_ERROR_INITIALIZATION_FAILED;
    }

    VkResult res = alt_cpu_readback(sd, sc, queue, wait_sem_count, wait_sems,
                                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    if (res != VK_SUCCESS) return res;

    const uint8_t *left  = (const uint8_t *)sc->cpu_map;
    const uint8_t *right = (sd->stereo.multiview &&
                             sd->multiview_pass_exists &&
                             !sd->stereo.shader_objects_mono)
                            ? left + sc->cpu_eye_bytes : left;

    uint32_t w = sc->app_width, h = sc->app_height;
    void *pSurf = sd->dx9_surf;
    {
        typedef HRESULT (WINAPI *PFN_LR)(void*, D3DLOCKED_RECT_*, const RECT*, DWORD);
        typedef HRESULT (WINAPI *PFN_ULR)(void*);
        PFN_LR  fnLock   = (PFN_LR) (*(void***)pSurf)[D3DSURF_LockRect];
        PFN_ULR fnUnlock = (PFN_ULR)(*(void***)pSurf)[D3DSURF_UnlockRect];

        D3DLOCKED_RECT_ locked;
        HRESULT hrLock = fnLock(pSurf, &locked, NULL, 0);

        STEREO_LOG(
            "[DX9] LockRect hr=0x%08x pitch=%d",
            (unsigned)hrLock,
            SUCCEEDED(hrLock) ? locked.Pitch : 0);

        if (SUCCEEDED(hrLock)) {
            uint8_t *dst = (uint8_t *)locked.pBits;
            size_t row_bytes = (size_t)w * 4;
            size_t stride_out = (size_t)locked.Pitch;
            for (uint32_t y = 0; y < h; y++) {
                uint8_t *row = dst + y * stride_out;
                memcpy(row,             right + y * row_bytes, row_bytes);
                memcpy(row + row_bytes, left  + y * row_bytes, row_bytes);
            }
            fnUnlock(pSurf);
        }
    }

    void *pDev = sd->dx9_dev;
    void *pBB  = NULL;
    typedef HRESULT (WINAPI *PFN_GBB)(void*, UINT, UINT, UINT, void**);
    ((PFN_GBB)(*(void***)pDev)[D3DDEV9_GetBackBuffer])(pDev, 0, 0, 0, &pBB);
    if (pBB) {
        typedef HRESULT (WINAPI *PFN_SR)(void*, void*, const RECT*, void*, const RECT*, UINT);
        HRESULT hrStretch =
            ((PFN_SR)(*(void***)pDev)[D3DDEV9_StretchRect])(
                pDev, pSurf, NULL, pBB, NULL, 2);

        STEREO_LOG(
            "[DX9] StretchRect hr=0x%08x",
            (unsigned)hrStretch);
        ((void(WINAPI*)(void*))(*(void***)pBB)[D3DSURF_Release])(pBB);
    }

    typedef HRESULT (WINAPI *PFN_PR)(void*, const RECT*, const RECT*, HWND, void*);
    STEREO_LOG("[DX9] before Present");

    HRESULT hr =
        ((PFN_PR)(*(void***)pDev)[D3DDEV9_Present])(
            pDev, NULL, NULL, NULL, NULL);

    STEREO_LOG(
        "[DX9] Present hr=0x%08x",
        (unsigned)hr);
    if (FAILED(hr)) STEREO_ERR("[DX9] Present failed: 0x%x", (unsigned)hr);

    if (sd->stereo.half_fps) Sleep(16);
    return VK_SUCCESS;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Compose modes (SBS / TAB / Interlaced)
 * ═══════════════════════════════════════════════════════════════════════════ */

bool compose_init(StereoDevice *sd, StereoSwapchain *sc)
{
    if (sd->comp_ok) return true;
    if (!sc->hwnd) return false;

    uint32_t w = sc->app_width, h = sc->app_height;
    sd->comp_composed = malloc((size_t)w * h * 4);
    if (!sd->comp_composed) return false;

    sd->comp_hwnd = sc->hwnd;
    sd->comp_w    = w;
    sd->comp_h    = h;
    sd->comp_ok   = true;
    STEREO_LOG("[Compose] init: GDI StretchDIBits  hwnd=%p  %ux%u", sc->hwnd, w, h);
    return true;
}

void compose_destroy(StereoDevice *sd)
{
    free(sd->comp_composed);
    sd->comp_composed = NULL;
    sd->comp_hwnd = NULL;
    sd->comp_ok = false;
}

static VkResult compose_upload_and_present(StereoDevice *sd, uint32_t w, uint32_t h,
                                            const void *pixels)
{
    HWND hwnd = sd->comp_hwnd;
    if (!hwnd) return VK_ERROR_INITIALIZATION_FAILED;

    HDC hdc = GetDC(hwnd);
    if (!hdc) return VK_ERROR_DEVICE_LOST;

    BITMAPINFO bmi;
    ZeroMemory(&bmi, sizeof(bmi));
    bmi.bmiHeader.biSize        = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth       = (LONG)w;
    bmi.bmiHeader.biHeight      = -(LONG)h;
    bmi.bmiHeader.biPlanes      = 1;
    bmi.bmiHeader.biBitCount    = 32;
    bmi.bmiHeader.biCompression = 0;

    StretchDIBits(hdc, 0, 0, (int)w, (int)h,
                  0, 0, (int)w, (int)h,
                  pixels, &bmi, 0, SRCCOPY);

    ReleaseDC(hwnd, hdc);
    return VK_SUCCESS;
}

VkResult compose_present(StereoDevice *sd, StereoSwapchain *sc,
                         VkQueue queue,
                         uint32_t wait_sem_count,
                         const VkSemaphore *wait_sems,
                         StereoPresentMode mode)
{
    if (!sd->comp_ok) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = alt_cpu_readback(sd, sc, queue, wait_sem_count, wait_sems,
                                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    if (res != VK_SUCCESS) return res;

    uint32_t w = sc->app_width, h = sc->app_height;

    /* When gl_ViewIndex worked correctly, both layers contain unique per-view
     * renders: layer 0 = left eye, layer 1 = right eye.  Use them directly.
     * Fall back to image-space shift of layer 0 when only one layer is valid
     * (e.g. multiview disabled, or driver did not populate gl_ViewIndex).   */
    bool two_layers =
        sd->stereo.multiview &&
        sd->multiview_pass_exists &&
        !sd->stereo.shader_objects_mono;
    STEREO_LOG("[PRESENT] using present_alt compose path");
    const uint8_t *left_eye  = (const uint8_t *)sc->cpu_map;
    const uint8_t *right_eye = left_eye + sc->cpu_eye_bytes;
    uint8_t *out = (uint8_t *)sd->comp_composed;

    switch (mode) {

    case STEREO_PRESENT_SBS: {
        uint32_t hw = w / 2;
        /* two_layers: no shift needed — each layer is a distinct eye render.
         * single layer: apply image-space shift to fake depth from screen plane. */
        int shift_px = two_layers ? 0 : (int)(sd->stereo.separation * (float)w * 0.5f);
        STEREO_LOG("[Compose SBS] two_layers=%d  shift_px=%d  sep=%.4f  w=%u",
                   (int)two_layers, shift_px, sd->stereo.separation, w);
        for (uint32_t y = 0; y < h; y++) {
            const uint8_t *lrow = left_eye  + y * w * 4;
            const uint8_t *rrow = right_eye + y * w * 4;
            uint8_t       *orow = out + y * w * 4;
            for (uint32_t x = 0; x < hw; x++) {
                int sx = (int)((uint32_t)x * w / hw);
                int sl = sx + shift_px; if (sl >= (int)w) sl = (int)w - 1;
                int sr = sx - shift_px; if (sr < 0) sr = 0;
                memcpy(orow + x * 4,        lrow + sl * 4, 4);
                memcpy(orow + (hw + x) * 4, rrow + sr * 4, 4);
            }
        }
        break;
    }

    case STEREO_PRESENT_TAB: {
        uint32_t hh = h / 2;
        int shift_py = two_layers ? 0 : (int)(sd->stereo.separation * (float)h * 0.5f);
        for (uint32_t y = 0; y < hh; y++) {
            int sy = (int)((uint32_t)y * h / hh);
            int sl = sy + shift_py; if (sl >= (int)h) sl = (int)h - 1;
            int sr = sy - shift_py; if (sr < 0) sr = 0;
            memcpy(out + y * w * 4,        left_eye  + sl * w * 4, w * 4);
            memcpy(out + (hh + y) * w * 4, right_eye + sr * w * 4, w * 4);
        }
        break;
    }

    case STEREO_PRESENT_INTERLACED:
    default: {
        int shift_px = two_layers ? 0 : (int)(sd->stereo.separation * (float)w * 0.5f);
        for (uint32_t y = 0; y < h; y++) {
            const uint8_t *erow = ((y & 1) ? right_eye : left_eye) + y * w * 4;
            uint8_t       *orow = out + y * w * 4;
            int shift = two_layers ? 0 : ((y & 1) ? -shift_px : shift_px);
            for (uint32_t x = 0; x < w; x++) {
                int sx = (int)x + shift;
                if (sx < 0) sx = 0; if (sx >= (int)w) sx = (int)w - 1;
                memcpy(orow + x * 4, erow + sx * 4, 4);
            }
        }
        break;
    }
    }

    if (sd->stereo.half_fps) Sleep(16);
    return compose_upload_and_present(sd, w, h, out);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * GPU blit compose — replaces CPU readback + GDI for SBS / TAB
 *
 * Creates a real VkSwapchainKHR and blits both eye layers on the GPU.
 * No PCIe round-trip. No CPU pixel work. No GDI.  ~50x faster than CPU path.
 *
 * Frame N flow:
 *   AcquireNextImageKHR (fake, just signals app sem)
 *   App renders → stereo_images[0] layers 0+1
 *   QueuePresentKHR →
 *     vkAcquireNextImageKHR (real SC)       — get output image index
 *     CmdBlitImage layer0 → left half       — GPU scales 2:1
 *     CmdBlitImage layer1 → right half
 *     QueueSubmit (waits on render+acquire sems, signals blit_done)
 *     QueuePresentKHR (waits on blit_done)
 *   Next AcquireNextImageKHR → WaitForFences(barrier_fences[0])
 *     ensures stereo_images[0] is safe to render into again
 * ═══════════════════════════════════════════════════════════════════════════ */

bool gpu_compose_sc_init(StereoDevice *sd, StereoSwapchain *sc, VkSurfaceKHR surface)
{
    /* Query surface capabilities */
    VkSurfaceCapabilitiesKHR caps;
    memset(&caps, 0, sizeof(caps));
    if (sd->si && sd->si->real.GetPhysicalDeviceSurfaceCapabilitiesKHR)
        sd->si->real.GetPhysicalDeviceSurfaceCapabilitiesKHR(
            sd->real_physdev, surface, &caps);

    if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        STEREO_ERR("[GPU Compose] TRANSFER_DST not in supportedUsageFlags — falling back to CPU");
        return false;
    }

    /* Choose present mode: prefer MAILBOX (no queue build-up) over FIFO */
    VkPresentModeKHR pmode = VK_PRESENT_MODE_FIFO_KHR;
    if (sd->si && sd->si->real.GetPhysicalDeviceSurfacePresentModesKHR) {
        uint32_t n = 0;
        sd->si->real.GetPhysicalDeviceSurfacePresentModesKHR(
            sd->real_physdev, surface, &n, NULL);
        VkPresentModeKHR *modes = n ? malloc(n * sizeof(*modes)) : NULL;
        if (modes) {
            sd->si->real.GetPhysicalDeviceSurfacePresentModesKHR(
                sd->real_physdev, surface, &n, modes);
            for (uint32_t i = 0; i < n; i++)
                if (modes[i] == VK_PRESENT_MODE_MAILBOX_KHR)
                    pmode = VK_PRESENT_MODE_MAILBOX_KHR;
            free(modes);
        }
    }

    uint32_t min_img = caps.minImageCount ? caps.minImageCount : 2;
    if (min_img < 2) min_img = 2;
    if (caps.maxImageCount && min_img > caps.maxImageCount) min_img = caps.maxImageCount;

    VkSurfaceTransformFlagBitsKHR pretransform =
        caps.currentTransform ? caps.currentTransform
                              : VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    VkCompositeAlphaFlagBitsKHR composite =
        (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
        ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
        : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;

    VkSwapchainCreateInfoKHR sci = {
        .sType            = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface          = surface,
        .oldSwapchain     = (sc->real_swapchain != VK_NULL_HANDLE) ? sc->real_swapchain : VK_NULL_HANDLE,
        .minImageCount    = min_img,
        .imageFormat      = sc->format,
        .imageColorSpace  = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
        .imageExtent      = caps.currentExtent,
        .imageArrayLayers = 1,
        .imageUsage       = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform     = pretransform,
        .compositeAlpha   = composite,
        .presentMode      = pmode,
        .clipped          = VK_TRUE,
    };
    STEREO_LOG(
        "[COMPOSE EXTENT] current=%ux%u min=%ux%u max=%ux%u",
        caps.currentExtent.width,
        caps.currentExtent.height,
        caps.minImageExtent.width,
        caps.minImageExtent.height,
        caps.maxImageExtent.width,
        caps.maxImageExtent.height);
    STEREO_LOG(
        "[COMPOSE] caps extent=%ux%u app extent=%ux%u",
        caps.currentExtent.width,
        caps.currentExtent.height,
        sc->app_width,
        sc->app_height);
    STEREO_LOG(
        "[COMPOSE] requested extent=%ux%u",
        sc->app_width,
        sc->app_height);
    STEREO_LOG(
        "[COMPOSE CREATE] oldSwapchain=%p current=%p extent=%ux%u",
        sci.oldSwapchain,
        sc->real_swapchain,
        sci.imageExtent.width,
        sci.imageExtent.height);
    STEREO_LOG(
        "[COMPOSE CREATE] handle before create=%p",
        sc->real_swapchain);
    STEREO_LOG(
        "[COMPOSE] surface=%p real_swapchain=%p",
        surface,
        sc->real_swapchain);
    STEREO_LOG(
        "[COMPOSE CAPS] usage=0x%08X supported=0x%08X",
        VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        caps.supportedUsageFlags);
    STEREO_LOG(
        "[COMPOSE CAPS] minImages=%u maxImages=%u transform=0x%X",
        caps.minImageCount,
        caps.maxImageCount,
        (unsigned)caps.currentTransform);
    VkResult res = sd->real.CreateSwapchainKHR(
        sd->real_device,
        &sci,
        NULL,
        &sc->real_swapchain);
    STEREO_LOG(
        "[COMPOSE CREATE RESULT] res=%d new_real=%p old=%p",
        (int)res,
        sc->real_swapchain,
        sci.oldSwapchain);
    
    if (res == VK_ERROR_OUT_OF_DATE_KHR)
    {
        STEREO_LOG(
            "[GPU Compose] init failed currentExtent=%ux%u",
            caps.currentExtent.width,
            caps.currentExtent.height);

        STEREO_LOG(
            "[GPU Compose] CreateSwapchainKHR OUT_OF_DATE");

        return false;
    }

    if (res != VK_SUCCESS)
    {
        STEREO_LOG(
            "[GPU Compose] init failed currentExtent=%ux%u",
            caps.currentExtent.width,
            caps.currentExtent.height);

        STEREO_ERR(
            "[GPU Compose] CreateSwapchainKHR failed: %d",
            res);

        return false;
    }

    STEREO_LOG(
        "[COMPOSE CREATE] created=%p",
        sc->real_swapchain);

    sd->real.GetSwapchainImagesKHR(sd->real_device, sc->real_swapchain, &sc->comp_sc_count, NULL);
    sc->comp_sc_images = calloc(sc->comp_sc_count, sizeof(VkImage));
    if (!sc->comp_sc_images) {
        VkSwapchainKHR dead = sc->real_swapchain;

        STEREO_LOG(
            "[COMPOSE DESTROY] sc=%p real=%p",
            sc,
            sc->real_swapchain);
        sd->real.DestroySwapchainKHR(
            sd->real_device,
            dead,
            NULL);

        sc->real_swapchain = VK_NULL_HANDLE;
        return false;
    }
    sd->real.GetSwapchainImagesKHR(sd->real_device, sc->real_swapchain,
                                    &sc->comp_sc_count, sc->comp_sc_images);
    STEREO_LOG(
        "[GPU Compose] real swapchain image_count=%u",
        sc->comp_sc_count);
    VkSemaphoreCreateInfo sinfo = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    /* Per internal image acquire semaphores (reused only after that image's compose
     * fence signalled) and per real-swapchain-image present semaphores (reused only
     * after the real swapchain hands that image out again). */
    sc->comp_acquire_sem_count = sc->req_image_count ? sc->req_image_count : 1;
    sc->comp_blit_sem_count    = sc->comp_sc_count;
    sc->comp_acquire_sems = calloc(sc->comp_acquire_sem_count, sizeof(VkSemaphore));
    sc->comp_blit_sems    = calloc(sc->comp_blit_sem_count, sizeof(VkSemaphore));
    if (!sc->comp_acquire_sems || !sc->comp_blit_sems) {
        free(sc->comp_acquire_sems); sc->comp_acquire_sems = NULL;
        free(sc->comp_blit_sems);    sc->comp_blit_sems    = NULL;
        sc->comp_acquire_sem_count = sc->comp_blit_sem_count = 0;
        free(sc->comp_sc_images);
        sc->comp_sc_images = NULL;
        sd->real.DestroySwapchainKHR(sd->real_device, sc->real_swapchain, NULL);
        sc->real_swapchain = VK_NULL_HANDLE;
        return false;
    }
    for (uint32_t k = 0; k < sc->comp_acquire_sem_count; k++)
        sd->real.CreateSemaphore(sd->real_device, &sinfo, NULL, &sc->comp_acquire_sems[k]);
    for (uint32_t k = 0; k < sc->comp_blit_sem_count; k++)
        sd->real.CreateSemaphore(sd->real_device, &sinfo, NULL, &sc->comp_blit_sems[k]);

    STEREO_LOG("[GPU Compose] init: sc=%p  %u images  %ux%u  %s",
               (void*)sc->real_swapchain, sc->comp_sc_count,
               sc->app_width, sc->app_height,
               pmode == VK_PRESENT_MODE_MAILBOX_KHR ? "MAILBOX" : "FIFO");
    return true;
}

void gpu_compose_sc_destroy(StereoDevice *sd, StereoSwapchain *sc)
{
    if (sc->comp_acquire_sem)   {
        sd->real.DestroySemaphore(sd->real_device, sc->comp_acquire_sem, NULL);
        sc->comp_acquire_sem = VK_NULL_HANDLE;
    }
    if (sc->comp_blit_done_sem) {
        sd->real.DestroySemaphore(sd->real_device, sc->comp_blit_done_sem, NULL);
        sc->comp_blit_done_sem = VK_NULL_HANDLE;
    }
    for (uint32_t k = 0; sc->comp_acquire_sems && k < sc->comp_acquire_sem_count; k++)
        if (sc->comp_acquire_sems[k])
            sd->real.DestroySemaphore(sd->real_device, sc->comp_acquire_sems[k], NULL);
    for (uint32_t k = 0; sc->comp_blit_sems && k < sc->comp_blit_sem_count; k++)
        if (sc->comp_blit_sems[k])
            sd->real.DestroySemaphore(sd->real_device, sc->comp_blit_sems[k], NULL);
    free(sc->comp_acquire_sems); sc->comp_acquire_sems = NULL; sc->comp_acquire_sem_count = 0;
    free(sc->comp_blit_sems);    sc->comp_blit_sems    = NULL; sc->comp_blit_sem_count    = 0;
    free(sc->comp_sc_images);
    sc->comp_sc_images = NULL;
    sc->comp_sc_count  = 0;
    /* sc->real_swapchain is destroyed by stereo_DestroySwapchainKHR */
}

VkResult gpu_compose_present(StereoDevice *sd, StereoSwapchain *sc,
                             VkQueue queue,
                             uint32_t wait_sem_count,
                             const VkSemaphore *wait_sems)
{
    if (!sc->real_swapchain || !sc->comp_sc_images || !sc->barrier_cmds)
        return VK_ERROR_INITIALIZATION_FAILED;

    /* Acquire output swapchain image */
    uint32_t slot = sc->present_idx % (sc->image_count ? sc->image_count : 1);
    VkSemaphore acq_sem = (sc->comp_acquire_sems && slot < sc->comp_acquire_sem_count)
        ? sc->comp_acquire_sems[slot] : sc->comp_acquire_sem;
    uint32_t img_idx = 0;
    VkResult res = sd->real.AcquireNextImageKHR(
        sd->real_device, sc->real_swapchain, UINT64_MAX,
        acq_sem, VK_NULL_HANDLE, &img_idx);
    if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR) {
        STEREO_ERR("[GPU Compose] AcquireNextImageKHR: %d", res); return res;
    }

    VkSemaphore blit_sem = (sc->comp_blit_sems && img_idx < sc->comp_blit_sem_count)
        ? sc->comp_blit_sems[img_idx] : sc->comp_blit_done_sem;
    VkCommandBuffer cmd = sc->barrier_cmds[slot];
    VkImage src = sc->stereo_images[slot];
    STEREO_LOG(
        "COMPOSE_SRC sc=%p src=%p img_idx=%u",
        (void *)sc,
        (void *)(uintptr_t)src,
        img_idx);
    VkImage dst = sc->comp_sc_images[img_idx];
    int32_t w   = (int32_t)sc->app_width;
    int32_t h   = (int32_t)sc->app_height;

    /* Record blit CB */
    sd->real.ResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    sd->real.BeginCommandBuffer(cmd, &cbbi);

    /* stereo_images[0] layers 0+1 → TRANSFER_SRC */
    VkImageMemoryBarrier b0 = {
        .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask       = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .dstAccessMask       = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout           = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .newLayout           = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image               = src,
        .subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2 },
    };
    sd->real.CmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,NULL,0,NULL,1,&b0);

    /* output image → TRANSFER_DST */
    VkImageMemoryBarrier b1 = {
        .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask       = 0,
        .dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image               = dst,
        .subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    sd->real.CmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,NULL,0,NULL,1,&b1);

    /* Blit: layer0 → left half, layer1 → right half */
    VkImageBlit blits[2] = {
        {
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .srcOffsets     = { {0,0,0}, {w,h,1} },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .dstOffsets     = { {0,0,0}, {w/2,h,1} },
        },
        {
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1 },
            .srcOffsets     = { {0,0,0}, {w,h,1} },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .dstOffsets     = { {w/2,0,0}, {w,h,1} },
        },
    };
    sd->real.CmdBlitImage(cmd,
        src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        2, blits, VK_FILTER_LINEAR);

    /* stereo_images[0] → COLOR_ATTACHMENT (ready for next frame) */
    VkImageMemoryBarrier b2 = b0;
    b2.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b2.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    b2.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b2.newLayout     = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    sd->real.CmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,0,NULL,0,NULL,1,&b2);

    /* output image → PRESENT_SRC */
    VkImageMemoryBarrier b3 = b1;
    b3.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b3.dstAccessMask = 0;
    b3.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b3.newLayout     = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    sd->real.CmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,0,NULL,0,NULL,1,&b3);

    sd->real.EndCommandBuffer(cmd);

    /* Submit: wait on render sems + acquire sem; signal blit_done; fence for next-frame sync */
    uint32_t             nw    = wait_sem_count + 1;
    VkSemaphore         *wsems = malloc(nw * sizeof(VkSemaphore));
    VkPipelineStageFlags *wmsk = malloc(nw * sizeof(VkPipelineStageFlags));
    for (uint32_t i = 0; i < wait_sem_count; i++) {
        wsems[i] = wait_sems[i];
        wmsk[i]  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    }
    wsems[wait_sem_count] = acq_sem;
    wmsk [wait_sem_count] = VK_PIPELINE_STAGE_TRANSFER_BIT;

    sd->real.ResetFences(sd->real_device, 1, &sc->barrier_fences[slot]);

    VkSubmitInfo sub = {
        .sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount   = nw,
        .pWaitSemaphores      = wsems,
        .pWaitDstStageMask    = wmsk,
        .commandBufferCount   = 1,
        .pCommandBuffers      = &cmd,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores    = &blit_sem,
    };
    res = sd->real.QueueSubmit(queue, 1, &sub, sc->barrier_fences[slot]);
    free(wsems); free(wmsk);
    if (res != VK_SUCCESS) { STEREO_ERR("[GPU Compose] QueueSubmit: %d", res); return res; }

    /* Present */
    VkPresentInfoKHR pi = {
        .sType              = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores    = &blit_sem,
        .swapchainCount     = 1,
        .pSwapchains        = &sc->real_swapchain,
        .pImageIndices      = &img_idx,
    };
    return sd->real.QueuePresentKHR(queue, &pi);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Hotkeys
 * ═══════════════════════════════════════════════════════════════════════════ */

#define HOT_DEC_SEP   0
#define HOT_INC_SEP   1
#define HOT_DEC_CONV  2
#define HOT_INC_CONV  3
#define HOT_SAVE      4
#define HOT_CYCLE_AUTO 5
#define HOT_CYCLE_EYE  6
#define HOT_DEPTH_VIEW 7

static double hotkey_repeat_rate = 10.0;
#define HOTKEY_REPEAT_DELAY_MS 250

#define HOT_MOD_CTRL  1u
#define HOT_MOD_SHIFT 2u
#define HOT_MOD_ALT   4u

typedef struct HotkeyBinding {
    int key;
    uint32_t modifiers;
} HotkeyBinding;

static int hotkey_parse_vk(const char *name)
{
    static const struct { const char *name; int vk; } keys[] = {
        {"VK_BACK", VK_BACK}, {"VK_TAB", VK_TAB}, {"VK_RETURN", VK_RETURN},
        {"VK_PAUSE", VK_PAUSE}, {"VK_CAPITAL", VK_CAPITAL}, {"VK_ESCAPE", VK_ESCAPE},
        {"VK_SPACE", VK_SPACE}, {"VK_PRIOR", VK_PRIOR}, {"VK_NEXT", VK_NEXT},
        {"VK_END", VK_END}, {"VK_HOME", VK_HOME}, {"VK_LEFT", VK_LEFT},
        {"VK_UP", VK_UP}, {"VK_RIGHT", VK_RIGHT}, {"VK_DOWN", VK_DOWN},
        {"VK_INSERT", VK_INSERT}, {"VK_DELETE", VK_DELETE},
        {"VK_CONTROL", VK_CONTROL}, {"VK_LCONTROL", VK_LCONTROL}, {"VK_RCONTROL", VK_RCONTROL},
        {"VK_SHIFT", VK_SHIFT}, {"VK_LSHIFT", VK_LSHIFT}, {"VK_RSHIFT", VK_RSHIFT},
        {"VK_MENU", VK_MENU}, {"VK_LMENU", VK_LMENU}, {"VK_RMENU", VK_RMENU},
        {"VK_LWIN", VK_LWIN}, {"VK_RWIN", VK_RWIN},
        {"VK_OEM_PLUS", VK_OEM_PLUS}, {"VK_OEM_MINUS", VK_OEM_MINUS},
        {"VK_OEM_COMMA", VK_OEM_COMMA}, {"VK_OEM_PERIOD", VK_OEM_PERIOD}
    };
    if (!name || strncmp(name, "VK_", 3) != 0) return 0;
    if (name[3] >= 'A' && name[3] <= 'Z' && name[4] == '\0') return name[3];
    if (name[3] >= '0' && name[3] <= '9' && name[4] == '\0') return name[3];
    if (name[3] == 'F') {
        char *end = NULL;
        long n = strtol(name + 4, &end, 10);
        if (end && *end == '\0' && n >= 1 && n <= 24) return VK_F1 + (int)n - 1;
    }
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++)
        if (strcmp(name, keys[i].name) == 0) return keys[i].vk;
    return 0;
}

static uint32_t hotkey_modifier_flag(int vk)
{
    if (vk == VK_CONTROL || vk == VK_LCONTROL || vk == VK_RCONTROL) return HOT_MOD_CTRL;
    if (vk == VK_SHIFT || vk == VK_LSHIFT || vk == VK_RSHIFT) return HOT_MOD_SHIFT;
    if (vk == VK_MENU || vk == VK_LMENU || vk == VK_RMENU) return HOT_MOD_ALT;
    return 0;
}

static HotkeyBinding hotkey_parse(const char *text)
{
    HotkeyBinding binding = {0, 0};
    char buf[64];
    snprintf(buf, sizeof(buf), "%s", text ? text : "");
    char *context = NULL;
    char *token = strtok_s(buf, "+", &context);
    int values[8];
    uint32_t count = 0;
    while (token && count < 8) {
        while (*token == ' ' || *token == '\t') token++;
        char *end = token + strlen(token);
        while (end > token && (end[-1] == ' ' || end[-1] == '\t')) *--end = '\0';
        int vk = hotkey_parse_vk(token);
        if (!vk) return (HotkeyBinding){0, 0};
        values[count++] = vk;
        token = strtok_s(NULL, "+", &context);
    }
    if (count == 1) {
        binding.key = values[0];
        return binding;
    }
    for (uint32_t i = 0; i < count; i++) {
        uint32_t flag = hotkey_modifier_flag(values[i]);
        if (flag) binding.modifiers |= flag;
        else binding.key = values[i];
    }
    return binding;
}

static bool hotkey_key_down(int vk)
{
    if (vk == VK_CONTROL)
        return (GetAsyncKeyState(VK_CONTROL) | GetAsyncKeyState(VK_LCONTROL) | GetAsyncKeyState(VK_RCONTROL)) & 0x8000;
    if (vk == VK_SHIFT)
        return (GetAsyncKeyState(VK_SHIFT) | GetAsyncKeyState(VK_LSHIFT) | GetAsyncKeyState(VK_RSHIFT)) & 0x8000;
    if (vk == VK_MENU)
        return (GetAsyncKeyState(VK_MENU) | GetAsyncKeyState(VK_LMENU) | GetAsyncKeyState(VK_RMENU)) & 0x8000;
    return (GetAsyncKeyState(vk) & 0x8000) != 0;
}

static bool hotkey_binding_down(const HotkeyBinding *binding)
{
    if (!binding->key) return false;
    if ((binding->modifiers & HOT_MOD_CTRL) && !hotkey_key_down(VK_CONTROL)) return false;
    if ((binding->modifiers & HOT_MOD_SHIFT) && !hotkey_key_down(VK_SHIFT)) return false;
    if ((binding->modifiers & HOT_MOD_ALT) && !hotkey_key_down(VK_MENU)) return false;
    return hotkey_key_down(binding->key);
}

static uint32_t sample_hotkeys(const StereoConfig *cfg)
{
    HotkeyBinding bindings[8] = {
        hotkey_parse(cfg->hotkey_separation_decrease),
        hotkey_parse(cfg->hotkey_separation_increase),
        hotkey_parse(cfg->hotkey_convergence_decrease),
        hotkey_parse(cfg->hotkey_convergence_increase),
        hotkey_parse(cfg->hotkey_save_settings),
        hotkey_parse(cfg->hotkey_autoconvergence_cycle),
        hotkey_parse(cfg->hotkey_depth_eye_cycle),
        hotkey_parse(cfg->hotkey_depth_view_toggle)
    };
    uint32_t mask = 0;
    for (uint32_t i = 0; i < 8; i++)
        if (hotkey_binding_down(&bindings[i])) mask |= (1u << i);
    return mask;
}

/* Beep() has no volume control: play a generated tone at 1/4 amplitude. */
static void hotkey_beep(int freq, int count)
{
    enum { RATE = 22050, TONE = RATE * 80 / 1000, GAP = RATE * 70 / 1000, RAMP = 66,
           MAX = 2 * TONE + GAP };
    static struct { uint8_t hdr[44]; int16_t pcm[MAX]; } wav;
    PlaySoundA(NULL, NULL, 0);                 /* stop before rewriting the buffer */
    uint32_t n = count > 1 ? MAX : TONE, bytes = n * 2;
    uint32_t u[] = { 36 + bytes, 16, 0x00010001u, RATE, RATE * 2, 0x00100002u, bytes };
    memcpy(wav.hdr, "RIFF", 4);      memcpy(wav.hdr + 4, &u[0], 4);
    memcpy(wav.hdr + 8, "WAVEfmt ", 8);
    memcpy(wav.hdr + 16, &u[1], 20); /* fmt size, PCM mono, rate, byte rate, align/bits */
    memcpy(wav.hdr + 36, "data", 4); memcpy(wav.hdr + 40, &u[6], 4);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t t = i >= TONE + GAP ? i - TONE - GAP : i;
        float env = t >= TONE ? 0.0f : (float)(t < RAMP ? t : TONE - t < RAMP ? TONE - t : RAMP) / RAMP;
        wav.pcm[i] = (int16_t)(env * 0.25f * 32767.0f * sinf(6.2831853f * (float)freq * (float)t / RATE));
    }
    PlaySoundA((LPCSTR)&wav, NULL, SND_MEMORY | SND_ASYNC | SND_NODEFAULT);
}

void hotkeys_poll(StereoDevice *sd)
{
    static ULONGLONG repeat_start[4] = {0, 0, 0, 0};
    static ULONGLONG repeat_last[4] = {0, 0, 0, 0};
    static bool repeat_started[4] = {false, false, false, false};
    static double repeat_accum[4] = {0.0, 0.0, 0.0, 0.0};
    uint32_t repeat_bits[4] = {
        1u << HOT_DEC_SEP,
        1u << HOT_INC_SEP,
        1u << HOT_DEC_CONV,
        1u << HOT_INC_CONV
    };
    uint32_t steps[4] = {0, 0, 0, 0};
    uint32_t cur = sample_hotkeys(&sd->stereo);
    uint32_t prev = sd->hotkey_prev;
    uint32_t rise = cur & ~prev;
    sd->hotkey_prev = cur;

    ULONGLONG now = GetTickCount64();
    double rate = hotkey_repeat_rate;
    float step_multiplier = 1.0f;
    HotkeyBinding rate_increase = hotkey_parse(sd->stereo.hotkey_rate_increase_modifier);
    HotkeyBinding rate_decrease = hotkey_parse(sd->stereo.hotkey_rate_decrease_modifier);
    if (hotkey_binding_down(&rate_increase)) step_multiplier *= 10.0f;
    if (hotkey_binding_down(&rate_decrease)) step_multiplier /= 10.0f;
    for (uint32_t i = 0; i < 4; i++) {
        if (!(cur & repeat_bits[i])) {
            repeat_start[i] = 0;
            repeat_last[i] = 0;
            repeat_started[i] = false;
            repeat_accum[i] = 0.0;
            continue;
        }
        if (rise & repeat_bits[i]) {
            steps[i] = 1;
            repeat_start[i] = now + HOTKEY_REPEAT_DELAY_MS;
            repeat_last[i] = 0;
            repeat_started[i] = false;
            repeat_accum[i] = 0.0;
            continue;
        }
        if (!repeat_started[i]) {
            if (now < repeat_start[i]) continue;
            double elapsed = (double)(now - repeat_start[i]);
            double earned = elapsed * rate / 1000.0;
            uint32_t extra = (uint32_t)earned;
            steps[i] = 1 + extra;
            repeat_accum[i] = earned - (double)extra;
            repeat_last[i] = now;
            repeat_started[i] = true;
        } else {
            double elapsed = (double)(now - repeat_last[i]);
            repeat_last[i] = now;
            repeat_accum[i] += elapsed * rate / 1000.0;
            steps[i] = (uint32_t)repeat_accum[i];
            repeat_accum[i] -= (double)steps[i];
        }
    }
    StereoConfig *cfg = &sd->stereo;
    bool changed = false;

    if (steps[HOT_DEC_SEP]) {
        cfg->separation -= cfg->step_separation * step_multiplier * (float)steps[HOT_DEC_SEP];
        if (cfg->separation < 0.0f) cfg->separation = 0.0f;
        changed = true;
        STEREO_LOG("[Hotkey] Separation → %.4f", cfg->separation);
    }
    if (steps[HOT_INC_SEP]) {
        cfg->separation += cfg->step_separation * step_multiplier * (float)steps[HOT_INC_SEP];
        changed = true;
        STEREO_LOG("[Hotkey] Separation → %.4f", cfg->separation);
    }
    /* In auto mode the convergence keys scale the multiplier instead. */
    if (cfg->auto_mode != STEREO_AUTOCONV_OFF &&
        (steps[HOT_DEC_CONV] || steps[HOT_INC_CONV])) {
        float exponent = step_multiplier *
            ((float)steps[HOT_INC_CONV] - (float)steps[HOT_DEC_CONV]);
        cfg->auto_multiplier *= powf(1.0f + cfg->step_auto_multiplier, exponent);
        steps[HOT_DEC_CONV] = steps[HOT_INC_CONV] = 0;
        changed = true;
        STEREO_LOG("[Hotkey] Auto-convergence multiplier -> %.5f", cfg->auto_multiplier);
    }
    if (rise & (1u << HOT_CYCLE_EYE)) {
        cfg->depth_eye = (cfg->depth_eye + 1) % 4;
        STEREO_LOG("[Hotkey] depth_buffer_eye -> %d", cfg->depth_eye);
        hotkey_beep(523 + 130 * cfg->depth_eye, 1);
    }
    if (rise & (1u << HOT_DEPTH_VIEW)) {
        cfg->depth_view = !cfg->depth_view;
        STEREO_LOG("[Hotkey] Depth view -> %d", (int)cfg->depth_view);
        hotkey_beep(cfg->depth_view ? 988 : 659,
                    cfg->depth_view && !autoconv_depth_available(sd) ? 2 : 1);
    }
    if (rise & (1u << HOT_CYCLE_AUTO)) {
        cfg->auto_mode = (StereoAutoConvergence)(((int)cfg->auto_mode + 1) % 3);
        changed = true;
        STEREO_LOG("[Hotkey] Auto-convergence -> %d", (int)cfg->auto_mode);
        /* second beep = soft/hard selected but no usable depth buffer */
        hotkey_beep(440 + 220 * (int)cfg->auto_mode,
                    cfg->auto_mode != STEREO_AUTOCONV_OFF && !autoconv_depth_available(sd) ? 2 : 1);
    }
    if (steps[HOT_DEC_CONV] || steps[HOT_INC_CONV]) {
        float exponent = step_multiplier *
            ((float)steps[HOT_INC_CONV] - (float)steps[HOT_DEC_CONV]);
        if (cfg->convergence < 0.001f) cfg->convergence = 0.001f;
        cfg->convergence *= powf(1.0f + cfg->step_convergence, exponent);
        changed = true;
        STEREO_LOG("[Hotkey] Convergence -> %.4f", cfg->convergence);
    }

    if (changed) {
        stereo_config_compute_offsets(cfg);
        if (sd->stereo_ubo_map) {
            stereo_write_ubo(sd);
        }
    }

    if (rise & (1u << HOT_SAVE)) {
        const char *ini = sd->local_ini[0] ? sd->local_ini : sd->global_ini;
        ini_write_float(ini, "VKS3D", "separation",  cfg->separation);
        ini_write_float(ini, "VKS3D", "convergence", cfg->convergence);
        ini_write_str(ini, "VKS3D", "autoconvergence",
                      cfg->auto_mode == STEREO_AUTOCONV_HARD ? "hard" :
                      cfg->auto_mode == STEREO_AUTOCONV_SOFT ? "soft" : "off");
        ini_write_float(ini, "VKS3D", "autoconvergence_multiplier", cfg->auto_multiplier);
        {
            static const char *const eyes[] = { "both", "left", "right", "merged" };
            ini_write_str(ini, "VKS3D", "depth_buffer_eye", eyes[cfg->depth_eye & 3]);
        }
        ini_write_bool(ini, "VKS3D", "mono_ui", cfg->mono_ui);
        ini_write_bool(ini, "VKS3D", "mono_shadow", cfg->mono_shadow);
        ini_write_bool(ini, "VKS3D", "mono_fullscreen_quad", cfg->mono_fullscreen_quad);
        ini_write_bool(ini, "VKS3D", "sky_flatten", cfg->sky_flatten);
        ini_write_bool(ini, "VKS3D", "sky_extend", cfg->sky_extend);
        STEREO_LOG("[Hotkey] Saved sep=%.4f conv=%.4f → %s",
                   cfg->separation, cfg->convergence, ini);
        hotkey_beep(880, 1);
    }
}
