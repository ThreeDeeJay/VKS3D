/*
 * physdev.c — Physical device wrapper stubs
 *
 * Real VkPhysicalDevice handles from the underlying ICD are returned directly
 * to the Vulkan loader so the loader can properly initialize their dispatch
 * tables (writing its dispatch pointer into handle[0]).  This is required
 * for the NVIDIA driver to accept the handles in surface / swapchain queries.
 *
 * We track the physdev→StereoInstance association in stereo.c via a flat map.
 * LOOKUP_PD_R(pd) looks up _si from that map; _real = pd (the handle IS real).
 */

#include <string.h>
#include <stdlib.h>
#include "stereo_icd.h"

/* Real physdevs are returned directly to the loader — pd IS the real handle.
 * We just need to look up which StereoInstance owns this physdev. */
#define LOOKUP_PD(pd) \
    STEREO_LOG("%s: pd=%p", __func__, (void*)(uintptr_t)(pd)); \
    StereoPhysdev   *_spd  = (StereoPhysdev *)(uintptr_t)(pd); \
    StereoInstance  *_si   = _spd ? _spd->si : NULL; \
    if (!_si) { STEREO_ERR("%s: si==NULL for pd=%p (not our wrapper?)", __func__, (void*)(uintptr_t)(pd)); return; } \
    VkPhysicalDevice _real = _spd->real_pd

#define LOOKUP_PD_R(pd, err) \
    STEREO_LOG("%s: pd=%p", __func__, (void*)(uintptr_t)(pd)); \
    StereoPhysdev   *_spd  = (StereoPhysdev *)(uintptr_t)(pd); \
    StereoInstance  *_si   = _spd ? _spd->si : NULL; \
    if (!_si) { STEREO_ERR("%s: si==NULL for pd=%p (not our wrapper?)", __func__, (void*)(uintptr_t)(pd)); return (err); } \
    VkPhysicalDevice _real = _spd->real_pd

/* ── Properties ─────────────────────────────────────────────────────────── */

VKAPI_ATTR void VKAPI_CALL
stereo_GetPhysicalDeviceProperties(
    VkPhysicalDevice pd, VkPhysicalDeviceProperties *p)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceProperties");
    LOOKUP_PD(pd);
    _si->real.GetPhysicalDeviceProperties(_real, p);
}

VKAPI_ATTR void VKAPI_CALL
stereo_GetPhysicalDeviceProperties2(
    VkPhysicalDevice pd, VkPhysicalDeviceProperties2 *p)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceProperties2");
    LOOKUP_PD(pd);
    if (_si->real.GetPhysicalDeviceProperties2)
        _si->real.GetPhysicalDeviceProperties2(_real, p);
    STEREO_LOG("PHYSDEV_PROPERTIES2 wrapper=%p real=%p si=%p name='%s' vendor=0x%04x device=0x%04x",
        (void*)pd, (void*)_real, (void*)_si,
        p ? p->properties.deviceName : "<null>",
        p ? p->properties.vendorID : 0,
        p ? p->properties.deviceID : 0);
}

VKAPI_ATTR void VKAPI_CALL
stereo_GetPhysicalDeviceFeatures(
    VkPhysicalDevice pd, VkPhysicalDeviceFeatures *f)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceFeatures");
    LOOKUP_PD(pd);
    _si->real.GetPhysicalDeviceFeatures(_real, f);
}

VKAPI_ATTR void VKAPI_CALL
stereo_GetPhysicalDeviceFeatures2(
    VkPhysicalDevice pd, VkPhysicalDeviceFeatures2 *f)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceFeatures2");
    LOOKUP_PD(pd);
    if (_si->real.GetPhysicalDeviceFeatures2)
        _si->real.GetPhysicalDeviceFeatures2(_real, f);
}

VKAPI_ATTR void VKAPI_CALL
stereo_GetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties *p)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceMemoryProperties");
    LOOKUP_PD(pd);
    _si->real.GetPhysicalDeviceMemoryProperties(_real, p);
}

VKAPI_ATTR void VKAPI_CALL
stereo_GetPhysicalDeviceMemoryProperties2(
    VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties2 *p)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceMemoryProperties2");
    LOOKUP_PD(pd);
    if (_si->real.GetPhysicalDeviceMemoryProperties2)
        _si->real.GetPhysicalDeviceMemoryProperties2(_real, p);
}

/* ── Queue families ──────────────────────────────────────────────────────── */

VKAPI_ATTR void VKAPI_CALL
stereo_GetPhysicalDeviceQueueFamilyProperties(
    VkPhysicalDevice pd,
    uint32_t *pCount,
    VkQueueFamilyProperties *pProps)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceQueueFamilyProperties");
    LOOKUP_PD(pd);
    _si->real.GetPhysicalDeviceQueueFamilyProperties(_real, pCount, pProps);
}

VKAPI_ATTR void VKAPI_CALL
stereo_GetPhysicalDeviceQueueFamilyProperties2(
    VkPhysicalDevice pd,
    uint32_t *pCount,
    VkQueueFamilyProperties2 *pProps)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceQueueFamilyProperties2");
    LOOKUP_PD(pd);
    if (_si->real.GetPhysicalDeviceQueueFamilyProperties2)
        _si->real.GetPhysicalDeviceQueueFamilyProperties2(_real, pCount, pProps);
}

/* ── Format / image ──────────────────────────────────────────────────────── */

VKAPI_ATTR void VKAPI_CALL
stereo_GetPhysicalDeviceFormatProperties(
    VkPhysicalDevice pd, VkFormat fmt, VkFormatProperties *p)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceFormatProperties");
    LOOKUP_PD(pd);
    _si->real.GetPhysicalDeviceFormatProperties(_real, fmt, p);
}

VKAPI_ATTR void VKAPI_CALL
stereo_GetPhysicalDeviceFormatProperties2(
    VkPhysicalDevice pd, VkFormat fmt, VkFormatProperties2 *p)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceFormatProperties2");
    LOOKUP_PD(pd);
    if (_si->real.GetPhysicalDeviceFormatProperties2)
        _si->real.GetPhysicalDeviceFormatProperties2(_real, fmt, p);
}

VKAPI_ATTR VkResult VKAPI_CALL
stereo_GetPhysicalDeviceImageFormatProperties(
    VkPhysicalDevice pd, VkFormat fmt, VkImageType type,
    VkImageTiling tiling, VkImageUsageFlags usage,
    VkImageCreateFlags flags, VkImageFormatProperties *p)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceImageFormatProperties");
    LOOKUP_PD_R(pd, VK_ERROR_INITIALIZATION_FAILED);
    return _si->real.GetPhysicalDeviceImageFormatProperties(
        _real, fmt, type, tiling, usage, flags, p);
}

VKAPI_ATTR void VKAPI_CALL
stereo_GetPhysicalDeviceSparseImageFormatProperties(
    VkPhysicalDevice pd, VkFormat fmt, VkImageType type,
    VkSampleCountFlagBits samples, VkImageUsageFlags usage,
    VkImageTiling tiling, uint32_t *pCount,
    VkSparseImageFormatProperties *pProps)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceSparseImageFormatProperties");
    LOOKUP_PD(pd);
    _si->real.GetPhysicalDeviceSparseImageFormatProperties(
        _real, fmt, type, samples, usage, tiling, pCount, pProps);
}

/* ── Extension / layer enumeration ──────────────────────────────────────── */

/* Device extensions VKS3D hides from the app.  Both take a VkSwapchainKHR
 * (vkSetLatencySleepModeNV / vkLatencySleepNV / vkSetLatencyMarkerNV /
 * vkGetLatencyTimingsNV / vkReleaseSwapchainImagesEXT, VkSwapchainPresentFenceInfoEXT)
 * and VKS3D's app-visible swapchain handle is its own StereoSwapchain*, so
 * VKD3D-Proton >= 2.12 crashed the driver right after swapchain creation. */
static bool stereo_hidden_dev_ext(const char *n)
{
    return !strcmp(n, "VK_NV_low_latency2") ||
           !strcmp(n, "VK_EXT_swapchain_maintenance1");
}

VKAPI_ATTR VkResult VKAPI_CALL
stereo_EnumerateDeviceExtensionProperties(
    VkPhysicalDevice pd, const char *pLayerName,
    uint32_t *pCount, VkExtensionProperties *pProps)
{
    STEREO_LOG("CALLED stereo_EnumerateDeviceExtensionProperties");
    LOOKUP_PD_R(pd, VK_ERROR_INITIALIZATION_FAILED);
    if (pLayerName || !_si->stereo.enabled)   /* stereo off: nothing is hidden, real swapchains are used */
        return _si->real.EnumerateDeviceExtensionProperties(_real, pLayerName, pCount, pProps);
    uint32_t n = 0;
    VkResult r = _si->real.EnumerateDeviceExtensionProperties(_real, NULL, &n, NULL);
    if (r != VK_SUCCESS)
        return r;
    VkExtensionProperties *all = n ? malloc(n * sizeof(*all)) : NULL;
    if (n && !all)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    r = _si->real.EnumerateDeviceExtensionProperties(_real, NULL, &n, all);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
        free(all);
        return r;
    }
    uint32_t kept = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (stereo_hidden_dev_ext(all[i].extensionName))
            continue;
        all[kept++] = all[i];
    }
    if (!pProps) {
        *pCount = kept;
        free(all);
        return VK_SUCCESS;
    }
    uint32_t w = (*pCount < kept) ? *pCount : kept;
    if (w)
        memcpy(pProps, all, w * sizeof(*all));
    *pCount = w;
    free(all);
    return (w < kept) ? VK_INCOMPLETE : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
stereo_EnumerateDeviceLayerProperties(
    VkPhysicalDevice pd, uint32_t *pCount, VkLayerProperties *pProps)
{
    STEREO_LOG("CALLED stereo_EnumerateDeviceLayerProperties");
    LOOKUP_PD_R(pd, VK_ERROR_INITIALIZATION_FAILED);
    return _si->real.EnumerateDeviceLayerProperties(_real, pCount, pProps);
}

/* ── Surface queries ─────────────────────────────────────────────────────── */
/*
 * These are the functions that were failing with ERROR_INITIALIZATION_FAILED.
 * The real ICD's surface support function was being called with VKS3D's
 * StereoPhysicalDevice* handle instead of the real VkPhysicalDevice.
 */

VKAPI_ATTR VkResult VKAPI_CALL
stereo_GetPhysicalDeviceSurfaceSupportKHR(
    VkPhysicalDevice pd,
    uint32_t         queueFamilyIndex,
    VkSurfaceKHR     surface,
    VkBool32        *pSupported)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceSurfaceSupportKHR");
    STEREO_LOG("stereo_GetPhysicalDeviceSurfaceSupportKHR: pd=%p surface=%p", (void*)pd, (void*)(uintptr_t)surface);
    LOOKUP_PD_R(pd, VK_ERROR_INITIALIZATION_FAILED);
    STEREO_LOG("stereo_GetPhysicalDeviceSurfaceSupportKHR: _real=%p _si=%p real_inst=%p",
               (void*)_real, (void*)_si, (void*)_si->real_instance);
    if (!_si->real.GetPhysicalDeviceSurfaceSupportKHR) {
        STEREO_ERR("stereo_GetPhysicalDeviceSurfaceSupportKHR: real fn is NULL");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    VkResult _r = _si->real.GetPhysicalDeviceSurfaceSupportKHR(
        _real, queueFamilyIndex, surface, pSupported);
    if (_r) STEREO_ERR("stereo_GetPhysicalDeviceSurfaceSupportKHR: real returned %d"
                       " (real_pd=%p surf=%p inst=%p fn=%p)",
                       (int)_r, (void*)_real, (void*)(uintptr_t)surface,
                       (void*)_si->real_instance,
                       (void*)(uintptr_t)(uintptr_t)_si->real.GetPhysicalDeviceSurfaceSupportKHR);
    return _r;
}

VKAPI_ATTR VkResult VKAPI_CALL
stereo_GetPhysicalDeviceSurfaceCapabilitiesKHR(
    VkPhysicalDevice           pd,
    VkSurfaceKHR               surface,
    VkSurfaceCapabilitiesKHR  *pCaps)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceSurfaceCapabilitiesKHR");
    STEREO_LOG("stereo_GetPhysicalDeviceSurfaceCapabilitiesKHR: pd=%p surface=%p", (void*)pd, (void*)(uintptr_t)surface);
    LOOKUP_PD_R(pd, VK_ERROR_INITIALIZATION_FAILED);
    STEREO_LOG("stereo_GetPhysicalDeviceSurfaceCapabilitiesKHR: _real=%p real_inst=%p",
               (void*)_real, (void*)_si->real_instance);
    if (!_si->real.GetPhysicalDeviceSurfaceCapabilitiesKHR) {
        STEREO_ERR("stereo_GetPhysicalDeviceSurfaceCapabilitiesKHR: real fn is NULL");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    VkResult _r = _si->real.GetPhysicalDeviceSurfaceCapabilitiesKHR(_real, surface, pCaps);
    if (_r) STEREO_ERR("stereo_GetPhysicalDeviceSurfaceCapabilitiesKHR: real returned %d"
                       " (real_pd=%p surf=%p inst=%p)",
                       (int)_r, (void*)_real, (void*)(uintptr_t)surface,
                       (void*)_si->real_instance);
    return _r;
}

VKAPI_ATTR VkResult VKAPI_CALL
stereo_GetPhysicalDeviceSurfaceFormatsKHR(
    VkPhysicalDevice    pd,
    VkSurfaceKHR        surface,
    uint32_t           *pCount,
    VkSurfaceFormatKHR *pFormats)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceSurfaceFormatsKHR");
    STEREO_LOG("stereo_GetPhysicalDeviceSurfaceFormatsKHR: pd=%p surface=%p", (void*)pd, (void*)(uintptr_t)surface);
    LOOKUP_PD_R(pd, VK_ERROR_INITIALIZATION_FAILED);
    if (!_si->real.GetPhysicalDeviceSurfaceFormatsKHR) {
        STEREO_ERR("stereo_GetPhysicalDeviceSurfaceFormatsKHR: real fn is NULL");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    /* NV3D mode: the shared D3D11/D3D9 texture is B8G8R8A8.  Offer only BGRA surface
     * formats so apps/DXVK pick a swapchain format that matches it (DXVK picks
     * R8G8B8A8 for D3D10/11 apps otherwise -> red/blue swapped).                    */
    if (_si->stereo.enabled && _si->stereo.present_mode == STEREO_PRESENT_NV3DLIB) {
        uint32_t n = 0;
        VkResult r0 = _si->real.GetPhysicalDeviceSurfaceFormatsKHR(_real, surface, &n, NULL);
        if (r0 == VK_SUCCESS && n) {
            VkSurfaceFormatKHR *all = (VkSurfaceFormatKHR *)malloc(n * sizeof(*all));
            if (all) {
                r0 = _si->real.GetPhysicalDeviceSurfaceFormatsKHR(_real, surface, &n, all);
                if (r0 == VK_SUCCESS || r0 == VK_INCOMPLETE) {
                    uint32_t k = 0;
                    for (uint32_t i = 0; i < n; i++)
                        if (all[i].format == VK_FORMAT_B8G8R8A8_UNORM ||
                            all[i].format == VK_FORMAT_B8G8R8A8_SRGB)
                            all[k++] = all[i];
                    if (k) {
                        n = k;
                        if (!pFormats) {
                            *pCount = n;
                            free(all);
                            return VK_SUCCESS;
                        }
                        uint32_t w = (*pCount < n) ? *pCount : n;
                        memcpy(pFormats, all, w * sizeof(*all));
                        *pCount = w;
                        free(all);
                        return (w < n) ? VK_INCOMPLETE : VK_SUCCESS;
                    }
                }
                free(all);
            }
        }
    }
    VkResult _r = _si->real.GetPhysicalDeviceSurfaceFormatsKHR(_real, surface, pCount, pFormats);
    if (_r) STEREO_ERR("stereo_GetPhysicalDeviceSurfaceFormatsKHR: real returned %d", (int)_r);
    return _r;
}

VKAPI_ATTR VkResult VKAPI_CALL
stereo_GetPhysicalDeviceSurfacePresentModesKHR(
    VkPhysicalDevice  pd,
    VkSurfaceKHR      surface,
    uint32_t         *pCount,
    VkPresentModeKHR *pModes)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceSurfacePresentModesKHR");
    STEREO_LOG("stereo_GetPhysicalDeviceSurfacePresentModesKHR: pd=%p surface=%p", (void*)pd, (void*)(uintptr_t)surface);
    LOOKUP_PD_R(pd, VK_ERROR_INITIALIZATION_FAILED);
    if (!_si->real.GetPhysicalDeviceSurfacePresentModesKHR) {
        STEREO_ERR("stereo_GetPhysicalDeviceSurfacePresentModesKHR: real fn is NULL");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    VkResult _r = _si->real.GetPhysicalDeviceSurfacePresentModesKHR(_real, surface, pCount, pModes);
    if (_r) STEREO_ERR("stereo_GetPhysicalDeviceSurfacePresentModesKHR: real returned %d", (int)_r);
    return _r;
}

/* ── Vulkan 1.3 core physdev functions ───────────────────────────────────── */

/* vkGetPhysicalDeviceToolProperties (Vulkan 1.3 core, promoted from EXT).
 * Required by Vulkan loader v7 when the ICD declares api_version >= 1.3.
 * Pass through to the real ICD; if the driver is older than 1.3 and lacks the
 * function, return VK_SUCCESS with zero tools — this is a valid response and
 * the loader accepts it. */
VKAPI_ATTR VkResult VKAPI_CALL
stereo_GetPhysicalDeviceToolProperties(
    VkPhysicalDevice                    pd,
    uint32_t                           *pToolCount,
    VkPhysicalDeviceToolProperties     *pProperties)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceToolProperties");
    LOOKUP_PD_R(pd, VK_ERROR_INITIALIZATION_FAILED);
    /* Try 1.3 core name first */
    typedef VkResult (VKAPI_PTR *PFN_t)(VkPhysicalDevice, uint32_t*, VkPhysicalDeviceToolProperties*);
    PFN_t fn = (PFN_t)(uintptr_t)_si->real_get_instance_proc_addr(
        _si->real_instance, "vkGetPhysicalDeviceToolProperties");
    if (!fn)
        fn = (PFN_t)(uintptr_t)_si->real_get_instance_proc_addr(
            _si->real_instance, "vkGetPhysicalDeviceToolPropertiesEXT");
    if (fn)
        return fn(_real, pToolCount, pProperties);
    /* Driver predates 1.3 — no tools active */
    if (pToolCount) *pToolCount = 0;
    return VK_SUCCESS;
}

/* EXT alias — same implementation */
VKAPI_ATTR VkResult VKAPI_CALL
stereo_GetPhysicalDeviceToolPropertiesEXT(
    VkPhysicalDevice                    pd,
    uint32_t                           *pToolCount,
    VkPhysicalDeviceToolProperties     *pProperties)
{
    STEREO_LOG("CALLED stereo_GetPhysicalDeviceToolPropertiesEXT");
    return stereo_GetPhysicalDeviceToolProperties(pd, pToolCount, pProperties);
}
