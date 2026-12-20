/*
 * icd_main.c — Vulkan ICD entry points
 *
 * The Vulkan loader calls:
 *   1. vk_icdNegotiateLoaderICDInterfaceVersion   — agree on ABI version
 *   2. vk_icdGetInstanceProcAddr(NULL, ...)        — pre-instance queries
 *   3. vk_icdGetInstanceProcAddr(instance, ...)    — all other lookups
 *
 * We return our wrapped function pointers for intercepted functions
 * and passthrough pointers for everything else.
 */

#include <stdio.h>
#include <string.h>
#include "stereo_icd.h"

/* ── Global real-ICD get-instance-proc-addr ─────────────────────────────── */
/* Set during CreateInstance from the loaded real ICD */
/* Forward declarations for real-ICD proc-addr getters (stereo.c) */
PFN_vkGetInstanceProcAddr stereo_get_real_pdPA(void);
stereo_dl_t               stereo_get_real_icd_handle(void);

/* ── Helper: map function name → our wrapped pointer ─────────────────────── */
static PFN_vkVoidFunction get_instance_proc_addr_internal(
    VkInstance instance, const char *name)
{
    /* Pre-instance commands */
    if (!strcmp(name, "vkCreateInstance"))
        return (PFN_vkVoidFunction)stereo_CreateInstance;
    if (!strcmp(name, "vkEnumerateInstanceExtensionProperties"))
        return (PFN_vkVoidFunction)stereo_EnumerateInstanceExtensionProperties;
    if (!strcmp(name, "vkEnumerateInstanceVersion"))
        return (PFN_vkVoidFunction)stereo_EnumerateInstanceVersion;

    if (!instance)
        return NULL;

    StereoInstance *si = stereo_instance_from_handle(instance);

    STEREO_LOG(
        "GIPA request: %s instance=%p",
        name ? name : "<NULL>",
        (void *)(uintptr_t)instance);

    /* ── Instance-level commands ─────────────────────────────────────────── */
    if (!strcmp(name, "vkDestroyInstance"))
        return (PFN_vkVoidFunction)stereo_DestroyInstance;
    if (!strcmp(name, "vkEnumeratePhysicalDevices"))
        return (PFN_vkVoidFunction)stereo_EnumeratePhysicalDevices;

    /*
     * Physical device functions — return our own wrapper stubs (defined at the
     * bottom of this file), NOT the real ICD's raw function pointers.
     *
     * We must not return the real ICD's pointer here: the loader will call it
     * with VKS3D's StereoPhysicalDevice* handle (which is what we returned
     * from vkEnumeratePhysicalDevices), not the real ICD's VkPhysicalDevice.
     * The real ICD does not recognise our handle and returns errors.
     * Our wrappers look up the real handle via stereo_physdev_from_handle()
     * before forwarding to the real ICD.
     */
/* PD_FN: return our wrapper stub for any function whose first argument is
 * VkPhysicalDevice.  We MUST NOT return the real ICD's raw pointer here:
 * the loader calls it with the real physdev handle — this is fine because
 * the real ICD's VkPhysicalDevice.  The real ICD would dereference our
 * wrapper as its own internal struct, corrupt heap state, and crash.      */
#define PD_FN(fn) if (!strcmp(name, "vk"#fn)) return (PFN_vkVoidFunction)stereo_##fn;

    /* ── Vulkan 1.0 core ── */
    PD_FN(GetPhysicalDeviceProperties)
    PD_FN(GetPhysicalDeviceFeatures)
    PD_FN(GetPhysicalDeviceMemoryProperties)
    PD_FN(GetPhysicalDeviceQueueFamilyProperties)
    PD_FN(GetPhysicalDeviceFormatProperties)
    PD_FN(GetPhysicalDeviceImageFormatProperties)
    PD_FN(GetPhysicalDeviceSparseImageFormatProperties)
    PD_FN(EnumerateDeviceExtensionProperties)
    PD_FN(EnumerateDeviceLayerProperties)
    /* ── Vulkan 1.1 core (promoted from KHR) ── */
    PD_FN(GetPhysicalDeviceProperties2)
    PD_FN(GetPhysicalDeviceFeatures2)
    PD_FN(GetPhysicalDeviceMemoryProperties2)
    PD_FN(GetPhysicalDeviceQueueFamilyProperties2)
    PD_FN(GetPhysicalDeviceFormatProperties2)
    PD_FN(GetPhysicalDeviceImageFormatProperties2)
    PD_FN(GetPhysicalDeviceSparseImageFormatProperties2)
    PD_FN(GetPhysicalDeviceExternalBufferProperties)
    PD_FN(GetPhysicalDeviceExternalFenceProperties)
    PD_FN(GetPhysicalDeviceExternalSemaphoreProperties)
    /* ── VkPhysicalDeviceGroup enumeration (handles inside need wrapping) ── */
    PD_FN(EnumeratePhysicalDeviceGroups)
    /* ── Surface KHR ── */
    PD_FN(GetPhysicalDeviceSurfaceSupportKHR)
    PD_FN(GetPhysicalDeviceSurfaceCapabilitiesKHR)
    PD_FN(GetPhysicalDeviceSurfaceFormatsKHR)
    PD_FN(GetPhysicalDeviceSurfacePresentModesKHR)
    /* Vulkan 1.3 core physdev */
    PD_FN(GetPhysicalDeviceToolProperties)
    PD_FN(GetPhysicalDeviceToolPropertiesEXT)
    PD_FN(GetPhysicalDeviceSurfaceCapabilities2KHR)
    PD_FN(GetPhysicalDeviceSurfaceFormats2KHR)
    PD_FN(GetPhysicalDevicePresentRectanglesKHR)
    PD_FN(GetPhysicalDeviceDisplayPropertiesKHR)
    PD_FN(GetPhysicalDeviceDisplayPlanePropertiesKHR)
    PD_FN(GetDisplayPlaneSupportedDisplaysKHR)
    PD_FN(GetDisplayModePropertiesKHR)
    PD_FN(CreateDisplayModeKHR)
    PD_FN(GetDisplayPlaneCapabilitiesKHR)
    PD_FN(GetPhysicalDeviceDisplayProperties2KHR)
    PD_FN(GetPhysicalDeviceDisplayPlaneProperties2KHR)
    PD_FN(GetDisplayModeProperties2KHR)
    PD_FN(GetDisplayPlaneCapabilities2KHR)
    PD_FN(GetPhysicalDeviceSurfaceCapabilities2EXT)
    /* ── Win32 ── */
#ifdef VK_KHR_win32_surface
    PD_FN(GetPhysicalDeviceWin32PresentationSupportKHR)
#endif
    /* ── EXT extensions ── */
#ifdef VK_EXT_full_screen_exclusive
    PD_FN(GetPhysicalDeviceSurfacePresentModes2EXT)
#endif
#ifdef VK_EXT_calibrated_timestamps
    PD_FN(GetPhysicalDeviceCalibrateableTimeDomainsEXT)
#endif
    PD_FN(GetPhysicalDeviceMultisamplePropertiesEXT)
    /* KHR/NV additions: must be wrapped, never the real driver's raw pointer */
    PD_FN(GetPhysicalDeviceCalibrateableTimeDomainsKHR)
    PD_FN(GetPhysicalDeviceFragmentShadingRatesKHR)
    PD_FN(GetPhysicalDeviceCooperativeMatrixPropertiesKHR)
    PD_FN(GetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV)
    PD_FN(GetPhysicalDeviceVideoCapabilitiesKHR)
    PD_FN(GetPhysicalDeviceVideoFormatPropertiesKHR)
    PD_FN(GetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR)
    PD_FN(GetPhysicalDeviceOpticalFlowImageFormatsNV)
    PD_FN(AcquireWinrtDisplayNV)
    PD_FN(GetWinrtDisplayNV)
    /* ── NV / NVX vendor extensions ── */
    PD_FN(GetPhysicalDeviceExternalImageFormatPropertiesNV)
    PD_FN(GetPhysicalDeviceGeneratedCommandsPropertiesNVX)
#ifdef VK_NV_cooperative_matrix
    PD_FN(GetPhysicalDeviceCooperativeMatrixPropertiesNV)
#endif
#ifdef VK_NV_coverage_reduction_mode
    PD_FN(GetPhysicalDeviceSupportedFramebufferMixedSamplesCombinationsNV)
#endif
#undef PD_FN

    /* ── KHR aliases — same underlying wrapper as the core 1.1 function ──── */
    /* Vulkan 1.1 promoted these KHR extensions to core.  The NVIDIA ICD uses
     * the same function pointer for both names.  We alias to the core wrapper
     * rather than duplicating stubs. */
    if (!strcmp(name, "vkGetPhysicalDeviceProperties2KHR"))
        return (PFN_vkVoidFunction)stereo_GetPhysicalDeviceProperties2;
    if (!strcmp(name, "vkGetPhysicalDeviceFeatures2KHR"))
        return (PFN_vkVoidFunction)stereo_GetPhysicalDeviceFeatures2;
    if (!strcmp(name, "vkGetPhysicalDeviceMemoryProperties2KHR"))
        return (PFN_vkVoidFunction)stereo_GetPhysicalDeviceMemoryProperties2;
    if (!strcmp(name, "vkGetPhysicalDeviceQueueFamilyProperties2KHR"))
        return (PFN_vkVoidFunction)stereo_GetPhysicalDeviceQueueFamilyProperties2;
    if (!strcmp(name, "vkGetPhysicalDeviceFormatProperties2KHR"))
        return (PFN_vkVoidFunction)stereo_GetPhysicalDeviceFormatProperties2;
    if (!strcmp(name, "vkGetPhysicalDeviceImageFormatProperties2KHR"))
        return (PFN_vkVoidFunction)stereo_GetPhysicalDeviceImageFormatProperties2;
    if (!strcmp(name, "vkGetPhysicalDeviceSparseImageFormatProperties2KHR"))
        return (PFN_vkVoidFunction)stereo_GetPhysicalDeviceSparseImageFormatProperties2;
    if (!strcmp(name, "vkGetPhysicalDeviceExternalBufferPropertiesKHR"))
        return (PFN_vkVoidFunction)stereo_GetPhysicalDeviceExternalBufferProperties;
    if (!strcmp(name, "vkGetPhysicalDeviceExternalFencePropertiesKHR"))
        return (PFN_vkVoidFunction)stereo_GetPhysicalDeviceExternalFenceProperties;
    if (!strcmp(name, "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR"))
        return (PFN_vkVoidFunction)stereo_GetPhysicalDeviceExternalSemaphoreProperties;
    if (!strcmp(name, "vkEnumeratePhysicalDeviceGroupsKHR"))
        return (PFN_vkVoidFunction)stereo_EnumeratePhysicalDeviceGroups;

    /* ── Instance-level surface / debug ─────────────────────────────────── */
    /* These take VkInstance as first arg.  We MUST wrap them so the real ICD
     * receives si->real_instance, not our StereoInstance* wrapper. */
    if (!strcmp(name, "vkDestroySurfaceKHR"))
        return (PFN_vkVoidFunction)stereo_DestroySurfaceKHR;
#ifdef VK_KHR_win32_surface
    if (!strcmp(name, "vkCreateWin32SurfaceKHR"))
        return (PFN_vkVoidFunction)stereo_CreateWin32SurfaceKHR;
#endif
    if (!strcmp(name, "vkCreateDebugReportCallbackEXT"))
        return (PFN_vkVoidFunction)stereo_CreateDebugReportCallbackEXT;
    if (!strcmp(name, "vkDestroyDebugReportCallbackEXT"))
        return (PFN_vkVoidFunction)stereo_DestroyDebugReportCallbackEXT;
    if (!strcmp(name, "vkDebugReportMessageEXT"))
        return (PFN_vkVoidFunction)stereo_DebugReportMessageEXT;
    if (!strcmp(name, "vkCreateDebugUtilsMessengerEXT"))
        return (PFN_vkVoidFunction)stereo_CreateDebugUtilsMessengerEXT;
    if (!strcmp(name, "vkDestroyDebugUtilsMessengerEXT"))
        return (PFN_vkVoidFunction)stereo_DestroyDebugUtilsMessengerEXT;
    if (!strcmp(name, "vkSubmitDebugUtilsMessageEXT"))
        return (PFN_vkVoidFunction)stereo_SubmitDebugUtilsMessageEXT;

    /* CreateDevice is wrapped */
    if (!strcmp(name, "vkCreateDevice"))
        return (PFN_vkVoidFunction)stereo_CreateDevice;

    /* ── Device-level commands ───────────────────────────────────────────── */
    /* For device commands, the loader uses vkGetDeviceProcAddr which maps to
     * our stereo_GetDeviceProcAddr below.  We still handle them here for
     * callers that go through vkGetInstanceProcAddr for device funcs. */
    if (!strcmp(name, "vkGetDeviceProcAddr"))
        return (PFN_vkVoidFunction)stereo_GetDeviceProcAddr;
    if (!strcmp(name, "vkDestroyDevice"))
        return (PFN_vkVoidFunction)stereo_DestroyDevice;
    if (!strcmp(name, "vkCreateImageView"))
        return (PFN_vkVoidFunction)stereo_CreateImageView;
    if (!strcmp(name, "vkCreateFramebuffer"))
        return (PFN_vkVoidFunction)stereo_CreateFramebuffer;
    if (!strcmp(name, "vkDestroyFramebuffer"))
        return (PFN_vkVoidFunction)stereo_DestroyFramebuffer;
    if (!strcmp(name, "vkCmdBeginRenderPass"))
        return (PFN_vkVoidFunction)stereo_CmdBeginRenderPass;
    if (!strcmp(name, "vkCmdBeginRenderPass2") || !strcmp(name, "vkCmdBeginRenderPass2KHR"))
        return (PFN_vkVoidFunction)stereo_CmdBeginRenderPass2;
    if (!strcmp(name, "vkDestroyRenderPass"))
        return (PFN_vkVoidFunction)stereo_DestroyRenderPass;
    if (!strcmp(name, "vkCreateRenderPass"))
        return (PFN_vkVoidFunction)stereo_CreateRenderPass;
#ifdef VK_KHR_create_renderpass2
    if (!strcmp(name, "vkCreateRenderPass2KHR"))
        return (PFN_vkVoidFunction)stereo_CreateRenderPass2KHR;
#endif
    if (!strcmp(name, "vkCreateShaderModule"))
        return (PFN_vkVoidFunction)stereo_CreateShaderModule;
    if (!strcmp(name, "vkDestroyShaderModule"))
        return (PFN_vkVoidFunction)stereo_DestroyShaderModule;
    if (!strcmp(name, "vkCreateShadersEXT"))
        return (PFN_vkVoidFunction)stereo_CreateShadersEXT;
    if (!strcmp(name, "vkDestroyShaderEXT"))
        return (PFN_vkVoidFunction)stereo_DestroyShaderEXT;
    if (!strcmp(name, "vkCmdBindShadersEXT"))
        return (PFN_vkVoidFunction)stereo_CmdBindShadersEXT;
    if (!strcmp(name, "vkCreateSwapchainKHR"))
        return (PFN_vkVoidFunction)stereo_CreateSwapchainKHR;
    if (!strcmp(name, "vkDestroySwapchainKHR"))
        return (PFN_vkVoidFunction)stereo_DestroySwapchainKHR;
    if (!strcmp(name, "vkGetSwapchainImagesKHR"))
        return (PFN_vkVoidFunction)stereo_GetSwapchainImagesKHR;
    if (!strcmp(name, "vkAcquireNextImageKHR"))
        return (PFN_vkVoidFunction)stereo_AcquireNextImageKHR;
    if (!strcmp(name, "vkQueuePresentKHR"))
        return (PFN_vkVoidFunction)stereo_QueuePresentKHR;

    /* Everything else: forward instance-level functions dynamically. */
    if (si && name) {
        if (strncmp(name, "vkGetPhysicalDevice",           19) == 0 ||
            strncmp(name, "vkEnumerateDevice",             17) == 0 ||
            strncmp(name, "vkEnumeratePhysicalDeviceGroup", 30) == 0) {
            /* Forward unknown physdev functions via generic trampoline.
             * The trampoline translates our StereoPhysdev* to real_pd
             * before calling the real ICD function pointer. */
            extern PFN_vkVoidFunction stereo_physdev_trampoline_lookup(
                StereoInstance *si, const char *name);
            PFN_vkVoidFunction t = stereo_physdev_trampoline_lookup(si, name);
            if (t) return t;
            /* NEVER hand out the real driver's raw pointer for a physdev-level
             * function: the caller passes VKS3D's StereoPhysdev* wrapper and the
             * real driver would dereference it as its own VkPhysicalDevice. */
            STEREO_LOG("GIPA physdev '%s' has no wrapper stub -> NULL", name);
            return NULL;
        }
        PFN_vkVoidFunction fn =
            si->real_get_instance_proc_addr(si->real_instance, name);
        if (fn) {
            STEREO_LOG("GIPA fallback(real): %s -> %p", name, fn);
            return fn;
        }
        PFN_vkGetInstanceProcAddr pdPA = stereo_get_real_pdPA();
        if (pdPA) {
            PFN_vkVoidFunction fp =
                pdPA(si->real_instance, name);
            STEREO_LOG("GIPA fallback(loader): %s -> %p", name, fp);
            return fp;
        }
    }
    return NULL;
}


/* ── Device-level proc addr ─────────────────────────────────────────────────
 *
 * The Vulkan loader calls vkGetDeviceProcAddr(device, name) to build the
 * device dispatch table.  If we don't intercept this, the loader gets
 * NVIDIA's real vkGetDeviceProcAddr which returns NVIDIA's own function
 * pointers — bypassing ALL of VKS3D's device-level wrappers (swapchain,
 * present, render pass injection).  This is why stereo was not working.
 *
 * We must intercept every device-level command VKS3D wraps, then forward
 * everything else to the real device.
 */
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
stereo_GetDeviceProcAddr(VkDevice device, const char *pName)
{
    STEREO_LOG("CALLED stereo_GetDeviceProcAddr");
    if (!pName)
        return NULL;
    STEREO_LOG(
        "GDPA request: %s device=%p",
        pName,
        (void *)(uintptr_t)device);
#define GDPA_WRAP(name, fn) \
    if (!strcmp(pName, name)) { \
        STEREO_LOG("GDPA WRAPPED %s -> %p", name, (void *)fn); \
        return (PFN_vkVoidFunction)fn; \
    }
    /* ── VKS3D wrapped device commands ───────────────────────────── */
    GDPA_WRAP("vkGetDeviceProcAddr",
              stereo_GetDeviceProcAddr);
    GDPA_WRAP("vkDestroyDevice",
              stereo_DestroyDevice);
    GDPA_WRAP("vkCreateImage",
              stereo_CreateImage);
    GDPA_WRAP("vkCreateImageView",
              stereo_CreateImageView);
    GDPA_WRAP("vkCreateFramebuffer",
              stereo_CreateFramebuffer);
    GDPA_WRAP("vkDestroyFramebuffer",
              stereo_DestroyFramebuffer);
    GDPA_WRAP("vkCmdBeginRenderPass",
              stereo_CmdBeginRenderPass);
    GDPA_WRAP("vkCmdBeginRenderPass2",
              stereo_CmdBeginRenderPass2);
    GDPA_WRAP("vkCmdBeginRenderPass2KHR",
              stereo_CmdBeginRenderPass2);
    GDPA_WRAP("vkDestroyRenderPass",
              stereo_DestroyRenderPass);
    GDPA_WRAP("vkDestroyImage",
              stereo_DestroyImage);
    GDPA_WRAP("vkCmdCopyImage",
              stereo_CmdCopyImage);
    GDPA_WRAP("vkCmdBlitImage",
              stereo_CmdBlitImage);
    if (!strcmp(pName, "vkCmdCopyImage2") || !strcmp(pName, "vkCmdCopyImage2KHR") ||
        !strcmp(pName, "vkCmdBlitImage2") || !strcmp(pName, "vkCmdBlitImage2KHR")) {
        /* Only expose the wrapper if the real device exposes the function. */
        extern StereoDevice g_devices[];
        extern uint32_t g_device_count;
        for (uint32_t ci = 0; ci < g_device_count; ci++) {
            if (g_devices[ci].real_device == device &&
                g_devices[ci].real.GetDeviceProcAddr) {
                if (!g_devices[ci].real.GetDeviceProcAddr(g_devices[ci].real_device, pName))
                    return NULL;
                return (PFN_vkVoidFunction)(strstr(pName, "Copy") ?
                    (void *)stereo_CmdCopyImage2 : (void *)stereo_CmdBlitImage2);
            }
        }
    }
    if (!strcmp(pName, "vkWaitForPresentKHR")) {
    /* Only expose the wrapper if the real device actually has VK_KHR_present_wait enabled. */
        extern StereoDevice g_devices[];
        extern uint32_t g_device_count;
        for (uint32_t wi = 0; wi < g_device_count; wi++) {
            if (g_devices[wi].real_device == device &&
                g_devices[wi].real.GetDeviceProcAddr) {
                if (g_devices[wi].real.GetDeviceProcAddr(g_devices[wi].real_device, pName))
                    return (PFN_vkVoidFunction)stereo_WaitForPresentKHR;
                return NULL;
            }
        }
    }
    GDPA_WRAP("vkCmdEndRenderPass",
              stereo_CmdEndRenderPass);
    GDPA_WRAP("vkCmdBeginRendering",
              stereo_CmdBeginRendering);
    GDPA_WRAP("vkCmdBeginRenderingKHR",
              stereo_CmdBeginRendering);
    GDPA_WRAP("vkCmdEndRendering",
              stereo_CmdEndRendering);
    GDPA_WRAP("vkCmdEndRenderingKHR",
              stereo_CmdEndRendering);
    GDPA_WRAP("vkCmdBindPipeline",
              stereo_CmdBindPipeline);
    GDPA_WRAP("vkCmdDraw",
              stereo_CmdDraw);
    GDPA_WRAP("vkCmdDrawIndexed",
              stereo_CmdDrawIndexed);
    GDPA_WRAP("vkCmdDrawIndirect",
              stereo_CmdDrawIndirect);
    GDPA_WRAP("vkCmdDrawIndexedIndirect",
              stereo_CmdDrawIndexedIndirect);
    GDPA_WRAP("vkAllocateCommandBuffers",
              stereo_AllocateCommandBuffers);
    GDPA_WRAP("vkFreeCommandBuffers",
              stereo_FreeCommandBuffers);
    GDPA_WRAP("vkDestroyCommandPool",
              stereo_DestroyCommandPool);
    GDPA_WRAP("vkAllocateDescriptorSets",
              stereo_AllocateDescriptorSets);
    GDPA_WRAP("vkFreeDescriptorSets",
              stereo_FreeDescriptorSets);
    GDPA_WRAP("vkResetDescriptorPool",
              stereo_ResetDescriptorPool);
    GDPA_WRAP("vkDestroyDescriptorPool",
              stereo_DestroyDescriptorPool);
    GDPA_WRAP("vkUpdateDescriptorSets",
              stereo_UpdateDescriptorSets);
    GDPA_WRAP("vkCreateDescriptorUpdateTemplate",
              stereo_CreateDescriptorUpdateTemplate);
    GDPA_WRAP("vkDestroyDescriptorUpdateTemplate",
              stereo_DestroyDescriptorUpdateTemplate);
    GDPA_WRAP("vkUpdateDescriptorSetWithTemplate",
              stereo_UpdateDescriptorSetWithTemplate);
    if (!strcmp(pName, "vkCreateDescriptorUpdateTemplateKHR"))
        return (PFN_vkVoidFunction)stereo_CreateDescriptorUpdateTemplate;
    if (!strcmp(pName, "vkDestroyDescriptorUpdateTemplateKHR"))
        return (PFN_vkVoidFunction)stereo_DestroyDescriptorUpdateTemplate;
    if (!strcmp(pName, "vkUpdateDescriptorSetWithTemplateKHR"))
        return (PFN_vkVoidFunction)stereo_UpdateDescriptorSetWithTemplate;
    GDPA_WRAP("vkCreateBuffer", stereo_CreateBuffer);
    GDPA_WRAP("vkDestroyBuffer", stereo_DestroyBuffer);
    GDPA_WRAP("vkBindBufferMemory", stereo_BindBufferMemory);
    GDPA_WRAP("vkBindBufferMemory2", stereo_BindBufferMemory2);
    if (!strcmp(pName, "vkBindBufferMemory2KHR"))
    {
        StereoDevice *sd = stereo_device_from_handle(device);
        if (sd && sd->real.BindBufferMemory2) return (PFN_vkVoidFunction)stereo_BindBufferMemory2;
    }
    GDPA_WRAP("vkMapMemory", stereo_MapMemory);
    GDPA_WRAP("vkUnmapMemory", stereo_UnmapMemory);
    if (!strcmp(pName, "vkGetBufferDeviceAddress") || !strcmp(pName, "vkGetBufferDeviceAddressKHR"))
    {
        StereoDevice *sd = stereo_device_from_handle(device);
        if (sd && sd->real.GetBufferDeviceAddress)
            return (PFN_vkVoidFunction)stereo_GetBufferDeviceAddress;
    }
    GDPA_WRAP("vkCmdBindDescriptorSets",
              stereo_CmdBindDescriptorSets);
    GDPA_WRAP("vkCreateDescriptorSetLayout",
              stereo_CreateDescriptorSetLayout);
    GDPA_WRAP("vkDestroyDescriptorSetLayout",
              stereo_DestroyDescriptorSetLayout);
    GDPA_WRAP("vkCreatePipelineLayout",
              stereo_CreatePipelineLayout);
    GDPA_WRAP("vkDestroyPipelineLayout",
              stereo_DestroyPipelineLayout);
#ifdef VK_EXT_descriptor_buffer
    if (!strcmp(pName, "vkGetDescriptorSetLayoutSizeEXT") ||
        !strcmp(pName, "vkGetDescriptorSetLayoutBindingOffsetEXT") ||
        !strcmp(pName, "vkGetDescriptorEXT") ||
        !strcmp(pName, "vkCmdBindDescriptorBuffersEXT") ||
        !strcmp(pName, "vkCmdSetDescriptorBufferOffsetsEXT") ||
        !strcmp(pName, "vkCmdBindDescriptorBufferEmbeddedSamplersEXT")
#if defined(VK_KHR_maintenance6)
        || !strcmp(pName, "vkCmdSetDescriptorBufferOffsets2EXT")
#endif
        )
    {
        StereoDevice *sd = stereo_device_from_handle(device);
        if (!sd)
            return NULL;
        if (!strcmp(pName, "vkGetDescriptorSetLayoutSizeEXT") && sd->real.GetDescriptorSetLayoutSizeEXT)
            return (PFN_vkVoidFunction)stereo_GetDescriptorSetLayoutSizeEXT;
        if (!strcmp(pName, "vkGetDescriptorSetLayoutBindingOffsetEXT") && sd->real.GetDescriptorSetLayoutBindingOffsetEXT)
            return (PFN_vkVoidFunction)stereo_GetDescriptorSetLayoutBindingOffsetEXT;
        if (!strcmp(pName, "vkGetDescriptorEXT") && sd->real.GetDescriptorEXT)
            return (PFN_vkVoidFunction)stereo_GetDescriptorEXT;
        if (!strcmp(pName, "vkCmdBindDescriptorBuffersEXT") && sd->real.CmdBindDescriptorBuffersEXT)
            return (PFN_vkVoidFunction)stereo_CmdBindDescriptorBuffersEXT;
        if (!strcmp(pName, "vkCmdSetDescriptorBufferOffsetsEXT") && sd->real.CmdSetDescriptorBufferOffsetsEXT)
            return (PFN_vkVoidFunction)stereo_CmdSetDescriptorBufferOffsetsEXT;
        if (!strcmp(pName, "vkCmdBindDescriptorBufferEmbeddedSamplersEXT") && sd->real.CmdBindDescriptorBufferEmbeddedSamplersEXT)
            return (PFN_vkVoidFunction)stereo_CmdBindDescriptorBufferEmbeddedSamplersEXT;
#if defined(VK_KHR_maintenance6)
        if (!strcmp(pName, "vkCmdSetDescriptorBufferOffsets2EXT") && sd->real.CmdSetDescriptorBufferOffsets2EXT)
            return (PFN_vkVoidFunction)stereo_CmdSetDescriptorBufferOffsets2EXT;
#endif
        return NULL;
    }
#endif
#ifdef VK_KHR_maintenance6
    if (!strcmp(pName, "vkCmdBindDescriptorSets2KHR") ||
        !strcmp(pName, "vkCmdBindDescriptorSets2"))
    {
        extern StereoDevice g_devices[];
        extern uint32_t g_device_count;
        for (uint32_t bi = 0; bi < g_device_count; bi++)
        {
            if (g_devices[bi].real_device == device &&
                g_devices[bi].real.CmdBindDescriptorSets2KHR)
                return (PFN_vkVoidFunction)stereo_CmdBindDescriptorSets2KHR;
        }
        return NULL;
    }
#endif
    GDPA_WRAP("vkCreateRenderPass",
              stereo_CreateRenderPass);
#ifdef VK_KHR_create_renderpass2
    GDPA_WRAP("vkCreateRenderPass2KHR",
              stereo_CreateRenderPass2KHR);
    GDPA_WRAP("vkCreateRenderPass2",
              stereo_CreateRenderPass2KHR);
#endif
    GDPA_WRAP("vkCreateRayTracingPipelinesKHR",
              stereo_CreateRayTracingPipelinesKHR);
    GDPA_WRAP("vkCmdTraceRaysKHR",
              stereo_CmdTraceRaysKHR);
    GDPA_WRAP("vkCreateShaderModule",
              stereo_CreateShaderModule);
    GDPA_WRAP("vkDestroyShaderModule",
              stereo_DestroyShaderModule);
    GDPA_WRAP("vkCreateShadersEXT",
              stereo_CreateShadersEXT);
    GDPA_WRAP("vkDestroyShaderEXT",
              stereo_DestroyShaderEXT);
    GDPA_WRAP("vkCmdBindShadersEXT",
              stereo_CmdBindShadersEXT);
    //GDPA_WRAP("vkCmdSetViewport",
    //          stereo_CmdSetViewport);
    //GDPA_WRAP("vkCmdSetScissor",
    //          stereo_CmdSetScissor);
    //GDPA_WRAP("vkCmdSetCullMode",
    //          stereo_CmdSetCullMode);
    //GDPA_WRAP("vkCmdSetCullModeEXT",
    //          stereo_CmdSetCullMode);
    //GDPA_WRAP("vkCmdSetFrontFace",
    //          stereo_CmdSetFrontFace);
    //GDPA_WRAP("vkCmdSetFrontFaceEXT",
    //          stereo_CmdSetFrontFace);
    //GDPA_WRAP("vkCmdSetPrimitiveTopology",
    //          stereo_CmdSetPrimitiveTopology);
    //GDPA_WRAP("vkCmdSetPrimitiveTopologyEXT",
    //          stereo_CmdSetPrimitiveTopology);
    //GDPA_WRAP("vkCmdSetViewportWithCountEXT",
    //          stereo_CmdSetViewportWithCountEXT);
    //GDPA_WRAP("vkCmdSetScissorWithCountEXT",
    //          stereo_CmdSetScissorWithCountEXT);
    //GDPA_WRAP("vkCmdSetDepthTestEnableEXT",
    //          stereo_CmdSetDepthTestEnableEXT);
    //GDPA_WRAP("vkCmdSetDepthWriteEnableEXT",
    //          stereo_CmdSetDepthWriteEnableEXT);
    //GDPA_WRAP("vkCmdSetDepthCompareOpEXT",
    //          stereo_CmdSetDepthCompareOpEXT);
    //GDPA_WRAP("vkCmdSetRasterizerDiscardEnableEXT",
    //          stereo_CmdSetRasterizerDiscardEnableEXT);
    //GDPA_WRAP("vkCmdSetPolygonModeEXT",
    //          stereo_CmdSetPolygonModeEXT);
    //GDPA_WRAP("vkCmdSetRasterizationSamplesEXT",
    //          stereo_CmdSetRasterizationSamplesEXT);
    //GDPA_WRAP("vkCmdSetAlphaToCoverageEnableEXT",
    //          stereo_CmdSetAlphaToCoverageEnableEXT);
    //GDPA_WRAP("vkCmdSetDepthBiasEnableEXT",
    //          stereo_CmdSetDepthBiasEnableEXT);
    //GDPA_WRAP("vkCmdSetStencilTestEnableEXT",
    //          stereo_CmdSetStencilTestEnableEXT);
    //GDPA_WRAP("vkCmdSetPrimitiveRestartEnableEXT",
    //          stereo_CmdSetPrimitiveRestartEnableEXT);
    //GDPA_WRAP("vkCmdSetSampleMaskEXT",
    //          stereo_CmdSetSampleMaskEXT);
    //GDPA_WRAP("vkCmdSetColorBlendEnableEXT",
    //          stereo_CmdSetColorBlendEnableEXT);
    //GDPA_WRAP("vkCmdSetColorWriteMaskEXT",
    //          stereo_CmdSetColorWriteMaskEXT);
    //GDPA_WRAP("vkCmdSetVertexInputEXT",
    //          stereo_CmdSetVertexInputEXT);
    if (!strcmp(pName, "vkCreateGraphicsPipelines")) {
        STEREO_LOG(
            "GDPA wrapper addr=%p stereo_CreateGraphicsPipelines=%p",
            (void*)stereo_CreateGraphicsPipelines,
            (void*)&stereo_CreateGraphicsPipelines);
        STEREO_LOG(
            "GDPA returning stereo_CreateGraphicsPipelines=%p",
            (void*)stereo_CreateGraphicsPipelines);
        STEREO_LOG(
            "GDPA WRAPPED vkCreateGraphicsPipelines -> %p",
            (void*)stereo_CreateGraphicsPipelines);
        return (PFN_vkVoidFunction)stereo_CreateGraphicsPipelines;
    }
    GDPA_WRAP("vkCreateSwapchainKHR",
              stereo_CreateSwapchainKHR);
    GDPA_WRAP("vkDestroySwapchainKHR",
              stereo_DestroySwapchainKHR);
    GDPA_WRAP("vkGetSwapchainImagesKHR",
              stereo_GetSwapchainImagesKHR);
    GDPA_WRAP("vkAcquireNextImageKHR",
              stereo_AcquireNextImageKHR);
    GDPA_WRAP("vkQueuePresentKHR",
              stereo_QueuePresentKHR);
#undef GDPA_WRAP
    /*
     * Forward everything else.
     */
    extern StereoDevice g_devices[];
    extern uint32_t g_device_count;
    for (uint32_t i = 0; i < g_device_count; i++) {
        if (g_devices[i].real_device == device ||
            (VkDevice)(uintptr_t)&g_devices[i] == device) {
            PFN_vkGetDeviceProcAddr real_gdpa =
                g_devices[i].real.GetDeviceProcAddr;
            if (real_gdpa) {
                PFN_vkVoidFunction fp =
                    real_gdpa(g_devices[i].real_device, pName);
                STEREO_LOG(
                    "GDPA FALLBACK %s -> %p",
                    pName,
                    (void *)fp);
                return fp;
            }
            break;
        }
    }
    STEREO_LOG(
        "GDPA FALLBACK NO DEVICE %s",
        pName);
    return get_instance_proc_addr_internal(
        VK_NULL_HANDLE,
        pName);
}

/* ── Loader interface v6+: DXGI adapter physdev enumeration ─────────────────
 *
 * At loader interface version 6+, the Vulkan loader uses DXGI adapter
 * enumeration alongside the ICD registry.  For each DXGI adapter it calls
 * vk_icdEnumerateAdapterPhysicalDevices on every registered ICD.
 *
 * If we don't implement this, the loader falls back to the old
 * vkEnumeratePhysicalDevices path for VKS3D but ALSO loads nvoglv64 via
 * DXGI (if nvoglv64 implements interface v6+), presenting the app with BOTH
 * VKS3D's and nvoglv64's physdevs.  The app then picks nvoglv64's physdev
 * for rendering, completely bypassing stereo_CreateDevice.
 *
 * Fix: implement the function, forward to the real ICD, and wrap the
 * returned physdevs so the app only ever sees StereoPhysdev* handles.      */
VKAPI_ATTR VkResult VKAPI_CALL
vk_icdEnumerateAdapterPhysicalDevices(
    VkInstance  instance,
    LUID        adapterLUID,
    uint32_t   *pPhysicalDeviceCount,
    VkPhysicalDevice *pPhysicalDevices)
{
    STEREO_LOG("vk_icdEnumerateAdapterPhysicalDevices: instance=%p LUID=%08lx:%08lx",
               (void*)instance,
               (unsigned long)adapterLUID.HighPart,
               (unsigned long)adapterLUID.LowPart);

    StereoInstance *si = stereo_instance_from_handle(instance);
    if (!si) {
        STEREO_ERR("vk_icdEnumerateAdapterPhysicalDevices: unknown instance %p", (void*)instance);
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    /* Look up real ICD's adapter enumeration function via GetProcAddress.
     * It's an ICD entry point, not a Vulkan API function, so it's not in
     * the vkGetInstanceProcAddr table. */
    typedef VkResult (VKAPI_PTR *PFN_EnumAdapter)(
        VkInstance, LUID, uint32_t *, VkPhysicalDevice *);
    stereo_dl_t real_mod = stereo_get_real_icd_handle();
    PFN_EnumAdapter real_fn = real_mod
        ? (PFN_EnumAdapter)GetProcAddress((HMODULE)real_mod,
                                           "vk_icdEnumerateAdapterPhysicalDevices")
        : NULL;

    if (!real_fn) {
        /* Real ICD doesn't implement it — fall back to standard enumeration */
        STEREO_LOG("vk_icdEnumerateAdapterPhysicalDevices: real ICD has no adapter fn, "
                   "falling back to vkEnumeratePhysicalDevices");
        return si->real.EnumeratePhysicalDevices
            ? (VkResult)si->real.EnumeratePhysicalDevices(
                  si->real_instance, pPhysicalDeviceCount, pPhysicalDevices)
            : VK_ERROR_INITIALIZATION_FAILED;
    }

    /* Two-call pattern: first get count, then fill array */
    if (!pPhysicalDevices) {
        VkResult r = real_fn(si->real_instance, adapterLUID, pPhysicalDeviceCount, NULL);
        STEREO_LOG("vk_icdEnumerateAdapterPhysicalDevices: count=%u", *pPhysicalDeviceCount);
        return r;
    }

    /* Get raw physdevs from real ICD then wrap each one */
    uint32_t count = *pPhysicalDeviceCount;
    VkPhysicalDevice raw[MAX_PHYSICAL_DEVICES];
    if (count > MAX_PHYSICAL_DEVICES) count = MAX_PHYSICAL_DEVICES;
    VkResult r = real_fn(si->real_instance, adapterLUID, &count, raw);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) return r;

    for (uint32_t i = 0; i < count; i++) {
        StereoPhysdev *spd = stereo_physdev_get_or_create(raw[i], si);
        pPhysicalDevices[i] = spd ? (VkPhysicalDevice)(uintptr_t)spd : raw[i];
        STEREO_LOG("vk_icdEnumerateAdapterPhysicalDevices: [%u] real=%p wrapper=%p",
                   i, (void*)raw[i], (void*)pPhysicalDevices[i]);
    }
    *pPhysicalDeviceCount = count;
    return r;
}

/* ── ICD negotiation ─────────────────────────────────────────────────────── */
VKAPI_ATTR VkResult VKAPI_CALL
vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t *pVersion)
{
    STEREO_LOG("vk_icdNegotiateLoaderICDInterfaceVersion: called, pVersion=%p",
               (void*)pVersion);
    if (!pVersion) {
        STEREO_ERR("vk_icdNegotiateLoaderICDInterfaceVersion: pVersion is NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    uint32_t requested = *pVersion;
    if (requested > STEREO_ICD_INTERFACE_VERSION)
        *pVersion = STEREO_ICD_INTERFACE_VERSION;

    STEREO_LOG("vk_icdNegotiateLoaderICDInterfaceVersion: requested=%u negotiated=%u",
               requested, *pVersion);
    return VK_SUCCESS;
}

/* ── Primary entry point ─────────────────────────────────────────────────── */
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName)
{
    if (!pName)
        return NULL;
    STEREO_LOG("vk_icdGetInstanceProcAddr: instance=%p name='%s'",
               (void*)instance, pName);
    PFN_vkVoidFunction fn = get_instance_proc_addr_internal(instance, pName);
    STEREO_LOG("vk_icdGetInstanceProcAddr: '%s' -> %p", pName, (void*)(uintptr_t)fn);
    return fn;
}

/* ── Physical device proc addr (ICD interface v4+) ───────────────────────── */
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetPhysicalDeviceProcAddr(VkInstance instance, const char *pName)
{
    if (!pName)
        return NULL;
    STEREO_LOG("vk_icdGetPhysicalDeviceProcAddr: instance=%p name='%s'",
               (void*)instance, pName);
    PFN_vkVoidFunction fn = get_instance_proc_addr_internal(instance, pName);
    STEREO_LOG("vk_icdGetPhysicalDeviceProcAddr: '%s' -> %p", pName, (void*)(uintptr_t)fn);
    return fn;
}

/* ── Public export: vkGetDeviceProcAddr ─────────────────────────────────────
 * Exported from the DLL so the loader can find it.  The loader queries this
 * via GetProcAddress("vkGetDeviceProcAddr") or vk_icdGetInstanceProcAddr.
 */
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetDeviceProcAddr(VkDevice device, const char *pName)
{
    STEREO_LOG(
        "EXPORT vkGetDeviceProcAddr(%s) device=%p",
        pName ? pName : "<NULL>",
        (void *)(uintptr_t)device);
    return stereo_GetDeviceProcAddr(device, pName);
}

/* ── Named DLL exports for device-level intercept functions ─────────────────
 * The loader uses vk_icdGetInstanceProcAddr to get these, but exporting them
 * as named symbols allows tools (vks3d_diag, validation layers, debuggers)
 * to verify presence via GetProcAddress, and provides a fallback for loaders
 * that call GetProcAddress after failing vk_icdGetInstanceProcAddr.
 *
 * Each function simply forwards to the internal stereo_* implementation.
 */
VKAPI_ATTR VkResult VKAPI_CALL
vkCreateSwapchainKHR(VkDevice d, const VkSwapchainCreateInfoKHR *c,
                     const VkAllocationCallbacks *a, VkSwapchainKHR *s)
{ return stereo_CreateSwapchainKHR(d, c, a, s); }

VKAPI_ATTR void VKAPI_CALL
vkDestroySwapchainKHR(VkDevice d, VkSwapchainKHR s, const VkAllocationCallbacks *a)
{ stereo_DestroySwapchainKHR(d, s, a); }

VKAPI_ATTR VkResult VKAPI_CALL
vkGetSwapchainImagesKHR(VkDevice d, VkSwapchainKHR s, uint32_t *c, VkImage *i)
{ return stereo_GetSwapchainImagesKHR(d, s, c, i); }

VKAPI_ATTR VkResult VKAPI_CALL
vkAcquireNextImageKHR(VkDevice d, VkSwapchainKHR s, uint64_t t,
                      VkSemaphore sem, VkFence f, uint32_t *i)
{ return stereo_AcquireNextImageKHR(d, s, t, sem, f, i); }

VKAPI_ATTR VkResult VKAPI_CALL
vkQueuePresentKHR(VkQueue q, const VkPresentInfoKHR *p)
{ return stereo_QueuePresentKHR(q, p); }

VKAPI_ATTR VkResult VKAPI_CALL
vkCreateRenderPass(VkDevice d, const VkRenderPassCreateInfo *c,
                   const VkAllocationCallbacks *a, VkRenderPass *r)
{ return stereo_CreateRenderPass(d, c, a, r); }

#ifdef VK_KHR_create_renderpass2
VKAPI_ATTR VkResult VKAPI_CALL
vkCreateRenderPass2KHR(VkDevice d, const VkRenderPassCreateInfo2 *c,
                       const VkAllocationCallbacks *a, VkRenderPass *r)
{ return stereo_CreateRenderPass2KHR(d, c, a, r); }
#endif

VKAPI_ATTR VkResult VKAPI_CALL
vkCreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo *c,
                     const VkAllocationCallbacks *a, VkShaderModule *s)
{ return stereo_CreateShaderModule(d, c, a, s); }

VKAPI_ATTR void VKAPI_CALL
vkDestroyShaderModule(VkDevice d, VkShaderModule s, const VkAllocationCallbacks *a)
{ stereo_DestroyShaderModule(d, s, a); }

/* Named export: vkCreateImageView */
VKAPI_ATTR VkResult VKAPI_CALL
vkCreateImageView(VkDevice d, const VkImageViewCreateInfo *c,
                  const VkAllocationCallbacks *a, VkImageView *v)
{ return stereo_CreateImageView(d, c, a, v); }
