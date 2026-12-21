#pragma once
/*
 * stereo_icd.h — Vulkan 1.1 Stereoscopic ICD (VKS3D)
 */

#include "platform.h"

#ifdef _WIN32
#  ifndef VK_USE_PLATFORM_WIN32_KHR
#    define VK_USE_PLATFORM_WIN32_KHR
#  endif
#endif

#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>

/* -- Self-contained fallbacks for external memory extensions --------------- */
#if !defined(VK_KHR_external_memory)
#define VK_KHR_external_memory 1
typedef struct VkExternalMemoryImageCreateInfo {
    VkStructureType                       sType;
    const void                           *pNext;
    VkExternalMemoryHandleTypeFlags       handleTypes;
} VkExternalMemoryImageCreateInfo;
#define VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO ((VkStructureType)1000072001)
#endif

#if defined(_WIN32) && !defined(VK_KHR_external_memory_win32)
#define VK_KHR_external_memory_win32 1
#define VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME "VK_KHR_external_memory_win32"

#ifndef VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT
#define VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT \
    ((VkExternalMemoryHandleTypeFlagBits)0x00000008)
#endif

#ifndef VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR
#define VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR \
    ((VkStructureType)1000078000)
#endif

#ifndef VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT
#define VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT \
    ((VkExternalSemaphoreHandleTypeFlagBits)0x00000008)
#endif

#ifndef VK_KHR_external_semaphore_win32

typedef struct VkImportSemaphoreWin32HandleInfoKHR {
    VkStructureType                           sType;
    const void                               *pNext;
    VkSemaphore                               semaphore;
    VkSemaphoreImportFlags                    flags;
    VkExternalSemaphoreHandleTypeFlagBits     handleType;
    HANDLE                                    handle;
    LPCWSTR                                   name;
} VkImportSemaphoreWin32HandleInfoKHR;

#endif

typedef struct VkImportMemoryWin32HandleInfoKHR {
    VkStructureType                          sType;
    const void                              *pNext;
    VkExternalMemoryHandleTypeFlagBits       handleType;
    HANDLE                                   handle;
    LPCWSTR                                  name;
} VkImportMemoryWin32HandleInfoKHR;

typedef struct VkMemoryWin32HandlePropertiesKHR {
    VkStructureType    sType;
    void              *pNext;
    uint32_t           memoryTypeBits;
} VkMemoryWin32HandlePropertiesKHR;

#define VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR  ((VkStructureType)1000073000)
#define VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR   ((VkStructureType)1000073002)

typedef VkResult (VKAPI_PTR *PFN_vkGetMemoryWin32HandlePropertiesKHR)(
    VkDevice                              device,
    VkExternalMemoryHandleTypeFlagBits    handleType,
    HANDLE                                handle,
    VkMemoryWin32HandlePropertiesKHR     *pMemoryWin32HandleProperties);
typedef VkResult (VKAPI_PTR *PFN_vkImportMemoryWin32HandleKHR)(
    VkDevice device,
    const VkImportMemoryWin32HandleInfoKHR *pImportMemoryWin32HandleInfo);

typedef VkResult (VKAPI_PTR *PFN_vkImportSemaphoreWin32HandleKHR)(
    VkDevice device,
    const VkImportSemaphoreWin32HandleInfoKHR *pImportSemaphoreWin32HandleInfo);

#endif /* VK_KHR_external_memory_win32 */
#ifndef PFN_vkImportMemoryWin32HandleKHR
typedef VkResult (VKAPI_PTR *PFN_vkImportMemoryWin32HandleKHR)(
    VkDevice device,
    const VkImportMemoryWin32HandleInfoKHR *pImportMemoryWin32HandleInfo);
#endif

#ifndef PFN_vkImportSemaphoreWin32HandleKHR
typedef VkResult (VKAPI_PTR *PFN_vkImportSemaphoreWin32HandleKHR)(
    VkDevice device,
    const VkImportSemaphoreWin32HandleInfoKHR *pImportSemaphoreWin32HandleInfo);
#endif

/* VkPhysicalDeviceToolProperties compat shim */
#ifndef VK_MAX_EXTENSION_NAME_SIZE
#  define VK_MAX_EXTENSION_NAME_SIZE 256
#endif
#ifndef VK_MAX_DESCRIPTION_SIZE
#  define VK_MAX_DESCRIPTION_SIZE 256
#endif
#if defined(VK_VERSION_1_3)
#elif defined(VK_EXT_tooling_info)
  typedef VkPhysicalDeviceToolPropertiesEXT VkPhysicalDeviceToolProperties;
# ifndef VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TOOL_PROPERTIES
#   define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TOOL_PROPERTIES \
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TOOL_PROPERTIES_EXT
# endif
#else
  typedef VkFlags VkToolPurposeFlags;
  typedef struct VkPhysicalDeviceToolProperties {
      VkStructureType    sType; void *pNext;
      char name[VK_MAX_EXTENSION_NAME_SIZE];
      char version[VK_MAX_EXTENSION_NAME_SIZE];
      VkToolPurposeFlags purposes;
      char description[VK_MAX_DESCRIPTION_SIZE];
      char layer[VK_MAX_EXTENSION_NAME_SIZE];
  } VkPhysicalDeviceToolProperties;
# define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TOOL_PROPERTIES ((VkStructureType)1000245000)
#endif

#ifndef ICD_LOADER_MAGIC
#  define ICD_LOADER_MAGIC 0xCD1CDABA1DABADABULL
#endif
#ifndef SET_LOADER_MAGIC_VALUE
#  define SET_LOADER_MAGIC_VALUE(obj) \
    do { ((VK_LOADER_DATA*)(void*)(obj))->loaderMagic = ICD_LOADER_MAGIC; } while(0)
#endif

#define CHECK_ARRAY_COUNT(count, max, name)                     \
    STEREO_LOG(                                                 \
        "ARRAY OVERFLOW CHECK %s count=%u max=%u",             \
        name,                                                   \
        (unsigned)(count),                                      \
        (unsigned)(max));                                       \
    do {                                                        \
        if ((count) >= (max)) {                                 \
            STEREO_LOG(                                          \
                "ARRAY OVERFLOW %s count=%u max=%u",             \
                name,                                            \
                (unsigned)(count),                               \
                (unsigned)(max));                                \
            __debugbreak();                                      \
        }                                                       \
    } while (0)

#include <stdint.h>
#include <stdbool.h>

/* -- Loader/ICD interface version ------------------------------------------- */
#define STEREO_ICD_INTERFACE_VERSION 7

/* -- Maximum tracked objects ----------------------------------------------- */
#define MAX_INSTANCES           8
#define MAX_PHYSICAL_DEVICES    16
#define MAX_DEVICES             32
#define MAX_RENDER_PASSES       4096
#define MAX_SWAPCHAINS          64
#define MAX_DEPTH_IMAGES        2048

/* -- Shader module cache ---------------------------------------------------- *
 * Stores original (unpatched) SPIR-V for vertex/geometry/tesseval shaders.   *
 * Used by stereo_CreateGraphicsPipelines to patch the correct stage.          *
 * Fragment and compute shaders are never cached.                              */
#define MAX_SHADER_CACHE 65536
typedef struct {
    VkShaderModule  handle;
    uint32_t       *spv;    /* heap copy of original SPIR-V words */
    size_t          words;
    int             exec_model;
} StereoShaderCache;

/* -- Stereo presentation mode ----------------------------------------------- */
typedef enum StereoPresentMode {
    STEREO_PRESENT_AUTO       = 0,
    STEREO_PRESENT_DXGI       = 1,
    STEREO_PRESENT_DX9        = 2,
    STEREO_PRESENT_SBS        = 3,
    STEREO_PRESENT_TAB        = 4,
    STEREO_PRESENT_INTERLACED = 5,
    STEREO_PRESENT_MONO       = 6,
    STEREO_PRESENT_NV3DLIB    = 7,
} StereoPresentMode;

typedef enum StereoProjectionMode {
    STEREO_PROJECTION_PARALLEL = 0,
    STEREO_PROJECTION_OFF_AXIS = 1
} StereoProjectionMode;

typedef struct StereoConfig {
    bool                    enabled;
    float                   separation;
    float                   convergence;
    bool                    flip_eyes;
    float                   left_eye_offset;
    float                   right_eye_offset;
    StereoPresentMode       present_mode;
    uint32_t                override_width;
    uint32_t                override_height;
    uint32_t                refresh_rate;
    bool                    half_fps;
    bool                    multiview;
    bool                    shader_objects_mono;
    bool                    mono_ui;
    bool                    mono_shadow;
    bool                    mono_fullscreen_quad;
    bool                    sky_flatten;
    bool                    sky_extend;
    StereoProjectionMode    projection;
    float                   step_separation;
    float                   step_convergence;
    char                    hotkey_separation_decrease[64];
    char                    hotkey_separation_increase[64];
    char                    hotkey_convergence_decrease[64];
    char                    hotkey_convergence_increase[64];
    char                    hotkey_rate_increase_modifier[64];
    char                    hotkey_rate_decrease_modifier[64];
    char                    hotkey_save_settings[64];
    uint64_t                dyn_addr;   /* device address of StereoUBO (0 = bake offsets into shaders) */
    bool                    nv3d_tracked_game;
} StereoConfig;

void stereo_config_init(StereoConfig *cfg);
void stereo_config_compute_offsets(StereoConfig *cfg);

extern char g_dll_dir[512];
extern char g_exe_dir[512];
extern char g_global_ini[512];
extern char g_local_ini[512];

/* -- Dispatch tables ------------------------------------------------------- */
typedef struct RealInstanceDispatch {
    PFN_vkDestroyInstance                     DestroyInstance;
    PFN_vkEnumeratePhysicalDevices            EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties         GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2        GetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceFeatures           GetPhysicalDeviceFeatures;
    PFN_vkGetPhysicalDeviceFeatures2          GetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceMemoryProperties   GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties2  GetPhysicalDeviceMemoryProperties2;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties  GetPhysicalDeviceQueueFamilyProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties2 GetPhysicalDeviceQueueFamilyProperties2;
    PFN_vkGetPhysicalDeviceFormatProperties   GetPhysicalDeviceFormatProperties;
    PFN_vkGetPhysicalDeviceFormatProperties2  GetPhysicalDeviceFormatProperties2;
    PFN_vkGetPhysicalDeviceImageFormatProperties  GetPhysicalDeviceImageFormatProperties;
    PFN_vkGetPhysicalDeviceSparseImageFormatProperties GetPhysicalDeviceSparseImageFormatProperties;
    PFN_vkEnumerateDeviceExtensionProperties  EnumerateDeviceExtensionProperties;
    PFN_vkEnumerateDeviceLayerProperties      EnumerateDeviceLayerProperties;
    PFN_vkCreateDevice                        CreateDevice;
    PFN_vkDestroySurfaceKHR                   DestroySurfaceKHR;
    PFN_vkGetPhysicalDeviceSurfaceSupportKHR  GetPhysicalDeviceSurfaceSupportKHR;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR GetPhysicalDeviceSurfaceCapabilitiesKHR;
    PFN_vkGetPhysicalDeviceSurfaceFormatsKHR  GetPhysicalDeviceSurfaceFormatsKHR;
    PFN_vkGetPhysicalDeviceSurfacePresentModesKHR GetPhysicalDeviceSurfacePresentModesKHR;
    PFN_vkGetPhysicalDeviceImageFormatProperties2   GetPhysicalDeviceImageFormatProperties2;
    PFN_vkGetPhysicalDeviceSparseImageFormatProperties2 GetPhysicalDeviceSparseImageFormatProperties2;
    PFN_vkGetPhysicalDeviceExternalBufferProperties GetPhysicalDeviceExternalBufferProperties;
    PFN_vkGetPhysicalDeviceExternalFenceProperties  GetPhysicalDeviceExternalFenceProperties;
    PFN_vkGetPhysicalDeviceExternalSemaphoreProperties GetPhysicalDeviceExternalSemaphoreProperties;
    PFN_vkEnumeratePhysicalDeviceGroups             EnumeratePhysicalDeviceGroups;
    PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR  GetPhysicalDeviceSurfaceCapabilities2KHR;
    PFN_vkGetPhysicalDeviceSurfaceFormats2KHR       GetPhysicalDeviceSurfaceFormats2KHR;
    PFN_vkGetPhysicalDevicePresentRectanglesKHR     GetPhysicalDevicePresentRectanglesKHR;
#ifdef VK_KHR_win32_surface
    PFN_vkGetPhysicalDeviceWin32PresentationSupportKHR GetPhysicalDeviceWin32PresentationSupportKHR;
#endif
#ifdef VK_EXT_full_screen_exclusive
    PFN_vkGetPhysicalDeviceSurfacePresentModes2EXT  GetPhysicalDeviceSurfacePresentModes2EXT;
#endif
#ifdef VK_EXT_calibrated_timestamps
    PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsEXT GetPhysicalDeviceCalibrateableTimeDomainsEXT;
#endif
    PFN_vkGetPhysicalDeviceMultisamplePropertiesEXT GetPhysicalDeviceMultisamplePropertiesEXT;
    PFN_vkGetPhysicalDeviceExternalImageFormatPropertiesNV GetPhysicalDeviceExternalImageFormatPropertiesNV;
#ifdef VK_NV_cooperative_matrix
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesNV GetPhysicalDeviceCooperativeMatrixPropertiesNV;
#endif
#ifdef VK_NV_coverage_reduction_mode
    PFN_vkGetPhysicalDeviceSupportedFramebufferMixedSamplesCombinationsNV GetPhysicalDeviceSupportedFramebufferMixedSamplesCombinationsNV;
#endif
    PFN_vkVoidFunction GetPhysicalDeviceGeneratedCommandsPropertiesNVX;
#ifdef VK_KHR_win32_surface
    PFN_vkCreateWin32SurfaceKHR                     CreateWin32SurfaceKHR;
#endif
    PFN_vkCreateDebugReportCallbackEXT              CreateDebugReportCallbackEXT;
    PFN_vkDestroyDebugReportCallbackEXT             DestroyDebugReportCallbackEXT;
    PFN_vkDebugReportMessageEXT                     DebugReportMessageEXT;
    PFN_vkCreateDebugUtilsMessengerEXT              CreateDebugUtilsMessengerEXT;
    PFN_vkDestroyDebugUtilsMessengerEXT             DestroyDebugUtilsMessengerEXT;
    PFN_vkSubmitDebugUtilsMessageEXT                SubmitDebugUtilsMessageEXT;
} RealInstanceDispatch;
typedef struct RealDeviceDispatch {
    PFN_vkGetDeviceProcAddr          GetDeviceProcAddr;
    PFN_vkDestroyDevice              DestroyDevice;
    PFN_vkGetDeviceQueue             GetDeviceQueue;
    PFN_vkQueueSubmit                QueueSubmit;
    PFN_vkQueueWaitIdle              QueueWaitIdle;
    PFN_vkDeviceWaitIdle             DeviceWaitIdle;
    PFN_vkAllocateMemory             AllocateMemory;
    PFN_vkFreeMemory                 FreeMemory;
    PFN_vkMapMemory                  MapMemory;
    PFN_vkUnmapMemory                UnmapMemory;
    PFN_vkFlushMappedMemoryRanges    FlushMappedMemoryRanges;
    PFN_vkInvalidateMappedMemoryRanges InvalidateMappedMemoryRanges;
    PFN_vkBindBufferMemory           BindBufferMemory;
    PFN_vkBindBufferMemory2          BindBufferMemory2;
    PFN_vkBindImageMemory            BindImageMemory;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
    PFN_vkGetImageMemoryRequirements  GetImageMemoryRequirements;
    PFN_vkCreateFence                CreateFence;
    PFN_vkDestroyFence               DestroyFence;
    PFN_vkResetFences                ResetFences;
    PFN_vkGetFenceStatus             GetFenceStatus;
    PFN_vkWaitForFences              WaitForFences;
    PFN_vkCreateSemaphore            CreateSemaphore;
    PFN_vkDestroySemaphore           DestroySemaphore;
    PFN_vkCreateEvent                CreateEvent;
    PFN_vkDestroyEvent               DestroyEvent;
    PFN_vkGetEventStatus             GetEventStatus;
    PFN_vkSetEvent                   SetEvent;
    PFN_vkResetEvent                 ResetEvent;
    PFN_vkCreateQueryPool            CreateQueryPool;
    PFN_vkDestroyQueryPool           DestroyQueryPool;
    PFN_vkGetQueryPoolResults        GetQueryPoolResults;
    PFN_vkCreateBuffer               CreateBuffer;
    PFN_vkDestroyBuffer              DestroyBuffer;
    PFN_vkCreateBufferView           CreateBufferView;
    PFN_vkDestroyBufferView          DestroyBufferView;
    PFN_vkCreateImage                CreateImage;
    PFN_vkDestroyImage               DestroyImage;
    PFN_vkGetImageSubresourceLayout  GetImageSubresourceLayout;
    PFN_vkCreateImageView            CreateImageView;
    PFN_vkDestroyImageView           DestroyImageView;
    PFN_vkCreateShaderModule         CreateShaderModule;
    PFN_vkDestroyShaderModule        DestroyShaderModule;
    PFN_vkCreateShadersEXT           CreateShadersEXT;
    PFN_vkDestroyShaderEXT           DestroyShaderEXT;
    PFN_vkCmdBindShadersEXT          CmdBindShadersEXT;
    PFN_vkCmdSetViewport             CmdSetViewport;
    PFN_vkCmdSetScissor              CmdSetScissor;
    PFN_vkCmdSetCullMode             CmdSetCullMode;
    PFN_vkCmdSetCullModeEXT          CmdSetCullModeEXT;
    PFN_vkCmdSetFrontFace            CmdSetFrontFace;
    PFN_vkCmdSetFrontFaceEXT         CmdSetFrontFaceEXT;
    PFN_vkCmdSetPrimitiveTopology    CmdSetPrimitiveTopology;
    PFN_vkCmdSetPrimitiveTopologyEXT CmdSetPrimitiveTopologyEXT;
    PFN_vkCmdSetViewportWithCountEXT CmdSetViewportWithCountEXT;
    PFN_vkCmdSetScissorWithCountEXT  CmdSetScissorWithCountEXT;
    PFN_vkCmdSetDepthTestEnableEXT   CmdSetDepthTestEnableEXT;
    PFN_vkCmdSetDepthWriteEnableEXT  CmdSetDepthWriteEnableEXT;
    PFN_vkCmdSetDepthCompareOpEXT    CmdSetDepthCompareOpEXT;
    PFN_vkCmdSetRasterizerDiscardEnableEXT CmdSetRasterizerDiscardEnableEXT;
    PFN_vkCmdSetPolygonModeEXT       CmdSetPolygonModeEXT;
    PFN_vkCmdSetRasterizationSamplesEXT CmdSetRasterizationSamplesEXT;
    PFN_vkCmdSetAlphaToCoverageEnableEXT CmdSetAlphaToCoverageEnableEXT;
    PFN_vkCmdSetDepthBiasEnableEXT   CmdSetDepthBiasEnableEXT;
    PFN_vkCmdSetStencilTestEnableEXT CmdSetStencilTestEnableEXT;
    PFN_vkCmdSetPrimitiveRestartEnableEXT CmdSetPrimitiveRestartEnableEXT;
    PFN_vkCmdSetSampleMaskEXT        CmdSetSampleMaskEXT;
    PFN_vkCmdSetColorBlendEnableEXT  CmdSetColorBlendEnableEXT;
    PFN_vkCmdSetColorWriteMaskEXT    CmdSetColorWriteMaskEXT;
    PFN_vkCmdSetVertexInputEXT       CmdSetVertexInputEXT;
    PFN_vkCreatePipelineCache        CreatePipelineCache;
    PFN_vkDestroyPipelineCache       DestroyPipelineCache;
    PFN_vkGetPipelineCacheData       GetPipelineCacheData;
    PFN_vkMergePipelineCaches        MergePipelineCaches;
    PFN_vkCreateGraphicsPipelines    CreateGraphicsPipelines;
    PFN_vkCreateComputePipelines     CreateComputePipelines;
    PFN_vkDestroyPipeline            DestroyPipeline;
    PFN_vkCreateRayTracingPipelinesKHR CreateRayTracingPipelinesKHR;
    PFN_vkCmdTraceRaysKHR            CmdTraceRaysKHR;
    PFN_vkCreatePipelineLayout       CreatePipelineLayout;
    PFN_vkDestroyPipelineLayout      DestroyPipelineLayout;
    PFN_vkCreateSampler              CreateSampler;
    PFN_vkDestroySampler             DestroySampler;
    PFN_vkCreateDescriptorSetLayout  CreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout;
    PFN_vkCreateDescriptorPool       CreateDescriptorPool;
    PFN_vkDestroyDescriptorPool      DestroyDescriptorPool;
    PFN_vkResetDescriptorPool        ResetDescriptorPool;
    PFN_vkAllocateDescriptorSets     AllocateDescriptorSets;
    PFN_vkFreeDescriptorSets         FreeDescriptorSets;
    PFN_vkUpdateDescriptorSets       UpdateDescriptorSets;
    PFN_vkCreateDescriptorUpdateTemplate CreateDescriptorUpdateTemplate;
    PFN_vkDestroyDescriptorUpdateTemplate DestroyDescriptorUpdateTemplate;
    PFN_vkUpdateDescriptorSetWithTemplate UpdateDescriptorSetWithTemplate;
#ifdef VK_EXT_descriptor_buffer
    PFN_vkGetDescriptorSetLayoutSizeEXT GetDescriptorSetLayoutSizeEXT;
    PFN_vkGetDescriptorSetLayoutBindingOffsetEXT GetDescriptorSetLayoutBindingOffsetEXT;
    PFN_vkGetDescriptorEXT GetDescriptorEXT;
    PFN_vkCmdBindDescriptorBuffersEXT CmdBindDescriptorBuffersEXT;
    PFN_vkCmdSetDescriptorBufferOffsetsEXT CmdSetDescriptorBufferOffsetsEXT;
    PFN_vkCmdBindDescriptorBufferEmbeddedSamplersEXT CmdBindDescriptorBufferEmbeddedSamplersEXT;
#endif
#if defined(VK_EXT_descriptor_buffer) && defined(VK_KHR_maintenance6)
    PFN_vkCmdSetDescriptorBufferOffsets2EXT CmdSetDescriptorBufferOffsets2EXT;
#endif
#ifdef VK_KHR_maintenance6
    PFN_vkCmdBindDescriptorSets2KHR CmdBindDescriptorSets2KHR;
#endif
    PFN_vkCreateFramebuffer          CreateFramebuffer;
    PFN_vkDestroyFramebuffer         DestroyFramebuffer;
    PFN_vkCreateRenderPass           CreateRenderPass;
    PFN_vkCreateRenderPass2KHR       CreateRenderPass2KHR;
    PFN_vkDestroyRenderPass          DestroyRenderPass;
    PFN_vkGetRenderAreaGranularity   GetRenderAreaGranularity;
    PFN_vkCreateCommandPool          CreateCommandPool;
    PFN_vkDestroyCommandPool         DestroyCommandPool;
    PFN_vkResetCommandPool           ResetCommandPool;
    PFN_vkAllocateCommandBuffers     AllocateCommandBuffers;
    PFN_vkFreeCommandBuffers         FreeCommandBuffers;
    PFN_vkBeginCommandBuffer         BeginCommandBuffer;
    PFN_vkEndCommandBuffer           EndCommandBuffer;
    PFN_vkResetCommandBuffer         ResetCommandBuffer;
    PFN_vkCmdBindPipeline            CmdBindPipeline;
    PFN_vkCmdSetLineWidth            CmdSetLineWidth;
    PFN_vkCmdSetDepthBias            CmdSetDepthBias;
    PFN_vkCmdSetBlendConstants       CmdSetBlendConstants;
    PFN_vkCmdSetDepthBounds          CmdSetDepthBounds;
    PFN_vkCmdSetStencilCompareMask   CmdSetStencilCompareMask;
    PFN_vkCmdSetStencilWriteMask     CmdSetStencilWriteMask;
    PFN_vkCmdSetStencilReference     CmdSetStencilReference;
    PFN_vkCmdBindDescriptorSets      CmdBindDescriptorSets;
    PFN_vkCmdBindIndexBuffer         CmdBindIndexBuffer;
    PFN_vkCmdBindVertexBuffers       CmdBindVertexBuffers;
    PFN_vkCmdDraw                    CmdDraw;
    PFN_vkCmdDrawIndexed             CmdDrawIndexed;
    PFN_vkCmdDrawIndirect            CmdDrawIndirect;
    PFN_vkCmdDrawIndexedIndirect     CmdDrawIndexedIndirect;
    PFN_vkCmdDispatch                CmdDispatch;
    PFN_vkCmdDispatchIndirect        CmdDispatchIndirect;
    PFN_vkCmdCopyBuffer              CmdCopyBuffer;
    PFN_vkCmdCopyImage               CmdCopyImage;
    PFN_vkCmdBlitImage               CmdBlitImage;
    PFN_vkCmdCopyBufferToImage       CmdCopyBufferToImage;
    PFN_vkCmdCopyImageToBuffer       CmdCopyImageToBuffer;
    PFN_vkCmdUpdateBuffer            CmdUpdateBuffer;
    PFN_vkCmdFillBuffer              CmdFillBuffer;
    PFN_vkCmdClearColorImage         CmdClearColorImage;
    PFN_vkCmdClearDepthStencilImage  CmdClearDepthStencilImage;
    PFN_vkCmdClearAttachments        CmdClearAttachments;
    PFN_vkCmdResolveImage            CmdResolveImage;
    PFN_vkCmdSetEvent                CmdSetEvent;
    PFN_vkCmdResetEvent              CmdResetEvent;
    PFN_vkCmdWaitEvents              CmdWaitEvents;
    PFN_vkCmdPipelineBarrier         CmdPipelineBarrier;
    PFN_vkCmdBeginQuery              CmdBeginQuery;
    PFN_vkCmdEndQuery                CmdEndQuery;
    PFN_vkCmdResetQueryPool          CmdResetQueryPool;
    PFN_vkCmdWriteTimestamp          CmdWriteTimestamp;
    PFN_vkCmdCopyQueryPoolResults    CmdCopyQueryPoolResults;
    PFN_vkCmdPushConstants           CmdPushConstants;
    PFN_vkCmdBeginRenderPass         CmdBeginRenderPass;
    PFN_vkCmdNextSubpass             CmdNextSubpass;
    PFN_vkCmdEndRenderPass           CmdEndRenderPass;
    PFN_vkCmdBeginRenderPass2        CmdBeginRenderPass2;
    PFN_vkWaitForPresentKHR          WaitForPresentKHR;
    PFN_vkGetBufferDeviceAddress     GetBufferDeviceAddress;
    PFN_vkCmdCopyImage2              CmdCopyImage2;
    PFN_vkCmdBlitImage2              CmdBlitImage2;
    PFN_vkCmdBeginRendering          CmdBeginRendering;
    PFN_vkCmdEndRendering            CmdEndRendering;
    PFN_vkCmdExecuteCommands         CmdExecuteCommands;
    PFN_vkCreateSwapchainKHR         CreateSwapchainKHR;
    PFN_vkDestroySwapchainKHR        DestroySwapchainKHR;
    PFN_vkGetSwapchainImagesKHR      GetSwapchainImagesKHR;
    PFN_vkAcquireNextImageKHR        AcquireNextImageKHR;
    PFN_vkQueuePresentKHR            QueuePresentKHR;
    PFN_vkGetMemoryWin32HandlePropertiesKHR GetMemoryWin32HandlePropertiesKHR;
    VkResult (VKAPI_PTR *ImportMemoryWin32HandleKHR)(
        VkDevice,
        const VkImportMemoryWin32HandleInfoKHR *);

    VkResult (VKAPI_PTR *ImportSemaphoreWin32HandleKHR)(
        VkDevice,
        const VkImportSemaphoreWin32HandleInfoKHR *);
} RealDeviceDispatch;

/* -- Object wrappers ------------------------------------------------------- */

#define MAX_SURFACES 16
typedef struct StereoSurfaceHWND { VkSurfaceKHR surface; HWND hwnd; } StereoSurfaceHWND;

typedef struct StereoInstance {
    VK_LOADER_DATA            loader_data;
    VkInstance                real_instance;
    RealInstanceDispatch      real;
    StereoConfig              stereo;
    PFN_vkGetInstanceProcAddr real_get_instance_proc_addr;
    VkDebugUtilsMessengerEXT  debug_messenger;
    StereoSurfaceHWND         surface_hwnd[MAX_SURFACES];
    uint32_t                  surface_hwnd_count;
} StereoInstance;

static inline HWND stereo_si_hwnd_for_surface(StereoInstance *si, VkSurfaceKHR surface)
{
    for (uint32_t i=0; i<si->surface_hwnd_count; i++)
        if (si->surface_hwnd[i].surface==surface) return si->surface_hwnd[i].hwnd;
    return NULL;
}

typedef struct StereoPhysdev {
    VK_LOADER_DATA   loader_data;
    VkPhysicalDevice real_pd;
    StereoInstance  *si;
} StereoPhysdev;

typedef struct StereoSwapchain {
    VkSwapchainKHR    real_swapchain;
    VkSwapchainKHR    app_handle;
    VkDevice          device;
    uint32_t          app_width, app_height;
    VkFormat          format;
    bool              stereo_active, dxgi_mode;
    bool              resize_reused;
    uint32_t          image_count;
    VkImage          *stereo_images;
    VkDeviceMemory   *stereo_memory;
    VkImageView      *stereo_views_arr;
    HWND              hwnd;
    void             *dxgi_sc, *shared_d3d11_tex;
    HANDLE            shared_nt_handle;
    VkCommandPool     barrier_pool;
    VkCommandBuffer  *barrier_cmds;
    VkFence          *barrier_fences;
    uint32_t          acquire_idx;
    /* GPU blit compose � replaces CPU readback + GDI for SBS/TAB */
    VkImage    *comp_sc_images;     /* real output swapchain images  */
    uint32_t    comp_sc_count;
    VkSemaphore comp_acquire_sem;   /* image-available semaphore     */
    VkSemaphore comp_blit_done_sem; /* blit-complete semaphore       */
    /* Multi-image swapchains: the app is told app_image_count images (>= its
     * minImageCount); image_count of them are really allocated (1 for modes that
     * can only own a single render target; the rest alias image 0). */
    uint32_t    app_image_count;
    uint32_t    req_image_count;    /* internal image count requested before allocation */
    uint32_t    present_idx;        /* internal image being presented (QueuePresent)    */
    uint32_t    cur_idx;            /* internal image most recently acquired            */
    VkSemaphore *comp_acquire_sems; /* per internal image: real-SC acquire semaphore    */
    uint32_t    comp_acquire_sem_count;
    VkSemaphore *comp_blit_sems;    /* per real-SC image: blit-done / present semaphore */
    uint32_t    comp_blit_sem_count;
    VkImage          *sbs_images;
    uint32_t          sbs_width;
    StereoPresentMode present_mode;
    bool              cpu_ok;
    VkCommandPool     cpu_pool;
    VkCommandBuffer   cpu_cmd;
    VkFence           cpu_fence;
    VkBuffer          cpu_buf;
    VkDeviceMemory    cpu_mem;
    void             *cpu_map;
    uint32_t          cpu_eye_bytes;
    VkImage           nv3d_sbs_image;
    VkDeviceMemory    nv3d_sbs_memory;
    VkImageView       nv3d_sbs_view;
} StereoSwapchain;

typedef struct StereoRenderPassInfo {
    VkRenderPass  handle;
    bool          has_multiview;
    uint32_t      view_mask;
    uint32_t      subpass_count;
    VkRenderPass  mv_handle;     /* multiview version � VK_NULL_HANDLE until framebuffer confirms */
    uint32_t      shading_rate_attachment;
    bool          has_shading_rate_attachment;
    uint8_t       _pad[2];
} StereoRenderPassInfo;

typedef struct StereoFramebufferTrack {
    VkFramebuffer fb;
    VkRenderPass  rp;      /* original RP */
    VkRenderPass  rp_used_at_create;
    VkRenderPass  mv_rp;   /* multiview RP */
    bool          has_mv;
} StereoFramebufferTrack;

typedef struct StereoDescriptorSetTrack {
    VkDescriptorSet set;
    VkDescriptorPool pool;
    struct StereoDescriptorSetTrack *next;
} StereoDescriptorSetTrack;
typedef struct StereoDescriptorResourceTrack {
    VkDescriptorSet set;
    uint32_t binding;
    uint32_t array_element;
    VkDescriptorType descriptor_type;
    VkImageView image_view;
    VkImageLayout image_layout;
    VkBool32 upgraded;
    struct StereoDescriptorResourceTrack *next;
} StereoDescriptorResourceTrack;
typedef struct StereoDescriptorTemplateTrack {
    VkDescriptorUpdateTemplate handle;
    VkDescriptorUpdateTemplateType template_type;
    uint32_t entry_count;
    VkDescriptorUpdateTemplateEntry *entries;
    struct StereoDescriptorTemplateTrack *next;
} StereoDescriptorTemplateTrack;
typedef struct StereoPipelineInfo
{
    VkPipeline pipeline;
    VkRenderPass original_renderpass;
    VkRenderPass mv_renderpass;
    uint32_t stage_count;
    VkShaderModule vs_module;
    VkShaderModule fs_module;
    VkShaderModule gs_module;
    VkShaderModule ms_module;
    VkBool32 rt_raygen;
    VkBool32 patched_rt_raygen;
    VkBool32 patched_vs;
    VkBool32 patched_fs;
    VkBool32 patched_ms;
    /* Classification recorded at pipeline creation */
    VkBool32 is_quad;
    uint32_t vertex_binding_count;
    uint64_t vs_hash;
    VkBool32 depth_test_enable;
    VkBool32 depth_write_enable;
    VkCompareOp depth_compare_op;
    VkBool32 blend_enable;
    /* Vulkan 1.3 dynamic rendering multiview */
    uint32_t view_mask;
    /* Projection-UBO candidate discovered while scanning the patched stage */
    VkBool32 has_proj_ubo;
    uint32_t proj_set;
    uint32_t proj_binding;
    uint32_t proj_member_mask;
    uint32_t proj_var;
} StereoPipelineInfo;


#define MAX_DESC_BUFFER_TRACK 128
#define MAX_DESC_MEMORY_TRACK 128
#define MAX_DESC_BLOB_TRACK 1024
#define MAX_DESC_LAYOUT_TRACK 1024
#define MAX_DESC_BINDING_OFFSET_TRACK 8192
#define MAX_DESC_PIPELINE_LAYOUT_TRACK 512
#define MAX_DESC_PIPELINE_LAYOUT_SETS 4096
#define MAX_DESC_CB_BUFFER_BIND_TRACK 512
#define MAX_DESC_CB_BUFFER_BINDINGS 16
typedef struct StereoDescBufferTrack { VkBuffer buffer; VkDeviceMemory memory; VkDeviceSize size; VkDeviceSize memory_offset; VkDeviceAddress address; VkBufferUsageFlags usage; } StereoDescBufferTrack;
typedef struct StereoDescMemoryTrack { VkDeviceMemory memory; void *mapped; VkDeviceSize map_offset; VkDeviceSize map_size; } StereoDescMemoryTrack;
typedef struct StereoDescBlobTrack { uint8_t bytes[16]; uint32_t size; VkImageView view; VkDescriptorType type; VkImageLayout layout; uint64_t hash; } StereoDescBlobTrack;
typedef struct StereoDescLayoutTrack { VkDescriptorSetLayout layout; VkDeviceSize size; } StereoDescLayoutTrack;
typedef struct StereoDescBindingOffsetTrack { VkDescriptorSetLayout layout; uint32_t binding; VkDeviceSize offset; } StereoDescBindingOffsetTrack;
typedef struct StereoDescPipelineLayoutTrack { VkPipelineLayout layout; uint32_t first_set; uint32_t set_count; } StereoDescPipelineLayoutTrack;
typedef struct StereoDescPipelineLayoutSetTrack { VkPipelineLayout layout; uint32_t set; VkDescriptorSetLayout descriptor_layout; } StereoDescPipelineLayoutSetTrack;
typedef struct StereoDescCommandBufferTrack { VkCommandBuffer cb; uint32_t count; VkDeviceAddress addresses[MAX_DESC_CB_BUFFER_BINDINGS]; VkBufferUsageFlags usages[MAX_DESC_CB_BUFFER_BINDINGS]; } StereoDescCommandBufferTrack;

typedef struct StereoDevice {
    /* MUST be first: loader reads *(void**)device for dispatch table. */
    VK_LOADER_DATA         loader_data;
    VkDevice               real_device;
    StereoInstance        *si;
    VkPhysicalDevice       real_physdev;
    RealDeviceDispatch     real;
    StereoConfig           stereo;
    VkBuffer               stereo_ubo;
    VkDeviceMemory         stereo_ubo_mem;
    void                  *stereo_ubo_map;
    StereoRenderPassInfo   render_passes[MAX_RENDER_PASSES];
    uint32_t               render_pass_count;
    StereoSwapchain        swapchains[MAX_SWAPCHAINS];
    uint32_t               swapchain_count;
    VkImage                intercepted_depth[MAX_DEPTH_IMAGES];
    uint32_t               intercepted_depth_count;
    /* Color attachment images also upgraded to arrayLayers=2 for deferred stereo */
#define MAX_COLOR_IMAGES        2048
    VkImage                intercepted_color[MAX_COLOR_IMAGES];
    uint32_t               intercepted_color_count;
    VkImage                intercepted_storage[MAX_COLOR_IMAGES];
    uint32_t               intercepted_storage_count;
    uint32_t               stereo_w, stereo_h;
    /* Upgraded image-view tracking for per-framebuffer multiview decision */
#define MAX_UPGRADED_VIEWS     4096
    VkImageView            upgraded_views[MAX_UPGRADED_VIEWS];
    uint32_t               upgraded_view_count;
    /* Per-framebuffer: which render pass (multiview version) was used */
#define MAX_FB_TRACK           512
    StereoFramebufferTrack fb_tracks[MAX_FB_TRACK];
    uint32_t               fb_track_count;
    stereo_mutex_t         lock;
    /* -- Multiview render pass tracking ----------------------------------- *
     * Set to true when stereo_CreateRenderPass successfully injects          *
     * viewMask=0x3 into a swapchain output render pass.                      *
     * alt_cpu_readback uses this to decide layer_count (1 vs 2):             *
     *   true  → both layers rendered → read layer_count=2                    *
     *   false → DXVK / app did not use PRESENT_SRC_KHR as finalLayout →     *
     *           layer 1 is UNDEFINED → read layer_count=1, show left for     *
     *           both eyes (2D, not black, not a GPU TDR).                    */
    bool                   multiview_pass_exists;
    /* -- Shader module cache for deferred SPIR-V patching ----------------- *
     * stereo_CreateShaderModule stores original SPIR-V here for VS/GS/TES.  *
     * stereo_CreateGraphicsPipelines picks the last pre-rast stage, patches  *
     * it, creates a temporary VkShaderModule, builds the pipeline, then      *
     * destroys the temporary module — all in one call.                        *
     * stereo_DestroyShaderModule frees the cache entry.                       */
    StereoShaderCache      shader_cache[MAX_SHADER_CACHE];
    uint32_t               shader_cache_count;
    /* -- Temporary patched shader modules (alive until DestroyDevice) ----- *
     * Driver 426.06 holds a reference to module SPIR-V even after           *
     * CreateGraphicsPipelines returns, so we must not destroy the temp      *
     * module immediately.  Pool them here and destroy in stereo_DestroyDevice */
#define MAX_TMP_MODULES 512
    VkShaderModule         tmp_modules[MAX_TMP_MODULES];
    uint32_t               tmp_module_count;
    /* -- D3D11 / DXGI stereo output ---------------------------------------- */
    bool                   d3d11_ok, dxgi_init_in_progress;
    void                  *d3d11_dev, *d3d11_ctx, *nvapi_stereo, *nvapi_lib, *d3d11_lib;
    /* -- Graphics queue ----------------------------------------------------- */
    VkQueue                gfx_queue;
    uint32_t               gfx_qf;
    /* -- INI file paths ----------------------------------------------------- */
    char                   global_ini[512];
    char                   local_ini[512];
    /* -- Hotkey debounce ---------------------------------------------------- */
    uint32_t               hotkey_prev;
    /* -- D3D9 direct-mode state --------------------------------------------- */
    bool                   dx9_ok;
    void                  *dx9_lib, *dx9_d3d, *dx9_dev, *dx9_surf, *dx9_nvstereo;
    /* -- NV3D-Lib direct stereo output ------------------------------------- */
    bool                   nv3d_ok;
    void                  *nv3d_iface;
    VkImage                nv3d_image;
    VkDeviceMemory         nv3d_memory;
    VkSemaphore            nv3d_timeline;
    uint64_t               nv3d_value;
    HANDLE                 nv3d_mem_handle;
    HANDLE                 nv3d_fence_handle;
    uint32_t               nv3d_width;
    uint32_t               nv3d_height;
    /* -- Compose swap chain state ------------------------------------------- */
    bool                   comp_ok;
    HWND                   comp_hwnd;
    void                  *comp_composed;
    uint32_t               comp_w, comp_h;
    /* -- Pipelines ------------------------------------------- */
    StereoPipelineInfo *pipeline_info;
    uint32_t pipeline_info_count;
    uint32_t pipeline_info_capacity;
    /* -- CommandBuffer -> currently bound graphics pipeline -------- */
#define MAX_CB_TRACK 4096
    struct {
        VkCommandBuffer cb;
        VkPipeline pipeline;
        uint32_t subpass;
        VkRenderPass render_pass;
        VkFramebuffer framebuffer;
    } cb_track[MAX_CB_TRACK];
    uint32_t cb_track_count;
    struct {
        VkCommandBuffer cb;
        VkCommandPool pool;
    } allocated_command_buffers[MAX_CB_TRACK];
    uint32_t allocated_command_buffer_count;
    VkImage upgraded_images[MAX_UPGRADED_VIEWS];
    uint32_t upgraded_image_count;
    StereoDescriptorSetTrack *descriptor_sets;
    StereoDescriptorResourceTrack *descriptor_resources;
    StereoDescriptorTemplateTrack *descriptor_templates;
    StereoDescBufferTrack desc_buffers[MAX_DESC_BUFFER_TRACK];
    uint32_t desc_buffer_count;
    StereoDescMemoryTrack desc_memories[MAX_DESC_MEMORY_TRACK];
    uint32_t desc_memory_count;
    StereoDescBlobTrack desc_blobs[MAX_DESC_BLOB_TRACK];
    uint32_t desc_blob_count;
    StereoDescLayoutTrack desc_layouts[MAX_DESC_LAYOUT_TRACK];
    uint32_t desc_layout_count;
    StereoDescBindingOffsetTrack desc_binding_offsets[MAX_DESC_BINDING_OFFSET_TRACK];
    uint32_t desc_binding_offset_count;
    StereoDescPipelineLayoutTrack desc_pipeline_layouts[MAX_DESC_PIPELINE_LAYOUT_TRACK];
    uint32_t desc_pipeline_layout_count;
    StereoDescPipelineLayoutSetTrack desc_pipeline_layout_sets[MAX_DESC_PIPELINE_LAYOUT_SETS];
    uint32_t desc_pipeline_layout_set_count;
    StereoDescCommandBufferTrack desc_command_buffers[MAX_DESC_CB_BUFFER_BIND_TRACK];
    uint32_t desc_command_buffer_count;
} StereoDevice;

void stereo_write_ubo(StereoDevice *sd);
/* -- Stereo UBO layout ----------------------------------------------------- */
typedef struct StereoUBO {
    float eye_offset[2];
    float convergence;
    float inv_convergence;
    float projection_mode;
    float bg_expand;   /* max(|left*conv|, |right*conv|) for sky/background widening */
    float _pad[2];
} StereoUBO;   /* 32 bytes: read by patched shaders as 2 x vec4 through buffer device address */

/* -- Object lookup helpers ------------------------------------------------- */
StereoInstance  *stereo_instance_from_handle(VkInstance h);
StereoInstance  *stereo_si_from_physdev(VkPhysicalDevice pd);
StereoPhysdev   *stereo_physdev_get_or_create(VkPhysicalDevice real_pd, StereoInstance *si);
StereoDevice    *stereo_device_from_handle(VkDevice h);
StereoSwapchain *stereo_swapchain_lookup(StereoDevice *dev, VkSwapchainKHR sc);
StereoRenderPassInfo *stereo_rp_lookup(StereoDevice *dev, VkRenderPass rp);
PFN_vkGetInstanceProcAddr stereo_get_real_giPA(void);
PFN_vkGetInstanceProcAddr stereo_get_real_pdPA(void);
void             stereo_instance_free(VkInstance h);
StereoDevice    *stereo_device_alloc(void);

/* -- Forward declarations -------------------------------------------------- */
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateInstance(const VkInstanceCreateInfo*, const VkAllocationCallbacks*, VkInstance*);
VKAPI_ATTR void     VKAPI_CALL stereo_DestroyInstance(VkInstance, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_EnumeratePhysicalDevices(VkInstance, uint32_t*, VkPhysicalDevice*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceProperties(VkPhysicalDevice, VkPhysicalDeviceProperties*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceProperties2(VkPhysicalDevice, VkPhysicalDeviceProperties2*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceFeatures(VkPhysicalDevice, VkPhysicalDeviceFeatures*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceFeatures2(VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceMemoryProperties(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceMemoryProperties2(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceQueueFamilyProperties2(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties2*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceFormatProperties(VkPhysicalDevice, VkFormat, VkFormatProperties*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice, VkFormat, VkFormatProperties2*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceImageFormatProperties(VkPhysicalDevice, VkFormat, VkImageType, VkImageTiling, VkImageUsageFlags, VkImageCreateFlags, VkImageFormatProperties*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceSparseImageFormatProperties(VkPhysicalDevice, VkFormat, VkImageType, VkSampleCountFlagBits, VkImageUsageFlags, VkImageTiling, uint32_t*, VkSparseImageFormatProperties*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_EnumerateDeviceExtensionProperties(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_EnumerateDeviceLayerProperties(VkPhysicalDevice, uint32_t*, VkLayerProperties*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceSurfaceSupportKHR(VkPhysicalDevice, uint32_t, VkSurfaceKHR, VkBool32*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilitiesKHR*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t*, VkSurfaceFormatKHR*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t*, VkPresentModeKHR*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceToolProperties(VkPhysicalDevice, uint32_t*, VkPhysicalDeviceToolProperties*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceToolPropertiesEXT(VkPhysicalDevice, uint32_t*, VkPhysicalDeviceToolProperties*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceFeatures2KHR(VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceProperties2KHR(VkPhysicalDevice, VkPhysicalDeviceProperties2*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceFormatProperties2KHR(VkPhysicalDevice, VkFormat, VkFormatProperties2*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceMemoryProperties2KHR(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceQueueFamilyProperties2KHR(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties2*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceImageFormatProperties2(VkPhysicalDevice, const VkPhysicalDeviceImageFormatInfo2*, VkImageFormatProperties2*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceImageFormatProperties2KHR(VkPhysicalDevice, const VkPhysicalDeviceImageFormatInfo2*, VkImageFormatProperties2*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceSparseImageFormatProperties2(VkPhysicalDevice, const VkPhysicalDeviceSparseImageFormatInfo2*, uint32_t*, VkSparseImageFormatProperties2*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceSparseImageFormatProperties2KHR(VkPhysicalDevice, const VkPhysicalDeviceSparseImageFormatInfo2*, uint32_t*, VkSparseImageFormatProperties2*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceExternalBufferProperties(VkPhysicalDevice, const VkPhysicalDeviceExternalBufferInfo*, VkExternalBufferProperties*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceExternalBufferPropertiesKHR(VkPhysicalDevice, const VkPhysicalDeviceExternalBufferInfo*, VkExternalBufferProperties*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceExternalFenceProperties(VkPhysicalDevice, const VkPhysicalDeviceExternalFenceInfo*, VkExternalFenceProperties*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceExternalFencePropertiesKHR(VkPhysicalDevice, const VkPhysicalDeviceExternalFenceInfo*, VkExternalFenceProperties*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceExternalSemaphoreProperties(VkPhysicalDevice, const VkPhysicalDeviceExternalSemaphoreInfo*, VkExternalSemaphoreProperties*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceExternalSemaphorePropertiesKHR(VkPhysicalDevice, const VkPhysicalDeviceExternalSemaphoreInfo*, VkExternalSemaphoreProperties*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_EnumeratePhysicalDeviceGroups(VkInstance, uint32_t*, VkPhysicalDeviceGroupProperties*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_EnumeratePhysicalDeviceGroupsKHR(VkInstance, uint32_t*, VkPhysicalDeviceGroupProperties*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceSurfaceCapabilities2KHR(VkPhysicalDevice, const VkPhysicalDeviceSurfaceInfo2KHR*, VkSurfaceCapabilities2KHR*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceSurfaceFormats2KHR(VkPhysicalDevice, const VkPhysicalDeviceSurfaceInfo2KHR*, uint32_t*, VkSurfaceFormat2KHR*);
#ifdef VK_EXT_full_screen_exclusive
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceSurfacePresentModes2EXT(VkPhysicalDevice, const VkPhysicalDeviceSurfaceInfo2KHR*, uint32_t*, VkPresentModeKHR*);
#endif
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDevicePresentRectanglesKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t*, VkRect2D*);
#ifdef VK_KHR_win32_surface
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceDisplayPropertiesKHR(VkPhysicalDevice, uint32_t*, VkDisplayPropertiesKHR*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceDisplayPlanePropertiesKHR(VkPhysicalDevice, uint32_t*, VkDisplayPlanePropertiesKHR*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetDisplayPlaneSupportedDisplaysKHR(VkPhysicalDevice, uint32_t, uint32_t*, VkDisplayKHR*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetDisplayModePropertiesKHR(VkPhysicalDevice, VkDisplayKHR, uint32_t*, VkDisplayModePropertiesKHR*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateDisplayModeKHR(VkPhysicalDevice, VkDisplayKHR, const VkDisplayModeCreateInfoKHR*, const VkAllocationCallbacks*, VkDisplayModeKHR*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetDisplayPlaneCapabilitiesKHR(VkPhysicalDevice, VkDisplayModeKHR, uint32_t, VkDisplayPlaneCapabilitiesKHR*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceDisplayProperties2KHR(VkPhysicalDevice, uint32_t*, VkDisplayProperties2KHR*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceDisplayPlaneProperties2KHR(VkPhysicalDevice, uint32_t*, VkDisplayPlaneProperties2KHR*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetDisplayModeProperties2KHR(VkPhysicalDevice, VkDisplayKHR, uint32_t*, VkDisplayModeProperties2KHR*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetDisplayPlaneCapabilities2KHR(VkPhysicalDevice, const VkDisplayPlaneInfo2KHR*, VkDisplayPlaneCapabilities2KHR*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceSurfaceCapabilities2EXT(VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilities2EXT*);
VKAPI_ATTR VkBool32 VKAPI_CALL stereo_GetPhysicalDeviceWin32PresentationSupportKHR(VkPhysicalDevice, uint32_t);
#endif
#ifdef VK_EXT_calibrated_timestamps
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceCalibrateableTimeDomainsEXT(VkPhysicalDevice, uint32_t*, VkTimeDomainEXT*);
#endif
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceMultisamplePropertiesEXT(VkPhysicalDevice, VkSampleCountFlagBits, VkMultisamplePropertiesEXT*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceExternalImageFormatPropertiesNV(VkPhysicalDevice, VkFormat, VkImageType, VkImageTiling, VkImageUsageFlags, VkImageCreateFlags, VkExternalMemoryHandleTypeFlagsNV, VkExternalImageFormatPropertiesNV*);
VKAPI_ATTR void     VKAPI_CALL stereo_GetPhysicalDeviceGeneratedCommandsPropertiesNVX(VkPhysicalDevice, void*, void*);
#ifdef VK_NV_cooperative_matrix
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceCooperativeMatrixPropertiesNV(VkPhysicalDevice, uint32_t*, VkCooperativeMatrixPropertiesNV*);
#endif
#ifdef VK_NV_coverage_reduction_mode
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceSupportedFramebufferMixedSamplesCombinationsNV(VkPhysicalDevice, uint32_t*, VkFramebufferMixedSamplesCombinationNV*);
#endif
VKAPI_ATTR VkResult VKAPI_CALL stereo_EnumerateInstanceExtensionProperties(const char*, uint32_t*, VkExtensionProperties*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_EnumerateInstanceVersion(uint32_t*);
VKAPI_ATTR void     VKAPI_CALL stereo_DestroySurfaceKHR(VkInstance, VkSurfaceKHR, const VkAllocationCallbacks*);
#ifdef VK_KHR_win32_surface
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateWin32SurfaceKHR(VkInstance, const VkWin32SurfaceCreateInfoKHR*, const VkAllocationCallbacks*, VkSurfaceKHR*);
#endif
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateDebugReportCallbackEXT(VkInstance, const VkDebugReportCallbackCreateInfoEXT*, const VkAllocationCallbacks*, VkDebugReportCallbackEXT*);
VKAPI_ATTR void     VKAPI_CALL stereo_DestroyDebugReportCallbackEXT(VkInstance, VkDebugReportCallbackEXT, const VkAllocationCallbacks*);
VKAPI_ATTR void     VKAPI_CALL stereo_DebugReportMessageEXT(VkInstance, VkDebugReportFlagsEXT, VkDebugReportObjectTypeEXT, uint64_t, size_t, int32_t, const char*, const char*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateDebugUtilsMessengerEXT(VkInstance, const VkDebugUtilsMessengerCreateInfoEXT*, const VkAllocationCallbacks*, VkDebugUtilsMessengerEXT*);
VKAPI_ATTR void     VKAPI_CALL stereo_DestroyDebugUtilsMessengerEXT(VkInstance, VkDebugUtilsMessengerEXT, const VkAllocationCallbacks*);
VKAPI_ATTR void     VKAPI_CALL stereo_SubmitDebugUtilsMessageEXT(VkInstance, VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateDevice(VkPhysicalDevice, const VkDeviceCreateInfo*, const VkAllocationCallbacks*, VkDevice*);
VKAPI_ATTR void     VKAPI_CALL stereo_DestroyDevice(VkDevice, const VkAllocationCallbacks*);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL stereo_GetDeviceProcAddr(VkDevice, const char*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateImageView(VkDevice, const VkImageViewCreateInfo*, const VkAllocationCallbacks*, VkImageView*);
/* -- framebuffer.c -------------------------------------------------------- */
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateFramebuffer(VkDevice, const VkFramebufferCreateInfo *, const VkAllocationCallbacks *, VkFramebuffer *);
VKAPI_ATTR void     VKAPI_CALL stereo_DestroyFramebuffer(VkDevice, VkFramebuffer, const VkAllocationCallbacks *);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdBeginRenderPass(VkCommandBuffer, const VkRenderPassBeginInfo *, VkSubpassContents);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdEndRenderPass(VkCommandBuffer commandBuffer);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdBeginRenderPass2(VkCommandBuffer, const VkRenderPassBeginInfo *, const VkSubpassBeginInfo *);
VKAPI_ATTR void     VKAPI_CALL stereo_DestroyRenderPass(VkDevice, VkRenderPass, const VkAllocationCallbacks *);
VKAPI_ATTR VkResult VKAPI_CALL stereo_WaitForPresentKHR(VkDevice, VkSwapchainKHR, uint64_t, uint64_t);
VKAPI_ATTR void     VKAPI_CALL stereo_DestroyImage(VkDevice, VkImage, const VkAllocationCallbacks *);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdCopyImage(VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t, const VkImageCopy *);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdBlitImage(VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t, const VkImageBlit *, VkFilter);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdCopyImage2(VkCommandBuffer, const VkCopyImageInfo2 *);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdBlitImage2(VkCommandBuffer, const VkBlitImageInfo2 *);
/* Physical-device-level wrappers for functions promoted/added after the original stub set.
 * Pointer params are void* on purpose: the stubs only translate the VkPhysicalDevice handle. */
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceCalibrateableTimeDomainsKHR(VkPhysicalDevice, uint32_t*, void*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceFragmentShadingRatesKHR(VkPhysicalDevice, uint32_t*, void*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(VkPhysicalDevice, uint32_t*, void*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV(VkPhysicalDevice, uint32_t*, void*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceVideoCapabilitiesKHR(VkPhysicalDevice, const void*, void*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceVideoFormatPropertiesKHR(VkPhysicalDevice, const void*, uint32_t*, void*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR(VkPhysicalDevice, const void*, void*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetPhysicalDeviceOpticalFlowImageFormatsNV(VkPhysicalDevice, const void*, uint32_t*, void*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_AcquireWinrtDisplayNV(VkPhysicalDevice, VkDisplayKHR);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetWinrtDisplayNV(VkPhysicalDevice, uint32_t, VkDisplayKHR*);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdBeginRendering(VkCommandBuffer commandBuffer, const VkRenderingInfo *pRenderingInfo);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdEndRendering(VkCommandBuffer commandBuffer);
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateImage(VkDevice, const VkImageCreateInfo*, const VkAllocationCallbacks*, VkImage*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateRenderPass(VkDevice, const VkRenderPassCreateInfo*, const VkAllocationCallbacks*, VkRenderPass*);
#ifdef VK_KHR_create_renderpass2
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateRenderPass2KHR(VkDevice, const VkRenderPassCreateInfo2*, const VkAllocationCallbacks*, VkRenderPass*);
#endif
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateGraphicsPipelines(VkDevice, VkPipelineCache, uint32_t, const VkGraphicsPipelineCreateInfo*, const VkAllocationCallbacks*, VkPipeline*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateShaderModule(VkDevice, const VkShaderModuleCreateInfo*, const VkAllocationCallbacks*, VkShaderModule*);
VKAPI_ATTR void     VKAPI_CALL stereo_DestroyShaderModule(VkDevice, VkShaderModule, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateShadersEXT(VkDevice, uint32_t, const VkShaderCreateInfoEXT*, const VkAllocationCallbacks*, VkShaderEXT*);
VKAPI_ATTR void     VKAPI_CALL stereo_DestroyShaderEXT(VkDevice, VkShaderEXT, const VkAllocationCallbacks*);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdBindShadersEXT(VkCommandBuffer, uint32_t, const VkShaderStageFlagBits*, const VkShaderEXT*);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetViewport(VkCommandBuffer commandBuffer, uint32_t firstViewport, uint32_t viewportCount, const VkViewport *pViewports);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetScissor(VkCommandBuffer commandBuffer, uint32_t firstScissor, uint32_t scissorCount, const VkRect2D *pScissors);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetCullMode(VkCommandBuffer commandBuffer, VkCullModeFlags cullMode);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetFrontFace(VkCommandBuffer commandBuffer, VkFrontFace frontFace);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetPrimitiveTopology(VkCommandBuffer commandBuffer, VkPrimitiveTopology primitiveTopology);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetViewportWithCountEXT(VkCommandBuffer commandBuffer, uint32_t viewportCount, const VkViewport *pViewports);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetScissorWithCountEXT(VkCommandBuffer commandBuffer, uint32_t scissorCount, const VkRect2D *pScissors);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetDepthTestEnableEXT(VkCommandBuffer commandBuffer, VkBool32 depthTestEnable);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetDepthWriteEnableEXT(VkCommandBuffer commandBuffer, VkBool32 depthWriteEnable);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetDepthCompareOpEXT(VkCommandBuffer commandBuffer, VkCompareOp depthCompareOp);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetRasterizerDiscardEnableEXT(VkCommandBuffer commandBuffer, VkBool32 rasterizerDiscardEnable);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetPolygonModeEXT(VkCommandBuffer commandBuffer, VkPolygonMode polygonMode);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetRasterizationSamplesEXT(VkCommandBuffer commandBuffer, VkSampleCountFlagBits rasterizationSamples);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetAlphaToCoverageEnableEXT(VkCommandBuffer commandBuffer, VkBool32 alphaToCoverageEnable);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetDepthBiasEnableEXT(VkCommandBuffer commandBuffer, VkBool32 depthBiasEnable);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetStencilTestEnableEXT(VkCommandBuffer commandBuffer, VkBool32 stencilTestEnable);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetPrimitiveRestartEnableEXT(VkCommandBuffer commandBuffer, VkBool32 primitiveRestartEnable);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetSampleMaskEXT(VkCommandBuffer commandBuffer, VkSampleCountFlagBits samples, const VkSampleMask *pSampleMask);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetColorBlendEnableEXT(VkCommandBuffer commandBuffer, uint32_t firstAttachment, uint32_t attachmentCount, const VkBool32 *pColorBlendEnables);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetColorWriteMaskEXT(VkCommandBuffer commandBuffer, uint32_t firstAttachment, uint32_t attachmentCount, const VkColorComponentFlags *pColorWriteMasks);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdSetVertexInputEXT(VkCommandBuffer commandBuffer, uint32_t vertexBindingDescriptionCount, const VkVertexInputBindingDescription2EXT *pVertexBindingDescriptions, uint32_t vertexAttributeDescriptionCount, const VkVertexInputAttributeDescription2EXT *pVertexAttributeDescriptions);
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateSwapchainKHR(VkDevice, const VkSwapchainCreateInfoKHR*, const VkAllocationCallbacks*, VkSwapchainKHR*);
VKAPI_ATTR void     VKAPI_CALL stereo_DestroySwapchainKHR(VkDevice, VkSwapchainKHR, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_GetSwapchainImagesKHR(VkDevice, VkSwapchainKHR, uint32_t*, VkImage*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_AcquireNextImageKHR(VkDevice, VkSwapchainKHR, uint64_t, VkSemaphore, VkFence, uint32_t*);
VKAPI_ATTR VkResult VKAPI_CALL stereo_QueuePresentKHR(VkQueue, const VkPresentInfoKHR*);
VKAPI_ATTR void     VKAPI_CALL stereo_DestroyImageView(VkDevice device, VkImageView imageView, const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdBindPipeline(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipeline pipeline);
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateRayTracingPipelinesKHR( VkDevice device, VkDeferredOperationKHR deferredOperation, VkPipelineCache pipelineCache, uint32_t createInfoCount, const VkRayTracingPipelineCreateInfoKHR *pCreateInfos, const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdTraceRaysKHR( VkCommandBuffer commandBuffer, const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable, const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable, const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable, const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable, uint32_t width, uint32_t height, uint32_t depth);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdDraw(VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdDrawIndexed(VkCommandBuffer, uint32_t, uint32_t, uint32_t, int32_t, uint32_t);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdDrawIndirect(VkCommandBuffer, VkBuffer, VkDeviceSize, uint32_t, uint32_t);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdDrawIndexedIndirect(VkCommandBuffer, VkBuffer, VkDeviceSize, uint32_t, uint32_t);
void stereo_descriptor_forget_image_view(StereoDevice *sd, VkImageView imageView);
void stereo_descriptor_tracking_cleanup(StereoDevice *sd);
VKAPI_ATTR VkResult VKAPI_CALL stereo_AllocateCommandBuffers(VkDevice device, const VkCommandBufferAllocateInfo *pAllocateInfo, VkCommandBuffer *pCommandBuffers);
VKAPI_ATTR void VKAPI_CALL stereo_FreeCommandBuffers(VkDevice device, VkCommandPool commandPool, uint32_t commandBufferCount, const VkCommandBuffer *pCommandBuffers);
VKAPI_ATTR void VKAPI_CALL stereo_DestroyCommandPool(VkDevice device, VkCommandPool commandPool, const VkAllocationCallbacks *pAllocator);
#ifdef VK_EXT_descriptor_buffer
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateBuffer(VkDevice device, const VkBufferCreateInfo *ci, const VkAllocationCallbacks *allocator, VkBuffer *out);
VKAPI_ATTR void VKAPI_CALL stereo_DestroyBuffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks *allocator);
VKAPI_ATTR VkResult VKAPI_CALL stereo_BindBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset);
VKAPI_ATTR VkResult VKAPI_CALL stereo_BindBufferMemory2(VkDevice device, uint32_t count, const VkBindBufferMemoryInfo *infos);
VKAPI_ATTR VkResult VKAPI_CALL stereo_MapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size, VkMemoryMapFlags flags, void **data);
VKAPI_ATTR void VKAPI_CALL stereo_UnmapMemory(VkDevice device, VkDeviceMemory memory);
VKAPI_ATTR VkDeviceAddress VKAPI_CALL stereo_GetBufferDeviceAddress(VkDevice device, const VkBufferDeviceAddressInfo *info);
VKAPI_ATTR void VKAPI_CALL stereo_GetDescriptorEXT(VkDevice device, const VkDescriptorGetInfoEXT *pDescriptorInfo, size_t dataSize, void *pDescriptor);
VKAPI_ATTR void VKAPI_CALL stereo_CmdBindDescriptorBuffersEXT(VkCommandBuffer commandBuffer, uint32_t bufferCount, const VkDescriptorBufferBindingInfoEXT *pBindingInfos);
VKAPI_ATTR void VKAPI_CALL stereo_CmdSetDescriptorBufferOffsetsEXT(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout, uint32_t firstSet, uint32_t setCount, const uint32_t *pBufferIndices, const VkDeviceSize *pOffsets);
VKAPI_ATTR void VKAPI_CALL stereo_CmdBindDescriptorBufferEmbeddedSamplersEXT(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout, uint32_t set);
#endif
#if defined(VK_EXT_descriptor_buffer) && defined(VK_KHR_maintenance6)
VKAPI_ATTR void VKAPI_CALL stereo_CmdSetDescriptorBufferOffsets2EXT(VkCommandBuffer commandBuffer, const VkSetDescriptorBufferOffsetsInfoEXT *pSetDescriptorBufferOffsetsInfo);
#endif
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateDescriptorSetLayout(VkDevice device, const VkDescriptorSetLayoutCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator, VkDescriptorSetLayout *pSetLayout);
VKAPI_ATTR void VKAPI_CALL stereo_DestroyDescriptorSetLayout(VkDevice device, VkDescriptorSetLayout descriptorSetLayout, const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreatePipelineLayout(VkDevice device, const VkPipelineLayoutCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator, VkPipelineLayout *pPipelineLayout);
VKAPI_ATTR void VKAPI_CALL stereo_DestroyPipelineLayout(VkDevice device, VkPipelineLayout pipelineLayout, const VkAllocationCallbacks *pAllocator);
#ifdef VK_EXT_descriptor_buffer
VKAPI_ATTR void VKAPI_CALL stereo_GetDescriptorSetLayoutSizeEXT(VkDevice device, VkDescriptorSetLayout layout, VkDeviceSize *pLayoutSize);
VKAPI_ATTR void VKAPI_CALL stereo_GetDescriptorSetLayoutBindingOffsetEXT(VkDevice device, VkDescriptorSetLayout layout, uint32_t binding, VkDeviceSize *pOffset);
#endif
VKAPI_ATTR VkResult VKAPI_CALL stereo_AllocateDescriptorSets(VkDevice device, const VkDescriptorSetAllocateInfo *pAllocateInfo, VkDescriptorSet *pDescriptorSets);
VKAPI_ATTR VkResult VKAPI_CALL stereo_FreeDescriptorSets(VkDevice device, VkDescriptorPool descriptorPool, uint32_t descriptorSetCount, const VkDescriptorSet *pDescriptorSets);
VKAPI_ATTR VkResult VKAPI_CALL stereo_ResetDescriptorPool(VkDevice device, VkDescriptorPool descriptorPool, VkDescriptorPoolResetFlags flags);
VKAPI_ATTR void VKAPI_CALL stereo_DestroyDescriptorPool(VkDevice device, VkDescriptorPool descriptorPool, const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR void     VKAPI_CALL stereo_UpdateDescriptorSets(VkDevice device, uint32_t descriptorWriteCount, const VkWriteDescriptorSet *pDescriptorWrites, uint32_t descriptorCopyCount, const VkCopyDescriptorSet *pDescriptorCopies);
VKAPI_ATTR VkResult VKAPI_CALL stereo_CreateDescriptorUpdateTemplate(VkDevice device, const VkDescriptorUpdateTemplateCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator, VkDescriptorUpdateTemplate *pDescriptorUpdateTemplate);
VKAPI_ATTR void     VKAPI_CALL stereo_DestroyDescriptorUpdateTemplate(VkDevice device, VkDescriptorUpdateTemplate descriptorUpdateTemplate, const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR void     VKAPI_CALL stereo_UpdateDescriptorSetWithTemplate(VkDevice device, VkDescriptorSet descriptorSet, VkDescriptorUpdateTemplate descriptorUpdateTemplate, const void *pData);
VKAPI_ATTR void     VKAPI_CALL stereo_CmdBindDescriptorSets(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout, uint32_t firstSet, uint32_t descriptorSetCount, const VkDescriptorSet *pDescriptorSets, uint32_t dynamicOffsetCount, const uint32_t *pDynamicOffsets);
#ifdef VK_KHR_maintenance6
VKAPI_ATTR void     VKAPI_CALL stereo_CmdBindDescriptorSets2KHR(VkCommandBuffer commandBuffer, const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo);
#endif

/* shader.c */
StereoPipelineInfo *
find_pipeline_info(
    StereoDevice *,
    VkPipeline);

void
remember_bound_pipeline(
    StereoDevice *,
    VkCommandBuffer,
    VkPipeline);

VkPipeline
lookup_bound_pipeline(
    StereoDevice *,
    VkCommandBuffer);

typedef struct StereoDebugCtx StereoDebugCtx;
bool spirv_patch_stereo_vertex(
    const StereoConfig *cfg,
    const uint32_t *in, size_t in_c,
    uint32_t **out, size_t *out_c,
    float lo, float ro,
    float conv,
    bool inj_vi,
    bool force_far_depth,
    bool procedural_sky,
    StereoDebugCtx *dbg);
bool spirv_patch_stereo_raygen(
    const uint32_t *in,
    size_t in_c,
    uint32_t **out,
    size_t *out_c,
    float lo,
    float ro,
    float conv,
    int projection_mode);
void spirv_patched_free(uint32_t *w);

StereoPipelineInfo *
find_pipeline_info(
    StereoDevice *sd,
    VkPipeline pipeline);

VkResult stereo_dxgi_present(StereoDevice*, VkQueue, StereoSwapchain*,
    uint32_t, uint32_t, const VkSemaphore*);

#ifdef __cplusplus
extern "C" {
#endif

bool nv3d_init(
    StereoDevice*,
    uint32_t,
    uint32_t);

void nv3d_destroy(
    StereoDevice*);

VkResult nv3d_present(
    StereoDevice*,
    StereoSwapchain*,
    VkQueue,
    uint32_t,
    const VkSemaphore*);

#ifdef __cplusplus
}
#endif