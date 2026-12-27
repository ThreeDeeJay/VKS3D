cmake_minimum_required(VERSION 3.20)

project(VKS3D
    VERSION 1.0.${VKS3D_VER_PATCH}.${VKS3D_VER_BUILD}
    LANGUAGES C CXX
    DESCRIPTION "Vulkan Stereoscopic 3D ICD"
)

# ── Version number cache variables ──────────────────────────────────────────
# Allow passing via: cmake -DVKS3D_VER_PATCH=10 -DVKS3D_VER_BUILD=2
if(NOT DEFINED VKS3D_VER_PATCH)
    set(VKS3D_VER_PATCH 0 CACHE STRING "Patch version number (0-65535)")
endif()
if(NOT DEFINED VKS3D_VER_BUILD)
    set(VKS3D_VER_BUILD 0 CACHE STRING "Build version number (0-65535)")
endif()

message(STATUS "VKS3D: version 1.0.${VKS3D_VER_PATCH}.${VKS3D_VER_BUILD}")

# ── Policy: MSVC requires C11 via /std:c11 ─────────────────────────────────
if(POLICY CMP0091)
    cmake_policy(SET CMP0091 NEW)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# ── Policy: present_nv3d.cpp requires C20 via /std:c++20 ─────────────────────────────────
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Determine bitness from generator/toolchain ──────────────────────────────
if(CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(STEREO_BITS 64)
    set(STEREO_ARCH "x64")
else()
    set(STEREO_BITS 32)
    set(STEREO_ARCH "x86")
endif()
message(STATUS "VKS3D: building ${STEREO_ARCH} (${STEREO_BITS}-bit)")

# ── Output names ────────────────────────────────────────────────────────────
#   VKS3D_x64.dll  /  VKS3D_x86.dll   (Windows)
#   VKS3D_x64.so   /  VKS3D_x86.so    (Linux)
set(TARGET_NAME VKS3D_${STEREO_ARCH})

# ── Configure RC file from template ──────────────────────────────────────────
configure_file(
    "${CMAKE_SOURCE_DIR}/src/VKS3D.rc.in"
    "${CMAKE_BINARY_DIR}/VKS3D.rc"
)

# ── Vulkan SDK ───────────────────────────────────────────────────────────────
find_package(Vulkan REQUIRED)

# Also try the VulkanSDK env var explicitly (MSVC installs don't always set
# the cmake config path, but the env var is always present after SDK install)
if(NOT Vulkan_FOUND AND DEFINED ENV{VULKAN_SDK})
    set(Vulkan_INCLUDE_DIR "$ENV{VULKAN_SDK}/Include")
    message(STATUS "VKS3D: Using Vulkan headers from VULKAN_SDK env: ${Vulkan_INCLUDE_DIR}")
endif()

# ── Source files ─────────────────────────────────────────────────────────────
set(STEREO_SOURCES
    src/regex.cpp
    src/icd_main.c
    src/stereo.c
    src/instance.c
    src/device.c
    src/physdev.c
    src/physdev_ext.c
    src/render_pass.c
    src/shader.c
    src/present_nv3d.cpp
    src/swapchain.c
    src/present.c
    src/present_alt.c
    src/framebuffer.c
    src/dxgi_output.c
    src/ini.c
    src/tes_inject.c
    src/autoconverge.c
)

# ── Shader compilation ───────────────────────────────────────────────────────
find_program(GLSLC     glslc
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
find_program(GLSLANG   glslangValidator
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")

if(GLSLC OR GLSLANG)
    set(SHADER_DIR   "${CMAKE_SOURCE_DIR}/shaders")
    set(SPIRV_OUT    "${CMAKE_BINARY_DIR}/shaders")
    file(MAKE_DIRECTORY "${SPIRV_OUT}")

    set(SHADER_TARGETS "")

    # Each entry is "stage:basename" — glslc needs explicit -fshader-stage=
    # because it does not infer the stage from a .glsl extension.
    set(SHADERS "vert:composite.vert" "frag:composite.frag")

    foreach(SHADER_ENTRY ${SHADERS})
        string(REPLACE ":" ";" SHADER_PARTS "${SHADER_ENTRY}")
        list(GET SHADER_PARTS 0 STAGE)
        list(GET SHADER_PARTS 1 SHADER)

        set(GLSL_FILE  "${SHADER_DIR}/${SHADER}.glsl")
        set(SPIRV_FILE "${SPIRV_OUT}/${SHADER}.spv")

        if(GLSLC)
            add_custom_command(OUTPUT "${SPIRV_FILE}"
                COMMAND "${GLSLC}" -fshader-stage=${STAGE} "${GLSL_FILE}" -o "${SPIRV_FILE}"
                DEPENDS "${GLSL_FILE}"
                COMMENT "Compiling ${SHADER}.glsl -> ${SHADER}.spv")
        else()
            add_custom_command(OUTPUT "${SPIRV_FILE}"
                COMMAND "${GLSLANG}" -V -S "${STAGE}" "${GLSL_FILE}" -o "${SPIRV_FILE}"
                DEPENDS "${GLSL_FILE}"
                COMMENT "Compiling ${SHADER}.glsl -> ${SHADER}.spv (glslangValidator)")
        endif()

        list(APPEND SHADER_TARGETS "${SPIRV_FILE}")
    endforeach()

    add_custom_target(shaders ALL DEPENDS ${SHADER_TARGETS})
else()
    message(WARNING "Neither glslc nor glslangValidator found — shaders won't be compiled.\n"
                    "Install the Vulkan SDK or set VULKAN_SDK.")
endif()

# ── DLL / shared library ─────────────────────────────────────────────────────
add_library(${TARGET_NAME} SHARED ${STEREO_SOURCES})

set_target_properties(${TARGET_NAME} PROPERTIES
    OUTPUT_NAME  ${TARGET_NAME}
    PREFIX       ""           # no "lib" prefix on Linux either
    C_VISIBILITY_PRESET hidden
)

target_include_directories(${TARGET_NAME} PRIVATE
    include
    ${Vulkan_INCLUDE_DIRS}
)
target_include_directories(${TARGET_NAME} PRIVATE
    third_party/NV3D-Lib/NV3DLib/include)
target_include_directories(${TARGET_NAME} PRIVATE
    third_party/SPIRV-Headers/include)

# ── Version string: embed git commit hash + build date ───────────────────────
# Baked in at configure time so it appears in the log without any runtime
# calls to git.  Falls back to "unknown" when building outside a git repo.
find_program(GIT_EXECUTABLE git)
set(VKS3D_GIT_COMMIT "unknown")
if(GIT_EXECUTABLE)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse --short HEAD
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        OUTPUT_VARIABLE VKS3D_GIT_COMMIT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
endif()
string(TIMESTAMP VKS3D_BUILD_DATE "%Y-%m-%d" UTC)
message(STATUS "VKS3D: commit=${VKS3D_GIT_COMMIT}  date=${VKS3D_BUILD_DATE}")

target_compile_definitions(${TARGET_NAME} PRIVATE
    VKS3D_GIT_COMMIT="${VKS3D_GIT_COMMIT}"
    VKS3D_BUILD_DATE="${VKS3D_BUILD_DATE}"
    VKS3D_VERSION="${PROJECT_VERSION}"
)

# ── Windows-specific settings ────────────────────────────────────────────────
if(WIN32)
    # .def file controls exports (correct on both x64 and x86 __stdcall)
    target_sources(${TARGET_NAME} PRIVATE src/VKS3D.def "${CMAKE_BINARY_DIR}/VKS3D.rc")
    set_target_properties(${TARGET_NAME} PROPERTIES
        LINK_FLAGS "/DEF:${CMAKE_SOURCE_DIR}/src/VKS3D.def"
    )
    target_link_libraries(${TARGET_NAME} PRIVATE
        advapi32    # RegOpenKeyEx, RegEnumValue
        winmm       # PlaySound (hotkey beeps)
    )
    target_link_libraries(${TARGET_NAME} PRIVATE 
        ${CMAKE_SOURCE_DIR}/third_party/NV3D-Lib/NV3DLib/lib/NV3DLib.lib
        dxgi.lib
        d3d11.lib
        d3d9.lib
        )
    if(STEREO_BITS EQUAL 64)
        target_link_libraries(${TARGET_NAME} PRIVATE
            ${CMAKE_SOURCE_DIR}/third_party/NV3D-Lib/external/nvapi/amd64/nvapi64.lib
        )
    else()
        target_link_libraries(${TARGET_NAME} PRIVATE
            ${CMAKE_SOURCE_DIR}/third_party/NV3D-Lib/external/nvapi/x86/nvapi.lib
        )
    endif()
    target_compile_definitions(${TARGET_NAME} PRIVATE
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
        VKS3D_ARCH="${STEREO_ARCH}"
    )
    # MSVC: enable C11, treat warnings sensibly
    if(MSVC)
        target_compile_options(${TARGET_NAME} PRIVATE
            /std:c11
            /W3
            /wd4100  # unreferenced formal parameter
            /wd4152  # nonstandard extension: function/data pointer conversion
        )
    else()
        # MinGW / clang-cl
        target_compile_options(${TARGET_NAME} PRIVATE
            -Wall -Wno-unused-parameter
        )
    endif()

    # Install DLL + JSON manifest together
    install(TARGETS ${TARGET_NAME}
        RUNTIME DESTINATION "."
    )
    install(FILES "manifest/VKS3D_${STEREO_ARCH}.json"
        DESTINATION "."
    )
    install(FILES "scripts/install.bat" "scripts/uninstall.bat" "scripts/Install-VKS3D.ps1"
        DESTINATION "."
    )

else()
    # ── Linux ────────────────────────────────────────────────────────────────
    target_link_libraries(${TARGET_NAME} PRIVATE dl pthread m)

    # Linker version script: only expose the three ICD symbols
    if(EXISTS "${CMAKE_SOURCE_DIR}/stereo_icd.map.in")
        configure_file(stereo_icd.map.in stereo_icd.map @ONLY)
        set_target_properties(${TARGET_NAME} PROPERTIES
            LINK_FLAGS "-Wl,--version-script=${CMAKE_BINARY_DIR}/stereo_icd.map"
        )
    endif()

    install(TARGETS ${TARGET_NAME} LIBRARY DESTINATION lib)
    install(FILES "manifest/VKS3D_${STEREO_ARCH}.json" DESTINATION share/vulkan/icd.d)
endif()

if(TARGET shaders)
    add_dependencies(${TARGET_NAME} shaders)
endif()

# ── Tests ────────────────────────────────────────────────────────────────────
option(VKS3D_BUILD_TESTS "Build unit tests" OFF)
option(VKS3D_BUILD_DEMO  "Build integration demo" OFF)

# Diagnostics tool is always built — it checks all prerequisites for stereo
# rendering and is useful even in release builds / installed alongside the DLL.
# enable_testing()
# add_subdirectory(tests)

# ── Summary ──────────────────────────────────────────────────────────────────
message(STATUS "")
message(STATUS "  VKS3D build summary")
message(STATUS "  -------------------")
message(STATUS "  Target     : ${TARGET_NAME}")
message(STATUS "  Arch       : ${STEREO_ARCH} (${STEREO_BITS}-bit)")
message(STATUS "  Vulkan SDK : ${Vulkan_INCLUDE_DIRS}")
# message(STATUS "  Tests      : ${VKS3D_BUILD_TESTS}")
message(STATUS "")
