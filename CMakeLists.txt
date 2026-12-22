cmake_minimum_required(VERSION 3.22)
project(Switch2Play VERSION 1.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Version / git commit tracking
find_package(Git QUIET)
set(S2P_GIT_HASH "unknown")
if(GIT_FOUND)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse --short HEAD
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        OUTPUT_VARIABLE S2P_GIT_HASH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" diff-index --quiet HEAD --
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        RESULT_VARIABLE S2P_GIT_DIRTY
        ERROR_QUIET
    )
    if(S2P_GIT_DIRTY)
        set(S2P_GIT_HASH "${S2P_GIT_HASH}-dirty")
    endif()
endif()
if(NOT S2P_GIT_HASH)
    set(S2P_GIT_HASH "unknown")
endif()
string(TIMESTAMP S2P_BUILD_DATE "%Y-%m-%d" UTC)

set(S2P_VERSION_DEFS
    S2P_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    S2P_VERSION_MINOR=${PROJECT_VERSION_MINOR}
    S2P_VERSION_PATCH=${PROJECT_VERSION_PATCH}
    S2P_VERSION_STR="${PROJECT_VERSION}"
    S2P_GIT_HASH="${S2P_GIT_HASH}"
    S2P_BUILD_DATE="${S2P_BUILD_DATE}"
)

if(WIN32)
    set(ORT_DML_DIR "${CMAKE_SOURCE_DIR}/third_party/onnxruntime-directml")
    set(DML_SDK_DIR "${CMAKE_SOURCE_DIR}/third_party/directml")

    add_executable(Switch2Play WIN32
        src/main.cpp
        src/log.cpp
        src/settings.cpp
        src/capture_video.cpp
        src/capture_audio.cpp
        src/directml_ai.cpp
        src/dx11_renderer.cpp
        src/overlay_ui.cpp
    )

    target_include_directories(Switch2Play PRIVATE
        src
        "${ORT_DML_DIR}/build/native/include"
        "${DML_SDK_DIR}/include"
    )

    target_compile_definitions(Switch2Play PRIVATE
        UNICODE
        _UNICODE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        ${S2P_VERSION_DEFS}
    )

    if(MSVC)
        target_compile_options(Switch2Play PRIVATE /W3 /permissive- /EHsc /O2 /Zi /utf-8)
    endif()

    target_link_libraries(Switch2Play PRIVATE
        dbghelp
        d3d11
        d3d12
        dxgi
        d3dcompiler
        d2d1
        dwrite
        mf
        mfplat
        mfreadwrite
        mfuuid
        ole32
        oleaut32
        avrt
        winmm
        dwmapi
        shlwapi
        shell32
        advapi32
        uuid
        "${ORT_DML_DIR}/runtimes/win-x64/native/onnxruntime.lib"
        "${DML_SDK_DIR}/bin/x64-win/DirectML.lib"
    )

    # Copy shaders, models, and DirectML/ONNX Runtime DLLs next to executable after build
    add_custom_command(TARGET Switch2Play POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_SOURCE_DIR}/shaders"
            "$<TARGET_FILE_DIR:Switch2Play>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_SOURCE_DIR}/models"
            "$<TARGET_FILE_DIR:Switch2Play>/models"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ORT_DML_DIR}/runtimes/win-x64/native/onnxruntime.dll"
            "$<TARGET_FILE_DIR:Switch2Play>/onnxruntime.dll"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ORT_DML_DIR}/runtimes/win-x64/native/onnxruntime_providers_shared.dll"
            "$<TARGET_FILE_DIR:Switch2Play>/onnxruntime_providers_shared.dll"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${DML_SDK_DIR}/bin/x64-win/DirectML.dll"
            "$<TARGET_FILE_DIR:Switch2Play>/DirectML.dll"
    )

    # Also build a tiny headless diagnostic tool to verify capture card modes & shader compilation
    add_executable(s2p_probe
        tools/probe_capture.cpp
        src/capture_video.cpp
    )
    target_include_directories(s2p_probe PRIVATE src)
    target_compile_definitions(s2p_probe PRIVATE UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(s2p_probe PRIVATE mf mfplat mfreadwrite mfuuid ole32 oleaut32 avrt uuid)
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(S2P_DEPS REQUIRED IMPORTED_TARGET
        sdl3
        vulkan
        cairo
        pangocairo
        libpulse
        libpulse-simple
        libsystemd
    )

    find_program(GLSLANG_VALIDATOR glslangValidator REQUIRED)

    set(SPV_OUT_DIR "${CMAKE_BINARY_DIR}/shaders_spv")
    file(MAKE_DIRECTORY "${SPV_OUT_DIR}")

    set(SPV_OUTPUTS "")
    macro(add_hlsl_spv SRC_REL STAGE ENTRY)
        set(_src "${CMAKE_SOURCE_DIR}/${SRC_REL}")
        set(_out "${SPV_OUT_DIR}/${ENTRY}.spv")
        add_custom_command(
            OUTPUT "${_out}"
            COMMAND "${GLSLANG_VALIDATOR}" -D -V --target-env vulkan1.2 --no-storage-format
                    --hlsl-iomap
                    --shift-cbuffer-binding 0
                    --shift-sampler-binding 8
                    --shift-texture-binding 16
                    --shift-uav-binding 32
                    -S "${STAGE}" -e "${ENTRY}" "${_src}" -o "${_out}"
            DEPENDS "${_src}"
            COMMENT "Compiling HLSL -> SPIR-V: ${ENTRY}.spv"
            VERBATIM
        )
        list(APPEND SPV_OUTPUTS "${_out}")
    endmacro()

    # Core pipeline + present
    foreach(_e cs_convert_input cs_deband cs_smaa_edges cs_smaa_weights cs_smaa_blend cs_upscale cs_rcas)
        add_hlsl_spv("shaders/pipeline.hlsl" comp "${_e}")
    endforeach()
    add_hlsl_spv("shaders/pipeline.hlsl" vert vs_present)
    add_hlsl_spv("shaders/pipeline.hlsl" frag ps_present)

    # Overlay quad
    add_hlsl_spv("shaders/overlay_quad.hlsl" vert vs_overlay)
    add_hlsl_spv("shaders/overlay_quad.hlsl" frag ps_overlay)

    # CMAA2 & Temporal AA
    add_hlsl_spv("shaders/cmaa2.hlsl" comp cs_cmaa2_edges)
    add_hlsl_spv("shaders/cmaa2.hlsl" comp cs_cmaa2_blend)
    add_hlsl_spv("shaders/temporal_aa.hlsl" comp cs_temporal_aa)

    # ArtCNN C4F16 DN
    foreach(_i RANGE 0 6)
        add_hlsl_spv("shaders/artcnn_dn.hlsl" comp "artcnn_pass${_i}")
    endforeach()
    add_hlsl_spv("shaders/artcnn_dn.hlsl" comp artcnn_resolve_1x)
    add_hlsl_spv("shaders/artcnn_dn.hlsl" comp artcnn_upscale_2x)

    # Anime4K Natural & Crisp CNNs
    foreach(_i RANGE 0 7)
        add_hlsl_spv("shaders/neural_aa_natural.hlsl" comp "cnn_nat_pass${_i}")
        add_hlsl_spv("shaders/neural_aa_crisp.hlsl" comp "cnn_crisp_pass${_i}")
    endforeach()

    # Optical Flow & 2x Frame Generation
    foreach(_e cs_fg_luma_mip0 cs_fg_downsample cs_fg_flow_level cs_fg_flow_smooth cs_fg_scene_cut cs_fg_interpolate)
        add_hlsl_spv("shaders/framegen.hlsl" comp "${_e}")
    endforeach()

    add_custom_target(s2p_shaders ALL DEPENDS ${SPV_OUTPUTS})

    add_executable(Switch2Play
        src/main_linux.cpp
        src/log.cpp
        src/settings.cpp
        src/capture_video_linux.cpp
        src/capture_audio_linux.cpp
        src/directml_ai_linux.cpp
        src/vk_renderer.cpp
        src/overlay_ui_linux.cpp
        src/tray_linux.cpp
    )

    add_dependencies(Switch2Play s2p_shaders)
    find_path(VULKAN_INCLUDE_DIR vulkan/vulkan.h)
    if(NOT VULKAN_INCLUDE_DIR)
        set(VULKAN_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/vulkan/include")
    endif()
    target_include_directories(Switch2Play PRIVATE src "${VULKAN_INCLUDE_DIR}")
    target_compile_definitions(Switch2Play PRIVATE ${S2P_VERSION_DEFS})
    target_compile_options(Switch2Play PRIVATE -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
    target_link_libraries(Switch2Play PRIVATE PkgConfig::S2P_DEPS pthread)

    add_custom_command(TARGET Switch2Play POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_SOURCE_DIR}/models"
            "$<TARGET_FILE_DIR:Switch2Play>/models"
    )

    add_executable(s2p_probe
        tools/probe_capture.cpp
        src/capture_video_linux.cpp
        src/log.cpp
    )
    target_include_directories(s2p_probe PRIVATE src)
    target_link_libraries(s2p_probe PRIVATE pthread)
endif()
