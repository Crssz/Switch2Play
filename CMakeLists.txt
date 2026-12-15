cmake_minimum_required(VERSION 3.22)
project(Switch2Play LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ORT_DML_DIR "${CMAKE_SOURCE_DIR}/third_party/onnxruntime-directml")
set(DML_SDK_DIR "${CMAKE_SOURCE_DIR}/third_party/directml")

add_executable(Switch2Play WIN32
    src/main.cpp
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
)

if(MSVC)
    target_compile_options(Switch2Play PRIVATE /W3 /permissive- /EHsc /O2 /Zi /utf-8)
endif()

target_link_libraries(Switch2Play PRIVATE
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
