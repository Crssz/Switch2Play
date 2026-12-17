#pragma once

#include <cstdint>
#include <string>

struct RenderStats {
    uint32_t inWidth = 0;
    uint32_t inHeight = 0;
    uint32_t outWidth = 0;
    uint32_t outHeight = 0;
    uint32_t winWidth = 0;
    uint32_t winHeight = 0;
    double captureFps = 0.0;
    double displayFps = 0.0;
    double gpuTimeMs = 0.0;
    bool frameGenActive = false;
    bool temporalAAActive = false;
    bool directMLActive = false;
    bool hasSignal = false;
    std::wstring gpuName;
    std::wstring dmlStatus;
};
