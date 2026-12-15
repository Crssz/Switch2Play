#pragma once

#include <string>
#include <cstdint>

enum class AntiAliasMode : int {
    Off = 0,
    ArtCNN_SSAA = 1,       // Option 2: MIT ArtCNN C4F16 DN 16-ch 2x->1x Neural SSAA
    ArtCNN_Plus_CMAA2 = 2, // Option 2 + 4: ArtCNN Neural SSAA + Intel CMAA2
    DirectML_ONNX = 3,     // Option 3: Real DirectML ONNX Runtime AI on GPU Tensor/Matrix Cores
    CMAA2 = 4,             // Option 4: Conservative Morphological AA 2 (zero AI look, crisp text)
    AI_CNN_Natural = 5,    // Anime4K 8-layer Restore CNN (Soft/Natural)
    AI_CNN_Crisp = 6,      // Anime4K 8-layer Restore CNN (Crisp/Stylized)
    AI_CNN_Plus_SMAA = 7,  // Anime4K Neural + SMAA 1x
    SMAA_1x = 8,           // Fast classic SMAA 1x
    Count
};

enum class UpscalerMode : int {
    FSR1_EASU = 0,
    ArtCNN_2x = 1,   // Option 2: MIT ArtCNN C4F16 DN 2x Neural Super-Resolution
    DirectML_2x = 2, // Option 3: DirectML ONNX 2x Super-Resolution
    Bicubic = 3,
    Bilinear = 4,
    Count
};

enum class ScaleLayout : int {
    FitAspect = 0,
    Native1to1 = 1,
    FillScreen = 2,
    Count
};

enum class ColorRangeMode : int {
    Auto = 0,
    Limited = 1,
    Full = 2,
    Count
};

struct AppSettings {
    // Capture preferences
    std::wstring preferredVideoDevice = L"Live Gamer Ultra 2.1";
    std::wstring preferredAudioDevice = L"Live Gamer Ultra 2.1";
    int selectedModeIndex = -1; // -1 = Auto best native mode

    // Image quality (All 4 options configurable!)
    AntiAliasMode aaMode = AntiAliasMode::ArtCNN_SSAA;
    float aiStrength = 0.85f;         // 0.0 .. 1.0 neural blend strength
    bool temporalAAEnabled = true;    // Option 1: FSR/TAA-style Optical-Flow Temporal AA
    float taaStrength = 0.60f;        // Option 1: 0.0 .. 1.0 temporal stability weight
    bool guidedChroma = true;         // Option 4: Luma-Guided Joint Bilateral Chroma Upsampling
    float debandStrength = 0.35f;     // Option 4: 0.0 .. 1.0 edge-preserving debanding + IGN dither
    int onnxModelIndex = 0;           // Option 3: Active .onnx model in models/
    UpscalerMode upscaler = UpscalerMode::FSR1_EASU;
    ScaleLayout scaleLayout = ScaleLayout::FitAspect;
    ColorRangeMode colorRange = ColorRangeMode::Auto;
    float rcasSharpness = 0.25f;      // 0.0 .. 1.0 AMD RCAS sharpening
    bool hdrTonemap = true;

    // 2x Frame Generation
    bool frameGenEnabled = true;
    float fgFlowSmoothness = 0.65f;   // 0.0 .. 1.0
    float fgSceneCutThreshold = 0.22f;
    bool fgHudProtect = true;

    // Audio
    bool audioEnabled = true;
    bool audioMuted = false;
    float audioVolume = 1.0f; // 0.0 .. 1.5

    // Display / UI
    bool startFullscreen = false;
    bool allowTearing = true;
    bool showPerfHud = true;
    bool splitCompare = false;
    float splitPos = 0.5f;

    // Auto Signal Detection & Standby
    bool autoDetectSignal = true;
    bool autoFullscreenOnSignal = true;
    bool autoStandbyOnSignalLoss = true;
    float signalLossDelaySec = 6.0f; // 2.0 .. 30.0 seconds before auto-standby
    bool startInTray = true;

    bool load(const std::wstring& path);
    bool save(const std::wstring& path) const;
};

const wchar_t* ToString(AntiAliasMode m);
const wchar_t* ToString(UpscalerMode m);
const wchar_t* ToString(ScaleLayout m);
const wchar_t* ToString(ColorRangeMode m);
