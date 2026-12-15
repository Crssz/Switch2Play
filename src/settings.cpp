#include "settings.h"

#include <windows.h>
#include <algorithm>
#include <cstdio>

const wchar_t* ToString(AntiAliasMode m) {
    switch (m) {
        case AntiAliasMode::Off:               return L"Off (Raw)";
        case AntiAliasMode::ArtCNN_SSAA:       return L"ArtCNN Neural SSAA";
        case AntiAliasMode::ArtCNN_Plus_CMAA2: return L"ArtCNN + CMAA2";
        case AntiAliasMode::DirectML_ONNX:     return L"DirectML ONNX AI";
        case AntiAliasMode::CMAA2:             return L"CMAA2 (Analytical)";
        case AntiAliasMode::AI_CNN_Natural:    return L"Anime4K AI (Natural)";
        case AntiAliasMode::AI_CNN_Crisp:      return L"Anime4K AI (Crisp)";
        case AntiAliasMode::AI_CNN_Plus_SMAA:  return L"Anime4K + SMAA";
        case AntiAliasMode::SMAA_1x:           return L"SMAA 1x (Fast)";
        default:                               return L"ArtCNN Neural SSAA";
    }
}

const wchar_t* ToString(UpscalerMode m) {
    switch (m) {
        case UpscalerMode::FSR1_EASU:   return L"AMD FSR 1.0 (EASU)";
        case UpscalerMode::ArtCNN_2x:   return L"ArtCNN 2x Neural SR";
        case UpscalerMode::DirectML_2x: return L"DirectML ONNX 2x SR";
        case UpscalerMode::Bicubic:     return L"Catmull-Rom Bicubic";
        case UpscalerMode::Bilinear:    return L"Bilinear (Fast)";
        default:                        return L"AMD FSR 1.0 (EASU)";
    }
}

const wchar_t* ToString(ScaleLayout m) {
    switch (m) {
        case ScaleLayout::FitAspect:  return L"Fit Screen (16:9)";
        case ScaleLayout::Native1to1: return L"1:1 Native Pixels";
        case ScaleLayout::FillScreen: return L"Fill Screen";
        default:                      return L"Fit Screen (16:9)";
    }
}

const wchar_t* ToString(ColorRangeMode m) {
    switch (m) {
        case ColorRangeMode::Auto:    return L"Auto";
        case ColorRangeMode::Limited: return L"Limited (16-235)";
        case ColorRangeMode::Full:    return L"Full (0-255)";
        default:                      return L"Auto";
    }
}

static float ReadIniFloat(const wchar_t* sec, const wchar_t* key, float defVal, const wchar_t* path) {
    wchar_t buf[64]{};
    GetPrivateProfileStringW(sec, key, L"", buf, 64, path);
    if (buf[0] == L'\0') return defVal;
    return static_cast<float>(_wtof(buf));
}

static void WriteIniFloat(const wchar_t* sec, const wchar_t* key, float val, const wchar_t* path) {
    wchar_t buf[64]{};
    swprintf_s(buf, L"%.3f", val);
    WritePrivateProfileStringW(sec, key, buf, path);
}

static void WriteIniInt(const wchar_t* sec, const wchar_t* key, int val, const wchar_t* path) {
    wchar_t buf[32]{};
    swprintf_s(buf, L"%d", val);
    WritePrivateProfileStringW(sec, key, buf, path);
}

bool AppSettings::load(const std::wstring& path) {
    if (GetFileAttributesW(path.c_str()) == INVALID_FILE_ATTRIBUTES) {
        return false;
    }
    const wchar_t* p = path.c_str();
    wchar_t sbuf[256]{};

    GetPrivateProfileStringW(L"Capture", L"VideoDevice", preferredVideoDevice.c_str(), sbuf, 256, p);
    preferredVideoDevice = sbuf;
    GetPrivateProfileStringW(L"Capture", L"AudioDevice", preferredAudioDevice.c_str(), sbuf, 256, p);
    preferredAudioDevice = sbuf;
    selectedModeIndex = GetPrivateProfileIntW(L"Capture", L"ModeIndex", selectedModeIndex, p);

    int aa = GetPrivateProfileIntW(L"Image", L"AAMode", (int)aaMode, p);
    aaMode = static_cast<AntiAliasMode>(std::clamp(aa, 0, (int)AntiAliasMode::Count - 1));
    aiStrength = std::clamp(ReadIniFloat(L"Image", L"AIStrength", aiStrength, p), 0.0f, 1.0f);
    temporalAAEnabled = GetPrivateProfileIntW(L"Image", L"TemporalAA", temporalAAEnabled ? 1 : 0, p) != 0;
    taaStrength = std::clamp(ReadIniFloat(L"Image", L"TAAStrength", taaStrength, p), 0.0f, 1.0f);
    guidedChroma = GetPrivateProfileIntW(L"Image", L"GuidedChroma", guidedChroma ? 1 : 0, p) != 0;
    debandStrength = std::clamp(ReadIniFloat(L"Image", L"DebandStrength", debandStrength, p), 0.0f, 1.0f);
    onnxModelIndex = std::max(0, static_cast<int>(GetPrivateProfileIntW(L"Image", L"OnnxModelIndex", onnxModelIndex, p)));

    int up = GetPrivateProfileIntW(L"Image", L"Upscaler", (int)upscaler, p);
    upscaler = static_cast<UpscalerMode>(std::clamp(up, 0, (int)UpscalerMode::Count - 1));
    int sl = GetPrivateProfileIntW(L"Image", L"ScaleLayout", (int)scaleLayout, p);
    scaleLayout = static_cast<ScaleLayout>(std::clamp(sl, 0, (int)ScaleLayout::Count - 1));
    int cr = GetPrivateProfileIntW(L"Image", L"ColorRange", (int)colorRange, p);
    colorRange = static_cast<ColorRangeMode>(std::clamp(cr, 0, (int)ColorRangeMode::Count - 1));
    rcasSharpness = std::clamp(ReadIniFloat(L"Image", L"RCASSharpness", rcasSharpness, p), 0.0f, 1.0f);
    hdrTonemap = GetPrivateProfileIntW(L"Image", L"HDRTonemap", hdrTonemap ? 1 : 0, p) != 0;

    frameGenEnabled = GetPrivateProfileIntW(L"FrameGen", L"Enabled", frameGenEnabled ? 1 : 0, p) != 0;
    fgFlowSmoothness = std::clamp(ReadIniFloat(L"FrameGen", L"FlowSmoothness", fgFlowSmoothness, p), 0.0f, 1.0f);
    fgSceneCutThreshold = std::clamp(ReadIniFloat(L"FrameGen", L"SceneCutThreshold", fgSceneCutThreshold, p), 0.05f, 0.8f);
    fgHudProtect = GetPrivateProfileIntW(L"FrameGen", L"HudProtect", fgHudProtect ? 1 : 0, p) != 0;

    audioEnabled = GetPrivateProfileIntW(L"Audio", L"Enabled", audioEnabled ? 1 : 0, p) != 0;
    audioMuted = GetPrivateProfileIntW(L"Audio", L"Muted", audioMuted ? 1 : 0, p) != 0;
    audioVolume = std::clamp(ReadIniFloat(L"Audio", L"Volume", audioVolume, p), 0.0f, 1.5f);

    startFullscreen = GetPrivateProfileIntW(L"Display", L"StartFullscreen", startFullscreen ? 1 : 0, p) != 0;
    allowTearing = GetPrivateProfileIntW(L"Display", L"AllowTearing", allowTearing ? 1 : 0, p) != 0;
    showPerfHud = GetPrivateProfileIntW(L"Display", L"ShowPerfHud", showPerfHud ? 1 : 0, p) != 0;

    autoDetectSignal = GetPrivateProfileIntW(L"AutoSignal", L"Enabled", autoDetectSignal ? 1 : 0, p) != 0;
    autoFullscreenOnSignal = GetPrivateProfileIntW(L"AutoSignal", L"AutoFullscreen", autoFullscreenOnSignal ? 1 : 0, p) != 0;
    autoStandbyOnSignalLoss = GetPrivateProfileIntW(L"AutoSignal", L"AutoStandby", autoStandbyOnSignalLoss ? 1 : 0, p) != 0;
    signalLossDelaySec = std::clamp(ReadIniFloat(L"AutoSignal", L"LossDelaySec", signalLossDelaySec, p), 2.0f, 30.0f);
    startInTray = GetPrivateProfileIntW(L"AutoSignal", L"StartInTray", startInTray ? 1 : 0, p) != 0;
    return true;
}

bool AppSettings::save(const std::wstring& path) const {
    const wchar_t* p = path.c_str();
    WritePrivateProfileStringW(L"Capture", L"VideoDevice", preferredVideoDevice.c_str(), p);
    WritePrivateProfileStringW(L"Capture", L"AudioDevice", preferredAudioDevice.c_str(), p);
    WriteIniInt(L"Capture", L"ModeIndex", selectedModeIndex, p);

    WriteIniInt(L"Image", L"AAMode", (int)aaMode, p);
    WriteIniFloat(L"Image", L"AIStrength", aiStrength, p);
    WriteIniInt(L"Image", L"TemporalAA", temporalAAEnabled ? 1 : 0, p);
    WriteIniFloat(L"Image", L"TAAStrength", taaStrength, p);
    WriteIniInt(L"Image", L"GuidedChroma", guidedChroma ? 1 : 0, p);
    WriteIniFloat(L"Image", L"DebandStrength", debandStrength, p);
    WriteIniInt(L"Image", L"OnnxModelIndex", onnxModelIndex, p);
    WriteIniInt(L"Image", L"Upscaler", (int)upscaler, p);
    WriteIniInt(L"Image", L"ScaleLayout", (int)scaleLayout, p);
    WriteIniInt(L"Image", L"ColorRange", (int)colorRange, p);
    WriteIniFloat(L"Image", L"RCASSharpness", rcasSharpness, p);
    WriteIniInt(L"Image", L"HDRTonemap", hdrTonemap ? 1 : 0, p);

    WriteIniInt(L"FrameGen", L"Enabled", frameGenEnabled ? 1 : 0, p);
    WriteIniFloat(L"FrameGen", L"FlowSmoothness", fgFlowSmoothness, p);
    WriteIniFloat(L"FrameGen", L"SceneCutThreshold", fgSceneCutThreshold, p);
    WriteIniInt(L"FrameGen", L"HudProtect", fgHudProtect ? 1 : 0, p);

    WriteIniInt(L"Audio", L"Enabled", audioEnabled ? 1 : 0, p);
    WriteIniInt(L"Audio", L"Muted", audioMuted ? 1 : 0, p);
    WriteIniFloat(L"Audio", L"Volume", audioVolume, p);

    WriteIniInt(L"Display", L"StartFullscreen", startFullscreen ? 1 : 0, p);
    WriteIniInt(L"Display", L"AllowTearing", allowTearing ? 1 : 0, p);
    WriteIniInt(L"Display", L"ShowPerfHud", showPerfHud ? 1 : 0, p);

    WriteIniInt(L"AutoSignal", L"Enabled", autoDetectSignal ? 1 : 0, p);
    WriteIniInt(L"AutoSignal", L"AutoFullscreen", autoFullscreenOnSignal ? 1 : 0, p);
    WriteIniInt(L"AutoSignal", L"AutoStandby", autoStandbyOnSignalLoss ? 1 : 0, p);
    WriteIniFloat(L"AutoSignal", L"LossDelaySec", signalLossDelaySec, p);
    WriteIniInt(L"AutoSignal", L"StartInTray", startInTray ? 1 : 0, p);
    return true;
}
