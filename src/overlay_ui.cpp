#include "overlay_ui.h"

#include <dxgi.h>
#include <algorithm>
#include <cmath>
#include <cstdio>

using Microsoft::WRL::ComPtr;

namespace {

enum WidgetIds : int {
    W_OPEN_MENU = 100,
    W_FULLSCREEN = 101,
    W_CLOSE_MENU = 102,
    W_HIDE_TRAY = 103,

    W_AA_MODE = 200,
    W_AI_STRENGTH = 201,
    W_FG_TOGGLE = 202,
    W_FG_SMOOTH = 203,
    W_FG_HUD_PROT = 204,
    W_TAA_TOGGLE = 205,
    W_TAA_STRENGTH = 206,
    W_GUIDED_CHROMA = 207,
    W_DEBAND_STRENGTH = 208,
    W_ONNX_MODEL = 209,

    W_RCAS_SHARP = 300,
    W_UPSCALER = 301,
    W_SCALE_LAYOUT = 302,

    W_DEVICE_CYCLE = 400,
    W_MODE_CYCLE = 401,
    W_COLOR_RANGE = 402,
    W_HDR_TONEMAP = 403,
    W_REFRESH_DEV = 404,
    W_PRESET_4K60 = 410,
    W_PRESET_1440P60 = 411,
    W_PRESET_1440P120 = 412,
    W_PRESET_1080P60 = 413,

    W_AUDIO_MUTE = 500,
    W_AUDIO_VOL = 501,

    W_SPLIT_COMPARE = 600,
    W_PERF_HUD = 601,

    W_AUTO_DETECT = 700,
    W_AUTO_FS = 701,
    W_AUTO_STANDBY = 702,
    W_LOSS_DELAY = 703,
    W_START_TRAY = 704,
    W_START_WIN = 705,

    W_FATAL_RETRY = 800,
    W_FATAL_DISMISS = 801,
};

static bool PtInRectF(const D2D1_RECT_F& r, float x, float y) {
    return x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
}

static D2D1_COLOR_F RGBA(float r, float g, float b, float a = 1.0f) {
    return D2D1::ColorF(r, g, b, a);
}

} // namespace

OverlayUI::OverlayUI() = default;

OverlayUI::~OverlayUI() {
    shutdown();
}

bool OverlayUI::initialize(ID3D11Device* d3dDevice) {
    if (!d3dDevice) return false;

    D2D1_FACTORY_OPTIONS opts{};
    if (FAILED(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, __uuidof(ID2D1Factory1), &opts,
                                 reinterpret_cast<void**>(d2dFactory_.GetAddressOf())))) {
        return false;
    }

    ComPtr<IDXGIDevice> dxgiDev;
    if (FAILED(d3dDevice->QueryInterface(IID_PPV_ARGS(&dxgiDev)))) return false;
    if (FAILED(d2dFactory_->CreateDevice(dxgiDev.Get(), &d2dDevice_))) return false;
    if (FAILED(d2dDevice_->CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE, &d2dCtx_))) return false;

    d2dCtx_->SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
    d2dCtx_->SetUnitMode(D2D1_UNIT_MODE_PIXELS);
    d2dCtx_->CreateSolidColorBrush(RGBA(1, 1, 1, 1), &brush_);

    if (FAILED(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory),
                                   reinterpret_cast<IUnknown**>(dwrite_.GetAddressOf())))) {
        return false;
    }

    auto makeFmt = [&](const wchar_t* font, DWRITE_FONT_WEIGHT w, float size, ComPtr<IDWriteTextFormat>& out) {
        dwrite_->CreateTextFormat(font, nullptr, w, DWRITE_FONT_STYLE_NORMAL,
                                  DWRITE_FONT_STRETCH_NORMAL, size, L"en-us", &out);
        if (out) {
            out->SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
            out->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
        }
    };
    makeFmt(L"Segoe UI", DWRITE_FONT_WEIGHT_BOLD,     20.0f, fmtTitle_);
    makeFmt(L"Segoe UI", DWRITE_FONT_WEIGHT_SEMI_BOLD,13.5f, fmtSection_);
    makeFmt(L"Segoe UI", DWRITE_FONT_WEIGHT_NORMAL,   14.0f, fmtBody_);
    makeFmt(L"Segoe UI", DWRITE_FONT_WEIGHT_NORMAL,   12.0f, fmtSmall_);
    makeFmt(L"Consolas", DWRITE_FONT_WEIGHT_SEMI_BOLD,13.0f, fmtMono_);

    return true;
}

void OverlayUI::releaseSwapchainTargets() {
    if (d2dCtx_) d2dCtx_->SetTarget(nullptr);
    targetBitmap_.Reset();
    lastBackbuffer_.Reset();
}

void OverlayUI::shutdown() {
    releaseSwapchainTargets();
    brush_.Reset();
    fmtTitle_.Reset(); fmtSection_.Reset(); fmtBody_.Reset(); fmtSmall_.Reset(); fmtMono_.Reset();
    dwrite_.Reset();
    d2dCtx_.Reset();
    d2dDevice_.Reset();
    d2dFactory_.Reset();
}

bool OverlayUI::ensureRenderTarget(ID3D11Texture2D* backbuffer) {
    if (!d2dCtx_ || !backbuffer) return false;
    if (lastBackbuffer_.Get() == backbuffer && targetBitmap_) return true;

    releaseSwapchainTargets();
    ComPtr<IDXGISurface> surf;
    if (FAILED(backbuffer->QueryInterface(IID_PPV_ARGS(&surf)))) return false;

    D2D1_BITMAP_PROPERTIES1 props = D2D1::BitmapProperties1(
        D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
        D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED),
        96.0f, 96.0f);
    if (FAILED(d2dCtx_->CreateBitmapFromDxgiSurface(surf.Get(), &props, &targetBitmap_))) {
        return false;
    }
    lastBackbuffer_ = backbuffer;
    d2dCtx_->SetTarget(targetBitmap_.Get());
    return true;
}

void OverlayUI::drawRoundedCard(D2D1_RECT_F r, float radius, D2D1_COLOR_F fill, D2D1_COLOR_F border, float borderW) {
    D2D1_ROUNDED_RECT rr = D2D1::RoundedRect(r, radius, radius);
    brush_->SetColor(fill);
    d2dCtx_->FillRoundedRectangle(rr, brush_.Get());
    if (border.a > 0.001f && borderW > 0.0f) {
        brush_->SetColor(border);
        d2dCtx_->DrawRoundedRectangle(rr, brush_.Get(), borderW);
    }
}

void OverlayUI::drawText(const std::wstring& s, D2D1_RECT_F r, IDWriteTextFormat* fmt,
                         D2D1_COLOR_F col, DWRITE_TEXT_ALIGNMENT align) {
    if (!fmt || s.empty()) return;
    fmt->SetTextAlignment(align);
    brush_->SetColor(col);
    d2dCtx_->DrawTextW(s.c_str(), static_cast<UINT32>(s.size()), fmt, r, brush_.Get(),
                       D2D1_DRAW_TEXT_OPTIONS_CLIP);
}

void OverlayUI::applySliderValue(int id, float v, AppSettings& settings, UiAction& outAction) {
    switch (id) {
        case W_AI_STRENGTH:
            settings.aiStrength = std::clamp(v, 0.0f, 1.0f);
            outAction.settingsChanged = true;
            break;
        case W_TAA_STRENGTH:
            settings.taaStrength = std::clamp(v, 0.0f, 1.0f);
            outAction.settingsChanged = true;
            break;
        case W_DEBAND_STRENGTH:
            settings.debandStrength = std::clamp(v, 0.0f, 1.0f);
            outAction.settingsChanged = true;
            break;
        case W_FG_SMOOTH:
            settings.fgFlowSmoothness = std::clamp(v, 0.0f, 1.0f);
            outAction.settingsChanged = true;
            break;
        case W_RCAS_SHARP:
            settings.rcasSharpness = std::clamp(v, 0.0f, 1.0f);
            outAction.settingsChanged = true;
            break;
        case W_AUDIO_VOL:
            settings.audioVolume = std::clamp(v, 0.0f, 1.5f);
            outAction.settingsChanged = true;
            break;
        case W_LOSS_DELAY:
            settings.signalLossDelaySec = std::round(std::clamp(v, 2.0f, 30.0f));
            outAction.settingsChanged = true;
            break;
        default: break;
    }
}

bool OverlayUI::onMouseMove(float x, float y, bool leftDown, AppSettings& settings, UiAction& outAction) {
    mouseX_ = x;
    mouseY_ = y;

    if (activeSliderId_ >= 0 && leftDown) {
        for (const auto& w : widgets_) {
            if (w.id == activeSliderId_) {
                float t = (x - w.rect.left) / std::max(w.rect.right - w.rect.left, 1.0f);
                t = std::clamp(t, 0.0f, 1.0f);
                applySliderValue(w.id, w.sliderMin + t * (w.sliderMax - w.sliderMin), settings, outAction);
                return true;
            }
        }
    }

    if (draggingSplit_ && leftDown && settings.splitCompare) {
        settings.splitPos = std::clamp(x / std::max<float>(static_cast<float>(lastWinW_), 1.0f), 0.05f, 0.95f);
        return true;
    }

    hoveredWidgetId_ = -1;
    for (const auto& w : widgets_) {
        if (PtInRectF(w.rect, x, y)) {
            hoveredWidgetId_ = w.id;
            return true;
        }
    }
    return false;
}

bool OverlayUI::onMouseDown(float x, float y, AppSettings& settings, UiAction& outAction) {
    mouseX_ = x;
    mouseY_ = y;

    // Fatal-error modal sits on top and swallows all clicks.
    if (hasFatalError()) {
        for (const auto& w : widgets_) {
            if (!PtInRectF(w.rect, x, y)) continue;
            if (w.id == W_FATAL_RETRY) {
                outAction.retryCapture = true;
                return true;
            }
            if (w.id == W_FATAL_DISMISS) {
                outAction.dismissFatal = true;
                return true;
            }
        }
        return true;
    }

    for (const auto& w : widgets_) {
        if (!PtInRectF(w.rect, x, y)) continue;

        if (w.kind == WidgetKind::Slider) {
            activeSliderId_ = w.id;
            float t = std::clamp((x - w.rect.left) / std::max(w.rect.right - w.rect.left, 1.0f), 0.0f, 1.0f);
            applySliderValue(w.id, w.sliderMin + t * (w.sliderMax - w.sliderMin), settings, outAction);
            return true;
        }

        switch (w.id) {
            case W_OPEN_MENU:
                menuOpen_ = !menuOpen_;
                return true;
            case W_CLOSE_MENU:
                menuOpen_ = false;
                return true;
            case W_FULLSCREEN:
                outAction.toggleFullscreen = true;
                return true;
            case W_HIDE_TRAY:
                outAction.hideToTray = true;
                return true;
            case W_AUTO_DETECT:
                settings.autoDetectSignal = !settings.autoDetectSignal;
                outAction.settingsChanged = true;
                return true;
            case W_AUTO_FS:
                settings.autoFullscreenOnSignal = !settings.autoFullscreenOnSignal;
                outAction.settingsChanged = true;
                return true;
            case W_AUTO_STANDBY:
                settings.autoStandbyOnSignalLoss = !settings.autoStandbyOnSignalLoss;
                outAction.settingsChanged = true;
                return true;
            case W_START_TRAY:
                settings.startInTray = !settings.startInTray;
                outAction.settingsChanged = true;
                return true;
            case W_START_WIN:
                outAction.toggleStartWithWindows = true;
                return true;
            case W_AA_MODE:
                settings.aaMode = static_cast<AntiAliasMode>(((int)settings.aaMode + 1) % (int)AntiAliasMode::Count);
                outAction.settingsChanged = true;
                return true;
            case W_TAA_TOGGLE:
                settings.temporalAAEnabled = !settings.temporalAAEnabled;
                outAction.settingsChanged = true;
                return true;
            case W_GUIDED_CHROMA:
                settings.guidedChroma = !settings.guidedChroma;
                outAction.settingsChanged = true;
                return true;
            case W_ONNX_MODEL:
                if (cachedDmlModelCount_ > 0) {
                    settings.onnxModelIndex = (settings.onnxModelIndex + 1) % cachedDmlModelCount_;
                    outAction.settingsChanged = true;
                }
                return true;
            case W_FG_TOGGLE:
                settings.frameGenEnabled = !settings.frameGenEnabled;
                outAction.settingsChanged = true;
                return true;
            case W_FG_HUD_PROT:
                settings.fgHudProtect = !settings.fgHudProtect;
                outAction.settingsChanged = true;
                return true;
            case W_UPSCALER:
                settings.upscaler = static_cast<UpscalerMode>(((int)settings.upscaler + 1) % (int)UpscalerMode::Count);
                outAction.settingsChanged = true;
                return true;
            case W_SCALE_LAYOUT:
                settings.scaleLayout = static_cast<ScaleLayout>(((int)settings.scaleLayout + 1) % (int)ScaleLayout::Count);
                outAction.settingsChanged = true;
                return true;
            case W_COLOR_RANGE:
                settings.colorRange = static_cast<ColorRangeMode>(((int)settings.colorRange + 1) % (int)ColorRangeMode::Count);
                outAction.settingsChanged = true;
                return true;
            case W_HDR_TONEMAP:
                settings.hdrTonemap = !settings.hdrTonemap;
                outAction.settingsChanged = true;
                return true;
            case W_AUDIO_MUTE:
                settings.audioMuted = !settings.audioMuted;
                outAction.settingsChanged = true;
                return true;
            case W_SPLIT_COMPARE:
                settings.splitCompare = !settings.splitCompare;
                return true;
            case W_PERF_HUD:
                settings.showPerfHud = !settings.showPerfHud;
                outAction.settingsChanged = true;
                return true;
            case W_REFRESH_DEV:
                outAction.refreshDevices = true;
                return true;
            case W_DEVICE_CYCLE:
                if (cachedDeviceCount_ > 1) {
                    outAction.videoDeviceChanged = true;
                    outAction.newDeviceIndex = (cachedActiveDevice_ + 1) % cachedDeviceCount_;
                }
                return true;
            case W_MODE_CYCLE:
                if (cachedModeCount_ > 1) {
                    outAction.videoModeChanged = true;
                    outAction.newModeIndex = (cachedActiveMode_ + 1) % cachedModeCount_;
                }
                return true;
            case W_PRESET_4K60:
                if (presetIdx4k60_ >= 0) { outAction.videoModeChanged = true; outAction.newModeIndex = presetIdx4k60_; }
                return true;
            case W_PRESET_1440P60:
                if (presetIdx1440p60_ >= 0) { outAction.videoModeChanged = true; outAction.newModeIndex = presetIdx1440p60_; }
                return true;
            case W_PRESET_1440P120:
                if (presetIdx1440p120_ >= 0) { outAction.videoModeChanged = true; outAction.newModeIndex = presetIdx1440p120_; }
                return true;
            case W_PRESET_1080P60:
                if (presetIdx1080p60_ >= 0) { outAction.videoModeChanged = true; outAction.newModeIndex = presetIdx1080p60_; }
                return true;
            default:
                break;
        }
    }

    // If menu is open and user clicks outside drawer, close drawer cleanly
    if (menuOpen_) {
        float panelW = 390.0f * dpiScale_;
        if (x < static_cast<float>(lastWinW_) - panelW - 16.0f * dpiScale_) {
            menuOpen_ = false;
            return true;
        }
        return true;
    }

    // Allow dragging split compare divider directly on video
    if (settings.splitCompare) {
        draggingSplit_ = true;
        settings.splitPos = std::clamp(x / std::max<float>(static_cast<float>(lastWinW_), 1.0f), 0.05f, 0.95f);
        return true;
    }

    return false;
}

void OverlayUI::onMouseUp() {
    activeSliderId_ = -1;
    draggingSplit_ = false;
}

bool OverlayUI::onMouseWheel(float delta) {
    if (!menuOpen_ || menuMaxScrollY_ <= 1.0f) return false;
    menuScrollY_ = std::clamp(menuScrollY_ - delta * 0.45f * dpiScale_, 0.0f, menuMaxScrollY_);
    return true;
}

void OverlayUI::render(ID3D11Texture2D* backbuffer,
                       uint32_t winW, uint32_t winH, float dpiScale,
                       const AppSettings& settings,
                       const RenderStats& stats,
                       const std::vector<CaptureDeviceInfo>& devices,
                       int activeDeviceIdx,
                       const std::vector<CaptureModeInfo>& modes,
                       int activeModeIdx,
                       const std::vector<OnnxModelInfo>& dmlModels,
                       const std::wstring& audioDeviceName,
                       const std::wstring& statusMessage,
                       bool startWithWindows,
                       bool showQuickHint) {
    if (!ensureRenderTarget(backbuffer)) return;

    dpiScale_ = std::clamp(dpiScale, 1.0f, 2.5f);
    lastWinW_ = winW;
    lastWinH_ = winH;
    cachedDeviceCount_ = static_cast<int>(devices.size());
    cachedActiveDevice_ = activeDeviceIdx;
    cachedModeCount_ = static_cast<int>(modes.size());
    cachedActiveMode_ = activeModeIdx;
    cachedDmlModelCount_ = static_cast<int>(dmlModels.size());
    auto findPreset = [&](uint32_t tw, uint32_t th, double tfps) -> int {
        int found = -1;
        for (size_t i = 0; i < modes.size(); ++i) {
            if (modes[i].width == tw && modes[i].height == th && std::abs(modes[i].fps() - tfps) < 1.5) {
                found = static_cast<int>(i);
                break; // Modes are already sorted with best format first
            }
        }
        return found;
    };
    presetIdx4k60_     = findPreset(3840, 2160, 60.0);
    presetIdx1440p60_  = findPreset(2560, 1440, 60.0);
    presetIdx1440p120_ = findPreset(2560, 1440, 120.0);
    presetIdx1080p60_  = findPreset(1920, 1080, 60.0);
    widgets_.clear();

    const float S = dpiScale_;
    const float W = static_cast<float>(winW);
    const float H = static_cast<float>(winH);

    // Palette: Sleek OLED dark glass + cyan/teal accent
    const D2D1_COLOR_F colGlass   = RGBA(0.055f, 0.070f, 0.100f, 0.88f);
    const D2D1_COLOR_F colCard    = RGBA(0.095f, 0.118f, 0.165f, 0.92f);
    const D2D1_COLOR_F colCardHov = RGBA(0.145f, 0.180f, 0.245f, 0.96f);
    const D2D1_COLOR_F colAccent  = RGBA(0.10f, 0.78f, 0.95f, 1.0f);
    const D2D1_COLOR_F colAccentBg= RGBA(0.08f, 0.42f, 0.56f, 0.90f);
    const D2D1_COLOR_F colGreen   = RGBA(0.16f, 0.86f, 0.56f, 1.0f);
    const D2D1_COLOR_F colBorder  = RGBA(0.32f, 0.44f, 0.62f, 0.35f);
    const D2D1_COLOR_F colText    = RGBA(0.95f, 0.97f, 1.00f, 1.0f);
    const D2D1_COLOR_F colMuted   = RGBA(0.64f, 0.72f, 0.84f, 1.0f);

    d2dCtx_->BeginDraw();

    // ------------------------------------------------------------------------
    // 1. Top-Left Performance HUD Pill (F3)
    // ------------------------------------------------------------------------
    if (settings.showPerfHud) {
        wchar_t perfBuf[256]{};
        if (stats.hasSignal) {
            swprintf_s(perfBuf,
                L"IN %ux%u %.1ffps -> OUT %.1ffps | GPU %.1fms | %s%s%s",
                stats.inWidth, stats.inHeight, stats.captureFps,
                stats.displayFps, stats.gpuTimeMs,
                ToString(settings.aaMode),
                settings.temporalAAEnabled ? L" + TAA" : L"",
                settings.frameGenEnabled ? L" + 2x FG" : L"");
        } else {
            swprintf_s(perfBuf, L"Switch2Play  |  Waiting for HDMI signal...  |  Press Tab for Settings");
        }

        float pillW = std::min(W - 380.0f * S, (stats.hasSignal ? 720.0f : 480.0f) * S);
        D2D1_RECT_F pill = D2D1::RectF(16.0f * S, 16.0f * S, 16.0f * S + pillW, 48.0f * S);
        drawRoundedCard(pill, 10.0f * S, RGBA(0.04f, 0.05f, 0.08f, 0.78f),
                        settings.frameGenEnabled ? RGBA(0.10f, 0.78f, 0.95f, 0.50f) : colBorder, 1.2f);
        D2D1_RECT_F tr = D2D1::RectF(pill.left + 14.0f * S, pill.top, pill.right - 12.0f * S, pill.bottom);
        drawText(perfBuf, tr, fmtMono_.Get(), colText);
    }

    // ------------------------------------------------------------------------
    // 2. F4 Split-Screen Compare Labels
    // ------------------------------------------------------------------------
    if (settings.splitCompare && stats.hasSignal) {
        D2D1_RECT_F rL = D2D1::RectF(16.0f * S, H - 52.0f * S, 210.0f * S, H - 18.0f * S);
        drawRoundedCard(rL, 8.0f * S, RGBA(0.05f, 0.06f, 0.09f, 0.80f), colBorder);
        drawText(L"RAW SWITCH 2", rL, fmtSection_.Get(), colMuted, DWRITE_TEXT_ALIGNMENT_CENTER);

        D2D1_RECT_F rR = D2D1::RectF(W - 260.0f * S, H - 52.0f * S, W - 16.0f * S, H - 18.0f * S);
        drawRoundedCard(rR, 8.0f * S, RGBA(0.05f, 0.14f, 0.20f, 0.84f), colAccent);
        drawText(ToString(settings.aaMode), rR, fmtSection_.Get(), colAccent, DWRITE_TEXT_ALIGNMENT_CENTER);
    }

    // ------------------------------------------------------------------------
    // 3. Top-Right Quick Controls (auto-hide when playing unless mouse moves)
    // ------------------------------------------------------------------------
    if (showQuickHint || menuOpen_ || !stats.hasSignal) {
        float btnH = 34.0f * S;
        D2D1_RECT_F rMenu = D2D1::RectF(W - 148.0f * S, 16.0f * S, W - 16.0f * S, 16.0f * S + btnH);
        D2D1_RECT_F rFs   = D2D1::RectF(W - 252.0f * S, 16.0f * S, W - 156.0f * S, 16.0f * S + btnH);
        D2D1_RECT_F rTray = D2D1::RectF(W - 364.0f * S, 16.0f * S, W - 260.0f * S, 16.0f * S + btnH);

        widgets_.push_back({ W_OPEN_MENU, WidgetKind::ActionButton, rMenu });
        widgets_.push_back({ W_FULLSCREEN, WidgetKind::ActionButton, rFs });
        widgets_.push_back({ W_HIDE_TRAY, WidgetKind::ActionButton, rTray });

        drawRoundedCard(rTray, 9.0f * S, (hoveredWidgetId_ == W_HIDE_TRAY) ? colCardHov : colGlass, colBorder);
        drawText(L"Hide to Tray", rTray, fmtSmall_.Get(), colText, DWRITE_TEXT_ALIGNMENT_CENTER);

        drawRoundedCard(rFs, 9.0f * S, (hoveredWidgetId_ == W_FULLSCREEN) ? colCardHov : colGlass, colBorder);
        drawText(L"Fullscreen", rFs, fmtSmall_.Get(), colText, DWRITE_TEXT_ALIGNMENT_CENTER);

        drawRoundedCard(rMenu, 9.0f * S,
                        (menuOpen_ || hoveredWidgetId_ == W_OPEN_MENU) ? colAccentBg : colGlass,
                        menuOpen_ ? colAccent : colBorder);
        drawText(menuOpen_ ? L"Close (Tab)" : L"Settings (Tab)", rMenu, fmtSection_.Get(), colText,
                 DWRITE_TEXT_ALIGNMENT_CENTER);
    }

    // ------------------------------------------------------------------------
    // 4. Waiting-for-Signal Center Card
    // ------------------------------------------------------------------------
    if (!stats.hasSignal && !menuOpen_) {
        float cw = 540.0f * S;
        float ch = 220.0f * S;
        D2D1_RECT_F card = D2D1::RectF((W - cw) * 0.5f, (H - ch) * 0.5f, (W + cw) * 0.5f, (H + ch) * 0.5f);
        drawRoundedCard(card, 16.0f * S, colGlass, colAccent, 1.5f);

        float y = card.top + 22.0f * S;
        drawText(L"Switch2Play  —  AI Native AA + 2x Frame Gen",
                 D2D1::RectF(card.left + 24 * S, y, card.right - 24 * S, y + 32 * S),
                 fmtTitle_.Get(), colText, DWRITE_TEXT_ALIGNMENT_CENTER);
        y += 42.0f * S;

        std::wstring devName = (activeDeviceIdx >= 0 && activeDeviceIdx < (int)devices.size())
                               ? devices[activeDeviceIdx].friendlyName : L"No capture device detected";
        std::wstring modeStr = (activeModeIdx >= 0 && activeModeIdx < (int)modes.size())
                               ? modes[activeModeIdx].label : L"Auto";
        drawText(L"Capture: " + devName + L"  [" + modeStr + L"]",
                 D2D1::RectF(card.left + 24 * S, y, card.right - 24 * S, y + 24 * S),
                 fmtBody_.Get(), colAccent, DWRITE_TEXT_ALIGNMENT_CENTER);
        y += 28.0f * S;

        drawText(L"GPU: " + (stats.gpuName.empty() ? L"DirectX 11 Hardware" : stats.gpuName),
                 D2D1::RectF(card.left + 24 * S, y, card.right - 24 * S, y + 22 * S),
                 fmtSmall_.Get(), colMuted, DWRITE_TEXT_ALIGNMENT_CENTER);
        y += 30.0f * S;

        std::wstring msg = statusMessage.empty()
                           ? (settings.autoDetectSignal && settings.autoFullscreenOnSignal
                              ? L"Watching for HDMI picture — will auto-open fullscreen when Switch 2 turns on."
                              : L"Turn on your Switch 2 (docked HDMI) to begin — press Tab to adjust settings.")
                           : statusMessage;
        drawText(msg, D2D1::RectF(card.left + 24 * S, y, card.right - 24 * S, y + 28 * S),
                 fmtBody_.Get(), colText, DWRITE_TEXT_ALIGNMENT_CENTER);
        y += 38.0f * S;

        drawText(L"Hotkeys:  Tab = Menu   |   G = 2x Frame Gen   |   A = AI Native AA   |   F4 = Compare   |   F11 = Fullscreen",
                 D2D1::RectF(card.left + 16 * S, y, card.right - 16 * S, y + 24 * S),
                 fmtSmall_.Get(), colMuted, DWRITE_TEXT_ALIGNMENT_CENTER);
    }

    // ------------------------------------------------------------------------
    // 5. Slide-in Settings Drawer (Tab / F1) — Scrollable
    // ------------------------------------------------------------------------
    if (menuOpen_) {
        float panelW = 390.0f * S;
        float pad = 16.0f * S;
        D2D1_RECT_F panel = D2D1::RectF(W - panelW - 14.0f * S, 60.0f * S, W - 14.0f * S, H - 16.0f * S);
        drawRoundedCard(panel, 14.0f * S, colGlass, colBorder, 1.4f);

        float footerH = 28.0f * S;
        D2D1_RECT_F clipRect = D2D1::RectF(panel.left + 2.0f * S, panel.top + 8.0f * S,
                                           panel.right - 2.0f * S, panel.bottom - footerH);
        float viewH = std::max(clipRect.bottom - clipRect.top, 60.0f * S);
        menuScrollY_ = std::clamp(menuScrollY_, 0.0f, menuMaxScrollY_);

        d2dCtx_->PushAxisAlignedClip(clipRect, D2D1_ANTIALIAS_MODE_ALIASED);

        float x0 = panel.left + pad;
        float x1 = panel.right - pad;
        float contentStartY = clipRect.top + 6.0f * S;
        float y = contentStartY - menuScrollY_;

        auto addClippedWidget = [&](const Widget& w) {
            if (w.rect.bottom >= clipRect.top && w.rect.top <= clipRect.bottom) {
                Widget cw = w;
                cw.rect.top = std::max(cw.rect.top, clipRect.top);
                cw.rect.bottom = std::min(cw.rect.bottom, clipRect.bottom);
                widgets_.push_back(cw);
            }
        };

        auto sectionHeader = [&](const wchar_t* title) {
            drawText(title, D2D1::RectF(x0, y, x1, y + 20.0f * S), fmtSection_.Get(), colAccent);
            y += 23.0f * S;
        };

        auto rowButton = [&](int id, const std::wstring& label, const std::wstring& val, bool activePill = false) {
            float rh = 34.0f * S;
            D2D1_RECT_F r = D2D1::RectF(x0, y, x1, y + rh);
            addClippedWidget({ id, WidgetKind::CycleButton, r });
            bool hov = (hoveredWidgetId_ == id);
            D2D1_COLOR_F bg = activePill ? (hov ? RGBA(0.12f, 0.52f, 0.68f, 0.95f) : colAccentBg)
                                         : (hov ? colCardHov : colCard);
            drawRoundedCard(r, 8.0f * S, bg, activePill ? colAccent : colBorder);
            drawText(label, D2D1::RectF(r.left + 12 * S, r.top, r.left + 150 * S, r.bottom), fmtSmall_.Get(), colMuted);
            drawText(val, D2D1::RectF(r.left + 130 * S, r.top, r.right - 12 * S, r.bottom), fmtBody_.Get(),
                     colText, DWRITE_TEXT_ALIGNMENT_TRAILING);
            y += rh + 7.0f * S;
        };

        auto rowSlider = [&](int id, const std::wstring& label, float val, float minV, float maxV, const wchar_t* suffix, bool rawValue = false) {
            float rh = 38.0f * S;
            D2D1_RECT_F r = D2D1::RectF(x0, y, x1, y + rh);
            drawRoundedCard(r, 8.0f * S, colCard, colBorder);

            wchar_t vbuf[32]{};
            if (rawValue) {
                swprintf_s(vbuf, L"%.0f%s", val, suffix);
            } else {
                swprintf_s(vbuf, L"%.0f%s", (val / maxV) * (maxV > 1.1f ? 150.0f : 100.0f), suffix);
            }
            drawText(label, D2D1::RectF(r.left + 12 * S, r.top + 3 * S, r.right - 70 * S, r.top + 20 * S), fmtSmall_.Get(), colMuted);
            drawText(vbuf, D2D1::RectF(r.right - 70 * S, r.top + 3 * S, r.right - 12 * S, r.top + 20 * S), fmtMono_.Get(),
                     colText, DWRITE_TEXT_ALIGNMENT_TRAILING);

            D2D1_RECT_F track = D2D1::RectF(r.left + 12 * S, r.top + 24 * S, r.right - 12 * S, r.top + 31 * S);
            addClippedWidget({ id, WidgetKind::Slider, D2D1::RectF(track.left, r.top + 16 * S, track.right, r.bottom), val, minV, maxV });

            float norm = std::clamp((val - minV) / std::max(maxV - minV, 1e-5f), 0.0f, 1.0f);
            float fillX = track.left + norm * (track.right - track.left);
            drawRoundedCard(track, 3.5f * S, RGBA(0.18f, 0.22f, 0.30f, 1.0f), RGBA(0, 0, 0, 0), 0.0f);
            drawRoundedCard(D2D1::RectF(track.left, track.top, std::max(track.left + 6 * S, fillX), track.bottom),
                            3.5f * S, colAccent, RGBA(0, 0, 0, 0), 0.0f);
            brush_->SetColor(colText);
            d2dCtx_->FillEllipse(D2D1::Ellipse(D2D1::Point2F(fillX, (track.top + track.bottom) * 0.5f), 5.5f * S, 5.5f * S),
                                 brush_.Get());
            y += rh + 7.0f * S;
        };

        auto rowTwoToggles = [&](int idL, const wchar_t* lblL, bool onL, D2D1_COLOR_F accentL,
                                 int idR, const wchar_t* lblR, bool onR, D2D1_COLOR_F accentR) {
            float rh = 32.0f * S;
            float mid = (x0 + x1) * 0.5f;
            D2D1_RECT_F rL = D2D1::RectF(x0, y, mid - 4 * S, y + rh);
            D2D1_RECT_F rR = D2D1::RectF(mid + 4 * S, y, x1, y + rh);
            addClippedWidget({ idL, WidgetKind::ToggleButton, rL });
            addClippedWidget({ idR, WidgetKind::ToggleButton, rR });
            drawRoundedCard(rL, 8 * S, onL ? colAccentBg : (hoveredWidgetId_ == idL ? colCardHov : colCard),
                            onL ? accentL : colBorder);
            drawText(lblL, rL, fmtSmall_.Get(), colText, DWRITE_TEXT_ALIGNMENT_CENTER);
            drawRoundedCard(rR, 8 * S, onR ? colAccentBg : (hoveredWidgetId_ == idR ? colCardHov : colCard),
                            onR ? accentR : colBorder);
            drawText(lblR, rR, fmtSmall_.Get(), colText, DWRITE_TEXT_ALIGNMENT_CENTER);
            y += rh + 7.0f * S;
        };

        // Section 1: Image Quality (All 4 Options: Temporal AA, ArtCNN, DirectML ONNX, CMAA2 + Chroma + Deband)
        sectionHeader(L"IMAGE QUALITY  (AA • NEURAL • DIRECTML)");
        rowButton(W_AA_MODE, L"Native AA Mode (A)", ToString(settings.aaMode), settings.aaMode != AntiAliasMode::Off);
        bool usesNeuralStrength = (settings.aaMode == AntiAliasMode::ArtCNN_SSAA ||
                                   settings.aaMode == AntiAliasMode::ArtCNN_Plus_CMAA2 ||
                                   settings.aaMode == AntiAliasMode::DirectML_ONNX ||
                                   settings.aaMode == AntiAliasMode::AI_CNN_Natural ||
                                   settings.aaMode == AntiAliasMode::AI_CNN_Crisp ||
                                   settings.aaMode == AntiAliasMode::AI_CNN_Plus_SMAA);
        if (usesNeuralStrength) {
            rowSlider(W_AI_STRENGTH, L"AI Restoration Strength", settings.aiStrength, 0.0f, 1.0f, L"%");
        }

        // Option 3: DirectML ONNX Model Selector (shown when DirectML AA or 2x SR is selected)
        if (settings.aaMode == AntiAliasMode::DirectML_ONNX ||
            settings.upscaler == UpscalerMode::DirectML_2x) {
            std::wstring modelLabel = L"(No .onnx in models/)";
            if (!dmlModels.empty()) {
                int idx = std::clamp(settings.onnxModelIndex, 0, static_cast<int>(dmlModels.size()) - 1);
                modelLabel = dmlModels[idx].displayName;
                if (modelLabel.size() > 22) modelLabel = modelLabel.substr(0, 21) + L"…";
            }
            rowButton(W_ONNX_MODEL, L"DirectML ONNX Model", modelLabel, stats.directMLActive);
            if (!stats.dmlStatus.empty()) {
                drawText(stats.dmlStatus, D2D1::RectF(x0 + 6 * S, y - 4 * S, x1 - 6 * S, y + 14 * S),
                         fmtSmall_.Get(), stats.directMLActive ? colGreen : colMuted);
                y += 17.0f * S;
            }
        }

        // Option 1: Temporal Optical-Flow AA (FSR/TAA-Style)
        rowButton(W_TAA_TOGGLE, L"Temporal AA (T)",
                  settings.temporalAAEnabled ? L"ON  (FSR-Style TAA)" : L"OFF",
                  settings.temporalAAEnabled);
        if (settings.temporalAAEnabled) {
            rowSlider(W_TAA_STRENGTH, L"Temporal Stability", settings.taaStrength, 0.0f, 1.0f, L"%");
        }

        // Option 4: Luma-Guided Chroma + Debanding
        rowButton(W_GUIDED_CHROMA, L"Luma-Guided Chroma",
                  settings.guidedChroma ? L"ON  (Crisp UV Edges)" : L"OFF (Bilinear)",
                  settings.guidedChroma);
        rowSlider(W_DEBAND_STRENGTH, L"Debanding + Dither", settings.debandStrength, 0.0f, 1.0f, L"%");

        rowButton(W_UPSCALER, L"Upscaler", ToString(settings.upscaler),
                  settings.upscaler == UpscalerMode::ArtCNN_2x || settings.upscaler == UpscalerMode::DirectML_2x);
        rowSlider(W_RCAS_SHARP, L"AMD RCAS Sharpness", settings.rcasSharpness, 0.0f, 1.0f, L"%");
        rowButton(W_SCALE_LAYOUT, L"Display Scale", ToString(settings.scaleLayout));

        y += 4.0f * S;
        // Section 2: 2x Frame Generation
        sectionHeader(L"FRAME GENERATION (OPTICAL FLOW 2x)");
        rowButton(W_FG_TOGGLE, L"2x Frame Gen (G)",
                  settings.frameGenEnabled ? L"ON  (2x Smooth)" : L"OFF (Zero Delay)",
                  settings.frameGenEnabled);
        if (settings.frameGenEnabled) {
            rowSlider(W_FG_SMOOTH, L"Flow Smoothing", settings.fgFlowSmoothness, 0.0f, 1.0f, L"%");
            rowButton(W_FG_HUD_PROT, L"Static HUD Protect", settings.fgHudProtect ? L"ON (Sharp UI)" : L"OFF", settings.fgHudProtect);
        }

        y += 4.0f * S;
        // Section 3: Auto Signal & Standby
        sectionHeader(L"AUTO SIGNAL & STANDBY");
        rowButton(W_AUTO_DETECT, L"Picture Signal Detect",
                  settings.autoDetectSignal ? L"ON (Smart)" : L"OFF (Always On)",
                  settings.autoDetectSignal);
        if (settings.autoDetectSignal) {
            rowTwoToggles(W_AUTO_FS, settings.autoFullscreenOnSignal ? L"Auto Fullscreen: ON" : L"Auto Fullscreen: OFF",
                          settings.autoFullscreenOnSignal, colAccent,
                          W_AUTO_STANDBY, settings.autoStandbyOnSignalLoss ? L"Auto Standby: ON" : L"Auto Standby: OFF",
                          settings.autoStandbyOnSignalLoss, colGreen);
            if (settings.autoStandbyOnSignalLoss) {
                rowSlider(W_LOSS_DELAY, L"No-Signal Standby Delay", settings.signalLossDelaySec, 2.0f, 30.0f, L"s", true);
            }
        }
        rowTwoToggles(W_START_TRAY, settings.startInTray ? L"Start in Tray: ON" : L"Start in Tray: OFF",
                      settings.startInTray, colAccent,
                      W_START_WIN, startWithWindows ? L"Start w/ Win: ON" : L"Start w/ Win: OFF",
                      startWithWindows, colGreen);

        y += 4.0f * S;
        // Section 4: Capture Card (GC553G2)
        sectionHeader(L"CAPTURE CARD (AVERMEDIA GC553G2)");
        // Quick 1-click Switch 2 resolution presets
        {
            float rh = 28.0f * S;
            float gap = 5.0f * S;
            float bw = (x1 - x0 - gap * 3.0f) * 0.25f;
            struct PB { int id; const wchar_t* txt; int idx; };
            PB pbs[4] = {
                { W_PRESET_4K60,     L"4K 60",    presetIdx4k60_ },
                { W_PRESET_1440P60,  L"1440p 60", presetIdx1440p60_ },
                { W_PRESET_1440P120, L"1440p 120",presetIdx1440p120_ },
                { W_PRESET_1080P60,  L"1080p 60", presetIdx1080p60_ },
            };
            for (int i = 0; i < 4; ++i) {
                float bx = x0 + i * (bw + gap);
                D2D1_RECT_F r = D2D1::RectF(bx, y, bx + bw, y + rh);
                bool active = (pbs[i].idx >= 0 && pbs[i].idx == activeModeIdx);
                bool avail = (pbs[i].idx >= 0);
                if (avail) addClippedWidget({ pbs[i].id, WidgetKind::ActionButton, r });
                D2D1_COLOR_F bg = active ? colAccentBg : (hoveredWidgetId_ == pbs[i].id ? colCardHov : colCard);
                drawRoundedCard(r, 7 * S, bg, active ? colAccent : colBorder);
                drawText(pbs[i].txt, r, fmtSmall_.Get(), avail ? colText : colMuted, DWRITE_TEXT_ALIGNMENT_CENTER);
            }
            y += rh + 7.0f * S;
        }
        std::wstring devLabel = (activeDeviceIdx >= 0 && activeDeviceIdx < (int)devices.size())
                                ? devices[activeDeviceIdx].friendlyName : L"None";
        if (devLabel.size() > 24) devLabel = devLabel.substr(0, 23) + L"…";
        rowButton(W_DEVICE_CYCLE, L"Video Device", devLabel);

        std::wstring modeLabel = (activeModeIdx >= 0 && activeModeIdx < (int)modes.size())
                                 ? modes[activeModeIdx].label : L"Auto";
        if (modeLabel.size() > 26) modeLabel = modeLabel.substr(0, 25) + L"…";
        rowButton(W_MODE_CYCLE, L"Capture Mode", modeLabel);
        rowButton(W_COLOR_RANGE, L"HDMI Color Range", ToString(settings.colorRange));
        rowButton(W_HDR_TONEMAP, L"P010 HDR Tone-Map", settings.hdrTonemap ? L"ON (ACES)" : L"OFF", settings.hdrTonemap);

        y += 4.0f * S;
        // Section 5: Audio & Tools
        sectionHeader(L"AUDIO & TOOLS");
        rowButton(W_AUDIO_MUTE, L"Audio (M)",
                  settings.audioMuted ? L"MUTED" : (audioDeviceName.empty() ? L"No Audio Dev" : L"LIVE"),
                  !settings.audioMuted && !audioDeviceName.empty());
        rowSlider(W_AUDIO_VOL, L"Audio Volume", settings.audioVolume, 0.0f, 1.5f, L"%");
        rowTwoToggles(W_SPLIT_COMPARE, L"Compare (F4)", settings.splitCompare, colAccent,
                      W_PERF_HUD, L"Perf HUD (F3)", settings.showPerfHud, colGreen);

        float contentTotalH = (y + menuScrollY_) - contentStartY + 8.0f * S;
        menuMaxScrollY_ = std::max(0.0f, contentTotalH - viewH);
        menuScrollY_ = std::clamp(menuScrollY_, 0.0f, menuMaxScrollY_);

        // Subtle scrollbar indicator when content exceeds drawer height
        if (menuMaxScrollY_ > 1.0f) {
            float barX = panel.right - 6.0f * S;
            float thumbH = std::max(28.0f * S, viewH * (viewH / contentTotalH));
            float thumbY = clipRect.top + (menuScrollY_ / menuMaxScrollY_) * (viewH - thumbH);
            drawRoundedCard(D2D1::RectF(barX, thumbY, barX + 3.5f * S, thumbY + thumbH),
                            2.0f * S, RGBA(0.32f, 0.72f, 0.90f, 0.55f), RGBA(0, 0, 0, 0), 0.0f);
        }

        d2dCtx_->PopAxisAlignedClip();

        // Hotkey footer
        drawText(menuMaxScrollY_ > 1.0f
                     ? L"Scroll wheel for more  •  G: 2x FG  •  A: AI AA  •  F11: Fullscreen"
                     : L"Tab: Menu  •  G: 2x FG  •  A: AI AA  •  M: Mute  •  F11: Fullscreen",
                 D2D1::RectF(x0, panel.bottom - 26.0f * S, x1, panel.bottom - 6.0f * S),
                 fmtSmall_.Get(), colMuted, DWRITE_TEXT_ALIGNMENT_CENTER);
    }

    // Fatal capture-error modal (drawn last = on top).
    if (hasFatalError()) {
        const D2D1_COLOR_F colRed = RGBA(0.85f, 0.30f, 0.28f, 1.0f);
        const D2D1_COLOR_F colRedBg = RGBA(0.30f, 0.10f, 0.10f, 0.96f);
        float cw = std::min(W - 60.0f * S, 600.0f * S);
        float ch = 210.0f * S;
        D2D1_RECT_F card = D2D1::RectF((W - cw) * 0.5f, (H - ch) * 0.5f, (W + cw) * 0.5f, (H + ch) * 0.5f);
        drawRoundedCard(card, 14.0f * S, colRedBg, colRed, 1.6f);

        float y = card.top + 20.0f * S;
        drawText(L"Capture device error",
                 D2D1::RectF(card.left + 24 * S, y, card.right - 24 * S, y + 32 * S),
                 fmtTitle_.Get(), colRed, DWRITE_TEXT_ALIGNMENT_CENTER);
        y += 40.0f * S;
        drawText(fatalError_,
                 D2D1::RectF(card.left + 24 * S, y, card.right - 24 * S, y + 56 * S),
                 fmtBody_.Get(), colText, DWRITE_TEXT_ALIGNMENT_CENTER);
        y += 64.0f * S;

        float gap = 12.0f * S;
        float bw = (cw - 48 * S - gap) * 0.5f;
        D2D1_RECT_F rRetry = D2D1::RectF(card.left + 24 * S, y, card.left + 24 * S + bw, y + 40 * S);
        D2D1_RECT_F rDis = D2D1::RectF(rRetry.right + gap, y, card.right - 24 * S, y + 40 * S);
        widgets_.push_back({ W_FATAL_RETRY, WidgetKind::ActionButton, rRetry });
        widgets_.push_back({ W_FATAL_DISMISS, WidgetKind::ActionButton, rDis });
        drawRoundedCard(rRetry, 9.0f * S,
                        hoveredWidgetId_ == W_FATAL_RETRY ? colCardHov : colAccentBg, colAccent, 1.2f);
        drawText(L"Retry", rRetry, fmtSection_.Get(), colText, DWRITE_TEXT_ALIGNMENT_CENTER);
        drawRoundedCard(rDis, 9.0f * S,
                        hoveredWidgetId_ == W_FATAL_DISMISS ? colCardHov : colGlass, colBorder);
        drawText(L"Dismiss", rDis, fmtSmall_.Get(), colText, DWRITE_TEXT_ALIGNMENT_CENTER);
    }

    HRESULT hr = d2dCtx_->EndDraw();
    if (hr == D2DERR_RECREATE_TARGET) {
        releaseSwapchainTargets();
    }
}
