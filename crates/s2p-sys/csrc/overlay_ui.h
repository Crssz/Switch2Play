#pragma once

#ifdef _WIN32
#include <windows.h>
#include <d3d11.h>
#include <d2d1_1.h>
#include <dwrite.h>
#include <wrl/client.h>
#else
struct _cairo;
struct _cairo_surface;
struct _PangoFontDescription;
#endif

#include <cstdint>
#include <string>
#include <vector>

#include "settings.h"
#include "capture_video.h"
#include "directml_ai.h"
#include "render_stats.h"

struct UiAction {
    bool settingsChanged = false;
    bool videoDeviceChanged = false;
    bool videoModeChanged = false;
    bool toggleFullscreen = false;
    bool hideToTray = false;
    bool toggleStartWithWindows = false;
    bool refreshDevices = false;
    bool resetUsb = false;
    bool retryCapture = false;
    bool dismissFatal = false;
    int newDeviceIndex = -1;
    int newModeIndex = -1;
};

class OverlayUI {
public:
    OverlayUI();
    ~OverlayUI();

#ifdef _WIN32
    bool initialize(ID3D11Device* d3dDevice);
    void releaseSwapchainTargets();
#else
    bool initialize();
#endif
    void shutdown();

    bool isMenuOpen() const { return menuOpen_; }
    void setMenuOpen(bool open) { menuOpen_ = open; }
    void toggleMenu() { menuOpen_ = !menuOpen_; }

    // Fatal capture-device error modal (e.g. USB capture link dead). While
    // set, renderers draw a blocking popup with Retry/Dismiss instead of
    // leaving the user staring at a frozen window.
    void setFatalError(const std::wstring& msg) { fatalError_ = msg; }
    void clearFatalError() { fatalError_.clear(); }
    bool hasFatalError() const { return !fatalError_.empty(); }

    // Mouse interaction (returns true if UI consumed the event)
    bool onMouseMove(float x, float y, bool leftDown, AppSettings& settings, UiAction& outAction);
    bool onMouseDown(float x, float y, AppSettings& settings, UiAction& outAction);
    void onMouseUp();
    bool onMouseWheel(float delta);

#ifdef _WIN32
    void render(ID3D11Texture2D* backbuffer,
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
                bool showQuickHint);
#else
    // Renders overlay into internal premultiplied BGRA8 buffer. Returns nullptr if nothing is visible.
    const uint8_t* renderToBuffer(uint32_t winW, uint32_t winH, float dpiScale,
                                  const AppSettings& settings,
                                  const RenderStats& stats,
                                  const std::vector<CaptureDeviceInfo>& devices,
                                  int activeDeviceIdx,
                                  const std::vector<CaptureModeInfo>& modes,
                                  int activeModeIdx,
                                  const std::vector<OnnxModelInfo>& dmlModels,
                                  const std::wstring& audioDeviceName,
                                  const std::wstring& statusMessage,
                                  bool startWithOs,
                                  bool showQuickHint);
#endif

private:
    enum class WidgetKind {
        ToggleButton,
        CycleButton,
        ActionButton,
        Slider
    };

#ifdef _WIN32
    using RectF = D2D1_RECT_F;
#else
    struct RectF {
        float left = 0.0f;
        float top = 0.0f;
        float right = 0.0f;
        float bottom = 0.0f;
    };
#endif

    struct ColorF {
        float r = 0.0f, g = 0.0f, b = 0.0f, a = 1.0f;
    };

    struct Widget {
        int id = 0;
        WidgetKind kind = WidgetKind::ActionButton;
        RectF rect{};
        float sliderVal = 0.0f;
        float sliderMin = 0.0f;
        float sliderMax = 1.0f;
    };

    void applySliderValue(int id, float v, AppSettings& settings, UiAction& outAction);

#ifdef _WIN32
    bool ensureRenderTarget(ID3D11Texture2D* backbuffer);
    void drawRoundedCard(D2D1_RECT_F r, float radius, D2D1_COLOR_F fill, D2D1_COLOR_F border, float borderW = 1.0f);
    void drawText(const std::wstring& s, D2D1_RECT_F r, IDWriteTextFormat* fmt, D2D1_COLOR_F col,
                  DWRITE_TEXT_ALIGNMENT align = DWRITE_TEXT_ALIGNMENT_LEADING);

    Microsoft::WRL::ComPtr<ID2D1Factory1> d2dFactory_;
    Microsoft::WRL::ComPtr<ID2D1Device> d2dDevice_;
    Microsoft::WRL::ComPtr<ID2D1DeviceContext> d2dCtx_;
    Microsoft::WRL::ComPtr<ID2D1Bitmap1> targetBitmap_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> lastBackbuffer_;

    Microsoft::WRL::ComPtr<IDWriteFactory> dwrite_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> fmtTitle_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> fmtSection_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> fmtBody_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> fmtSmall_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> fmtMono_;
    Microsoft::WRL::ComPtr<ID2D1SolidColorBrush> brush_;
#else
    enum class Align { Left, Center, Right };
    bool ensureSurface(uint32_t w, uint32_t h);
    void drawRoundedCard(RectF r, float radius, ColorF fill, ColorF border, float borderW = 1.0f);
    void drawText(const std::wstring& s, RectF r, _PangoFontDescription* font, ColorF col, Align align = Align::Left);

    _cairo_surface* surface_ = nullptr;
    _cairo* cr_ = nullptr;
    uint32_t surfW_ = 0;
    uint32_t surfH_ = 0;
    _PangoFontDescription* fontTitle_ = nullptr;
    _PangoFontDescription* fontSection_ = nullptr;
    _PangoFontDescription* fontBody_ = nullptr;
    _PangoFontDescription* fontSmall_ = nullptr;
    _PangoFontDescription* fontMono_ = nullptr;
    float fontScale_ = 0.0f;
#endif

    bool menuOpen_ = false;
    float dpiScale_ = 1.0f;
    float mouseX_ = -1000.0f;
    float mouseY_ = -1000.0f;
    int hoveredWidgetId_ = -1;
    int activeSliderId_ = -1;
    bool draggingSplit_ = false;
    uint32_t lastWinW_ = 1280;
    uint32_t lastWinH_ = 720;

    std::vector<Widget> widgets_;
    int cachedDeviceCount_ = 0;
    int cachedActiveDevice_ = 0;
    int cachedModeCount_ = 0;
    int cachedActiveMode_ = 0;
    int cachedDmlModelCount_ = 0;
    int presetIdx4k60_ = -1;
    int presetIdx1440p60_ = -1;
    int presetIdx1440p120_ = -1;
    int presetIdx1080p60_ = -1;
    float menuScrollY_ = 0.0f;
    float menuMaxScrollY_ = 0.0f;
    std::wstring fatalError_;
};
