#pragma once

#include <windows.h>
#include <d3d11.h>
#include <d2d1_1.h>
#include <dwrite.h>
#include <wrl/client.h>

#include <string>
#include <vector>

#include "settings.h"
#include "capture_video.h"
#include "dx11_renderer.h"

struct UiAction {
    bool settingsChanged = false;
    bool videoDeviceChanged = false;
    bool videoModeChanged = false;
    bool toggleFullscreen = false;
    bool hideToTray = false;
    bool toggleStartWithWindows = false;
    bool refreshDevices = false;
    int newDeviceIndex = -1;
    int newModeIndex = -1;
};

class OverlayUI {
public:
    OverlayUI();
    ~OverlayUI();

    bool initialize(ID3D11Device* d3dDevice);
    void shutdown();
    void releaseSwapchainTargets();

    bool isMenuOpen() const { return menuOpen_; }
    void setMenuOpen(bool open) { menuOpen_ = open; }
    void toggleMenu() { menuOpen_ = !menuOpen_; }

    // Mouse interaction (returns true if UI consumed the event)
    bool onMouseMove(float x, float y, bool leftDown, AppSettings& settings, UiAction& outAction);
    bool onMouseDown(float x, float y, AppSettings& settings, UiAction& outAction);
    void onMouseUp();
    bool onMouseWheel(float delta);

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

private:
    enum class WidgetKind {
        ToggleButton,
        CycleButton,
        ActionButton,
        Slider
    };

    struct Widget {
        int id = 0;
        WidgetKind kind = WidgetKind::ActionButton;
        D2D1_RECT_F rect{};
        float sliderVal = 0.0f;
        float sliderMin = 0.0f;
        float sliderMax = 1.0f;
    };

    bool ensureRenderTarget(ID3D11Texture2D* backbuffer);
    void drawRoundedCard(D2D1_RECT_F r, float radius, D2D1_COLOR_F fill, D2D1_COLOR_F border, float borderW = 1.0f);
    void drawText(const std::wstring& s, D2D1_RECT_F r, IDWriteTextFormat* fmt, D2D1_COLOR_F col,
                  DWRITE_TEXT_ALIGNMENT align = DWRITE_TEXT_ALIGNMENT_LEADING);
    void applySliderValue(int id, float v, AppSettings& settings, UiAction& outAction);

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
};
