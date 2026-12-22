#include <windows.h>
#include <windowsx.h>
#include <dwmapi.h>
#include <mfapi.h>
#include <timeapi.h>
#include <shlwapi.h>
#include <shellapi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <string>
#include <vector>

#include "settings.h"
#include "capture_video.h"
#include "capture_audio.h"
#include "log.h"
#include "version.h"
#include "dx11_renderer.h"
#include "overlay_ui.h"

namespace {

constexpr UINT WM_APP_TRAY = WM_APP + 1;
constexpr UINT WM_APP_ACTIVATE_INSTANCE = WM_APP + 2;
constexpr UINT kTrayIconId = 1;

enum TrayMenuIds : UINT {
    IDM_TRAY_SHOW_HIDE = 1001,
    IDM_TRAY_FULLSCREEN = 1002,
    IDM_TRAY_AUTO_DETECT = 1003,
    IDM_TRAY_AUTO_FS = 1004,
    IDM_TRAY_AUTO_STANDBY = 1005,
    IDM_TRAY_START_WINDOWS = 1006,
    IDM_TRAY_REFRESH = 1007,
    IDM_TRAY_EXIT = 1008,
};

static std::wstring GetExePath() {
    wchar_t path[MAX_PATH]{};
    GetModuleFileNameW(nullptr, path, MAX_PATH);
    return path;
}

static std::wstring GetExeDirectory() {
    wchar_t path[MAX_PATH]{};
    GetModuleFileNameW(nullptr, path, MAX_PATH);
    PathRemoveFileSpecW(path);
    return path;
}

static std::wstring ToLowerW(std::wstring s) {
    for (auto& c : s) c = static_cast<wchar_t>(towlower(c));
    return s;
}

static bool HasCommandLineFlag(const wchar_t* flag) {
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) return false;
    std::wstring target = ToLowerW(flag);
    bool found = false;
    for (int i = 1; i < argc; ++i) {
        if (ToLowerW(argv[i]) == target) {
            found = true;
            break;
        }
    }
    LocalFree(argv);
    return found;
}

static bool IsStartWithWindowsEnabled() {
    HKEY key = nullptr;
    if (RegOpenKeyExW(HKEY_CURRENT_USER,
                      L"Software\\Microsoft\\Windows\\CurrentVersion\\Run",
                      0, KEY_READ, &key) != ERROR_SUCCESS) {
        return false;
    }
    DWORD type = 0;
    DWORD size = 0;
    LONG r = RegQueryValueExW(key, L"Switch2Play", nullptr, &type, nullptr, &size);
    RegCloseKey(key);
    return (r == ERROR_SUCCESS && type == REG_SZ && size > sizeof(wchar_t));
}

static bool SetStartWithWindows(bool enable) {
    HKEY key = nullptr;
    if (RegOpenKeyExW(HKEY_CURRENT_USER,
                      L"Software\\Microsoft\\Windows\\CurrentVersion\\Run",
                      0, KEY_SET_VALUE, &key) != ERROR_SUCCESS) {
        return false;
    }
    LONG r = ERROR_SUCCESS;
    if (enable) {
        std::wstring cmd = L"\"" + GetExePath() + L"\" --tray";
        r = RegSetValueExW(key, L"Switch2Play", 0, REG_SZ,
                           reinterpret_cast<const BYTE*>(cmd.c_str()),
                           static_cast<DWORD>((cmd.size() + 1) * sizeof(wchar_t)));
    } else {
        r = RegDeleteValueW(key, L"Switch2Play");
        if (r == ERROR_FILE_NOT_FOUND) r = ERROR_SUCCESS;
    }
    RegCloseKey(key);
    return r == ERROR_SUCCESS;
}

// Generate a crisp 32x32 ARGB Switch2Play icon in memory (dark OLED card + cyan/coral rails + play triangle)
static HICON CreateAppIcon() {
    constexpr int S = 32;
    BITMAPV5HEADER bi{};
    bi.bV5Size = sizeof(bi);
    bi.bV5Width = S;
    bi.bV5Height = -S; // top-down
    bi.bV5Planes = 1;
    bi.bV5BitCount = 32;
    bi.bV5Compression = BI_BITFIELDS;
    bi.bV5RedMask   = 0x00FF0000;
    bi.bV5GreenMask = 0x0000FF00;
    bi.bV5BlueMask  = 0x000000FF;
    bi.bV5AlphaMask = 0xFF000000;

    void* bits = nullptr;
    HDC hdc = GetDC(nullptr);
    HBITMAP hColor = CreateDIBSection(hdc, reinterpret_cast<BITMAPINFO*>(&bi), DIB_RGB_COLORS, &bits, nullptr, 0);
    ReleaseDC(nullptr, hdc);
    if (!hColor || !bits) return LoadIconW(nullptr, IDI_APPLICATION);

    auto* px = static_cast<uint32_t*>(bits);
    auto pack = [](int r, int g, int b, int a) -> uint32_t {
        return (static_cast<uint32_t>(a) << 24) |
               (static_cast<uint32_t>(r) << 16) |
               (static_cast<uint32_t>(g) << 8)  |
               static_cast<uint32_t>(b);
    };

    for (int y = 0; y < S; ++y) {
        for (int x = 0; x < S; ++x) {
            // Rounded square SDF
            float fx = (x + 0.5f) - 16.0f;
            float fy = (y + 0.5f) - 16.0f;
            float bx = std::max(std::abs(fx) - 10.0f, 0.0f);
            float by = std::max(std::abs(fy) - 10.0f, 0.0f);
            float d = std::sqrt(bx * bx + by * by) - 5.0f;

            if (d > 0.6f) {
                px[y * S + x] = 0;
                continue;
            }

            // Base OLED dark glass
            int r = 16, g = 22, b = 34, a = 255;

            // Left cyan rail (Switch blue) & right coral rail (Switch red)
            if (x >= 2 && x <= 6 && y >= 5 && y <= 26 && d <= -0.5f) {
                r = 25; g = 198; b = 242;
            } else if (x >= 25 && x <= 29 && y >= 5 && y <= 26 && d <= -0.5f) {
                r = 242; g = 74; b = 96;
            } else if (d > -1.3f) {
                // Crisp outer border
                r = 56; g = 152; b = 196;
            }

            // White centered play triangle
            float pxTri = (x + 0.5f) - 12.2f;
            float pyTri = std::abs((y + 0.5f) - 16.0f);
            if (pxTri >= 0.0f && pxTri <= 9.6f && pyTri <= (9.6f - pxTri) * 0.62f) {
                r = 244; g = 248; b = 255;
            }

            if (d > -0.4f) {
                float cov = std::clamp(0.6f - d, 0.0f, 1.0f);
                a = static_cast<int>(cov * 255.0f);
            }
            px[y * S + x] = pack(r, g, b, a);
        }
    }

    HBITMAP hMask = CreateBitmap(S, S, 1, 1, nullptr);
    ICONINFO ii{};
    ii.fIcon = TRUE;
    ii.hbmMask = hMask;
    ii.hbmColor = hColor;
    HICON hIcon = CreateIconIndirect(&ii);
    DeleteObject(hMask);
    DeleteObject(hColor);
    return hIcon ? hIcon : LoadIconW(nullptr, IDI_APPLICATION);
}

class Switch2PlayApp {
public:
    bool init(HINSTANCE hInst) {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        timeBeginPeriod(1);
        CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
        MFStartup(MF_VERSION);

        exeDir_ = GetExeDirectory();
        settingsPath_ = exeDir_ + L"\\settings.ini";
        settings_.load(settingsPath_);
        startWithWindows_ = IsStartWithWindowsEnabled();
        wmTaskbarCreated_ = RegisterWindowMessageW(L"TaskbarCreated");

        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        qpcFreq_ = f.QuadPart > 0 ? f.QuadPart : 10000000;
        lastMouseMoveQpc_ = qpcNow();

        appIcon_ = CreateAppIcon();

        // Register window class
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.style = CS_HREDRAW | CS_VREDRAW | CS_DBLCLKS;
        wc.lpfnWndProc = WndProcStatic;
        wc.hInstance = hInst;
        wc.hIcon = appIcon_;
        wc.hIconSm = appIcon_;
        wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        wc.hbrBackground = CreateSolidBrush(RGB(10, 12, 16));
        wc.lpszClassName = L"Switch2PlayWndClass";
        RegisterClassExW(&wc);

        // Create clean 16:9 window centered on primary monitor
        int initW = 1600, initH = 900;
        int sx = (GetSystemMetrics(SM_CXSCREEN) - initW) / 2;
        int sy = (GetSystemMetrics(SM_CYSCREEN) - initH) / 2;

        hwnd_ = CreateWindowExW(
            0, wc.lpszClassName,
            L"Switch2Play — AI Native AA + 2x Frame Gen",
            WS_OVERLAPPEDWINDOW,
            std::max(sx, 40), std::max(sy, 40), initW, initH,
            nullptr, nullptr, hInst, this);
        if (!hwnd_) return false;

        savedStyle_ = GetWindowLongW(hwnd_, GWL_STYLE) | WS_VISIBLE;
        savedExStyle_ = GetWindowLongW(hwnd_, GWL_EXSTYLE);
        GetWindowRect(hwnd_, &savedRect_);

        // Enable Windows 11 dark titlebar
        BOOL darkMode = TRUE;
        DwmSetWindowAttribute(hwnd_, 20 /*DWMWA_USE_IMMERSIVE_DARK_MODE*/, &darkMode, sizeof(darkMode));

        RECT rc{};
        GetClientRect(hwnd_, &rc);
        uint32_t cw = std::max<uint32_t>(rc.right - rc.left, 64);
        uint32_t ch = std::max<uint32_t>(rc.bottom - rc.top, 64);

        if (!renderer_.initialize(hwnd_, cw, ch, exeDir_ + L"\\shaders", exeDir_ + L"\\models")) {
            LOGE("D3D11 init failed: %ls", renderer_.lastError().c_str());
            MessageBoxW(hwnd_, renderer_.lastError().c_str(), L"Switch2Play — GPU Init Error", MB_ICONERROR);
            return false;
        }
        if (!ui_.initialize(renderer_.device())) {
            LOGE("Direct2D UI overlay init failed");
            MessageBoxW(hwnd_, L"Failed to initialize Direct2D UI overlay", L"Switch2Play", MB_ICONERROR);
            return false;
        }

        addTrayIcon();

        bool forceShow = HasCommandLineFlag(L"--show");
        bool launchToTray = !forceShow && (HasCommandLineFlag(L"--tray") ||
                                           HasCommandLineFlag(L"--standby") ||
                                           settings_.startInTray);
        if (launchToTray) {
            inTray_ = true;
            ShowWindow(hwnd_, SW_HIDE);
        } else {
            inTray_ = false;
            ShowWindow(hwnd_, SW_SHOW);
            UpdateWindow(hwnd_);
            if (settings_.startFullscreen) {
                setFullscreen(true);
            }
        }

        discoverAndStartCapture();
        if (!settings_.autoDetectSignal && !inTray_) {
            startAudio();
        }
        updateTrayTooltip();
        return true;
    }

    int run() {
        MSG msg{};
        uint64_t lastSeq = 0;
        CapturedFrame frameBuf;

        // Precision 2x Frame Gen Pacer state:
        // When frame F_n arrives at T_arrive:
        //   - Immediately present interpolated midpoint frame F_{n-0.5} (if FG on & >=2 frames)
        //   - Schedule real frame F_n at T_arrive + (captureInterval * 0.5)
        bool realFramePending = false;
        int64_t realFrameDueQpc = 0;
        int64_t lastIdleDrawQpc = 0;

        while (running_) {
            while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                if (msg.message == WM_QUIT) {
                    running_ = false;
                    break;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            if (!running_) break;

            int64_t now = qpcNow();
            updateSignalState(now);

            // Hidden in system tray standby: zero GPU work, ultra-low CPU polling
            if (inTray_) {
                realFramePending = false;
                Sleep(30);
                continue;
            }

            if (pendingResizeW_ > 0 && pendingResizeH_ > 0) {
                ui_.releaseSwapchainTargets();
                renderer_.resize(pendingResizeW_, pendingResizeH_);
                pendingResizeW_ = pendingResizeH_ = 0;
            }

            bool gotNewFrame = false;
            const bool allowIngest = !settings_.autoDetectSignal || signalActive_;
            if (allowIngest) {
                gotNewFrame = video_.acquireLatestFrame(lastSeq, frameBuf);
                renderer_.setCaptureFps(video_.measuredFps());
            } else {
                // Keep sequence caught up so we don't ingest stale blank frames on wake
                lastSeq = video_.latestSequence();
                renderer_.setCaptureFps(0.0);
                realFramePending = false;
            }

            // Auto-hide mouse cursor after 3 seconds in fullscreen/playing
            double sinceMouse = static_cast<double>(now - lastMouseMoveQpc_) / static_cast<double>(qpcFreq_);
            bool showHint = (sinceMouse < 3.0) || ui_.isMenuOpen();
            updateCursorVisibility(showHint || !fullscreen_);

            if (gotNewFrame) {
                lastSeq = frameBuf.sequence;
                renderer_.ingestCapturedFrame(frameBuf, settings_);

                if (settings_.frameGenEnabled && renderer_.hasTwoFrames()) {
                    // Step A: Present generated midpoint frame immediately
                    drawAndPresent(true, showHint);

                    // Step B: Schedule the real captured frame exactly half a capture interval later
                    double halfInterval = std::clamp(video_.smoothedIntervalSec() * 0.5, 0.003, 0.025);
                    realFrameDueQpc = qpcNow() + static_cast<int64_t>(halfInterval * static_cast<double>(qpcFreq_));
                    realFramePending = true;
                } else {
                    // Zero-delay native mode: present real frame immediately
                    realFramePending = false;
                    drawAndPresent(false, showHint);
                }
                lastIdleDrawQpc = now;
            } else if (realFramePending && now >= realFrameDueQpc) {
                // Present the real frame right on the exact halfway mark -> rock-solid 2x cadence!
                realFramePending = false;
                drawAndPresent(false, showHint);
                lastIdleDrawQpc = now;
            } else {
                // Keep UI responsive when no signal or menu open
                double sinceIdle = static_cast<double>(now - lastIdleDrawQpc) / static_cast<double>(qpcFreq_);
                double idleInterval = ui_.isMenuOpen() ? (1.0 / 60.0) : (1.0 / 24.0);
                if (sinceIdle >= idleInterval && (!renderer_.stats().hasSignal || ui_.isMenuOpen())) {
                    drawAndPresent(false, showHint);
                    lastIdleDrawQpc = now;
                } else if (realFramePending) {
                    // High-precision wait until realFrameDueQpc without burning CPU
                    double remMs = static_cast<double>(realFrameDueQpc - now) * 1000.0 / static_cast<double>(qpcFreq_);
                    if (remMs > 1.5) Sleep(1);
                    else SwitchToThread();
                } else {
                    Sleep(renderer_.stats().hasSignal ? 1 : 10);
                }
            }
        }

        shutdown();
        return static_cast<int>(msg.wParam);
    }

private:
    int64_t qpcNow() const {
        LARGE_INTEGER t{};
        QueryPerformanceCounter(&t);
        return t.QuadPart;
    }

    double qpcElapsedSec(int64_t startQpc, int64_t nowQpc) const {
        if (startQpc == 0 || nowQpc <= startQpc) return 0.0;
        return static_cast<double>(nowQpc - startQpc) / static_cast<double>(qpcFreq_);
    }

    float getDpiScale() const {
        UINT dpi = hwnd_ ? GetDpiForWindow(hwnd_) : 96;
        return static_cast<float>(dpi) / 96.0f;
    }

    void updateCursorVisibility(bool visible) {
        if (visible == cursorVisible_) return;
        cursorVisible_ = visible;
        ShowCursor(visible ? TRUE : FALSE);
    }

    void addTrayIcon() {
        if (!hwnd_) return;
        NOTIFYICONDATAW nid{};
        nid.cbSize = sizeof(nid);
        nid.hWnd = hwnd_;
        nid.uID = kTrayIconId;
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        nid.uCallbackMessage = WM_APP_TRAY;
        nid.hIcon = appIcon_;
        wcscpy_s(nid.szTip, L"Switch2Play — Watching for HDMI signal");
        Shell_NotifyIconW(NIM_ADD, &nid);
        trayAdded_ = true;
    }

    void updateTrayTooltip() {
        if (!trayAdded_ || !hwnd_) return;
        NOTIFYICONDATAW nid{};
        nid.cbSize = sizeof(nid);
        nid.hWnd = hwnd_;
        nid.uID = kTrayIconId;
        nid.uFlags = NIF_TIP;
        if (devices_.empty()) {
            wcscpy_s(nid.szTip, L"Switch2Play — Waiting for capture card...");
        } else if (signalActive_) {
            wcscpy_s(nid.szTip, inTray_
                ? L"Switch2Play — Signal Active (Hidden in Tray)"
                : L"Switch2Play — Live HDMI Signal");
        } else {
            wcscpy_s(nid.szTip, L"Switch2Play — Standby (Watching for HDMI signal)");
        }
        Shell_NotifyIconW(NIM_MODIFY, &nid);
    }

    void removeTrayIcon() {
        if (!trayAdded_ || !hwnd_) return;
        NOTIFYICONDATAW nid{};
        nid.cbSize = sizeof(nid);
        nid.hWnd = hwnd_;
        nid.uID = kTrayIconId;
        Shell_NotifyIconW(NIM_DELETE, &nid);
        trayAdded_ = false;
    }

    void showTrayContextMenu() {
        HMENU menu = CreatePopupMenu();
        if (!menu) return;

        AppendMenuW(menu, MF_STRING, IDM_TRAY_SHOW_HIDE,
                    inTray_ ? L"Show Switch2Play" : L"Hide to Tray (Standby)");
        AppendMenuW(menu, MF_STRING | (fullscreen_ && !inTray_ ? MF_CHECKED : 0),
                    IDM_TRAY_FULLSCREEN, L"Fullscreen");
        AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(menu, MF_STRING | (settings_.autoDetectSignal ? MF_CHECKED : 0),
                    IDM_TRAY_AUTO_DETECT, L"Auto-Detect Picture Signal");
        AppendMenuW(menu, MF_STRING | (settings_.autoFullscreenOnSignal ? MF_CHECKED : 0) |
                    (settings_.autoDetectSignal ? 0 : MF_GRAYED),
                    IDM_TRAY_AUTO_FS, L"Auto-Open Fullscreen on Signal");
        AppendMenuW(menu, MF_STRING | (settings_.autoStandbyOnSignalLoss ? MF_CHECKED : 0) |
                    (settings_.autoDetectSignal ? 0 : MF_GRAYED),
                    IDM_TRAY_AUTO_STANDBY, L"Auto-Standby on Signal Loss");
        AppendMenuW(menu, MF_STRING | (startWithWindows_ ? MF_CHECKED : 0),
                    IDM_TRAY_START_WINDOWS, L"Start with Windows (Tray Standby)");
        AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(menu, MF_STRING, IDM_TRAY_REFRESH, L"Refresh Capture Device");
        AppendMenuW(menu, MF_STRING, IDM_TRAY_EXIT, L"Exit Switch2Play");

        POINT pt{};
        GetCursorPos(&pt);
        SetForegroundWindow(hwnd_);
        UINT cmd = TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY,
                                  pt.x, pt.y, 0, hwnd_, nullptr);
        PostMessageW(hwnd_, WM_NULL, 0, 0);
        DestroyMenu(menu);

        switch (cmd) {
            case IDM_TRAY_SHOW_HIDE:
                if (inTray_) showFromTray(false);
                else hideToTray();
                break;
            case IDM_TRAY_FULLSCREEN:
                if (inTray_) showFromTray(true);
                else setFullscreen(!fullscreen_);
                break;
            case IDM_TRAY_AUTO_DETECT:
                settings_.autoDetectSignal = !settings_.autoDetectSignal;
                settings_.save(settingsPath_);
                syncCaptureStandby();
                break;
            case IDM_TRAY_AUTO_FS:
                settings_.autoFullscreenOnSignal = !settings_.autoFullscreenOnSignal;
                settings_.save(settingsPath_);
                break;
            case IDM_TRAY_AUTO_STANDBY:
                settings_.autoStandbyOnSignalLoss = !settings_.autoStandbyOnSignalLoss;
                settings_.save(settingsPath_);
                break;
            case IDM_TRAY_START_WINDOWS:
                toggleStartWithWindows();
                break;
            case IDM_TRAY_REFRESH:
                discoverAndStartCapture();
                if (!inTray_ && (!settings_.autoDetectSignal || signalActive_)) {
                    startAudio();
                }
                break;
            case IDM_TRAY_EXIT:
                running_ = false;
                DestroyWindow(hwnd_);
                break;
            default:
                break;
        }
    }

    void toggleStartWithWindows() {
        bool target = !startWithWindows_;
        if (SetStartWithWindows(target)) {
            startWithWindows_ = target;
        }
    }

    void bringToForeground() {
        if (!hwnd_) return;
        HWND fg = GetForegroundWindow();
        DWORD curTid = GetCurrentThreadId();
        DWORD fgTid = fg ? GetWindowThreadProcessId(fg, nullptr) : 0;
        bool attached = (fgTid != 0 && fgTid != curTid && AttachThreadInput(fgTid, curTid, TRUE) != 0);

        // Brief TOPMOST nudge reliably lifts fullscreen window above desktop apps
        SetWindowPos(hwnd_, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW);
        SetWindowPos(hwnd_, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW);
        SetForegroundWindow(hwnd_);
        BringWindowToTop(hwnd_);
        SetFocus(hwnd_);

        if (attached) {
            AttachThreadInput(fgTid, curTid, FALSE);
        }
    }

    void showFromTray(bool enterFullscreen) {
        inTray_ = false;
        ShowWindow(hwnd_, IsIconic(hwnd_) ? SW_RESTORE : SW_SHOW);
        if (enterFullscreen) {
            setFullscreen(true);
        }
        bringToForeground();

        RECT rc{};
        GetClientRect(hwnd_, &rc);
        pendingResizeW_ = std::max<uint32_t>(rc.right - rc.left, 64);
        pendingResizeH_ = std::max<uint32_t>(rc.bottom - rc.top, 64);
        lastMouseMoveQpc_ = qpcNow();
        noSignalVisibleStartQpc_ = qpcNow();

        syncCaptureStandby();
        if (settings_.audioEnabled && (!settings_.autoDetectSignal || signalActive_) && !audio_.isRunning()) {
            startAudio();
        }
        updateTrayTooltip();
    }

    void hideToTray() {
        if (fullscreen_) {
            setFullscreen(false);
        }
        ui_.setMenuOpen(false);
        audio_.stop();
        inTray_ = true;
        ShowWindow(hwnd_, SW_HIDE);
        updateCursorVisibility(true);
        syncCaptureStandby();
        updateTrayTooltip();
    }

    void syncCaptureStandby() {
        bool shouldStandby = inTray_ || (settings_.autoDetectSignal && !signalActive_);
        video_.setStandbyMode(shouldStandby);
    }

    void noteCaptureSuccess() {
        captureFailCount_ = 0;
        if (captureFatal_) {
            captureFatal_ = false;
            ui_.clearFatalError();
        }
    }

    void noteCaptureFailure(const std::wstring& msg) {
        statusMsg_ = msg;
        ++captureFailCount_;
        LOGW("capture failure %d/3: %ls", captureFailCount_, msg.c_str());
        if (captureFailCount_ >= 3 && !captureFatal_) {
            captureFatal_ = true;
            LOGE("capture device failed repeatedly, showing error popup: %ls", msg.c_str());
            ui_.setFatalError(msg);
        }
    }

    void updateSignalState(int64_t now) {
        // Auto-reconnect if capture device was disconnected or stream stalled
        int64_t lastSample = video_.lastSampleQpc();
        bool streamDead = !video_.isRunning() ||
                          (lastSample != 0 && qpcElapsedSec(lastSample, now) > 3.5) ||
                          (lastSample == 0 && captureStartQpc_ != 0 && qpcElapsedSec(captureStartQpc_, now) > 4.0);
        double retrySec = captureFatal_ ? 30.0 : 3.5;
        if (streamDead && (lastReconnectAttemptQpc_ == 0 || qpcElapsedSec(lastReconnectAttemptQpc_, now) >= retrySec)) {
            lastReconnectAttemptQpc_ = now;
            LOGW("capture stream dead (running=%d), reconnecting", video_.isRunning() ? 1 : 0);
            discoverAndStartCapture();
        }

        const bool streamAlive = video_.isRunning() && lastSample != 0 && (qpcElapsedSec(lastSample, now) < 1.5);
        const bool rawHasPicture = settings_.autoDetectSignal
            ? (streamAlive && video_.latestFrameHasPicture())
            : streamAlive;

        constexpr double kWakeConfirmSec = 0.30;

        if (!signalActive_) {
            if (rawHasPicture) {
                if (pictureDetectStartQpc_ == 0) {
                    pictureDetectStartQpc_ = now;
                }
                double confirmSec = settings_.autoDetectSignal ? kWakeConfirmSec : 0.0;
                if (qpcElapsedSec(pictureDetectStartQpc_, now) >= confirmSec) {
                    // Rising edge: confirmed live HDMI picture signal!
                    signalActive_ = true;
                    LOGI("HDMI signal acquired");
                    pictureDetectStartQpc_ = 0;
                    noPictureStartQpc_ = 0;
                    video_.setStandbyMode(false);

                    if (settings_.autoDetectSignal && settings_.autoFullscreenOnSignal) {
                        showFromTray(true);
                    } else if (inTray_) {
                        showFromTray(false);
                    } else if (settings_.audioEnabled && !audio_.isRunning()) {
                        startAudio();
                    }
                    updateTrayTooltip();
                }
            } else {
                pictureDetectStartQpc_ = 0;
                syncCaptureStandby();

                // If visible while no signal is present, auto-hide back to tray once idle & menu closed
                if (!inTray_ && settings_.autoDetectSignal && settings_.autoStandbyOnSignalLoss) {
                    if (ui_.isMenuOpen()) {
                        noSignalVisibleStartQpc_ = now;
                    } else {
                        if (noSignalVisibleStartQpc_ == 0) {
                            noSignalVisibleStartQpc_ = now;
                        }
                        double idleHideSec = static_cast<double>(std::clamp(settings_.signalLossDelaySec, 2.0f, 30.0f));
                        if (qpcElapsedSec(noSignalVisibleStartQpc_, now) >= idleHideSec) {
                            noSignalVisibleStartQpc_ = 0;
                            hideToTray();
                        }
                    }
                }
            }
        } else {
            if (rawHasPicture) {
                noPictureStartQpc_ = 0;
            } else {
                if (noPictureStartQpc_ == 0) {
                    noPictureStartQpc_ = now;
                }
                double lossDelay = settings_.autoDetectSignal
                    ? static_cast<double>(std::clamp(settings_.signalLossDelaySec, 2.0f, 30.0f))
                    : 3.0;
                if (qpcElapsedSec(noPictureStartQpc_, now) >= lossDelay) {
                    // Falling edge: HDMI picture signal lost (Switch 2 asleep/off)
                    signalActive_ = false;
                    LOGI("HDMI signal lost after %.1fs", lossDelay);
                    noPictureStartQpc_ = 0;
                    pictureDetectStartQpc_ = 0;
                    renderer_.clearSignal();
                    audio_.stop();

                    if (settings_.autoDetectSignal && settings_.autoStandbyOnSignalLoss) {
                        hideToTray();
                    } else {
                        if (fullscreen_) setFullscreen(false);
                        syncCaptureStandby();
                        updateTrayTooltip();
                    }
                }
            }
        }
    }

    void drawAndPresent(bool useInterpolated, bool showQuickHint) {
        if (renderer_.frameLatencyWaitableObject()) {
            WaitForSingleObjectEx(renderer_.frameLatencyWaitableObject(), 50, TRUE);
        }
        RECT rc{};
        GetClientRect(hwnd_, &rc);
        uint32_t w = std::max<uint32_t>(rc.right - rc.left, 16);
        uint32_t h = std::max<uint32_t>(rc.bottom - rc.top, 16);

        if (renderer_.renderToBackbuffer(useInterpolated, settings_)) {
            ui_.render(renderer_.backbuffer(), w, h, getDpiScale(),
                       settings_, renderer_.stats(),
                       devices_, activeDevIdx_, modes_, activeModeIdx_,
                       renderer_.dmlModels(),
                       audio_.activeDeviceName(), statusMsg_,
                       startWithWindows_, showQuickHint);
            // Present with tearing/VRR when enabled for lowest latency (especially on 360Hz display)
            renderer_.present(settings_.allowTearing, false);
        }
    }

    void discoverAndStartCapture() {
        video_.stop();
        devices_ = VideoCapture::enumerateDevices();
        modes_.clear();
        activeDevIdx_ = -1;
        activeModeIdx_ = -1;
        captureStartQpc_ = qpcNow();

        if (devices_.empty()) {
            noteCaptureFailure(L"No video capture devices found. Check the capture card USB cable, then press Retry.");
            LOGW("no video capture devices found");
            updateTrayTooltip();
            return;
        }
        // Match preferred device (AVerMedia Live Gamer Ultra 2.1)
        std::wstring pref = ToLowerW(settings_.preferredVideoDevice);
        for (size_t i = 0; i < devices_.size(); ++i) {
            std::wstring low = ToLowerW(devices_[i].friendlyName);
            if ((!pref.empty() && low.find(pref) != std::wstring::npos) ||
                low.find(L"live gamer") != std::wstring::npos ||
                low.find(L"avermedia") != std::wstring::npos ||
                low.find(L"gc553") != std::wstring::npos) {
                activeDevIdx_ = static_cast<int>(i);
                break;
            }
        }
        if (activeDevIdx_ < 0) activeDevIdx_ = 0;
        LOGI("enumerated %zu capture device(s), selected #%d", devices_.size(), activeDevIdx_);

        startSelectedDevice(settings_.selectedModeIndex);
        updateTrayTooltip();
    }

    void startSelectedDevice(int requestedModeIdx) {
        video_.stop();
        modes_.clear();
        activeModeIdx_ = -1;
        captureStartQpc_ = qpcNow();
        if (activeDevIdx_ < 0 || activeDevIdx_ >= static_cast<int>(devices_.size())) return;

        modes_ = VideoCapture::enumerateModes(devices_[activeDevIdx_].symbolicLink);
        if (modes_.empty()) {
            noteCaptureFailure(L"Capture device opened, but reported no video modes. Check the USB cable, then press Retry.");
            LOGW("device '%ls' reported no video modes", devices_[activeDevIdx_].friendlyName.c_str());
            return;
        }

        if (requestedModeIdx >= 0 && requestedModeIdx < static_cast<int>(modes_.size())) {
            activeModeIdx_ = requestedModeIdx;
        } else {
            activeModeIdx_ = VideoCapture::chooseBestAutoMode(modes_);
        }

        settings_.preferredVideoDevice = devices_[activeDevIdx_].friendlyName;
        syncCaptureStandby();
        if (video_.start(devices_[activeDevIdx_].symbolicLink, modes_[activeModeIdx_])) {
            statusMsg_.clear();
            noteCaptureSuccess();
            LOGI("capture started: '%ls' mode #%d (%ux%u@%g)",
                 devices_[activeDevIdx_].friendlyName.c_str(), activeModeIdx_,
                 modes_[activeModeIdx_].width, modes_[activeModeIdx_].height,
                 modes_[activeModeIdx_].fps());
        } else {
            noteCaptureFailure(video_.lastError());
            LOGE("capture start failed: %ls", video_.lastError().c_str());
        }
    }

    void startAudio() {
        if (!settings_.audioEnabled) return;
        audio_.setMuted(settings_.audioMuted);
        audio_.setVolume(settings_.audioVolume);
        audio_.start(settings_.preferredAudioDevice);
    }

    void setFullscreen(bool enable) {
        if (fullscreen_ == enable) return;
        fullscreen_ = enable;
        if (fullscreen_) {
            if (!IsIconic(hwnd_)) {
                RECT rc{};
                GetWindowRect(hwnd_, &rc);
                if (rc.right - rc.left > 200 && rc.bottom - rc.top > 150) {
                    savedRect_ = rc;
                }
                LONG st = GetWindowLongW(hwnd_, GWL_STYLE);
                if (st & WS_CAPTION) {
                    savedStyle_ = st | WS_VISIBLE;
                    savedExStyle_ = GetWindowLongW(hwnd_, GWL_EXSTYLE);
                }
            }

            MONITORINFO mi{ sizeof(mi) };
            HMONITOR mon = MonitorFromWindow(hwnd_, MONITOR_DEFAULTTONEAREST);
            GetMonitorInfoW(mon, &mi);
            SetWindowLongW(hwnd_, GWL_STYLE, (savedStyle_ & ~(WS_CAPTION | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX)) | WS_VISIBLE);
            SetWindowLongW(hwnd_, GWL_EXSTYLE, savedExStyle_ & ~(WS_EX_DLGMODALFRAME | WS_EX_WINDOWEDGE | WS_EX_CLIENTEDGE | WS_EX_STATICEDGE));
            SetWindowPos(hwnd_, HWND_TOP,
                         mi.rcMonitor.left, mi.rcMonitor.top,
                         mi.rcMonitor.right - mi.rcMonitor.left,
                         mi.rcMonitor.bottom - mi.rcMonitor.top,
                         SWP_NOOWNERZORDER | SWP_FRAMECHANGED | SWP_SHOWWINDOW);
        } else {
            SetWindowLongW(hwnd_, GWL_STYLE, savedStyle_);
            SetWindowLongW(hwnd_, GWL_EXSTYLE, savedExStyle_);
            SetWindowPos(hwnd_, nullptr,
                         savedRect_.left, savedRect_.top,
                         savedRect_.right - savedRect_.left,
                         savedRect_.bottom - savedRect_.top,
                         SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
        }
        updateCursorVisibility(true);
    }

    void toggleFullscreen() {
        setFullscreen(!fullscreen_);
    }

    void handleUiAction(const UiAction& act) {
        if (act.settingsChanged) {
            audio_.setMuted(settings_.audioMuted);
            audio_.setVolume(settings_.audioVolume);
            settings_.save(settingsPath_);
            syncCaptureStandby();
        }
        if (act.toggleFullscreen) {
            toggleFullscreen();
        }
        if (act.hideToTray) {
            hideToTray();
        }
        if (act.toggleStartWithWindows) {
            toggleStartWithWindows();
        }
        if (act.refreshDevices) {
            captureFatal_ = false;
            captureFailCount_ = 0;
            ui_.clearFatalError();
            discoverAndStartCapture();
            if (!inTray_ && (!settings_.autoDetectSignal || signalActive_)) {
                startAudio();
            }
        }
        if (act.retryCapture) {
            LOGI("capture error popup: manual retry");
            captureFatal_ = false;
            captureFailCount_ = 0;
            ui_.clearFatalError();
            lastReconnectAttemptQpc_ = 0;
            discoverAndStartCapture();
            if (!inTray_ && (!settings_.autoDetectSignal || signalActive_)) {
                startAudio();
            }
        }
        if (act.dismissFatal) {
            ui_.clearFatalError();
        }
        if (act.videoDeviceChanged && act.newDeviceIndex >= 0 && act.newDeviceIndex < (int)devices_.size()) {
            activeDevIdx_ = act.newDeviceIndex;
            settings_.selectedModeIndex = -1;
            startSelectedDevice(-1);
            settings_.save(settingsPath_);
        }
        if (act.videoModeChanged && act.newModeIndex >= 0 && act.newModeIndex < (int)modes_.size()) {
            settings_.selectedModeIndex = act.newModeIndex;
            startSelectedDevice(act.newModeIndex);
            settings_.save(settingsPath_);
        }
    }

    void shutdown() {
        LOGI("shutdown");
        removeTrayIcon();
        if (appIcon_) {
            DestroyIcon(appIcon_);
            appIcon_ = nullptr;
        }
        updateCursorVisibility(true);
        settings_.save(settingsPath_);
        video_.stop();
        audio_.stop();
        ui_.shutdown();
        renderer_.shutdown();
        MFShutdown();
        CoUninitialize();
        timeEndPeriod(1);
    }

    static LRESULT CALLBACK WndProcStatic(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        Switch2PlayApp* self = reinterpret_cast<Switch2PlayApp*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        if (msg == WM_NCCREATE) {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
            self = static_cast<Switch2PlayApp*>(cs->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        }
        return self ? self->wndProc(hwnd, msg, wp, lp) : DefWindowProcW(hwnd, msg, wp, lp);
    }

    LRESULT wndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (wmTaskbarCreated_ != 0 && msg == wmTaskbarCreated_) {
            trayAdded_ = false;
            addTrayIcon();
            updateTrayTooltip();
            return 0;
        }

        switch (msg) {
            case WM_APP_TRAY:
                if (lp == WM_LBUTTONUP || lp == WM_LBUTTONDBLCLK) {
                    if (inTray_ || IsIconic(hwnd_)) {
                        showFromTray(false);
                    } else {
                        bringToForeground();
                    }
                } else if (lp == WM_RBUTTONUP || lp == WM_CONTEXTMENU) {
                    showTrayContextMenu();
                }
                return 0;

            case WM_APP_ACTIVATE_INSTANCE:
                if (inTray_ || IsIconic(hwnd_)) {
                    showFromTray(false);
                } else {
                    bringToForeground();
                }
                return 0;

            case WM_SIZE:
                if (wp == SIZE_MINIMIZED) {
                    if (settings_.autoDetectSignal && settings_.autoStandbyOnSignalLoss) {
                        hideToTray();
                    }
                } else {
                    pendingResizeW_ = LOWORD(lp);
                    pendingResizeH_ = HIWORD(lp);
                }
                return 0;

            case WM_MOUSEWHEEL: {
                lastMouseMoveQpc_ = qpcNow();
                noSignalVisibleStartQpc_ = lastMouseMoveQpc_;
                float delta = static_cast<float>(GET_WHEEL_DELTA_WPARAM(wp));
                if (ui_.onMouseWheel(delta)) {
                    return 0;
                }
                break;
            }

            case WM_MOUSEMOVE: {
                float x = static_cast<float>(GET_X_LPARAM(lp));
                float y = static_cast<float>(GET_Y_LPARAM(lp));
                if (std::abs(x - lastMouseX_) >= 3.0f || std::abs(y - lastMouseY_) >= 3.0f) {
                    lastMouseX_ = x;
                    lastMouseY_ = y;
                    lastMouseMoveQpc_ = qpcNow();
                    noSignalVisibleStartQpc_ = lastMouseMoveQpc_;
                }
                UiAction act;
                ui_.onMouseMove(x, y, (wp & MK_LBUTTON) != 0, settings_, act);
                handleUiAction(act);
                return 0;
            }

            case WM_LBUTTONDOWN: {
                lastMouseMoveQpc_ = qpcNow();
                noSignalVisibleStartQpc_ = lastMouseMoveQpc_;
                SetCapture(hwnd);
                UiAction act;
                float x = static_cast<float>(GET_X_LPARAM(lp));
                float y = static_cast<float>(GET_Y_LPARAM(lp));
                ui_.onMouseDown(x, y, settings_, act);
                handleUiAction(act);
                return 0;
            }

            case WM_LBUTTONUP:
                ReleaseCapture();
                ui_.onMouseUp();
                return 0;

            case WM_CAPTURECHANGED:
                ui_.onMouseUp();
                return 0;

            case WM_LBUTTONDBLCLK:
                if (!ui_.isMenuOpen()) {
                    toggleFullscreen();
                }
                return 0;

            case WM_KEYDOWN:
            case WM_SYSKEYDOWN: {
                noSignalVisibleStartQpc_ = qpcNow();
                bool alt = (GetKeyState(VK_MENU) & 0x8000) != 0;
                if (wp == VK_F11 || (wp == VK_RETURN && alt)) {
                    toggleFullscreen();
                    return 0;
                }
                if (wp == VK_TAB || wp == VK_F1) {
                    ui_.toggleMenu();
                    lastMouseMoveQpc_ = qpcNow();
                    return 0;
                }
                if (wp == VK_ESCAPE) {
                    if (ui_.isMenuOpen()) ui_.setMenuOpen(false);
                    else if (fullscreen_) setFullscreen(false);
                    else if (!signalActive_ && settings_.autoStandbyOnSignalLoss) hideToTray();
                    return 0;
                }
                if (wp == 'G') {
                    settings_.frameGenEnabled = !settings_.frameGenEnabled;
                    settings_.save(settingsPath_);
                    return 0;
                }
                if (wp == 'A') {
                    settings_.aaMode = static_cast<AntiAliasMode>(((int)settings_.aaMode + 1) % (int)AntiAliasMode::Count);
                    settings_.save(settingsPath_);
                    return 0;
                }
                if (wp == 'T') {
                    settings_.temporalAAEnabled = !settings_.temporalAAEnabled;
                    settings_.save(settingsPath_);
                    return 0;
                }
                if (wp == 'M') {
                    settings_.audioMuted = !settings_.audioMuted;
                    audio_.setMuted(settings_.audioMuted);
                    settings_.save(settingsPath_);
                    return 0;
                }
                if (wp == 'R') {
                    captureFatal_ = false;
                    captureFailCount_ = 0;
                    ui_.clearFatalError();
                    discoverAndStartCapture();
                    if (!inTray_ && (!settings_.autoDetectSignal || signalActive_)) {
                        startAudio();
                    }
                    return 0;
                }
                if (wp == 'H') {
                    hideToTray();
                    return 0;
                }
                if (wp == VK_F3) {
                    settings_.showPerfHud = !settings_.showPerfHud;
                    settings_.save(settingsPath_);
                    return 0;
                }
                if (wp == VK_F4) {
                    settings_.splitCompare = !settings_.splitCompare;
                    return 0;
                }
                break;
            }

            case WM_DESTROY:
                removeTrayIcon();
                running_ = false;
                PostQuitMessage(0);
                return 0;
        }
        return DefWindowProcW(hwnd, msg, wp, lp);
    }

    HWND hwnd_ = nullptr;
    HICON appIcon_ = nullptr;
    UINT wmTaskbarCreated_ = 0;
    bool trayAdded_ = false;
    bool inTray_ = false;
    bool startWithWindows_ = false;

    bool running_ = true;
    bool fullscreen_ = false;
    bool cursorVisible_ = true;
    LONG savedStyle_ = 0;
    LONG savedExStyle_ = 0;
    RECT savedRect_{};
    uint32_t pendingResizeW_ = 0;
    uint32_t pendingResizeH_ = 0;

    std::wstring exeDir_;
    std::wstring settingsPath_;
    std::wstring statusMsg_;

    AppSettings settings_;
    VideoCapture video_;
    AudioPassthrough audio_;
    Dx11Renderer renderer_;
    OverlayUI ui_;

    std::vector<CaptureDeviceInfo> devices_;
    std::vector<CaptureModeInfo> modes_;
    int activeDevIdx_ = -1;
    int activeModeIdx_ = -1;
    int captureFailCount_ = 0;
    bool captureFatal_ = false;

    int64_t qpcFreq_ = 1;
    int64_t lastMouseMoveQpc_ = 0;
    float lastMouseX_ = -1000.0f;
    float lastMouseY_ = -1000.0f;
    int64_t captureStartQpc_ = 0;
    int64_t lastReconnectAttemptQpc_ = 0;
    int64_t pictureDetectStartQpc_ = 0;
    int64_t noPictureStartQpc_ = 0;
    int64_t noSignalVisibleStartQpc_ = 0;
    bool signalActive_ = false;
};

} // namespace

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, PWSTR, int) {
    // Ensure only one instance holds the capture card; focus existing instance if launched again
    HANDLE singleMutex = CreateMutexW(nullptr, TRUE, L"Local\\Switch2Play_SingleInstance_Mutex");
    if (singleMutex && GetLastError() == ERROR_ALREADY_EXISTS) {
        if (HWND existing = FindWindowW(L"Switch2PlayWndClass", nullptr)) {
            PostMessageW(existing, WM_APP_ACTIVATE_INSTANCE, 0, 0);
        }
        CloseHandle(singleMutex);
        return 0;
    }

    s2p::log::init();
    LOGI("Switch2Play v%s starting", s2p::kFullVersion);

    int code = 1;
    {
        Switch2PlayApp app;
        if (app.init(hInst)) {
            code = app.run();
        }
    }

    if (singleMutex) {
        ReleaseMutex(singleMutex);
        CloseHandle(singleMutex);
    }
    return code;
}
