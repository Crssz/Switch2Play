#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "capture_audio.h"
#include "capture_video.h"
#include "log.h"
#include "overlay_ui.h"
#include "platform_utils.h"
#include "settings.h"
#include "tray_linux.h"
#include "vk_renderer.h"

namespace {

std::wstring GetExePath() {
    char buf[4096]{};
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return s2p::Utf8ToWide(buf);
    }
    return L"./Switch2Play";
}

std::wstring GetExeDirectory() {
    std::filesystem::path p(s2p::WideToUtf8(GetExePath()));
    if (p.has_parent_path()) {
        return s2p::Utf8ToWide(p.parent_path().string());
    }
    return L".";
}

bool HasCommandLineFlag(int argc, char** argv, const char* flag) {
    for (int i = 1; i < argc; ++i) {
        if (argv[i] && strcasecmp(argv[i], flag) == 0) {
            return true;
        }
    }
    return false;
}

std::filesystem::path AutostartDesktopPath() {
    const char* xdgCfg = std::getenv("XDG_CONFIG_HOME");
    std::filesystem::path base = (xdgCfg && xdgCfg[0])
        ? std::filesystem::path(xdgCfg)
        : (std::filesystem::path(std::getenv("HOME") ? std::getenv("HOME") : "/tmp") / ".config");
    return base / "autostart" / "switch2play.desktop";
}

bool IsStartWithOsEnabled() {
    std::error_code ec;
    return std::filesystem::exists(AutostartDesktopPath(), ec);
}

bool SetStartWithOs(bool enable) {
    std::filesystem::path p = AutostartDesktopPath();
    std::error_code ec;
    if (enable) {
        std::filesystem::create_directories(p.parent_path(), ec);
        std::ofstream ofs(p);
        if (!ofs.is_open()) return false;
        ofs << "[Desktop Entry]\n"
            << "Type=Application\n"
            << "Name=Switch2Play\n"
            << "Comment=Low-latency Switch 2 HDMI player\n"
            << "Exec=\"" << s2p::WideToUtf8(GetExePath()) << "\" --tray\n"
            << "Terminal=false\n"
            << "X-GNOME-Autostart-enabled=true\n";
        return ofs.good();
    } else {
        std::filesystem::remove(p, ec);
        return !ec;
    }
}

SDL_Surface* CreateAppIconSurface(std::vector<uint32_t>& outPixels) {
    constexpr int S = 32;
    outPixels.resize(S * S, 0);
    auto pack = [](int r, int g, int b, int a) -> uint32_t {
        return (static_cast<uint32_t>(a) << 24) |
               (static_cast<uint32_t>(r) << 16) |
               (static_cast<uint32_t>(g) << 8)  |
               static_cast<uint32_t>(b);
    };

    for (int y = 0; y < S; ++y) {
        for (int x = 0; x < S; ++x) {
            float fx = (x + 0.5f) - 16.0f;
            float fy = (y + 0.5f) - 16.0f;
            float bx = std::max(std::abs(fx) - 10.0f, 0.0f);
            float by = std::max(std::abs(fy) - 10.0f, 0.0f);
            float d = std::sqrt(bx * bx + by * by) - 5.0f;
            if (d > 0.6f) {
                outPixels[y * S + x] = 0;
                continue;
            }
            int r = 16, g = 22, b = 34, a = 255;
            if (x >= 2 && x <= 6 && y >= 5 && y <= 26 && d <= -0.5f) {
                r = 25; g = 198; b = 242;
            } else if (x >= 25 && x <= 29 && y >= 5 && y <= 26 && d <= -0.5f) {
                r = 242; g = 74; b = 96;
            } else if (d > -1.3f) {
                r = 56; g = 152; b = 196;
            }
            float pxTri = (x + 0.5f) - 12.2f;
            float pyTri = std::abs((y + 0.5f) - 16.0f);
            if (pxTri >= 0.0f && pxTri <= 9.6f && pyTri <= (9.6f - pxTri) * 0.62f) {
                r = 244; g = 248; b = 255;
            }
            if (d > -0.4f) {
                float cov = std::clamp(0.6f - d, 0.0f, 1.0f);
                a = static_cast<int>(cov * 255.0f);
            }
            outPixels[y * S + x] = pack(r, g, b, a);
        }
    }

    return SDL_CreateSurfaceFrom(S, S, SDL_PIXELFORMAT_ARGB8888, outPixels.data(), S * 4);
}

class Switch2PlayApp {
public:
    bool init(int argc, char** argv) {
        SDL_SetHint(SDL_HINT_VIDEO_WAYLAND_ALLOW_LIBDECOR, "1");
        if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS)) {
            std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
            LOGE("SDL_Init failed: %s", SDL_GetError());
            return false;
        }

        qpcFreq_ = s2p::MonotonicTimeFreq();
        lastMouseMoveQpc_ = qpcNow();

        exeDir_ = GetExeDirectory();
        settingsPath_ = exeDir_ + L"/settings.ini";
        settings_.load(settingsPath_);
        startWithOs_ = IsStartWithOsEnabled();

        std::wstring shaderDir = exeDir_ + L"/shaders_spv";
        std::wstring modelsDir = exeDir_ + L"/models";
        if (!std::filesystem::exists(s2p::WideToUtf8(modelsDir))) {
            modelsDir = L"models";
        }

        window_ = SDL_CreateWindow(
            "Switch2Play — AI Native AA + 2x Frame Gen",
            1600, 900,
            SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_HIDDEN);
        if (!window_) {
            std::fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
            LOGE("SDL_CreateWindow failed: %s", SDL_GetError());
            return false;
        }

        iconSurface_ = CreateAppIconSurface(iconPixels_);
        if (iconSurface_) {
            SDL_SetWindowIcon(window_, iconSurface_);
        }

        int pxW = 1600, pxH = 900;
        SDL_GetWindowSizeInPixels(window_, &pxW, &pxH);
        if (!renderer_.initialize(window_, static_cast<uint32_t>(std::max(pxW, 64)),
                                   static_cast<uint32_t>(std::max(pxH, 64)),
                                   shaderDir, modelsDir)) {
            std::fprintf(stderr, "Vulkan Init Error: %s\n", s2p::WideToUtf8(renderer_.lastError()).c_str());
            LOGE("Vulkan init failed: %s", s2p::WideToUtf8(renderer_.lastError()).c_str());
            return false;
        }
        if (!ui_.initialize()) {
            std::fprintf(stderr, "OverlayUI Init Error\n");
            LOGE("OverlayUI init failed");
            return false;
        }

        setupTray();

        bool forceShow = HasCommandLineFlag(argc, argv, "--show");
        bool launchToTray = tray_.isAvailable() && !forceShow &&
                            (HasCommandLineFlag(argc, argv, "--tray") ||
                             HasCommandLineFlag(argc, argv, "--standby") ||
                             settings_.startInTray ||
                             (settings_.autoDetectSignal && settings_.autoStandbyOnSignalLoss));
        if (launchToTray) {
            inTray_ = true;
            SDL_HideWindow(window_);
        } else {
            inTray_ = false;
            SDL_ShowWindow(window_);
            if (settings_.startFullscreen) {
                setFullscreen(true);
            }
        }

        discoverAndStartCapture();
        if (!settings_.autoDetectSignal && !inTray_) {
            startAudio();
        }
        syncTrayState();
        LOGI("init done (tray=%d, fullscreen=%d)", inTray_ ? 1 : 0, fullscreen_ ? 1 : 0);
        return true;
    }

    int run() {
        uint64_t lastSeq = 0;
        CapturedFrame frameBuf;

        bool realFramePending = false;
        int64_t realFrameDueQpc = 0;
        int64_t lastIdleDrawQpc = 0;

        while (running_) {
            tray_.poll();
            audio_.poll();  // reap exited audio worker; spawn pending restart
            SDL_Event ev{};
            while (SDL_PollEvent(&ev)) {
                handleEvent(ev);
            }
            if (!running_) break;

            int64_t now = qpcNow();
            updateSignalState(now);

            if (inTray_) {
                realFramePending = false;
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                continue;
            }

            if (pendingResizeW_ > 0 && pendingResizeH_ > 0) {
                renderer_.resize(pendingResizeW_, pendingResizeH_);
                pendingResizeW_ = pendingResizeH_ = 0;
            }

            bool gotNewFrame = false;
            const bool allowIngest = !settings_.autoDetectSignal || signalActive_;
            if (allowIngest) {
                gotNewFrame = video_.acquireLatestFrame(lastSeq, frameBuf);
                renderer_.setCaptureFps(video_.measuredFps());
            } else {
                lastSeq = video_.latestSequence();
                renderer_.setCaptureFps(0.0);
                realFramePending = false;
            }

            double sinceMouse = static_cast<double>(now - lastMouseMoveQpc_) / static_cast<double>(qpcFreq_);
            bool showHint = (sinceMouse < 3.0) || ui_.isMenuOpen();
            updateCursorVisibility(showHint || !fullscreen_);

            if (gotNewFrame) {
                lastSeq = frameBuf.sequence;
                renderer_.ingestCapturedFrame(frameBuf, settings_);

                if (settings_.frameGenEnabled && renderer_.hasTwoFrames()) {
                    drawAndPresent(true, showHint);
                    double halfInterval = std::clamp(video_.smoothedIntervalSec() * 0.5, 0.003, 0.025);
                    realFrameDueQpc = qpcNow() + static_cast<int64_t>(halfInterval * static_cast<double>(qpcFreq_));
                    realFramePending = true;
                } else {
                    realFramePending = false;
                    drawAndPresent(false, showHint);
                }
                lastIdleDrawQpc = now;
            } else if (realFramePending && now >= realFrameDueQpc) {
                realFramePending = false;
                drawAndPresent(false, showHint);
                lastIdleDrawQpc = now;
            } else {
                double sinceIdle = static_cast<double>(now - lastIdleDrawQpc) / static_cast<double>(qpcFreq_);
                double idleInterval = ui_.isMenuOpen() ? (1.0 / 60.0) : (1.0 / 24.0);
                if (sinceIdle >= idleInterval && (!renderer_.stats().hasSignal || ui_.isMenuOpen())) {
                    drawAndPresent(false, showHint);
                    lastIdleDrawQpc = now;
                } else if (realFramePending) {
                    double remMs = static_cast<double>(realFrameDueQpc - now) * 1000.0 / static_cast<double>(qpcFreq_);
                    if (remMs > 1.5) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    else std::this_thread::yield();
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(renderer_.stats().hasSignal ? 1 : 10));
                }
            }
        }

        shutdown();
        return 0;
    }

private:
    int64_t qpcNow() const { return s2p::MonotonicTimeNow(); }

    double qpcElapsedSec(int64_t startQpc, int64_t nowQpc) const {
        if (startQpc == 0 || nowQpc <= startQpc) return 0.0;
        return static_cast<double>(nowQpc - startQpc) / static_cast<double>(qpcFreq_);
    }

    float getDpiScale() const {
        if (!window_) return 1.0f;
        float s = SDL_GetWindowDisplayScale(window_);
        return s > 0.1f ? s : 1.0f;
    }

    float getCoordScale() const {
        if (!window_) return 1.0f;
        int lw = 1, lh = 1, pw = 1, ph = 1;
        SDL_GetWindowSize(window_, &lw, &lh);
        SDL_GetWindowSizeInPixels(window_, &pw, &ph);
        if (lw <= 0) return 1.0f;
        return static_cast<float>(pw) / static_cast<float>(lw);
    }

    void updateCursorVisibility(bool visible) {
        if (visible == cursorVisible_) return;
        cursorVisible_ = visible;
        if (visible) SDL_ShowCursor();
        else SDL_HideCursor();
    }

    void setupTray() {
        tray_.init(iconPixels_.data(), 32, 32, [this](TrayAction act) {
            switch (act) {
                case TrayAction::ToggleShowHide:
                    if (inTray_) showFromTray(false);
                    else hideToTray();
                    break;
                case TrayAction::ToggleFullscreen:
                    if (inTray_) showFromTray(true);
                    else setFullscreen(!fullscreen_);
                    syncTrayState();
                    break;
                case TrayAction::ToggleAutoDetect:
                    settings_.autoDetectSignal = !settings_.autoDetectSignal;
                    settings_.save(settingsPath_);
                    syncCaptureStandby();
                    syncTrayState();
                    break;
                case TrayAction::ToggleAutoFs:
                    settings_.autoFullscreenOnSignal = !settings_.autoFullscreenOnSignal;
                    settings_.save(settingsPath_);
                    syncTrayState();
                    break;
                case TrayAction::ToggleAutoStandby:
                    settings_.autoStandbyOnSignalLoss = !settings_.autoStandbyOnSignalLoss;
                    settings_.save(settingsPath_);
                    syncTrayState();
                    break;
                case TrayAction::ToggleStartWithOs:
                    toggleStartWithOs();
                    syncTrayState();
                    break;
                case TrayAction::RefreshDevices:
                    discoverAndStartCapture();
                    if (!inTray_ && (!settings_.autoDetectSignal || signalActive_)) {
                        startAudio();
                    }
                    break;
                case TrayAction::Exit:
                    running_ = false;
                    break;
            }
        });
    }

    void syncTrayState() {
        TrayMenuState st{};
        st.inTray = inTray_;
        st.fullscreen = fullscreen_;
        st.autoDetect = settings_.autoDetectSignal;
        st.autoFs = settings_.autoFullscreenOnSignal;
        st.autoStandby = settings_.autoStandbyOnSignalLoss;
        st.startWithOs = startWithOs_;
        if (devices_.empty()) {
            st.tooltip = "Switch2Play — Waiting for capture card...";
        } else if (signalActive_) {
            st.tooltip = inTray_
                ? "Switch2Play — Signal Active (Hidden in Tray)"
                : "Switch2Play — Live HDMI Signal";
        } else {
            st.tooltip = "Switch2Play — Standby (Watching for HDMI signal)";
        }
        tray_.updateState(st);
    }

    void toggleStartWithOs() {
        bool target = !startWithOs_;
        if (SetStartWithOs(target)) {
            startWithOs_ = target;
        }
    }

    void showFromTray(bool enterFullscreen) {
        inTray_ = false;
        SDL_ShowWindow(window_);
        SDL_RestoreWindow(window_);
        SDL_RaiseWindow(window_);
        if (enterFullscreen) {
            setFullscreen(true);
        }

        int pw = 1600, ph = 900;
        SDL_GetWindowSizeInPixels(window_, &pw, &ph);
        pendingResizeW_ = static_cast<uint32_t>(std::max(pw, 64));
        pendingResizeH_ = static_cast<uint32_t>(std::max(ph, 64));
        lastMouseMoveQpc_ = qpcNow();
        noSignalVisibleStartQpc_ = qpcNow();

        syncCaptureStandby();
        if (settings_.audioEnabled && (!settings_.autoDetectSignal || signalActive_) && !audio_.isRunning()) {
            startAudio();
        }
        syncTrayState();
    }

    void hideToTray() {
        if (!tray_.isAvailable()) {
            SDL_MinimizeWindow(window_);
            return;
        }
        if (fullscreen_) {
            setFullscreen(false);
        }
        ui_.setMenuOpen(false);
        audio_.stop();
        inTray_ = true;
        SDL_HideWindow(window_);
        updateCursorVisibility(true);
        syncCaptureStandby();
        syncTrayState();
    }

    void syncCaptureStandby() {
        bool shouldStandby = inTray_ || (settings_.autoDetectSignal && !signalActive_);
        video_.setStandbyMode(shouldStandby);
    }

    void updateSignalState(int64_t now) {
        int64_t lastSample = video_.lastSampleQpc();
        bool streamDead = !video_.isRunning() ||
                          (lastSample != 0 && qpcElapsedSec(lastSample, now) > 3.5) ||
                          (lastSample == 0 && captureStartQpc_ != 0 && qpcElapsedSec(captureStartQpc_, now) > 4.0);
        if (streamDead && (lastReconnectAttemptQpc_ == 0 || qpcElapsedSec(lastReconnectAttemptQpc_, now) >= 3.5)) {
            lastReconnectAttemptQpc_ = now;
            LOGW("capture stream dead (running=%d, lastSampleAge=%.2fs), reconnecting",
                 video_.isRunning() ? 1 : 0, qpcElapsedSec(lastSample, now));
            discoverAndStartCapture();
        }

        if (settings_.audioEnabled && signalActive_ && audio_.isRunning() && audio_.isStalled(8000) &&
            (lastAudioRestartQpc_ == 0 || qpcElapsedSec(lastAudioRestartQpc_, now) >= 3.0)) {
            lastAudioRestartQpc_ = now;
            LOGW("audio stream starved (no data for 8s), restarting audio");
            audio_.restart();
        }

        const bool streamAlive = video_.isRunning() && lastSample != 0 && (qpcElapsedSec(lastSample, now) < 1.5);
        const bool rawHasPicture = settings_.autoDetectSignal
            ? (streamAlive && video_.latestFrameHasPicture())
            : streamAlive;

        constexpr double kWakeConfirmSec = 0.30;

        if (!signalActive_) {
            if (rawHasPicture) {
                if (pictureDetectStartQpc_ == 0) pictureDetectStartQpc_ = now;
                double confirmSec = settings_.autoDetectSignal ? kWakeConfirmSec : 0.0;
                if (qpcElapsedSec(pictureDetectStartQpc_, now) >= confirmSec) {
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
                    syncTrayState();
                }
            } else {
                pictureDetectStartQpc_ = 0;
                syncCaptureStandby();

                if (!inTray_ && tray_.isAvailable() && settings_.autoDetectSignal && settings_.autoStandbyOnSignalLoss) {
                    if (ui_.isMenuOpen()) {
                        noSignalVisibleStartQpc_ = now;
                    } else {
                        if (noSignalVisibleStartQpc_ == 0) noSignalVisibleStartQpc_ = now;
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
                if (noPictureStartQpc_ == 0) noPictureStartQpc_ = now;
                double lossDelay = settings_.autoDetectSignal
                    ? static_cast<double>(std::clamp(settings_.signalLossDelaySec, 2.0f, 30.0f))
                    : 3.0;
                if (qpcElapsedSec(noPictureStartQpc_, now) >= lossDelay) {
                    signalActive_ = false;
                    LOGI("HDMI signal lost after %.1fs", lossDelay);
                    noPictureStartQpc_ = 0;
                    pictureDetectStartQpc_ = 0;
                    renderer_.clearSignal();
                    audio_.stop();

                    if (tray_.isAvailable() && settings_.autoDetectSignal && settings_.autoStandbyOnSignalLoss) {
                        hideToTray();
                    } else {
                        if (fullscreen_) setFullscreen(false);
                        syncCaptureStandby();
                        syncTrayState();
                    }
                }
            }
        }
    }

    void drawAndPresent(bool useInterpolated, bool showQuickHint) {
        int pw = 1600, ph = 900;
        SDL_GetWindowSizeInPixels(window_, &pw, &ph);
        uint32_t w = static_cast<uint32_t>(std::max(pw, 16));
        uint32_t h = static_cast<uint32_t>(std::max(ph, 16));

        const uint8_t* overlay = ui_.renderToBuffer(
            w, h, getDpiScale(),
            settings_, renderer_.stats(),
            devices_, activeDevIdx_, modes_, activeModeIdx_,
            renderer_.dmlModels(),
            audio_.activeDeviceName(), statusMsg_,
            startWithOs_, showQuickHint);

        renderer_.renderAndPresent(useInterpolated, settings_, overlay, w, h, settings_.allowTearing, false);
    }

    void discoverAndStartCapture() {
        video_.stop();
        devices_ = VideoCapture::enumerateDevices();
        modes_.clear();
        activeDevIdx_ = -1;
        activeModeIdx_ = -1;
        captureStartQpc_ = qpcNow();

        if (devices_.empty()) {
            statusMsg_ = L"No video capture devices found. Connect AVerMedia GC553G2 and press R to retry.";
            LOGW("no video capture devices found");
            syncTrayState();
            return;
        }
        LOGI("enumerated %zu capture device(s), selected #%d", devices_.size(), activeDevIdx_);

        std::wstring pref = s2p::ToLowerW(settings_.preferredVideoDevice);
        for (size_t i = 0; i < devices_.size(); ++i) {
            std::wstring low = s2p::ToLowerW(devices_[i].friendlyName);
            if ((!pref.empty() && low.find(pref) != std::wstring::npos) ||
                low.find(L"live gamer") != std::wstring::npos ||
                low.find(L"avermedia") != std::wstring::npos ||
                low.find(L"gc553") != std::wstring::npos) {
                activeDevIdx_ = static_cast<int>(i);
                break;
            }
        }
        if (activeDevIdx_ < 0) activeDevIdx_ = 0;

        startSelectedDevice(settings_.selectedModeIndex);
        syncTrayState();
    }

    void startSelectedDevice(int requestedModeIdx) {
        video_.stop();
        modes_.clear();
        activeModeIdx_ = -1;
        captureStartQpc_ = qpcNow();
        if (activeDevIdx_ < 0 || activeDevIdx_ >= static_cast<int>(devices_.size())) return;

        modes_ = VideoCapture::enumerateModes(devices_[activeDevIdx_].symbolicLink);
        if (modes_.empty()) {
            statusMsg_ = L"Capture device opened, but no supported video modes reported.";
            LOGW("device '%s' reported no video modes", s2p::WideToUtf8(devices_[activeDevIdx_].friendlyName).c_str());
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
            LOGI("capture started: '%s' mode #%d (%ux%u@%g %s)",
                 s2p::WideToUtf8(devices_[activeDevIdx_].friendlyName).c_str(), activeModeIdx_,
                 modes_[activeModeIdx_].width, modes_[activeModeIdx_].height,
                 modes_[activeModeIdx_].fps(),
                 modes_[activeModeIdx_].format == CapturePixelFormat::NV12 ? "NV12" :
                 modes_[activeModeIdx_].format == CapturePixelFormat::P010 ? "P010" : "other");
        } else {
            statusMsg_ = video_.lastError();
            LOGE("capture start failed: %s", s2p::WideToUtf8(video_.lastError()).c_str());
        }
    }

    void startAudio() {
        if (!settings_.audioEnabled) return;
        audio_.setMuted(settings_.audioMuted);
        audio_.setVolume(settings_.audioVolume);
        audio_.start(settings_.preferredAudioDevice);
    }

    void setFullscreen(bool enable) {
        if (fullscreen_ == enable || !window_) return;
        fullscreen_ = enable;
        SDL_SetWindowFullscreen(window_, fullscreen_);
        updateCursorVisibility(true);
        syncTrayState();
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
            syncTrayState();
        }
        if (act.toggleFullscreen) toggleFullscreen();
        if (act.hideToTray) hideToTray();
        if (act.toggleStartWithWindows) {
            toggleStartWithOs();
            syncTrayState();
        }
        if (act.refreshDevices) {
            discoverAndStartCapture();
            if (!inTray_ && (!settings_.autoDetectSignal || signalActive_)) {
                startAudio();
            }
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

    void handleEvent(const SDL_Event& ev) {
        switch (ev.type) {
            case SDL_EVENT_QUIT:
                running_ = false;
                break;

            case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                if (tray_.isAvailable() && settings_.autoDetectSignal && settings_.autoStandbyOnSignalLoss) {
                    hideToTray();
                } else {
                    running_ = false;
                }
                break;

            case SDL_EVENT_WINDOW_MINIMIZED:
                if (tray_.isAvailable() && settings_.autoDetectSignal && settings_.autoStandbyOnSignalLoss) {
                    hideToTray();
                }
                break;

            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
            case SDL_EVENT_WINDOW_RESIZED: {
                int pw = 0, ph = 0;
                SDL_GetWindowSizeInPixels(window_, &pw, &ph);
                if (pw > 0 && ph > 0) {
                    pendingResizeW_ = static_cast<uint32_t>(pw);
                    pendingResizeH_ = static_cast<uint32_t>(ph);
                }
                break;
            }

            case SDL_EVENT_MOUSE_WHEEL: {
                lastMouseMoveQpc_ = qpcNow();
                noSignalVisibleStartQpc_ = lastMouseMoveQpc_;
                ui_.onMouseWheel(ev.wheel.y * 5.0f);
                break;
            }

            case SDL_EVENT_MOUSE_MOTION: {
                float cs = getCoordScale();
                float x = ev.motion.x * cs;
                float y = ev.motion.y * cs;
                if (std::abs(x - lastMouseX_) >= 3.0f || std::abs(y - lastMouseY_) >= 3.0f) {
                    lastMouseX_ = x;
                    lastMouseY_ = y;
                    lastMouseMoveQpc_ = qpcNow();
                    noSignalVisibleStartQpc_ = lastMouseMoveQpc_;
                }
                bool leftDown = (ev.motion.state & SDL_BUTTON_LMASK) != 0;
                UiAction act;
                ui_.onMouseMove(x, y, leftDown, settings_, act);
                handleUiAction(act);
                break;
            }

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if (ev.button.button == SDL_BUTTON_LEFT) {
                    lastMouseMoveQpc_ = qpcNow();
                    noSignalVisibleStartQpc_ = lastMouseMoveQpc_;
                    if (ev.button.clicks >= 2 && !ui_.isMenuOpen()) {
                        toggleFullscreen();
                        break;
                    }
                    float cs = getCoordScale();
                    UiAction act;
                    ui_.onMouseDown(ev.button.x * cs, ev.button.y * cs, settings_, act);
                    handleUiAction(act);
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_UP:
                if (ev.button.button == SDL_BUTTON_LEFT) {
                    ui_.onMouseUp();
                }
                break;

            case SDL_EVENT_KEY_DOWN: {
                noSignalVisibleStartQpc_ = qpcNow();
                SDL_Keycode key = ev.key.key;
                bool alt = (ev.key.mod & SDL_KMOD_ALT) != 0;

                if (key == SDLK_F11 || (key == SDLK_RETURN && alt)) {
                    toggleFullscreen();
                } else if (key == SDLK_TAB || key == SDLK_F1) {
                    ui_.toggleMenu();
                    lastMouseMoveQpc_ = qpcNow();
                } else if (key == SDLK_ESCAPE) {
                    if (ui_.isMenuOpen()) ui_.setMenuOpen(false);
                    else if (fullscreen_) setFullscreen(false);
                    else if (!signalActive_ && settings_.autoStandbyOnSignalLoss) hideToTray();
                } else if (key == SDLK_G) {
                    settings_.frameGenEnabled = !settings_.frameGenEnabled;
                    settings_.save(settingsPath_);
                } else if (key == SDLK_A) {
                    settings_.aaMode = static_cast<AntiAliasMode>(((int)settings_.aaMode + 1) % (int)AntiAliasMode::Count);
                    settings_.save(settingsPath_);
                } else if (key == SDLK_T) {
                    settings_.temporalAAEnabled = !settings_.temporalAAEnabled;
                    settings_.save(settingsPath_);
                } else if (key == SDLK_M) {
                    settings_.audioMuted = !settings_.audioMuted;
                    audio_.setMuted(settings_.audioMuted);
                    settings_.save(settingsPath_);
                } else if (key == SDLK_R) {
                    discoverAndStartCapture();
                    if (!inTray_ && (!settings_.autoDetectSignal || signalActive_)) {
                        startAudio();
                    }
                } else if (key == SDLK_H) {
                    hideToTray();
                } else if (key == SDLK_F3) {
                    settings_.showPerfHud = !settings_.showPerfHud;
                    settings_.save(settingsPath_);
                } else if (key == SDLK_F4) {
                    settings_.splitCompare = !settings_.splitCompare;
                }
                break;
            }

            default:
                break;
        }
    }

    void shutdown() {
        LOGI("shutdown");
        updateCursorVisibility(true);
        settings_.save(settingsPath_);
        video_.stop();
        audio_.stop();
        ui_.shutdown();
        renderer_.shutdown();

        tray_.shutdown();
        if (window_) {
            SDL_DestroyWindow(window_);
            window_ = nullptr;
        }
        if (iconSurface_) {
            SDL_DestroySurface(iconSurface_);
            iconSurface_ = nullptr;
        }
        SDL_Quit();
    }

    SDL_Window* window_ = nullptr;
    SDL_Surface* iconSurface_ = nullptr;
    std::vector<uint32_t> iconPixels_;
    LinuxTray tray_;

    bool inTray_ = false;
    bool startWithOs_ = false;
    bool running_ = true;
    bool fullscreen_ = false;
    bool cursorVisible_ = true;
    uint32_t pendingResizeW_ = 0;
    uint32_t pendingResizeH_ = 0;

    std::wstring exeDir_;
    std::wstring settingsPath_;
    std::wstring statusMsg_;

    AppSettings settings_;
    VideoCapture video_;
    AudioPassthrough audio_;
    VkRenderer renderer_;
    OverlayUI ui_;

    std::vector<CaptureDeviceInfo> devices_;
    std::vector<CaptureModeInfo> modes_;
    int activeDevIdx_ = -1;
    int activeModeIdx_ = -1;

    int64_t qpcFreq_ = 1;
    int64_t lastMouseMoveQpc_ = 0;
    float lastMouseX_ = -1000.0f;
    float lastMouseY_ = -1000.0f;
    int64_t captureStartQpc_ = 0;
    int64_t lastReconnectAttemptQpc_ = 0;
    int64_t lastAudioRestartQpc_ = 0;
    int64_t pictureDetectStartQpc_ = 0;
    int64_t noPictureStartQpc_ = 0;
    int64_t noSignalVisibleStartQpc_ = 0;
    bool signalActive_ = false;
};

} // namespace

int main(int argc, char** argv) {
    s2p::log::init();
    LOGI("Switch2Play starting (pid=%d)", static_cast<int>(getpid()));

    const char* rtDir = std::getenv("XDG_RUNTIME_DIR");
    std::string lockPath = (rtDir && rtDir[0])
        ? (std::string(rtDir) + "/switch2play.lock")
        : "/tmp/switch2play.lock";
    int lockFd = open(lockPath.c_str(), O_CREAT | O_RDWR, 0600);
    if (lockFd >= 0 && flock(lockFd, LOCK_EX | LOCK_NB) != 0) {
        std::fprintf(stderr, "Switch2Play is already running.\n");
        close(lockFd);
        return 0;
    }

    int code = 1;
    {
        Switch2PlayApp app;
        if (app.init(argc, argv)) {
            code = app.run();
        }
    }

    if (lockFd >= 0) {
        flock(lockFd, LOCK_UN);
        close(lockFd);
    }
    return code;
}
