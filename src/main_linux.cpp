#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include <fcntl.h>
#include <linux/usbdevice_fs.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "capture_audio.h"
#include "capture_video.h"
#include "log.h"
#include "version.h"
#include "overlay_ui.h"
#include "platform_utils.h"
#include "settings.h"
#include "tray_linux.h"
#include "vk_renderer.h"

namespace {

// USBDEVFS_RESET on the GC553G2 (07ca:2553). Works as a normal user
// (/dev/bus/usb nodes are world-writable); resets the whole composite
// device (video+audio+HID), forcing clean re-enumeration after a wedge.
// Cannot revive a dead host controller (device node gone entirely) —
// that still needs a controller unbind/bind from a terminal.
bool ResetCaptureUsbLink(std::wstring& msgOut) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator("/sys/bus/usb/devices", ec)) {
        auto readTrim = [&](const char* name) -> std::string {
            std::ifstream f(e.path() / name);
            std::string v;
            if (f) std::getline(f, v);
            while (!v.empty() && (v.back() == '\n' || v.back() == '\r' || v.back() == ' ')) v.pop_back();
            return v;
        };
        if (readTrim("idVendor") != "07ca" || readTrim("idProduct") != "2553") continue;
        int bus = 0, dev = 0;
        try {
            bus = std::stoi(readTrim("busnum"));
            dev = std::stoi(readTrim("devnum"));
        } catch (...) {
            continue;
        }
        char node[64]{};
        std::snprintf(node, sizeof(node), "/dev/bus/usb/%03d/%03d", bus, dev);
        int fd = open(node, O_WRONLY);
        if (fd < 0) {
            int err = errno;
            if (err == EACCES || err == EPERM) {
                msgOut = L"USB reset permission denied for " + s2p::Utf8ToWide(node) +
                         L". Add a udev rule granting user access to 07ca:2553 "
                         L"(SUBSYSTEM==\"usb\", ATTR{idVendor}==\"07ca\", ATTR{idProduct}==\"2553\", TAG+=\"uaccess\").";
            } else {
                msgOut = L"USB reset: cannot open " + s2p::Utf8ToWide(node) + L" (" +
                         s2p::Utf8ToWide(std::strerror(err)) + L")";
            }
            LOGE("%s", s2p::WideToUtf8(msgOut).c_str());
            return false;
        }
        int rc = ioctl(fd, USBDEVFS_RESET, 0);
        int err = errno;
        close(fd);
        if (rc == 0) {
            msgOut = L"USB reset issued to Live Gamer Ultra 2.1, waiting for re-enumeration…";
            LOGI("USBDEVFS_RESET issued on %s", node);
            return true;
        }
        msgOut = L"USB reset failed: " + s2p::Utf8ToWide(std::strerror(err));
        LOGE("USBDEVFS_RESET on %s failed: %s", node, std::strerror(err));
        return false;
    }
    msgOut = L"Capture card not found on USB (unplugged, or the host controller is dead and needs a terminal reset).";
    LOGW("USB reset: GC553G2 (07ca:2553) not present on USB");
    return false;
}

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
            "Switch2Play v" S2P_VERSION_STR " — AI Native AA + 2x Frame Gen",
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
                             settings_.startInTray);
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

        requestDiscover();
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
            pollUsbReset();  // apply finished async USB reset (non-blocking)
            pollDiscover();  // apply finished capture bring-up (non-blocking)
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
            const bool allowIngest = (!settings_.autoDetectSignal || signalActive_) &&
                                     !discoverBusy_.load(std::memory_order_acquire);
            if (allowIngest) {
                gotNewFrame = video_->acquireLatestFrame(lastSeq, frameBuf);
                renderer_.setCaptureFps(video_->measuredFps());
            } else {
                lastSeq = video_->latestSequence();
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
                    double halfInterval = std::clamp(video_->smoothedIntervalSec() * 0.5, 0.003, 0.025);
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
                    if (inTray_) {
                        captureFatal_ = false;
                        captureFailCount_ = 0;
                        ui_.clearFatalError();
                        showFromTray(false);
                        if (!video_->isRunning() || captureFatal_) {
                            lastReconnectAttemptQpc_ = 0;
                            requestDiscover();
                        }
                    } else {
                        hideToTray();
                    }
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
                case TrayAction::ResetUsb:
                    resetCaptureUsbLink();
                    break;
                case TrayAction::RefreshDevices:
                    captureFatal_ = false;
                    captureFailCount_ = 0;
                    ui_.clearFatalError();
                    requestDiscover();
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
        if (captureFatal_) {
            st.tooltip = "Switch2Play — Capture device error (click to retry)";
        } else if (devices_.empty()) {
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
        if (discoverBusy_.load(std::memory_order_acquire)) return;
        bool shouldStandby = inTray_ || (settings_.autoDetectSignal && !signalActive_);
        video_->setStandbyMode(shouldStandby);
    }

    void noteCaptureSuccess() {
        captureFailCount_ = 0;
        if (captureFatal_) {
            captureFatal_ = false;
            ui_.clearFatalError();
        }
    }

    struct UsbResetShared {
        std::mutex mutex;
        bool finished = false;
        bool ok = false;
        std::wstring msg;
        int64_t elapsedMs = 0;
    };

    // In-app USB port reset for a wedged GC553G2: stops capture + audio
    // (both live on the reset composite device), runs USBDEVFS_RESET on a
    // detached worker thread (never blocks the UI/D-Bus thread), then
    // re-discovers after a re-enumeration delay. No root needed if udev allows.
    void resetCaptureUsbLink() {
        if (usbResetBusy_.load(std::memory_order_acquire)) {
            statusMsg_ = L"USB reset already in progress…";
            return;
        }
        if (discoverBusy_.load(std::memory_order_acquire)) {
            statusMsg_ = L"Capture discovery already running, try again in a moment.";
            return;
        }
        audio_.stop();
        video_->stop();
        statusMsg_ = L"Resetting capture card USB link…";
        usbResetStartQpc_ = qpcNow();
        usbResetTimeoutLogged_ = false;
        auto shared = std::make_shared<UsbResetShared>();
        usbResetShared_ = shared;
        usbResetBusy_.store(true, std::memory_order_release);
        std::thread([shared]() {
            int64_t t0 = s2p::MonotonicTimeNow();
            int64_t freq = s2p::MonotonicTimeFreq();
            std::wstring msg;
            bool ok = ResetCaptureUsbLink(msg);
            int64_t ms = (s2p::MonotonicTimeNow() - t0) * 1000 / freq;
            {
                std::lock_guard<std::mutex> lk(shared->mutex);
                shared->ok = ok;
                shared->msg = std::move(msg);
                shared->elapsedMs = ms;
                shared->finished = true;
            }
        }).detach();
        syncTrayState();
    }

    void pollUsbReset() {
        if (!usbResetBusy_.load(std::memory_order_acquire)) return;
        auto shared = usbResetShared_;
        if (!shared) {
            usbResetBusy_.store(false, std::memory_order_release);
            return;
        }
        bool done = false;
        bool ok = false;
        std::wstring msg;
        int64_t elapsedMs = 0;
        {
            std::lock_guard<std::mutex> lk(shared->mutex);
            if (shared->finished) {
                done = true;
                ok = shared->ok;
                msg = std::move(shared->msg);
                elapsedMs = shared->elapsedMs;
            }
        }
        if (!done) {
            if (!usbResetTimeoutLogged_ && qpcElapsedSec(usbResetStartQpc_, qpcNow()) > 5.0) {
                usbResetTimeoutLogged_ = true;
                LOGE("USBDEVFS_RESET worker still blocked after 5.0s (USB controller/hub may be wedged)");
                statusMsg_ = L"USB reset is taking longer than expected (driver/hub may be wedged)…";
            }
            return;
        }
        usbResetShared_.reset();
        usbResetBusy_.store(false, std::memory_order_release);
        if (elapsedMs > 2000) {
            LOGW("USBDEVFS_RESET took %lld ms", static_cast<long long>(elapsedMs));
        }
        if (ok) {
            captureFatal_ = false;
            captureFailCount_ = 0;
            ui_.clearFatalError();
            statusMsg_ = msg;
            requestDiscover(-2, -1, 4);
        } else {
            statusMsg_ = msg;
        }
        syncTrayState();
    }

    void noteCaptureFailure(const std::wstring& msg) {
        statusMsg_ = msg;
        ++captureFailCount_;
        if (!captureFatal_ || (captureFailCount_ % 20) == 0) {
            LOGW("capture failure %d/3: %s", captureFailCount_,
                 s2p::WideToUtf8(msg).c_str());
        }
        // After 3 consecutive failures the link is dead (unplugged/wedged
        // USB), not flapping: stop hammering it, pop an error dialog with
        // Retry, and back off to a slow background retry.
        if (captureFailCount_ >= 3 && !captureFatal_) {
            captureFatal_ = true;
            LOGE("capture device failed repeatedly, showing error popup: %s",
                 s2p::WideToUtf8(msg).c_str());
            ui_.setFatalError(msg);
            syncTrayState();
        }
    }

    void updateSignalState(int64_t now) {
        const bool discovering = discoverBusy_.load(std::memory_order_acquire);
        int64_t lastSample = video_->lastSampleQpc();
        bool streamDead = !video_->isRunning() ||
                          (lastSample != 0 && qpcElapsedSec(lastSample, now) > 3.5) ||
                          (lastSample == 0 && captureStartQpc_ != 0 && qpcElapsedSec(captureStartQpc_, now) > 4.0);
        // Back off hard once the error popup is up: the device is gone or
        // wedged, and each attempt can stall seconds in a USB ioctl.
        double retrySec = captureFatal_ ? 30.0 : 3.5;
        if (streamDead && !discovering && !usbResetBusy_.load(std::memory_order_acquire) &&
            (lastReconnectAttemptQpc_ == 0 || qpcElapsedSec(lastReconnectAttemptQpc_, now) >= retrySec)) {
            lastReconnectAttemptQpc_ = now;
            if (!captureFatal_ || (captureFailCount_ % 20) == 0) {
                if (lastSample == 0) {
                    LOGW("capture stream dead (running=%d, lastSampleAge=never), reconnecting",
                         video_->isRunning() ? 1 : 0);
                } else {
                    LOGW("capture stream dead (running=%d, lastSampleAge=%.2fs), reconnecting",
                         video_->isRunning() ? 1 : 0, qpcElapsedSec(lastSample, now));
                }
            }
            requestDiscover();
        }

        if (settings_.audioEnabled && signalActive_ && audio_.isRunning() && audio_.isStalled(8000) &&
            (lastAudioRestartQpc_ == 0 || qpcElapsedSec(lastAudioRestartQpc_, now) >= 3.0)) {
            lastAudioRestartQpc_ = now;
            LOGW("audio stream starved (no data for 8s), restarting audio");
            audio_.restart();
        }

        const bool streamAlive = video_->isRunning() && lastSample != 0 && (qpcElapsedSec(lastSample, now) < 1.5);
        const bool rawHasPicture = settings_.autoDetectSignal
            ? (streamAlive && video_->latestFrameHasPicture())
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
                    if (!discovering) video_->setStandbyMode(false);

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

    // Async capture bring-up. Enumeration + open + S_FMT/STREAMON can stall
    // for seconds in a dead-USB ioctl, so they run on a worker thread and the
    // UI thread only applies the finished result. Never block the UI here.
    struct DiscoverResult {
        bool ready = false;
        bool success = false;
        std::wstring error;
        std::vector<CaptureDeviceInfo> devices;
        std::vector<CaptureModeInfo> modes;
        int devIdx = -1;
        int modeIdx = -1;
        std::wstring prefDevice;
    };

    struct DiscoverShared {
        std::mutex mutex;
        std::condition_variable cv;
        bool cancelled = false;
        bool finished = false;
        DiscoverResult result;
    };

    // reqMode: -2 = keep settings_.selectedModeIndex, else explicit index.
    // reqDev: -1 = auto-pick, else explicit device index.
    // preDelaySec: worker waits this long before enumerating (lets a freshly
    // USB-reset device re-enumerate; cancellable on shutdown).
    void requestDiscover(int reqMode = -2, int reqDev = -1, int preDelaySec = 0) {
        if (discoverBusy_.load(std::memory_order_acquire)) return;
        video_->stop();  // fast (bounded); a wedged worker is reaped later
        lastReconnectAttemptQpc_ = qpcNow();
        captureStartQpc_ = lastReconnectAttemptQpc_;
        if (reqMode != -2) settings_.selectedModeIndex = reqMode;
        statusMsg_ = L"Connecting to capture device…";
        syncTrayState();

        auto shared = std::make_shared<DiscoverShared>();
        auto video = video_;
        discoverShared_ = shared;
        discoverBusy_.store(true, std::memory_order_release);

        bool wantStandby = inTray_ || (settings_.autoDetectSignal && !signalActive_);
        std::wstring pref = settings_.preferredVideoDevice;
        int selMode = settings_.selectedModeIndex;
        // Worker captures only shared_ptrs (never raw `this`), so detaching
        // after a shutdown timeout cannot cause a use-after-free.
        discoverThread_ = std::thread([shared, video, pref, selMode, reqDev, wantStandby, preDelaySec]() {
            if (preDelaySec > 0) {
                std::unique_lock<std::mutex> lk(shared->mutex);
                if (shared->cv.wait_for(lk, std::chrono::seconds(preDelaySec),
                                        [&]() { return shared->cancelled; })) {
                    shared->finished = true;
                    shared->cv.notify_all();
                    return;
                }
            }
            {
                std::lock_guard<std::mutex> lk(shared->mutex);
                if (shared->cancelled) {
                    shared->finished = true;
                    shared->cv.notify_all();
                    return;
                }
            }
            DiscoverResult r;
            r.devices = VideoCapture::enumerateDevices();
            if (r.devices.empty()) {
                r.error = L"No video capture devices found. Check the capture card USB cable, then press Retry.";
            } else {
                int dev = reqDev;
                if (dev < 0 || dev >= static_cast<int>(r.devices.size())) {
                    dev = -1;
                    std::wstring pl = s2p::ToLowerW(pref);
                    for (size_t i = 0; i < r.devices.size(); ++i) {
                        std::wstring low = s2p::ToLowerW(r.devices[i].friendlyName);
                        if ((!pl.empty() && low.find(pl) != std::wstring::npos) ||
                            low.find(L"live gamer") != std::wstring::npos ||
                            low.find(L"avermedia") != std::wstring::npos ||
                            low.find(L"gc553") != std::wstring::npos) {
                            dev = static_cast<int>(i);
                            break;
                        }
                    }
                    if (dev < 0) dev = 0;
                }
                r.devIdx = dev;
                r.prefDevice = r.devices[static_cast<size_t>(dev)].friendlyName;
                r.modes = VideoCapture::enumerateModes(r.devices[static_cast<size_t>(dev)].symbolicLink);
                if (r.modes.empty()) {
                    r.error = L"Capture device opened, but reported no video modes. Check the USB cable, then press Retry.";
                } else {
                    int mi = selMode;
                    if (mi < 0 || mi >= static_cast<int>(r.modes.size())) {
                        mi = VideoCapture::chooseBestAutoMode(r.modes);
                    }
                    r.modeIdx = mi;
                    bool cancelled = false;
                    {
                        std::lock_guard<std::mutex> lk(shared->mutex);
                        cancelled = shared->cancelled;
                    }
                    if (!cancelled) {
                        video->setStandbyMode(wantStandby);
                        if (video->start(r.devices[static_cast<size_t>(dev)].symbolicLink,
                                         r.modes[static_cast<size_t>(mi)])) {
                            r.success = true;
                        } else {
                            r.error = video->lastError();
                        }
                    }
                }
            }
            r.ready = true;
            {
                std::lock_guard<std::mutex> lk(shared->mutex);
                shared->result = std::move(r);
                shared->finished = true;
            }
            shared->cv.notify_all();
        });
    }

    // Main thread: apply a finished discovery (non-blocking).
    void pollDiscover() {
        if (!discoverBusy_.load(std::memory_order_acquire)) return;
        auto shared = discoverShared_;
        if (!shared) {
            discoverBusy_.store(false, std::memory_order_release);
            return;
        }
        DiscoverResult r;
        {
            std::lock_guard<std::mutex> lk(shared->mutex);
            if (!shared->finished || !shared->result.ready) return;
            r = std::move(shared->result);
            shared->result = DiscoverResult{};
        }
        if (discoverThread_.joinable()) discoverThread_.join();
        discoverShared_.reset();
        discoverBusy_.store(false, std::memory_order_release);

        devices_ = std::move(r.devices);
        modes_ = std::move(r.modes);
        activeDevIdx_ = r.devIdx;
        activeModeIdx_ = r.modeIdx;
        if (!r.prefDevice.empty()) settings_.preferredVideoDevice = r.prefDevice;
        if (r.success) {
            statusMsg_.clear();
            noteCaptureSuccess();
            const auto& m = modes_[static_cast<size_t>(activeModeIdx_)];
            LOGI("capture started: '%s' mode #%d (%ux%u@%g %s)",
                 s2p::WideToUtf8(devices_[static_cast<size_t>(activeDevIdx_)].friendlyName).c_str(),
                 activeModeIdx_, m.width, m.height, m.fps(),
                 m.format == CapturePixelFormat::NV12 ? "NV12" :
                 m.format == CapturePixelFormat::P010 ? "P010" : "other");
            if (settings_.audioEnabled && !inTray_ && (!settings_.autoDetectSignal || signalActive_) && !audio_.isRunning()) {
                startAudio();
            }
        } else {
            bool wasFatal = captureFatal_;
            noteCaptureFailure(r.error);
            if (!wasFatal || (captureFailCount_ % 20) == 0) {
                LOGE("capture start failed: %s", s2p::WideToUtf8(r.error).c_str());
            }
        }
        syncTrayState();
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
            captureFatal_ = false;
            captureFailCount_ = 0;
            ui_.clearFatalError();
            requestDiscover();
        }
        if (act.resetUsb) {
            resetCaptureUsbLink();
        }
        if (act.retryCapture) {
            LOGI("capture error popup: manual retry");
            captureFatal_ = false;
            captureFailCount_ = 0;
            ui_.clearFatalError();
            lastReconnectAttemptQpc_ = 0;
            requestDiscover();
        }
        if (act.dismissFatal) {
            // Hide the popup but keep the slow background retry running.
            ui_.clearFatalError();
        }
        if (act.videoDeviceChanged && act.newDeviceIndex >= 0) {
            requestDiscover(-1, act.newDeviceIndex);
            settings_.save(settingsPath_);
        }
        if (act.videoModeChanged && act.newModeIndex >= 0) {
            requestDiscover(act.newModeIndex);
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
                    captureFatal_ = false;
                    captureFailCount_ = 0;
                    ui_.clearFatalError();
                    requestDiscover();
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
        bool discoverTimedOut = false;
        if (discoverBusy_.load(std::memory_order_acquire)) {
            LOGI("waiting for capture discovery worker to finish (max 3s)");
            auto shared = discoverShared_;
            if (shared) {
                std::unique_lock<std::mutex> lk(shared->mutex);
                shared->cancelled = true;
                shared->cv.notify_all();
                bool done = shared->cv.wait_for(lk, std::chrono::seconds(3),
                                                [&]() { return shared->finished; });
                if (done) {
                    lk.unlock();
                    if (discoverThread_.joinable()) discoverThread_.join();
                } else {
                    discoverTimedOut = true;
                    LOGE("capture discovery worker timed out after 3s during shutdown — detaching to avoid hang");
                    if (discoverThread_.joinable()) discoverThread_.detach();
                }
            } else if (discoverThread_.joinable()) {
                discoverThread_.detach();
            }
            discoverShared_.reset();
            discoverBusy_.store(false, std::memory_order_release);
        }
        if (discoverTimedOut) {
            LOGW("skipping video_->stop() on shutdown because discovery worker is still blocked in driver");
        } else {
            video_->stop();
        }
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
    std::shared_ptr<VideoCapture> video_ = std::make_shared<VideoCapture>();
    AudioPassthrough audio_;
    VkRenderer renderer_;
    OverlayUI ui_;

    std::vector<CaptureDeviceInfo> devices_;
    std::vector<CaptureModeInfo> modes_;
    int activeDevIdx_ = -1;
    int activeModeIdx_ = -1;
    int captureFailCount_ = 0;
    bool captureFatal_ = false;
    std::thread discoverThread_;
    std::atomic<bool> discoverBusy_{false};
    std::shared_ptr<DiscoverShared> discoverShared_;
    std::atomic<bool> usbResetBusy_{false};
    std::shared_ptr<UsbResetShared> usbResetShared_;
    int64_t usbResetStartQpc_ = 0;
    bool usbResetTimeoutLogged_ = false;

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
    if (HasCommandLineFlag(argc, argv, "--version") || HasCommandLineFlag(argc, argv, "-v")) {
        std::printf("Switch2Play %s\n", s2p::kFullVersion);
        return 0;
    }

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

    s2p::log::init();
    LOGI("Switch2Play v%s starting (pid=%d)", s2p::kFullVersion, static_cast<int>(getpid()));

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
