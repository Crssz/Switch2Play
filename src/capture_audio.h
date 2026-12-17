#pragma once

#ifdef _WIN32
#include <windows.h>
#endif
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

struct AudioDeviceInfo {
    std::wstring id;
    std::wstring friendlyName;
};

class AudioPassthrough {
public:
    AudioPassthrough();
    ~AudioPassthrough();

    static std::vector<AudioDeviceInfo> enumerateCaptureDevices();

    bool start(const std::wstring& preferredCaptureSubstr);
    void stop();
    // Non-blocking restart for a starved worker: the old thread may be stuck
    // inside a blocking pa_simple_read, so join() would hang. Bump the
    // generation; the old worker exits when it wakes.
    void restart();

    bool isRunning() const { return running_.load(std::memory_order_acquire); }
    void setMuted(bool m) { muted_.store(m, std::memory_order_relaxed); }
    bool isMuted() const { return muted_.load(std::memory_order_relaxed); }
    void setVolume(float v) { volume_.store(v, std::memory_order_relaxed); }
    float volume() const { return volume_.load(std::memory_order_relaxed); }
    std::wstring activeDeviceName() const { return activeName_; }
    std::wstring lastError() const { return lastError_; }

    // True when the worker is running but has received no audio data for
    // longer than thresholdMs. A starved stream (device/PipeWire stops
    // feeding it) delivers no error, so this is the only way to notice.
    bool isStalled(int64_t thresholdMs) const {
        if (!running_.load(std::memory_order_acquire)) return false;
        const int64_t last = lastDataMs_.load(std::memory_order_relaxed);
        if (last == 0) return false;
        return nowMs() - last > thresholdMs;
    }
    static int64_t nowMs() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

private:
    void workerLoop(std::wstring captureDeviceId, uint32_t gen);

    std::atomic<bool> running_{false};
    std::atomic<bool> stopRequested_{false};
    std::atomic<int64_t> lastDataMs_{0};
    std::atomic<uint32_t> gen_{0};
    std::wstring activeId_;
    std::atomic<bool> muted_{false};
    std::atomic<float> volume_{1.0f};
    std::thread thread_;
    std::wstring activeName_;
    std::wstring lastError_;
};
