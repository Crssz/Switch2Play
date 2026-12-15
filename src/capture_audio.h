#pragma once

#include <windows.h>
#include <atomic>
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

    bool isRunning() const { return running_.load(std::memory_order_acquire); }
    void setMuted(bool m) { muted_.store(m, std::memory_order_relaxed); }
    bool isMuted() const { return muted_.load(std::memory_order_relaxed); }
    void setVolume(float v) { volume_.store(v, std::memory_order_relaxed); }
    float volume() const { return volume_.load(std::memory_order_relaxed); }
    std::wstring activeDeviceName() const { return activeName_; }
    std::wstring lastError() const { return lastError_; }

private:
    void workerLoop(std::wstring captureDeviceId);

    std::atomic<bool> running_{false};
    std::atomic<bool> stopRequested_{false};
    std::atomic<bool> muted_{false};
    std::atomic<float> volume_{1.0f};
    std::thread thread_;
    std::wstring activeName_;
    std::wstring lastError_;
};
