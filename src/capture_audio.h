#pragma once

#ifdef _WIN32
#include <windows.h>
#endif
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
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
    // generation and mark a restart pending; poll() spawns the replacement
    // only after the old worker has actually exited. Never detach-and-replace:
    // detached workers outlive this object and dereference freed members.
    void restart();
    // Reap a finished worker and spawn a pending restart. Call every frame.
    void poll();

#ifdef _WIN32
    bool isRunning() const { return running_.load(std::memory_order_acquire); }
    void setMuted(bool m) { muted_.store(m, std::memory_order_relaxed); }
    bool isMuted() const { return muted_.load(std::memory_order_relaxed); }
    void setVolume(float v) { volume_.store(v, std::memory_order_relaxed); }
    float volume() const { return volume_.load(std::memory_order_relaxed); }
    std::wstring activeDeviceName() const { return activeName_; }
    std::wstring lastError() const {
        std::lock_guard<std::mutex> lk(errMutex_);
        return lastError_;
    }

    // True when the worker is running but has received no audio data for
    // longer than thresholdMs. A starved stream (device/PipeWire stops
    // feeding it) delivers no error, so this is the only way to notice.
    bool isStalled(int64_t thresholdMs) const {
        if (!running_.load(std::memory_order_acquire)) return false;
        const int64_t last = lastDataMs_.load(std::memory_order_relaxed);
        if (last == 0) return false;
        return nowMs() - last > thresholdMs;
    }
#else
    bool isRunning() const;
    void setMuted(bool m);
    bool isMuted() const;
    void setVolume(float v);
    float volume() const;
    std::wstring activeDeviceName() const { return activeName_; }
    std::wstring lastError() const;
    bool isStalled(int64_t thresholdMs) const;
#endif
    static int64_t nowMs() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

private:
#ifdef _WIN32
    void workerLoop(std::wstring captureDeviceId, uint32_t gen);
    void setLastError(std::wstring err) {
        std::lock_guard<std::mutex> lk(errMutex_);
        lastError_ = std::move(err);
    }
    // Only call when no worker is alive (workerAlive_ == false).
    void spawnWorker(const std::wstring& captureDeviceId);
    void reapFinished();  // join thread_ if its worker already exited
    void requestWorkerStop() {
        ++gen_;
        stopRequested_.store(true, std::memory_order_release);
    }

    std::atomic<bool> running_{false};
    std::atomic<bool> stopRequested_{false};
    std::atomic<bool> workerAlive_{false};
    std::atomic<int64_t> lastDataMs_{0};
    std::atomic<uint32_t> gen_{0};
    // Main-thread only: a (re)start was requested but the previous worker
    // has not exited yet, so the replacement cannot be spawned safely.
    bool wantRunning_ = false;
    bool restartPending_ = false;
    mutable std::mutex errMutex_;
    std::wstring activeId_;
    std::atomic<bool> muted_{false};
    std::atomic<float> volume_{1.0f};
    std::thread thread_;
    std::wstring activeName_;
    std::wstring lastError_;
#else
    struct SharedState;
    static void workerLoop(std::shared_ptr<SharedState> state, std::wstring captureDeviceId, uint32_t gen);
    void setLastError(std::wstring err);
    void spawnWorker(const std::wstring& captureDeviceId);
    void reapFinished();
    void requestWorkerStop();

    std::shared_ptr<SharedState> state_;
    bool wantRunning_ = false;
    bool restartPending_ = false;
    std::wstring activeId_;
    std::thread thread_;
    std::wstring activeName_;
#endif
};
