#pragma once

#ifdef _WIN32
#include <windows.h>
#endif
#include <cstdint>
#include <string>
#include <vector>
#include <mutex>
#include <atomic>

enum class CapturePixelFormat : int {
    Unknown = 0,
    NV12 = 1,
    YUY2 = 2,
    P010 = 3,
    BGRA32 = 4,
    BGR24 = 5,
    MJPG_To_NV12 = 6
};

struct CaptureDeviceInfo {
    std::wstring friendlyName;
    std::wstring symbolicLink;
};

struct CaptureModeInfo {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t fpsNum = 60;
    uint32_t fpsDen = 1;
    CapturePixelFormat format = CapturePixelFormat::Unknown;
    uint32_t nativeStreamIndex = 0;
    uint32_t nativeMediaTypeIndex = 0;
#ifdef _WIN32
    GUID subtype{};
#else
    uint32_t v4l2PixelFormat = 0;
#endif
    std::wstring label;

    double fps() const {
        return fpsDen ? (static_cast<double>(fpsNum) / static_cast<double>(fpsDen)) : 60.0;
    }
};

struct CapturedFrame {
    uint64_t sequence = 0;
    int64_t qpcTimestamp = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t stride = 0;
    CapturePixelFormat format = CapturePixelFormat::Unknown;
    bool hasPicture = false;
    std::vector<uint8_t> data;
};

struct SignalMetrics {
    bool hasPicture = false;
    bool isNoSignalBanner = false;
    uint8_t minY = 0;
    uint8_t maxY = 0;
    uint8_t lumaSpan = 0;
    uint8_t chromaSpan = 0;
    uint32_t activeSamples = 0;
    uint32_t coloredSamples = 0;
    uint32_t pureBlackSamples = 0;
    uint32_t totalSamples = 0;
};

class VideoCapture {
public:
    VideoCapture();
    ~VideoCapture();

    static std::vector<CaptureDeviceInfo> enumerateDevices();
    static std::vector<CaptureModeInfo> enumerateModes(const std::wstring& symbolicLink);
    static int chooseBestAutoMode(const std::vector<CaptureModeInfo>& modes);
    static SignalMetrics analyzeFrame(const uint8_t* data, size_t dataSize,
                                      uint32_t width, uint32_t height,
                                      int32_t pitch, CapturePixelFormat fmt);
    static SignalMetrics analyzeFrame(const CapturedFrame& frame);

    bool start(const std::wstring& symbolicLink, const CaptureModeInfo& mode);
    void stop();
#ifdef _WIN32
    bool isRunning() const { return running_.load(std::memory_order_acquire); }

    // Standby mode skips full-frame copies when no picture signal is present (probes ~5x/sec at ~0% CPU)
    void setStandbyMode(bool standby) { standbyMode_.store(standby, std::memory_order_release); }
    bool isStandbyMode() const { return standbyMode_.load(std::memory_order_acquire); }

    // Copies the latest frame if sequence > lastSeq. Returns true if a new frame was copied.
    bool acquireLatestFrame(uint64_t lastSeq, CapturedFrame& outFrame);

    uint64_t latestSequence() const { return latestSeq_.load(std::memory_order_acquire); }
    double measuredFps() const { return measuredFps_.load(std::memory_order_relaxed); }
    double smoothedIntervalSec() const { return smoothedIntervalSec_.load(std::memory_order_relaxed); }
    bool latestFrameHasPicture() const { return latestHasPicture_.load(std::memory_order_acquire); }
    int64_t lastSampleQpc() const { return lastSampleQpcAtomic_.load(std::memory_order_acquire); }
    int64_t lastPictureQpc() const { return lastPictureQpc_.load(std::memory_order_acquire); }
#else
    bool isRunning() const;

    // Standby mode skips full-frame copies when no picture signal is present (probes ~5x/sec at ~0% CPU)
    void setStandbyMode(bool standby);
    bool isStandbyMode() const;

    // Copies the latest frame if sequence > lastSeq. Returns true if a new frame was copied.
    bool acquireLatestFrame(uint64_t lastSeq, CapturedFrame& outFrame);

    uint64_t latestSequence() const;
    double measuredFps() const;
    double smoothedIntervalSec() const;
    bool latestFrameHasPicture() const;
    int64_t lastSampleQpc() const;
    int64_t lastPictureQpc() const;
#endif
    CaptureModeInfo activeMode() const;
    std::wstring lastError() const;

private:
    // Join the capture thread only if its worker already exited.
    // Non-blocking; returns true when no worker is alive.
    bool TryReapWorker();

#ifdef _WIN32
    class ReaderCallback;
    friend class ReaderCallback;

    void onSample(HRESULT hrStatus, DWORD dwStreamIndex, DWORD dwStreamFlags, LONGLONG llTimestamp, void* pSample);
#endif

    struct Impl;
    Impl* impl_ = nullptr;

    std::atomic<bool> running_{false};
    std::atomic<bool> standbyMode_{false};
    std::atomic<uint64_t> latestSeq_{0};
    std::atomic<double> measuredFps_{0.0};
    std::atomic<double> smoothedIntervalSec_{1.0 / 60.0};
    std::atomic<bool> latestHasPicture_{false};
    std::atomic<int64_t> lastSampleQpcAtomic_{0};
    std::atomic<int64_t> lastPictureQpc_{0};

    mutable std::mutex frameMutex_;
    CapturedFrame backFrame_;
    CaptureModeInfo activeMode_{};
    std::wstring lastError_;

    int64_t qpcFreq_ = 1;
    int64_t lastSampleQpc_ = 0;
    int64_t lastProbeQpc_ = 0;
};

const wchar_t* ToString(CapturePixelFormat fmt);
