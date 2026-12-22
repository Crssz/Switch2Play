#include "capture_video.h"
#include "log.h"
#include "platform_utils.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>

namespace {

int xioctl(int fd, unsigned long request, void* arg) {
    constexpr int kMaxEintrRetries = 64;
    constexpr int64_t kMaxTotalMs = 2000;
    constexpr int64_t kSlowCallMs = 500;
    const auto start = std::chrono::steady_clock::now();
    int retries = 0;
    int r;
    for (;;) {
        r = ioctl(fd, request, arg);
        if (r != -1 || errno != EINTR) {
            break;
        }
        ++retries;
        const int64_t elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start).count();
        if (retries >= kMaxEintrRetries || elapsedMs >= kMaxTotalMs) {
            LOGW("V4L2 ioctl 0x%lx aborted after %d EINTR retries (%lld ms)",
                 request, retries, (long long)elapsedMs);
            errno = ETIMEDOUT;
            return -1;
        }
    }
    const int64_t elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start).count();
    if (elapsedMs >= kSlowCallMs) {
        LOGW("V4L2 ioctl 0x%lx was slow (%lld ms, r=%d, errno=%d)",
             request, (long long)elapsedMs, r, errno);
    }
    return r;
}

CapturePixelFormat V4l2ToFormat(uint32_t pixfmt) {
    switch (pixfmt) {
        case V4L2_PIX_FMT_NV12:
            return CapturePixelFormat::NV12;
        case V4L2_PIX_FMT_YUYV:
            return CapturePixelFormat::YUY2;
        case v4l2_fourcc('P', '0', '1', '0'):
            return CapturePixelFormat::P010;
        case V4L2_PIX_FMT_ABGR32:
        case V4L2_PIX_FMT_XBGR32:
            return CapturePixelFormat::BGRA32;
        case V4L2_PIX_FMT_BGR24:
            return CapturePixelFormat::BGR24;
        default:
            return CapturePixelFormat::Unknown;
    }
}

int FormatPriority(CapturePixelFormat f) {
    switch (f) {
        case CapturePixelFormat::YUY2:         return 50;
        case CapturePixelFormat::NV12:         return 45;
        case CapturePixelFormat::P010:         return 40;
        case CapturePixelFormat::BGRA32:       return 38;
        case CapturePixelFormat::BGR24:        return 35;
        case CapturePixelFormat::MJPG_To_NV12: return 15;
        default:                               return 0;
    }
}

struct MappedBuffer {
    void* start = nullptr;
    size_t length = 0;
};

} // namespace

const wchar_t* ToString(CapturePixelFormat fmt) {
    switch (fmt) {
        case CapturePixelFormat::NV12:         return L"NV12";
        case CapturePixelFormat::YUY2:         return L"YUY2";
        case CapturePixelFormat::P010:         return L"P010 (HDR10)";
        case CapturePixelFormat::BGRA32:       return L"RGB32";
        case CapturePixelFormat::BGR24:        return L"RGB24";
        case CapturePixelFormat::MJPG_To_NV12: return L"MJPEG";
        default:                               return L"Unknown";
    }
}

struct SharedState {
    int fd = -1;
    std::vector<MappedBuffer> buffers;
    std::atomic<bool> stopRequested{false};
    // True while the capture thread owns the fd. The thread performs all
    // teardown (STREAMOFF/munmap/close) itself so the UI thread never blocks
    // in a hung USB ioctl on a dead device (uninterruptible D-state freeze).
    std::atomic<bool> workerAlive{false};

    std::atomic<bool> running{false};
    std::atomic<bool> standbyMode{false};
    std::atomic<uint64_t> latestSeq{0};
    std::atomic<double> measuredFps{0.0};
    std::atomic<double> smoothedIntervalSec{1.0 / 60.0};
    std::atomic<bool> latestHasPicture{false};
    std::atomic<int64_t> lastSampleQpcAtomic{0};
    std::atomic<int64_t> lastPictureQpc{0};

    mutable std::mutex frameMutex;
    CapturedFrame backFrame;
    CaptureModeInfo activeMode{};
    std::wstring lastError;

    int64_t qpcFreq = 1;
    int64_t lastSampleQpc = 0;
    int64_t lastProbeQpc = 0;
};

struct VideoCapture::Impl {
    std::shared_ptr<SharedState> state = std::make_shared<SharedState>();
    std::thread captureThread;
};

VideoCapture::VideoCapture() : impl_(new Impl()) {
    qpcFreq_ = s2p::MonotonicTimeFreq();
    impl_->state->qpcFreq = qpcFreq_;
}

VideoCapture::~VideoCapture() {
    stop();
    // Bounded wait: a worker stuck in a dead-USB ioctl may take a while
    // to exit; its teardown runs in-thread so join here is the only block.
    auto& st = impl_->state;
    for (int i = 0; i < 400 && st->workerAlive.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (impl_->captureThread.joinable()) {
        if (!st->workerAlive.load(std::memory_order_acquire)) {
            impl_->captureThread.join();
        } else {
            // Worker captures std::shared_ptr<SharedState> by value, never `this`,
            // so detaching here is safe even if the process tears down.
            LOGW("VideoCapture::~VideoCapture() timed out waiting for worker (2000 ms); detaching");
            impl_->captureThread.detach();
        }
    }
    delete impl_;
    impl_ = nullptr;
}

bool VideoCapture::TryReapWorker() {
    if (!impl_) return true;
    auto& st = impl_->state;
    if (impl_->captureThread.joinable() && !st->workerAlive.load(std::memory_order_acquire)) {
        impl_->captureThread.join();
    }
    return !st->workerAlive.load(std::memory_order_acquire);
}

bool VideoCapture::isRunning() const {
    return impl_ && impl_->state->running.load(std::memory_order_acquire);
}

void VideoCapture::setStandbyMode(bool standby) {
    if (impl_) impl_->state->standbyMode.store(standby, std::memory_order_release);
}

bool VideoCapture::isStandbyMode() const {
    return impl_ && impl_->state->standbyMode.load(std::memory_order_acquire);
}

uint64_t VideoCapture::latestSequence() const {
    return impl_ ? impl_->state->latestSeq.load(std::memory_order_acquire) : 0;
}

double VideoCapture::measuredFps() const {
    return impl_ ? impl_->state->measuredFps.load(std::memory_order_relaxed) : 0.0;
}

double VideoCapture::smoothedIntervalSec() const {
    return impl_ ? impl_->state->smoothedIntervalSec.load(std::memory_order_relaxed) : (1.0 / 60.0);
}

bool VideoCapture::latestFrameHasPicture() const {
    return impl_ && impl_->state->latestHasPicture.load(std::memory_order_acquire);
}

int64_t VideoCapture::lastSampleQpc() const {
    return impl_ ? impl_->state->lastSampleQpcAtomic.load(std::memory_order_acquire) : 0;
}

int64_t VideoCapture::lastPictureQpc() const {
    return impl_ ? impl_->state->lastPictureQpc.load(std::memory_order_acquire) : 0;
}

std::vector<CaptureDeviceInfo> VideoCapture::enumerateDevices() {
    std::vector<CaptureDeviceInfo> result;
    for (int i = 0; i < 64; ++i) {
        char devPath[32]{};
        std::snprintf(devPath, sizeof(devPath), "/dev/video%d", i);
        int fd = open(devPath, O_RDWR | O_NONBLOCK);
        if (fd < 0) continue;

        v4l2_capability cap{};
        if (xioctl(fd, VIDIOC_QUERYCAP, &cap) == 0) {
            uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
            if ((caps & V4L2_CAP_VIDEO_CAPTURE) && (caps & V4L2_CAP_STREAMING)) {
                CaptureDeviceInfo info;
                std::string card(reinterpret_cast<const char*>(cap.card));
                info.friendlyName = s2p::Utf8ToWide(card.empty() ? std::string(devPath) : card);
                info.symbolicLink = s2p::Utf8ToWide(devPath);
                result.push_back(std::move(info));
            }
        }
        close(fd);
    }
    return result;
}

std::vector<CaptureModeInfo> VideoCapture::enumerateModes(const std::wstring& symbolicLink) {
    std::vector<CaptureModeInfo> modes;
    std::string devPath = s2p::WideToUtf8(symbolicLink);
    int fd = open(devPath.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) return modes;

    constexpr uint32_t kMaxEnumFmts = 128;
    constexpr uint32_t kMaxEnumSizes = 256;
    constexpr uint32_t kMaxEnumIntervals = 256;

    v4l2_fmtdesc fdesc{};
    fdesc.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    for (fdesc.index = 0; fdesc.index < kMaxEnumFmts && xioctl(fd, VIDIOC_ENUM_FMT, &fdesc) == 0; ++fdesc.index) {
        CapturePixelFormat fmt = V4l2ToFormat(fdesc.pixelformat);
        if (fmt == CapturePixelFormat::Unknown) continue;

        v4l2_frmsizeenum fsize{};
        fsize.pixel_format = fdesc.pixelformat;
        for (fsize.index = 0; fsize.index < kMaxEnumSizes && xioctl(fd, VIDIOC_ENUM_FRAMESIZES, &fsize) == 0; ++fsize.index) {
            if (fsize.type != V4L2_FRMSIZE_TYPE_DISCRETE) continue;
            uint32_t w = fsize.discrete.width;
            uint32_t h = fsize.discrete.height;
            if (w < 1280 || h < 720) continue;

            v4l2_frmivalenum fival{};
            fival.pixel_format = fdesc.pixelformat;
            fival.width = w;
            fival.height = h;
            bool anyInterval = false;
            for (fival.index = 0; fival.index < kMaxEnumIntervals && xioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, &fival) == 0; ++fival.index) {
                if (fival.type != V4L2_FRMIVAL_TYPE_DISCRETE) continue;
                anyInterval = true;
                uint32_t fpsNum = fival.discrete.denominator;
                uint32_t fpsDen = fival.discrete.numerator;
                if (fpsDen == 0 || fpsNum == 0) {
                    fpsNum = 60;
                    fpsDen = 1;
                }
                double fpsVal = static_cast<double>(fpsNum) / static_cast<double>(fpsDen);

                bool dup = false;
                for (const auto& existing : modes) {
                    if (existing.width == w && existing.height == h && existing.format == fmt &&
                        std::abs(existing.fps() - fpsVal) < 0.25) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;

                CaptureModeInfo mi;
                mi.width = w;
                mi.height = h;
                mi.fpsNum = fpsNum;
                mi.fpsDen = fpsDen;
                mi.format = fmt;
                mi.v4l2PixelFormat = fdesc.pixelformat;

                char buf[128]{};
                std::string fmtName = s2p::WideToUtf8(ToString(fmt));
                if (std::abs(fpsVal - std::round(fpsVal)) < 0.05) {
                    std::snprintf(buf, sizeof(buf), "%ux%u @ %.0f fps (%s)", w, h, std::round(fpsVal), fmtName.c_str());
                } else {
                    std::snprintf(buf, sizeof(buf), "%ux%u @ %.2f fps (%s)", w, h, fpsVal, fmtName.c_str());
                }
                mi.label = s2p::Utf8ToWide(buf);
                modes.push_back(std::move(mi));
            }
            if (!anyInterval) {
                CaptureModeInfo mi;
                mi.width = w;
                mi.height = h;
                mi.fpsNum = 60;
                mi.fpsDen = 1;
                mi.format = fmt;
                mi.v4l2PixelFormat = fdesc.pixelformat;
                char buf[128]{};
                std::string fmtName = s2p::WideToUtf8(ToString(fmt));
                std::snprintf(buf, sizeof(buf), "%ux%u @ 60 fps (%s)", w, h, fmtName.c_str());
                mi.label = s2p::Utf8ToWide(buf);
                modes.push_back(std::move(mi));
            }
        }
    }

    close(fd);

    std::sort(modes.begin(), modes.end(), [](const CaptureModeInfo& a, const CaptureModeInfo& b) {
        uint64_t pixA = (uint64_t)a.width * a.height;
        uint64_t pixB = (uint64_t)b.width * b.height;
        if (pixA != pixB) return pixA > pixB;
        if (std::abs(a.fps() - b.fps()) > 0.5) return a.fps() > b.fps();
        return FormatPriority(a.format) > FormatPriority(b.format);
    });

    return modes;
}

int VideoCapture::chooseBestAutoMode(const std::vector<CaptureModeInfo>& modes) {
    if (modes.empty()) return -1;
    int bestIdx = 0;
    double bestScore = -1e9;
    for (size_t i = 0; i < modes.size(); ++i) {
        const auto& m = modes[i];
        double score = 0.0;
        double fps = m.fps();
        if (fps >= 59.0 && fps <= 61.0) score += 260.0;
        else if (fps >= 119.0) score += 210.0;
        else if (fps >= 29.0) score += 60.0;

        if (m.width == 3840 && m.height == 2160) score += 200.0;
        else if (m.width == 2560 && m.height == 1440) score += 160.0;
        else if (m.width == 1920 && m.height == 1080) score += 130.0;

        score += FormatPriority(m.format) * 2.0;
        if (score > bestScore) {
            bestScore = score;
            bestIdx = static_cast<int>(i);
        }
    }
    return bestIdx;
}

SignalMetrics VideoCapture::analyzeFrame(const uint8_t* data, size_t dataSize,
                                         uint32_t width, uint32_t height,
                                         int32_t pitch, CapturePixelFormat fmt) {
    SignalMetrics m{};
    if (!data || width < 16 || height < 16 || pitch == 0) return m;

    const int gx = 48;
    const int gy = 27;
    int minY = 255, maxY = 0;
    int minU = 255, maxU = 0;
    int minV = 255, maxV = 0;
    uint32_t active = 0;
    uint32_t colored = 0;
    uint32_t pureBlack = 0;
    uint32_t total = 0;

    const uint64_t absPitch = static_cast<uint64_t>(
        pitch < 0 ? -static_cast<int64_t>(pitch) : static_cast<int64_t>(pitch));
    auto rowPtr = [&](uint32_t row) -> const uint8_t* {
        size_t off = static_cast<size_t>(row) * static_cast<size_t>(absPitch);
        if (dataSize > 0 && off >= dataSize) return nullptr;
        if (pitch >= 0) {
            return data + off;
        } else {
            return data + static_cast<ptrdiff_t>(row) * static_cast<ptrdiff_t>(pitch);
        }
    };
    auto inRowBounds = [&](uint32_t row, uint32_t endByte) -> bool {
        if (endByte >= absPitch) return false;
        if (dataSize == 0) return true;
        size_t off = static_cast<size_t>(row) * static_cast<size_t>(absPitch);
        return off < dataSize && static_cast<size_t>(endByte) < (dataSize - off);
    };

    for (int j = 0; j < gy; ++j) {
        uint32_t y = static_cast<uint32_t>(((j + 0.5) * 0.98 + 0.01 * gy) * height / gy);
        y = std::min(y, height - 1);
        const uint8_t* yRow = rowPtr(y);
        if (!yRow) continue;

        const uint32_t uvRowIdx = height + y / 2;
        const uint8_t* uvRow = nullptr;
        if (fmt == CapturePixelFormat::NV12 || fmt == CapturePixelFormat::P010) {
            uvRow = rowPtr(uvRowIdx);
            if (!uvRow) continue;
        }

        for (int i = 0; i < gx; ++i) {
            uint32_t x = static_cast<uint32_t>(((i + 0.5) * 0.98 + 0.01 * gx) * width / gx);
            x = std::min(x, width - 1);

            int Y = 0, U = 128, V = 128;
            switch (fmt) {
                case CapturePixelFormat::NV12: {
                    uint32_t uvX = x & ~1u;
                    if (!inRowBounds(y, x) || !inRowBounds(uvRowIdx, uvX + 1)) continue;
                    Y = yRow[x];
                    U = uvRow[uvX];
                    V = uvRow[uvX + 1];
                    break;
                }
                case CapturePixelFormat::YUY2: {
                    uint32_t off = (x & ~1u) * 2;
                    if (!inRowBounds(y, off + 3)) continue;
                    Y = yRow[off + ((x & 1u) ? 2 : 0)];
                    U = yRow[off + 1];
                    V = yRow[off + 3];
                    break;
                }
                case CapturePixelFormat::P010: {
                    uint32_t yOff = x * 2;
                    uint32_t uvOff = (x & ~1u) * 2;
                    if (!inRowBounds(y, yOff + 1) || !inRowBounds(uvRowIdx, uvOff + 3)) continue;
                    Y = yRow[yOff + 1];
                    U = uvRow[uvOff + 1];
                    V = uvRow[uvOff + 3];
                    break;
                }
                case CapturePixelFormat::BGRA32: {
                    uint32_t off = x * 4;
                    if (!inRowBounds(y, off + 2)) continue;
                    int B = yRow[off];
                    int G = yRow[off + 1];
                    int R = yRow[off + 2];
                    Y = (77 * R + 150 * G + 29 * B) >> 8;
                    U = ((-43 * R - 85 * G + 128 * B) >> 8) + 128;
                    V = ((128 * R - 107 * G - 21 * B) >> 8) + 128;
                    break;
                }
                case CapturePixelFormat::BGR24: {
                    uint32_t off = x * 3;
                    if (!inRowBounds(y, off + 2)) continue;
                    int B = yRow[off];
                    int G = yRow[off + 1];
                    int R = yRow[off + 2];
                    Y = (77 * R + 150 * G + 29 * B) >> 8;
                    U = ((-43 * R - 85 * G + 128 * B) >> 8) + 128;
                    V = ((128 * R - 107 * G - 21 * B) >> 8) + 128;
                    break;
                }
                default:
                    continue;
            }

            minY = std::min(minY, Y); maxY = std::max(maxY, Y);
            minU = std::min(minU, U); maxU = std::max(maxU, U);
            minV = std::min(minV, V); maxV = std::max(maxV, V);
            const int dU = std::abs(U - 128);
            const int dV = std::abs(V - 128);
            if (Y <= 8 && dU <= 4 && dV <= 4) pureBlack++;
            if (dU > 8 || dV > 8) colored++;
            if (Y > 22 || dU > 10 || dV > 10) active++;
            total++;
        }
    }

    if (total == 0) return m;

    const int lumaSpan = std::max(0, maxY - minY);
    const int chromaSpan = std::max(std::max(0, maxU - minU), std::max(0, maxV - minV));
    const bool isBlack = (active < 3) && (lumaSpan <= 6) && (chromaSpan <= 6);
    const bool isSolidColor = (lumaSpan <= 4) && (chromaSpan <= 4);
    const bool isMonochromeNoSignalBanner =
        (pureBlack * 100 >= total * 88) &&
        (active * 100 <= total * 12) &&
        (colored <= 1) &&
        (chromaSpan <= 10);

    m.minY = static_cast<uint8_t>(std::clamp(minY, 0, 255));
    m.maxY = static_cast<uint8_t>(std::clamp(maxY, 0, 255));
    m.lumaSpan = static_cast<uint8_t>(std::clamp(lumaSpan, 0, 255));
    m.chromaSpan = static_cast<uint8_t>(std::clamp(chromaSpan, 0, 255));
    m.activeSamples = active;
    m.coloredSamples = colored;
    m.pureBlackSamples = pureBlack;
    m.totalSamples = total;
    m.isNoSignalBanner = isMonochromeNoSignalBanner;
    m.hasPicture = !isBlack && !isSolidColor && !isMonochromeNoSignalBanner;
    return m;
}

SignalMetrics VideoCapture::analyzeFrame(const CapturedFrame& frame) {
    return analyzeFrame(frame.data.data(), frame.data.size(),
                        frame.width, frame.height,
                        static_cast<int32_t>(frame.stride), frame.format);
}

bool VideoCapture::start(const std::wstring& symbolicLink, const CaptureModeInfo& mode) {
    stop();

    std::shared_ptr<SharedState> st = impl_->state;
    auto setLastError = [&](std::wstring err) {
        std::lock_guard<std::mutex> lk(st->frameMutex);
        st->lastError = std::move(err);
    };

    // A previous worker stuck in a dead-USB ioctl still owns the fd; starting
    // a second worker would double-open a wedged device and leak threads.
    // Fail fast (the reconnect loop retries) instead of blocking the UI.
    // Check BEFORE overwriting activeMode so we never corrupt the live mode.
    if (st->workerAlive.load(std::memory_order_acquire)) {
        const wchar_t* msg = L"Previous capture worker is still stopping, retrying";
        setLastError(msg);
        LOGW("%s", s2p::WideToUtf8(msg).c_str());
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(st->frameMutex);
        st->lastError.clear();
        st->activeMode = mode;
    }

    // Pre-thread failure cleanup: nothing streamed yet, so munmap+close
    // cannot hang in a driver ioctl. Never call stop() here: it is for
    // worker-owned teardown only.
    auto cleanupPreThread = [&]() {
        for (auto& b : st->buffers) {
            if (b.start && b.start != MAP_FAILED) {
                munmap(b.start, b.length);
            }
        }
        st->buffers.clear();
        if (st->fd >= 0) {
            close(st->fd);
            st->fd = -1;
        }
    };

    std::string devPath = s2p::WideToUtf8(symbolicLink);
    int fd = open(devPath.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) {
        const wchar_t* msg = L"Could not open V4L2 capture device (check permissions or if busy)";
        setLastError(msg);
        LOGE("%s", s2p::WideToUtf8(msg).c_str());
        return false;
    }

    uint32_t pixfmt = mode.v4l2PixelFormat;
    if (pixfmt == 0) {
        switch (mode.format) {
            case CapturePixelFormat::NV12:   pixfmt = V4L2_PIX_FMT_NV12; break;
            case CapturePixelFormat::YUY2:   pixfmt = V4L2_PIX_FMT_YUYV; break;
            case CapturePixelFormat::P010:   pixfmt = v4l2_fourcc('P', '0', '1', '0'); break;
            case CapturePixelFormat::BGRA32: pixfmt = V4L2_PIX_FMT_ABGR32; break;
            case CapturePixelFormat::BGR24:  pixfmt = V4L2_PIX_FMT_BGR24; break;
            default: pixfmt = V4L2_PIX_FMT_NV12; break;
        }
    }

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = mode.width;
    fmt.fmt.pix.height = mode.height;
    fmt.fmt.pix.pixelformat = pixfmt;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(fd, VIDIOC_S_FMT, &fmt) < 0) {
        const wchar_t* msg = L"VIDIOC_S_FMT failed for requested capture mode";
        setLastError(msg);
        LOGE("%s", s2p::WideToUtf8(msg).c_str());
        close(fd);
        return false;
    }

    if (mode.fpsNum > 0 && mode.fpsDen > 0) {
        v4l2_streamparm parm{};
        parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        parm.parm.capture.timeperframe.numerator = mode.fpsDen;
        parm.parm.capture.timeperframe.denominator = mode.fpsNum;
        xioctl(fd, VIDIOC_S_PARM, &parm);
    }

    uint32_t actualW = fmt.fmt.pix.width;
    uint32_t actualH = fmt.fmt.pix.height;
    CapturePixelFormat actualCapFmt = mode.format;
    {
        std::lock_guard<std::mutex> lk(st->frameMutex);
        st->activeMode.width = actualW;
        st->activeMode.height = actualH;
        CapturePixelFormat parsedFmt = V4l2ToFormat(fmt.fmt.pix.pixelformat);
        if (parsedFmt != CapturePixelFormat::Unknown) {
            st->activeMode.format = parsedFmt;
        }
        actualCapFmt = st->activeMode.format;
        st->activeMode.v4l2PixelFormat = fmt.fmt.pix.pixelformat;
    }

    uint32_t stride = fmt.fmt.pix.bytesperline;
    if (stride == 0) {
        switch (actualCapFmt) {
            case CapturePixelFormat::NV12:   stride = actualW; break;
            case CapturePixelFormat::YUY2:   stride = actualW * 2; break;
            case CapturePixelFormat::P010:   stride = actualW * 2; break;
            case CapturePixelFormat::BGRA32: stride = actualW * 4; break;
            case CapturePixelFormat::BGR24:  stride = actualW * 3; break;
            default: stride = actualW; break;
        }
    }

    v4l2_requestbuffers req{};
    req.count = 4;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
        const wchar_t* msg = L"VIDIOC_REQBUFS failed";
        setLastError(msg);
        LOGE("%s", s2p::WideToUtf8(msg).c_str());
        close(fd);
        return false;
    }

    st->fd = fd;
    st->buffers.resize(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (xioctl(fd, VIDIOC_QUERYBUF, &buf) < 0) {
            const wchar_t* msg = L"VIDIOC_QUERYBUF failed";
            setLastError(msg);
            LOGE("%s", s2p::WideToUtf8(msg).c_str());
            cleanupPreThread();
            return false;
        }
        void* mapped = mmap(nullptr, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, buf.m.offset);
        if (mapped == MAP_FAILED) {
            const wchar_t* msg = L"mmap failed on V4L2 buffer";
            setLastError(msg);
            LOGE("%s", s2p::WideToUtf8(msg).c_str());
            cleanupPreThread();
            return false;
        }
        st->buffers[i].start = mapped;
        st->buffers[i].length = buf.length;

        if (xioctl(fd, VIDIOC_QBUF, &buf) < 0) {
            const wchar_t* msg = L"VIDIOC_QBUF failed";
            setLastError(msg);
            LOGE("%s", s2p::WideToUtf8(msg).c_str());
            cleanupPreThread();
            return false;
        }
    }

    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_STREAMON, &type) < 0) {
        const wchar_t* msg = L"VIDIOC_STREAMON failed";
        setLastError(msg);
        LOGE("%s", s2p::WideToUtf8(msg).c_str());
        cleanupPreThread();
        return false;
    }

    st->latestSeq.store(0, std::memory_order_release);
    st->measuredFps.store(0.0, std::memory_order_relaxed);
    st->smoothedIntervalSec.store(1.0 / std::max(mode.fps(), 1.0), std::memory_order_relaxed);
    st->latestHasPicture.store(false, std::memory_order_release);
    st->lastSampleQpcAtomic.store(0, std::memory_order_release);
    st->lastPictureQpc.store(0, std::memory_order_release);
    st->lastSampleQpc = 0;
    st->lastProbeQpc = 0;
    st->running.store(true, std::memory_order_release);
    st->stopRequested.store(false, std::memory_order_release);
    st->workerAlive.store(true, std::memory_order_release);

    impl_->captureThread = std::thread([st, stride, w = actualW, h = actualH, capFmt = actualCapFmt]() {
        size_t expectedBytes = 0;
        switch (capFmt) {
            case CapturePixelFormat::NV12:
            case CapturePixelFormat::P010:
                expectedBytes = static_cast<size_t>(stride) * (static_cast<size_t>(h) + h / 2);
                break;
            default:
                expectedBytes = static_cast<size_t>(stride) * h;
                break;
        }

        int consecutiveEagain = 0;
        constexpr int kMaxConsecutiveEagain = 500;
        while (!st->stopRequested.load(std::memory_order_acquire)) {
            pollfd pfd{};
            pfd.fd = st->fd;
            pfd.events = POLLIN;
            int pr = poll(&pfd, 1, 50);
            if (pr < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (pr == 0) continue;
            // Dead/disconnected device surfaces as ERR/HUP/NVAL, never POLLIN.
            // Bail out so reconnect logic (and its error popup) can run
            // instead of spinning silently on a dead fd.
            if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) break;
            if (!(pfd.revents & POLLIN)) continue;

            v4l2_buffer buf{};
            buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            buf.memory = V4L2_MEMORY_MMAP;
            if (xioctl(st->fd, VIDIOC_DQBUF, &buf) < 0) {
                if (errno == EAGAIN) {
                    if (++consecutiveEagain >= kMaxConsecutiveEagain) {
                        LOGE("VIDIOC_DQBUF returned EAGAIN %d times consecutively after POLLIN; aborting capture loop",
                             consecutiveEagain);
                        break;
                    }
                    continue;
                }
                break;
            }
            consecutiveEagain = 0;

            if (buf.index < st->buffers.size() && buf.bytesused > 0) {
                int64_t now = s2p::MonotonicTimeNow();
                st->lastSampleQpcAtomic.store(now, std::memory_order_release);
                if (st->lastSampleQpc != 0) {
                    double dt = static_cast<double>(now - st->lastSampleQpc) / static_cast<double>(st->qpcFreq);
                    if (dt > 0.001 && dt < 0.5) {
                        double prev = st->smoothedIntervalSec.load(std::memory_order_relaxed);
                        double sm = prev * 0.9 + dt * 0.1;
                        st->smoothedIntervalSec.store(sm, std::memory_order_relaxed);
                        st->measuredFps.store(1.0 / sm, std::memory_order_relaxed);
                    }
                }
                st->lastSampleQpc = now;

                const bool standby = st->standbyMode.load(std::memory_order_acquire);
                if (standby) {
                    double sinceProbe = (st->lastProbeQpc == 0)
                        ? 1.0
                        : static_cast<double>(now - st->lastProbeQpc) / static_cast<double>(st->qpcFreq);
                    if (sinceProbe < 0.20) {
                        if (xioctl(st->fd, VIDIOC_QBUF, &buf) < 0) {
                            break;
                        }
                        continue;
                    }
                    st->lastProbeQpc = now;
                }

                const uint8_t* src = static_cast<const uint8_t*>(st->buffers[buf.index].start);
                size_t len = std::min<size_t>(buf.bytesused, st->buffers[buf.index].length);
                SignalMetrics sm = VideoCapture::analyzeFrame(src, len, w, h, static_cast<int32_t>(stride), capFmt);
                st->latestHasPicture.store(sm.hasPicture, std::memory_order_release);
                if (sm.hasPicture) {
                    st->lastPictureQpc.store(now, std::memory_order_release);
                }

                if (!standby || sm.hasPicture) {
                    size_t copyBytes = std::min<size_t>(len, expectedBytes);
                    std::lock_guard<std::mutex> lk(st->frameMutex);
                    st->backFrame.sequence = st->latestSeq.load(std::memory_order_relaxed) + 1;
                    st->backFrame.qpcTimestamp = now;
                    st->backFrame.width = w;
                    st->backFrame.height = h;
                    st->backFrame.stride = stride;
                    st->backFrame.format = capFmt;
                    st->backFrame.hasPicture = sm.hasPicture;
                    st->backFrame.data.resize(copyBytes);
                    std::memcpy(st->backFrame.data.data(), src, copyBytes);
                    st->latestSeq.store(st->backFrame.sequence, std::memory_order_release);
                }
            }

            if (xioctl(st->fd, VIDIOC_QBUF, &buf) < 0) {
                break;
            }
        }
        // Thread-owned teardown: STREAMOFF on a wedged USB device can hang
        // in uninterruptible sleep, so it must never run on the UI thread.
        // Best-effort here; close() releases the device either way.
        if (st->fd >= 0) {
            v4l2_buf_type streamType = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            xioctl(st->fd, VIDIOC_STREAMOFF, &streamType);
            for (auto& b : st->buffers) {
                if (b.start && b.start != MAP_FAILED) {
                    munmap(b.start, b.length);
                }
            }
            st->buffers.clear();
            close(st->fd);
            st->fd = -1;
        }
        LOGW("capture thread exited (%ux%u %s)", w, h,
             s2p::WideToUtf8(ToString(capFmt)).c_str());
        st->running.store(false, std::memory_order_release);
        // Last state update: stop()/start()/dtor only join after this store.
        st->workerAlive.store(false, std::memory_order_release);
    });

    return true;
}

void VideoCapture::stop() {
    if (!impl_) return;
    auto& st = impl_->state;
    st->running.store(false, std::memory_order_release);
    st->latestHasPicture.store(false, std::memory_order_release);
    st->lastSampleQpcAtomic.store(0, std::memory_order_release);
    st->lastPictureQpc.store(0, std::memory_order_release);
    st->stopRequested.store(true, std::memory_order_release);
    // Bounded wait: never block the UI thread on a worker stuck in a dead
    // USB ioctl. A live worker keeps owning the fd and tears it down itself;
    // the next start()/stop() reaps it once it exits.
    for (int i = 0; i < 100 && st->workerAlive.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    TryReapWorker();
    if (st->workerAlive.load(std::memory_order_acquire)) {
        LOGW("VideoCapture::stop() timed out waiting for worker (500 ms); worker still exiting");
    } else if (st->fd >= 0) {
        // No worker ever owned this fd (start() failed before spawning the
        // thread): nothing ever streamed, so close() cannot hang.
        for (auto& b : st->buffers) {
            if (b.start && b.start != MAP_FAILED) {
                munmap(b.start, b.length);
            }
        }
        st->buffers.clear();
        close(st->fd);
        st->fd = -1;
    }
}

bool VideoCapture::acquireLatestFrame(uint64_t lastSeq, CapturedFrame& outFrame) {
    if (!impl_) return false;
    auto& st = impl_->state;
    if (st->latestSeq.load(std::memory_order_acquire) <= lastSeq) {
        return false;
    }
    std::lock_guard<std::mutex> lk(st->frameMutex);
    if (st->backFrame.sequence <= lastSeq || st->backFrame.data.empty()) {
        return false;
    }
    outFrame.sequence = st->backFrame.sequence;
    outFrame.qpcTimestamp = st->backFrame.qpcTimestamp;
    outFrame.width = st->backFrame.width;
    outFrame.height = st->backFrame.height;
    outFrame.stride = st->backFrame.stride;
    outFrame.format = st->backFrame.format;
    outFrame.hasPicture = st->backFrame.hasPicture;
    outFrame.data = st->backFrame.data;
    return true;
}

CaptureModeInfo VideoCapture::activeMode() const {
    if (!impl_) return {};
    std::lock_guard<std::mutex> lk(impl_->state->frameMutex);
    return impl_->state->activeMode;
}

std::wstring VideoCapture::lastError() const {
    if (!impl_) return {};
    std::lock_guard<std::mutex> lk(impl_->state->frameMutex);
    return impl_->state->lastError;
}
