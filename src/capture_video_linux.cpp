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
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

namespace {

int xioctl(int fd, unsigned long request, void* arg) {
    int r;
    do {
        r = ioctl(fd, request, arg);
    } while (r == -1 && errno == EINTR);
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

struct VideoCapture::Impl {
    int fd = -1;
    std::vector<MappedBuffer> buffers;
    std::thread captureThread;
    std::atomic<bool> stopRequested{false};
};

VideoCapture::VideoCapture() : impl_(new Impl()) {
    qpcFreq_ = s2p::MonotonicTimeFreq();
}

VideoCapture::~VideoCapture() {
    stop();
    delete impl_;
    impl_ = nullptr;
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

    v4l2_fmtdesc fdesc{};
    fdesc.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    for (fdesc.index = 0; xioctl(fd, VIDIOC_ENUM_FMT, &fdesc) == 0; ++fdesc.index) {
        CapturePixelFormat fmt = V4l2ToFormat(fdesc.pixelformat);
        if (fmt == CapturePixelFormat::Unknown) continue;

        v4l2_frmsizeenum fsize{};
        fsize.pixel_format = fdesc.pixelformat;
        for (fsize.index = 0; xioctl(fd, VIDIOC_ENUM_FRAMESIZES, &fsize) == 0; ++fsize.index) {
            if (fsize.type != V4L2_FRMSIZE_TYPE_DISCRETE) continue;
            uint32_t w = fsize.discrete.width;
            uint32_t h = fsize.discrete.height;
            if (w < 1280 || h < 720) continue;

            v4l2_frmivalenum fival{};
            fival.pixel_format = fdesc.pixelformat;
            fival.width = w;
            fival.height = h;
            bool anyInterval = false;
            for (fival.index = 0; xioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, &fival) == 0; ++fival.index) {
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

    auto rowPtr = [&](uint32_t row) -> const uint8_t* {
        if (pitch >= 0) {
            size_t off = static_cast<size_t>(row) * static_cast<size_t>(pitch);
            if (dataSize > 0 && off >= dataSize) return nullptr;
            return data + off;
        } else {
            return data + static_cast<ptrdiff_t>(row) * static_cast<ptrdiff_t>(pitch);
        }
    };
    const uint32_t absPitch = static_cast<uint32_t>(pitch < 0 ? -pitch : pitch);

    for (int j = 0; j < gy; ++j) {
        uint32_t y = static_cast<uint32_t>(((j + 0.5) * 0.98 + 0.01 * gy) * height / gy);
        y = std::min(y, height - 1);
        const uint8_t* yRow = rowPtr(y);
        if (!yRow) continue;

        const uint8_t* uvRow = nullptr;
        if (fmt == CapturePixelFormat::NV12 || fmt == CapturePixelFormat::P010) {
            uvRow = rowPtr(height + y / 2);
            if (!uvRow) continue;
        }

        for (int i = 0; i < gx; ++i) {
            uint32_t x = static_cast<uint32_t>(((i + 0.5) * 0.98 + 0.01 * gx) * width / gx);
            x = std::min(x, width - 1);

            int Y = 0, U = 128, V = 128;
            switch (fmt) {
                case CapturePixelFormat::NV12: {
                    uint32_t uvX = x & ~1u;
                    if (x >= absPitch || uvX + 1 >= absPitch) continue;
                    Y = yRow[x];
                    U = uvRow[uvX];
                    V = uvRow[uvX + 1];
                    break;
                }
                case CapturePixelFormat::YUY2: {
                    uint32_t off = (x & ~1u) * 2;
                    if (off + 3 >= absPitch) continue;
                    Y = yRow[off + ((x & 1u) ? 2 : 0)];
                    U = yRow[off + 1];
                    V = yRow[off + 3];
                    break;
                }
                case CapturePixelFormat::P010: {
                    uint32_t yOff = x * 2;
                    uint32_t uvOff = (x & ~1u) * 2;
                    if (yOff + 1 >= absPitch || uvOff + 3 >= absPitch) continue;
                    Y = yRow[yOff + 1];
                    U = uvRow[uvOff + 1];
                    V = uvRow[uvOff + 3];
                    break;
                }
                case CapturePixelFormat::BGRA32: {
                    uint32_t off = x * 4;
                    if (off + 2 >= absPitch) continue;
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
                    if (off + 2 >= absPitch) continue;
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

    {
        std::lock_guard<std::mutex> lk(frameMutex_);
        lastError_.clear();
        activeMode_ = mode;
    }

    std::string devPath = s2p::WideToUtf8(symbolicLink);
    int fd = open(devPath.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) {
        lastError_ = L"Could not open V4L2 capture device (check permissions or if busy)";
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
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
        lastError_ = L"VIDIOC_S_FMT failed for requested capture mode";
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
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

    {
        std::lock_guard<std::mutex> lk(frameMutex_);
        activeMode_.width = fmt.fmt.pix.width;
        activeMode_.height = fmt.fmt.pix.height;
        CapturePixelFormat actualFmt = V4l2ToFormat(fmt.fmt.pix.pixelformat);
        if (actualFmt != CapturePixelFormat::Unknown) {
            activeMode_.format = actualFmt;
        }
        activeMode_.v4l2PixelFormat = fmt.fmt.pix.pixelformat;
    }

    uint32_t stride = fmt.fmt.pix.bytesperline;
    if (stride == 0) {
        switch (activeMode_.format) {
            case CapturePixelFormat::NV12:   stride = activeMode_.width; break;
            case CapturePixelFormat::YUY2:   stride = activeMode_.width * 2; break;
            case CapturePixelFormat::P010:   stride = activeMode_.width * 2; break;
            case CapturePixelFormat::BGRA32: stride = activeMode_.width * 4; break;
            case CapturePixelFormat::BGR24:  stride = activeMode_.width * 3; break;
            default: stride = activeMode_.width; break;
        }
    }

    v4l2_requestbuffers req{};
    req.count = 4;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
        lastError_ = L"VIDIOC_REQBUFS failed";
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
        close(fd);
        return false;
    }

    impl_->fd = fd;
    impl_->buffers.resize(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (xioctl(fd, VIDIOC_QUERYBUF, &buf) < 0) {
            lastError_ = L"VIDIOC_QUERYBUF failed";
            LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
            stop();
            return false;
        }
        void* mapped = mmap(nullptr, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, buf.m.offset);
        if (mapped == MAP_FAILED) {
            lastError_ = L"mmap failed on V4L2 buffer";
            LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
            stop();
            return false;
        }
        impl_->buffers[i].start = mapped;
        impl_->buffers[i].length = buf.length;

        if (xioctl(fd, VIDIOC_QBUF, &buf) < 0) {
            lastError_ = L"VIDIOC_QBUF failed";
            LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
            stop();
            return false;
        }
    }

    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_STREAMON, &type) < 0) {
        lastError_ = L"VIDIOC_STREAMON failed";
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
        stop();
        return false;
    }

    latestSeq_.store(0, std::memory_order_release);
    measuredFps_.store(0.0, std::memory_order_relaxed);
    smoothedIntervalSec_.store(1.0 / std::max(mode.fps(), 1.0), std::memory_order_relaxed);
    latestHasPicture_.store(false, std::memory_order_release);
    lastSampleQpcAtomic_.store(0, std::memory_order_release);
    lastPictureQpc_.store(0, std::memory_order_release);
    lastSampleQpc_ = 0;
    lastProbeQpc_ = 0;
    running_.store(true, std::memory_order_release);
    impl_->stopRequested.store(false, std::memory_order_release);

    impl_->captureThread = std::thread([this, stride]() {
        uint32_t w = activeMode_.width;
        uint32_t h = activeMode_.height;
        CapturePixelFormat fmt = activeMode_.format;

        uint32_t expectedBytes = 0;
        switch (fmt) {
            case CapturePixelFormat::NV12:
            case CapturePixelFormat::P010:
                expectedBytes = stride * (h + h / 2);
                break;
            default:
                expectedBytes = stride * h;
                break;
        }

        while (!impl_->stopRequested.load(std::memory_order_acquire)) {
            pollfd pfd{};
            pfd.fd = impl_->fd;
            pfd.events = POLLIN;
            int pr = poll(&pfd, 1, 50);
            if (pr < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (pr == 0 || !(pfd.revents & POLLIN)) continue;

            v4l2_buffer buf{};
            buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            buf.memory = V4L2_MEMORY_MMAP;
            if (xioctl(impl_->fd, VIDIOC_DQBUF, &buf) < 0) {
                if (errno == EAGAIN) continue;
                break;
            }

            if (buf.index < impl_->buffers.size() && buf.bytesused > 0) {
                int64_t now = s2p::MonotonicTimeNow();
                lastSampleQpcAtomic_.store(now, std::memory_order_release);
                if (lastSampleQpc_ != 0) {
                    double dt = static_cast<double>(now - lastSampleQpc_) / static_cast<double>(qpcFreq_);
                    if (dt > 0.001 && dt < 0.5) {
                        double prev = smoothedIntervalSec_.load(std::memory_order_relaxed);
                        double sm = prev * 0.9 + dt * 0.1;
                        smoothedIntervalSec_.store(sm, std::memory_order_relaxed);
                        measuredFps_.store(1.0 / sm, std::memory_order_relaxed);
                    }
                }
                lastSampleQpc_ = now;

                const bool standby = standbyMode_.load(std::memory_order_acquire);
                if (standby) {
                    double sinceProbe = (lastProbeQpc_ == 0)
                        ? 1.0
                        : static_cast<double>(now - lastProbeQpc_) / static_cast<double>(qpcFreq_);
                    if (sinceProbe < 0.20) {
                        xioctl(impl_->fd, VIDIOC_QBUF, &buf);
                        continue;
                    }
                    lastProbeQpc_ = now;
                }

                const uint8_t* src = static_cast<const uint8_t*>(impl_->buffers[buf.index].start);
                size_t len = std::min<size_t>(buf.bytesused, impl_->buffers[buf.index].length);
                SignalMetrics sm = analyzeFrame(src, len, w, h, static_cast<int32_t>(stride), fmt);
                latestHasPicture_.store(sm.hasPicture, std::memory_order_release);
                if (sm.hasPicture) {
                    lastPictureQpc_.store(now, std::memory_order_release);
                }

                if (!standby || sm.hasPicture) {
                    size_t copyBytes = std::min<size_t>(len, expectedBytes);
                    std::lock_guard<std::mutex> lk(frameMutex_);
                    backFrame_.sequence = latestSeq_.load(std::memory_order_relaxed) + 1;
                    backFrame_.qpcTimestamp = now;
                    backFrame_.width = w;
                    backFrame_.height = h;
                    backFrame_.stride = stride;
                    backFrame_.format = fmt;
                    backFrame_.hasPicture = sm.hasPicture;
                    backFrame_.data.resize(copyBytes);
                    std::memcpy(backFrame_.data.data(), src, copyBytes);
                    latestSeq_.store(backFrame_.sequence, std::memory_order_release);
                }
            }

            if (xioctl(impl_->fd, VIDIOC_QBUF, &buf) < 0) {
                break;
            }
        }
        LOGW("capture thread exited (%ux%u %s)", activeMode_.width, activeMode_.height,
             s2p::WideToUtf8(ToString(activeMode_.format)).c_str());
        running_.store(false, std::memory_order_release);
    });

    return true;
}

void VideoCapture::stop() {
    running_.store(false, std::memory_order_release);
    if (!impl_) return;

    impl_->stopRequested.store(true, std::memory_order_release);
    if (impl_->captureThread.joinable()) {
        impl_->captureThread.join();
    }
    if (impl_->fd >= 0) {
        v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        xioctl(impl_->fd, VIDIOC_STREAMOFF, &type);
        for (auto& b : impl_->buffers) {
            if (b.start && b.start != MAP_FAILED) {
                munmap(b.start, b.length);
            }
        }
        impl_->buffers.clear();
        close(impl_->fd);
        impl_->fd = -1;
    }
}

bool VideoCapture::acquireLatestFrame(uint64_t lastSeq, CapturedFrame& outFrame) {
    if (latestSeq_.load(std::memory_order_acquire) <= lastSeq) {
        return false;
    }
    std::lock_guard<std::mutex> lk(frameMutex_);
    if (backFrame_.sequence <= lastSeq || backFrame_.data.empty()) {
        return false;
    }
    outFrame.sequence = backFrame_.sequence;
    outFrame.qpcTimestamp = backFrame_.qpcTimestamp;
    outFrame.width = backFrame_.width;
    outFrame.height = backFrame_.height;
    outFrame.stride = backFrame_.stride;
    outFrame.format = backFrame_.format;
    outFrame.hasPicture = backFrame_.hasPicture;
    outFrame.data.swap(backFrame_.data);
    return true;
}

CaptureModeInfo VideoCapture::activeMode() const {
    std::lock_guard<std::mutex> lk(frameMutex_);
    return activeMode_;
}

std::wstring VideoCapture::lastError() const {
    std::lock_guard<std::mutex> lk(frameMutex_);
    return lastError_;
}
