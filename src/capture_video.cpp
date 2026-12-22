#include "capture_video.h"

#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>
#include <wrl/client.h>
#include <avrt.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>

using Microsoft::WRL::ComPtr;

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

static CapturePixelFormat SubtypeToFormat(const GUID& sub) {
    if (sub == MFVideoFormat_NV12)   return CapturePixelFormat::NV12;
    if (sub == MFVideoFormat_YUY2)   return CapturePixelFormat::YUY2;
    if (sub == MFVideoFormat_P010)   return CapturePixelFormat::P010;
    if (sub == MFVideoFormat_RGB32 || sub == MFVideoFormat_ARGB32) return CapturePixelFormat::BGRA32;
    if (sub == MFVideoFormat_RGB24)  return CapturePixelFormat::BGR24;
    if (sub == MFVideoFormat_MJPG)   return CapturePixelFormat::MJPG_To_NV12;
    return CapturePixelFormat::Unknown;
}

static int FormatPriority(CapturePixelFormat f) {
    // Prefer uncompressed 4:2:2 YUY2 > 10-bit P010 > 4:2:0 NV12 > RGB > MJPEG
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

class VideoCapture::ReaderCallback : public IMFSourceReaderCallback {
public:
    explicit ReaderCallback(VideoCapture* owner) : owner_(owner), refCount_(1) {}

    STDMETHODIMP QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == __uuidof(IUnknown) || riid == __uuidof(IMFSourceReaderCallback)) {
            *ppv = static_cast<IMFSourceReaderCallback*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }

    STDMETHODIMP_(ULONG) AddRef() override {
        return InterlockedIncrement(&refCount_);
    }

    STDMETHODIMP_(ULONG) Release() override {
        ULONG c = InterlockedDecrement(&refCount_);
        if (c == 0) delete this;
        return c;
    }

    STDMETHODIMP OnReadSample(HRESULT hrStatus, DWORD dwStreamIndex, DWORD dwStreamFlags,
                              LONGLONG llTimestamp, IMFSample* pSample) override {
        VideoCapture* o = nullptr;
        {
            std::lock_guard<std::mutex> lk(cbMutex_);
            o = owner_;
            if (!o) return S_OK;
            ++inFlight_;
        }
        o->onSample(hrStatus, dwStreamIndex, dwStreamFlags, llTimestamp, pSample);
        {
            std::lock_guard<std::mutex> lk(cbMutex_);
            --inFlight_;
            if (inFlight_ == 0 && !owner_) {
                cbCv_.notify_all();
            }
        }
        return S_OK;
    }

    STDMETHODIMP OnFlush(DWORD) override { return S_OK; }
    STDMETHODIMP OnEvent(DWORD, IMFMediaEvent*) override { return S_OK; }

    void detach() {
        std::unique_lock<std::mutex> lk(cbMutex_);
        owner_ = nullptr;
        cbCv_.wait(lk, [this] { return inFlight_ == 0; });
    }

private:
    std::mutex cbMutex_;
    std::condition_variable cbCv_;
    VideoCapture* owner_ = nullptr;
    int inFlight_ = 0;
    LONG refCount_;
};

struct VideoCapture::Impl {
    ComPtr<IMFMediaSource> source;
    ComPtr<IMFSourceReader> reader;
    ComPtr<ReaderCallback> callback;
    CapturePixelFormat outputFormat = CapturePixelFormat::Unknown;
    uint32_t width = 0;
    uint32_t height = 0;
    HANDLE stopEvent = nullptr;
};

VideoCapture::VideoCapture() : impl_(new Impl()) {
    LARGE_INTEGER f{};
    QueryPerformanceFrequency(&f);
    qpcFreq_ = f.QuadPart > 0 ? f.QuadPart : 10000000;
}

VideoCapture::~VideoCapture() {
    stop();
    delete impl_;
    impl_ = nullptr;
}

std::vector<CaptureDeviceInfo> VideoCapture::enumerateDevices() {
    std::vector<CaptureDeviceInfo> out;
    ComPtr<IMFAttributes> attrs;
    if (FAILED(MFCreateAttributes(&attrs, 1))) return out;
    if (FAILED(attrs->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID))) {
        return out;
    }

    IMFActivate** devices = nullptr;
    UINT32 count = 0;
    if (FAILED(MFEnumDeviceSources(attrs.Get(), &devices, &count))) return out;

    for (UINT32 i = 0; i < count; ++i) {
        WCHAR* name = nullptr;
        UINT32 nameLen = 0;
        WCHAR* sym = nullptr;
        UINT32 symLen = 0;
        CaptureDeviceInfo info;
        if (SUCCEEDED(devices[i]->GetAllocatedString(MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, &name, &nameLen)) && name) {
            info.friendlyName = name;
            CoTaskMemFree(name);
        }
        if (SUCCEEDED(devices[i]->GetAllocatedString(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK, &sym, &symLen)) && sym) {
            info.symbolicLink = sym;
            CoTaskMemFree(sym);
        }
        if (!info.symbolicLink.empty()) {
            out.push_back(std::move(info));
        }
        devices[i]->Release();
    }
    CoTaskMemFree(devices);
    return out;
}

std::vector<CaptureModeInfo> VideoCapture::enumerateModes(const std::wstring& symbolicLink) {
    std::vector<CaptureModeInfo> modes;

    ComPtr<IMFAttributes> attrs;
    if (FAILED(MFCreateAttributes(&attrs, 2))) return modes;
    attrs->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID);
    attrs->SetString(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK, symbolicLink.c_str());

    ComPtr<IMFMediaSource> source;
    if (FAILED(MFCreateDeviceSource(attrs.Get(), &source))) return modes;

    ComPtr<IMFSourceReader> reader;
    if (FAILED(MFCreateSourceReaderFromMediaSource(source.Get(), nullptr, &reader))) {
        source->Shutdown();
        return modes;
    }

    for (DWORD idx = 0; ; ++idx) {
        ComPtr<IMFMediaType> mt;
        HRESULT hr = reader->GetNativeMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, idx, &mt);
        if (hr == MF_E_NO_MORE_TYPES) break;
        if (FAILED(hr) || !mt) continue;

        GUID sub{};
        if (FAILED(mt->GetGUID(MF_MT_SUBTYPE, &sub))) continue;
        CapturePixelFormat fmt = SubtypeToFormat(sub);
        if (fmt == CapturePixelFormat::Unknown) continue;

        UINT32 w = 0, h = 0, fpsN = 0, fpsD = 1;
        if (FAILED(MFGetAttributeSize(mt.Get(), MF_MT_FRAME_SIZE, &w, &h))) continue;
        if (FAILED(MFGetAttributeRatio(mt.Get(), MF_MT_FRAME_RATE, &fpsN, &fpsD)) || fpsD == 0) {
            fpsN = 60; fpsD = 1;
        }
        if (w < 1280 || h < 720) continue;

        // Deduplicate exact same (w, h, round(fps), fmt)
        double fpsVal = static_cast<double>(fpsN) / static_cast<double>(fpsD);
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
        mi.fpsNum = fpsN;
        mi.fpsDen = fpsD;
        mi.format = fmt;
        mi.nativeStreamIndex = MF_SOURCE_READER_FIRST_VIDEO_STREAM;
        mi.nativeMediaTypeIndex = idx;
        mi.subtype = sub;

        wchar_t buf[128]{};
        if (std::abs(fpsVal - std::round(fpsVal)) < 0.05) {
            swprintf_s(buf, L"%ux%u @ %.0f fps (%s)", w, h, std::round(fpsVal), ToString(fmt));
        } else {
            swprintf_s(buf, L"%ux%u @ %.2f fps (%s)", w, h, fpsVal, ToString(fmt));
        }
        mi.label = buf;
        modes.push_back(std::move(mi));
    }

    reader.Reset();
    source->Shutdown();

    // Sort nicely: highest resolution first, then highest fps, then best pixel format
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
    // Score modes for Switch 2 play: favor 4K 60 first (4K -> 4K AI Native AA), then 1440p60 / 1080p60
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
                    // High byte of 16-bit little-endian P010 sample maps cleanly to 8-bit [0..255]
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
            if (Y <= 8 && dU <= 4 && dV <= 4) {
                pureBlack++;
            }
            if (dU > 8 || dV > 8) {
                colored++;
            }
            if (Y > 22 || dU > 10 || dV > 10) {
                active++;
            }
            total++;
        }
    }

    if (total == 0) return m;

    const int lumaSpan = std::max(0, maxY - minY);
    const int chromaSpan = std::max(std::max(0, maxU - minU), std::max(0, maxV - minV));
    const bool isBlack = (active < 3) && (lumaSpan <= 6) && (chromaSpan <= 6);
    const bool isSolidColor = (lumaSpan <= 4) && (chromaSpan <= 4);
    // Capture card hardware "No Signal" OSD banner (e.g. AVerMedia GC553G2 white box/text on pure Y=0 black, 0% color)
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

    auto setLastError = [&](std::wstring err) {
        std::lock_guard<std::mutex> lk(frameMutex_);
        lastError_ = std::move(err);
    };

    {
        std::lock_guard<std::mutex> lk(frameMutex_);
        lastError_.clear();
        activeMode_ = mode;
    }

    ComPtr<IMFAttributes> devAttrs;
    HRESULT hr = MFCreateAttributes(&devAttrs, 2);
    if (FAILED(hr)) {
        setLastError(L"Failed to create MF device attributes");
        return false;
    }
    devAttrs->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID);
    devAttrs->SetString(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK, symbolicLink.c_str());

    hr = MFCreateDeviceSource(devAttrs.Get(), &impl_->source);
    if (FAILED(hr)) {
        setLastError(L"Could not open capture device (may be in use by OBS/RECentral)");
        return false;
    }

    impl_->callback.Attach(new ReaderCallback(this));

    ComPtr<IMFAttributes> readerAttrs;
    hr = MFCreateAttributes(&readerAttrs, 4);
    if (FAILED(hr) || !readerAttrs) {
        setLastError(L"Failed to create Media Foundation reader attributes");
        stop();
        return false;
    }
    readerAttrs->SetUnknown(MF_SOURCE_READER_ASYNC_CALLBACK, impl_->callback.Get());
    readerAttrs->SetUINT32(MF_LOW_LATENCY, TRUE);
    // Enable video processing only when MJPEG needs decoding to NV12
    bool isMjpg = (mode.format == CapturePixelFormat::MJPG_To_NV12);
    readerAttrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, isMjpg ? TRUE : FALSE);
    readerAttrs->SetUINT32(MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, TRUE);

    hr = MFCreateSourceReaderFromMediaSource(impl_->source.Get(), readerAttrs.Get(), &impl_->reader);
    if (FAILED(hr)) {
        setLastError(L"Failed to create Media Foundation SourceReader");
        stop();
        return false;
    }

    // Set exact native media type first
    ComPtr<IMFMediaType> nativeType;
    hr = impl_->reader->GetNativeMediaType(mode.nativeStreamIndex, mode.nativeMediaTypeIndex, &nativeType);
    if (SUCCEEDED(hr) && nativeType) {
        if (isMjpg) {
            // Configure native input as MJPG, then ask reader to decode to NV12
            hr = impl_->reader->SetCurrentMediaType(mode.nativeStreamIndex, nullptr, nativeType.Get());
            if (SUCCEEDED(hr)) {
                ComPtr<IMFMediaType> outType;
                hr = MFCreateMediaType(&outType);
                if (SUCCEEDED(hr) && outType) {
                    outType->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
                    outType->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_NV12);
                    MFSetAttributeSize(outType.Get(), MF_MT_FRAME_SIZE, mode.width, mode.height);
                    MFSetAttributeRatio(outType.Get(), MF_MT_FRAME_RATE, mode.fpsNum, mode.fpsDen);
                    hr = impl_->reader->SetCurrentMediaType(mode.nativeStreamIndex, nullptr, outType.Get());
                    impl_->outputFormat = CapturePixelFormat::NV12;
                }
            }
        } else {
            hr = impl_->reader->SetCurrentMediaType(mode.nativeStreamIndex, nullptr, nativeType.Get());
            impl_->outputFormat = mode.format;
        }
    }

    if (FAILED(hr)) {
        setLastError(L"Failed to apply selected capture resolution/format");
        stop();
        return false;
    }

    // Query actual negotiated media type
    ComPtr<IMFMediaType> currentType;
    if (SUCCEEDED(impl_->reader->GetCurrentMediaType(mode.nativeStreamIndex, &currentType)) && currentType) {
        UINT32 w = mode.width, h = mode.height;
        MFGetAttributeSize(currentType.Get(), MF_MT_FRAME_SIZE, &w, &h);
        GUID sub{};
        if (SUCCEEDED(currentType->GetGUID(MF_MT_SUBTYPE, &sub))) {
            CapturePixelFormat negotiated = SubtypeToFormat(sub);
            if (negotiated != CapturePixelFormat::Unknown && negotiated != CapturePixelFormat::MJPG_To_NV12) {
                impl_->outputFormat = negotiated;
            }
        }
        impl_->width = w;
        impl_->height = h;
    } else {
        impl_->width = mode.width;
        impl_->height = mode.height;
    }

    lastSampleQpc_ = 0;
    lastProbeQpc_ = 0;
    lastSampleQpcAtomic_.store(0, std::memory_order_release);
    lastPictureQpc_.store(0, std::memory_order_release);
    latestHasPicture_.store(false, std::memory_order_release);
    smoothedIntervalSec_.store(1.0 / std::max(1.0, mode.fps()), std::memory_order_relaxed);
    measuredFps_.store(0.0, std::memory_order_relaxed);
    running_.store(true, std::memory_order_release);

    hr = impl_->reader->ReadSample(MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, nullptr, nullptr, nullptr, nullptr);
    if (FAILED(hr)) {
        setLastError(L"Failed to start video stream read");
        stop();
        return false;
    }

    return true;
}

bool VideoCapture::TryReapWorker() {
    // Windows teardown is synchronous (Media Foundation); nothing to reap.
    return true;
}

void VideoCapture::stop() {
    running_.store(false, std::memory_order_release);
    latestHasPicture_.store(false, std::memory_order_release);
    lastSampleQpcAtomic_.store(0, std::memory_order_release);
    lastPictureQpc_.store(0, std::memory_order_release);
    if (impl_) {
        if (impl_->callback) {
            impl_->callback->detach();
        }
        if (impl_->reader) {
            impl_->reader->Flush(MF_SOURCE_READER_ALL_STREAMS);
            impl_->reader.Reset();
        }
        if (impl_->source) {
            impl_->source->Shutdown();
            impl_->source.Reset();
        }
        impl_->callback.Reset();
    }
}

void VideoCapture::onSample(HRESULT hrStatus, DWORD, DWORD dwStreamFlags, LONGLONG, void* pSampleVoid) {
    if (!running_.load(std::memory_order_acquire)) return;

    IMFSample* pSample = static_cast<IMFSample*>(pSampleVoid);
    if (SUCCEEDED(hrStatus) && pSample && !(dwStreamFlags & MF_SOURCE_READERF_STREAMTICK)) {
        LARGE_INTEGER now{};
        QueryPerformanceCounter(&now);

        if (lastSampleQpc_ != 0) {
            double dt = static_cast<double>(now.QuadPart - lastSampleQpc_) / static_cast<double>(qpcFreq_);
            if (dt > 0.002 && dt < 0.25) {
                double prev = smoothedIntervalSec_.load(std::memory_order_relaxed);
                double smoothed = prev * 0.85 + dt * 0.15;
                smoothedIntervalSec_.store(smoothed, std::memory_order_relaxed);
                measuredFps_.store(1.0 / smoothed, std::memory_order_relaxed);
            }
        }
        lastSampleQpc_ = now.QuadPart;
        lastSampleQpcAtomic_.store(now.QuadPart, std::memory_order_release);

        const bool inStandby = standbyMode_.load(std::memory_order_acquire);
        const double sinceProbe = (lastProbeQpc_ == 0)
            ? 1.0
            : static_cast<double>(now.QuadPart - lastProbeQpc_) / static_cast<double>(qpcFreq_);
        const bool shouldProbe = (sinceProbe >= (inStandby ? 0.15 : 0.12));

        // In standby mode with no picture signal, skip locking/copying most frames (~0.1% CPU)
        if (!inStandby || shouldProbe || latestHasPicture_.load(std::memory_order_acquire)) {
            ComPtr<IMFMediaBuffer> mediaBuf;
            if (SUCCEEDED(pSample->ConvertToContiguousBuffer(&mediaBuf)) && mediaBuf) {
                ComPtr<IMF2DBuffer> buf2d;
                BYTE* srcPtr = nullptr;
                LONG pitch = 0;
                DWORD curLen = 0;
                bool locked2d = false;

                const uint32_t w = impl_->width;
                const uint32_t h = impl_->height;
                const CapturePixelFormat fmt = impl_->outputFormat;

                if (SUCCEEDED(mediaBuf.As(&buf2d)) && buf2d) {
                    if (SUCCEEDED(buf2d->Lock2D(&srcPtr, &pitch))) {
                        locked2d = true;
                    }
                }
                if (!locked2d) {
                    DWORD maxLen = 0;
                    if (SUCCEEDED(mediaBuf->Lock(&srcPtr, &maxLen, &curLen))) {
                        switch (fmt) {
                            case CapturePixelFormat::NV12:   pitch = static_cast<LONG>(w); break;
                            case CapturePixelFormat::YUY2:   pitch = static_cast<LONG>(w * 2); break;
                            case CapturePixelFormat::P010:   pitch = static_cast<LONG>(w * 2); break;
                            case CapturePixelFormat::BGRA32: pitch = static_cast<LONG>(w * 4); break;
                            case CapturePixelFormat::BGR24:  pitch = static_cast<LONG>(w * 3); break;
                            default:                         pitch = static_cast<LONG>(w * 4); break;
                        }
                    }
                }

                if (srcPtr && w > 0 && h > 0) {
                    uint32_t absPitch = static_cast<uint32_t>(pitch < 0 ? -pitch : pitch);
                    uint32_t totalRows = h;
                    if (fmt == CapturePixelFormat::NV12 || fmt == CapturePixelFormat::P010) {
                        totalRows = h + h / 2;
                    }
                    size_t neededBytes = static_cast<size_t>(absPitch) * totalRows;
                    size_t availBytes = (!locked2d && curLen > 0) ? static_cast<size_t>(curLen) : neededBytes;

                    bool hasPic = latestHasPicture_.load(std::memory_order_relaxed);
                    if (shouldProbe) {
                        SignalMetrics sm = analyzeFrame(srcPtr, availBytes, w, h,
                                                        static_cast<int32_t>(pitch), fmt);
                        hasPic = sm.hasPicture;
                        latestHasPicture_.store(hasPic, std::memory_order_release);
                        if (hasPic) {
                            lastPictureQpc_.store(now.QuadPart, std::memory_order_release);
                        }
                        lastProbeQpc_ = now.QuadPart;
                    }

                    // Only copy the full multi-megabyte frame buffer if active OR a picture was detected
                    if (!inStandby || hasPic) {
                        std::lock_guard<std::mutex> lk(frameMutex_);
                        backFrame_.width = w;
                        backFrame_.height = h;
                        backFrame_.stride = absPitch;
                        backFrame_.format = fmt;
                        backFrame_.hasPicture = hasPic;
                        backFrame_.qpcTimestamp = now.QuadPart;
                        if (backFrame_.data.size() != neededBytes) {
                            backFrame_.data.resize(neededBytes);
                        }

                        if (pitch >= 0) {
                            if (!locked2d && curLen > 0 && curLen < neededBytes) {
                                std::memcpy(backFrame_.data.data(), srcPtr, curLen);
                            } else {
                                std::memcpy(backFrame_.data.data(), srcPtr, neededBytes);
                            }
                        } else {
                            // Bottom-up DIB (RGB24/RGB32 occasionally): flip vertically while copying
                            for (uint32_t y = 0; y < totalRows; ++y) {
                                const BYTE* srcRow = srcPtr + static_cast<ptrdiff_t>(y) * pitch;
                                std::memcpy(backFrame_.data.data() + static_cast<size_t>(totalRows - 1 - y) * absPitch,
                                            srcRow, absPitch);
                            }
                        }
                        uint64_t nextSeq = latestSeq_.load(std::memory_order_relaxed) + 1;
                        backFrame_.sequence = nextSeq;
                        latestSeq_.store(nextSeq, std::memory_order_release);
                    }

                    if (locked2d) buf2d->Unlock2D();
                    else mediaBuf->Unlock();
                }
            }
        }
    }

    ComPtr<IMFSourceReader> reader = impl_ ? impl_->reader : nullptr;
    if (running_.load(std::memory_order_acquire) && reader) {
        reader->ReadSample(MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, nullptr, nullptr, nullptr, nullptr);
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
    outFrame.data = backFrame_.data;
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
