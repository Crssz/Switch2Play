#include "capture_video.h"
#include <mfapi.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>

static void SampleYuvStats(const CapturedFrame& f) {
    if (f.data.empty() || f.width == 0 || f.height == 0) return;

    const int gx = 16, gy = 9;
    double sumY = 0, sumY2 = 0, sumU = 0, sumV = 0;
    int minY = 255, maxY = 0;
    int minU = 255, maxU = 0;
    int minV = 255, maxV = 0;
    int count = 0;

    for (int j = 0; j < gy; ++j) {
        uint32_t y = (uint32_t)((j + 0.5) * f.height / gy);
        for (int i = 0; i < gx; ++i) {
            uint32_t x = (uint32_t)((i + 0.5) * f.width / gx);
            int Y = 0, U = 128, V = 128;
            if (f.format == CapturePixelFormat::NV12) {
                size_t yOff = (size_t)y * f.stride + x;
                size_t uvOff = (size_t)(f.height + y / 2) * f.stride + (x & ~1u);
                if (uvOff + 1 < f.data.size()) {
                    Y = f.data[yOff];
                    U = f.data[uvOff];
                    V = f.data[uvOff + 1];
                }
            } else if (f.format == CapturePixelFormat::YUY2) {
                size_t off = (size_t)y * f.stride + (x & ~1u) * 2;
                if (off + 3 < f.data.size()) {
                    Y = f.data[off + ((x & 1u) ? 2 : 0)];
                    U = f.data[off + 1];
                    V = f.data[off + 3];
                }
            } else if (f.format == CapturePixelFormat::P010) {
                size_t yOff = (size_t)y * f.stride + x * 2;
                size_t uvOff = (size_t)(f.height + y / 2) * f.stride + (x & ~1u) * 2;
                if (uvOff + 3 < f.data.size()) {
                    Y = f.data[yOff + 1];
                    U = f.data[uvOff + 1];
                    V = f.data[uvOff + 3];
                }
            } else if (f.format == CapturePixelFormat::BGRA32) {
                size_t off = (size_t)y * f.stride + x * 4;
                if (off + 2 < f.data.size()) {
                    int B = f.data[off], G = f.data[off + 1], R = f.data[off + 2];
                    Y = (77 * R + 150 * G + 29 * B) >> 8;
                    U = ((-43 * R - 85 * G + 128 * B) >> 8) + 128;
                    V = ((128 * R - 107 * G - 21 * B) >> 8) + 128;
                }
            }
            sumY += Y; sumY2 += Y * Y;
            sumU += U; sumV += V;
            minY = std::min(minY, Y); maxY = std::max(maxY, Y);
            minU = std::min(minU, U); maxU = std::max(maxU, U);
            minV = std::min(minV, V); maxV = std::max(maxV, V);
            count++;
        }
    }
    double meanY = sumY / std::max(count, 1);
    double varY = sumY2 / std::max(count, 1) - meanY * meanY;
    double stdY = std::sqrt(std::max(0.0, varY));
    wprintf(L"  Frame #%llu (%ux%u %s): Y[min=%d max=%d mean=%.1f std=%.2f] U[%d..%d mean=%.1f] V[%d..%d mean=%.1f]\n",
            (unsigned long long)f.sequence, f.width, f.height, ToString(f.format),
            minY, maxY, meanY, stdY, minU, maxU, sumU / count, minV, maxV, sumV / count);
    SignalMetrics sm = VideoCapture::analyzeFrame(f);
    wprintf(L"    Analyzer -> hasPicture=%s (Y=%u..%u span=%u chromaSpan=%u active=%u/%u black=%u color=%u)\n",
            sm.hasPicture ? L"YES" : (sm.isNoSignalBanner ? L"NO (No-Signal OSD banner)" : L"NO (blank/no-signal)"),
            sm.minY, sm.maxY, sm.lumaSpan, sm.chromaSpan, sm.activeSamples, sm.totalSamples,
            sm.pureBlackSamples, sm.coloredSamples);
}

int main(int argc, char** argv) {
    bool probeSignal = false;
    int forcedMode = -1;
    int probeSec = 2;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--signal") == 0) probeSignal = true;
        else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) forcedMode = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--sec") == 0 && i + 1 < argc) probeSec = std::clamp(std::atoi(argv[++i]), 1, 30);
    }

    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    MFStartup(MF_VERSION);

    auto devices = VideoCapture::enumerateDevices();
    wprintf(L"Found %zu video capture device(s):\n", devices.size());
    for (size_t i = 0; i < devices.size(); ++i) {
        wprintf(L"  [%zu] %s\n", i, devices[i].friendlyName.c_str());
        auto modes = VideoCapture::enumerateModes(devices[i].symbolicLink);
        int best = VideoCapture::chooseBestAutoMode(modes);
        if (forcedMode >= 0 && forcedMode < (int)modes.size()) best = forcedMode;
        wprintf(L"      %zu mode(s) (auto-best index: %d):\n", modes.size(), best);
        if (!probeSignal) {
            for (size_t m = 0; m < modes.size(); ++m) {
                wprintf(L"        %s[%2zu] %s\n", (int)m == best ? L"* " : L"  ", m, modes[m].label.c_str());
            }
        } else if (best >= 0) {
            wprintf(L"      Probing stream on mode [%d] %s for %d seconds...\n", best, modes[best].label.c_str(), probeSec);
            VideoCapture cap;
            if (!cap.start(devices[i].symbolicLink, modes[best])) {
                wprintf(L"      Start failed: %s\n", cap.lastError().c_str());
            } else {
                uint64_t lastSeq = 0;
                CapturedFrame f, prev;
                int got = 0;
                for (int t = 0; t < probeSec * 100; ++t) {
                    if (cap.acquireLatestFrame(lastSeq, f)) {
                        lastSeq = f.sequence;
                        got++;
                        if (got <= 3 || got % 60 == 0) {
                            SampleYuvStats(f);
                            if (!prev.data.empty() && prev.data.size() == f.data.size()) {
                                int diffPts = 0;
                                double sumDiff = 0;
                                size_t step = std::max<size_t>(1, (size_t)f.width * f.height / 1024);
                                int n = 0;
                                for (size_t p = 0; p < (size_t)f.width * f.height && p < f.data.size(); p += step) {
                                    int d = std::abs((int)f.data[p] - (int)prev.data[p]);
                                    if (d > 2) diffPts++;
                                    sumDiff += d;
                                    n++;
                                }
                                wprintf(L"    Delta vs prev: diffPts=%d/%d avgDiff=%.3f\n", diffPts, n, sumDiff / std::max(n, 1));
                            }
                            prev = f;
                        }
                    }
                    Sleep(10);
                }
                wprintf(L"      Total frames received in 2s: %d (measured %.1f fps)\n", got, cap.measuredFps());
                cap.stop();
            }
        }
    }

    MFShutdown();
    CoUninitialize();
    return 0;
}
