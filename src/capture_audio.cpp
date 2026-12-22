#include "capture_audio.h"

#include <mmdeviceapi.h>
#include <audioclient.h>
#include <functiondiscoverykeys_devpkey.h>
#include <avrt.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <cwctype>

using Microsoft::WRL::ComPtr;

static std::wstring ToLowerW(std::wstring s) {
    for (auto& c : s) c = static_cast<wchar_t>(towlower(c));
    return s;
}

static std::wstring GetDeviceFriendlyName(IMMDevice* dev) {
    ComPtr<IPropertyStore> props;
    if (FAILED(dev->OpenPropertyStore(STGM_READ, &props)) || !props) return L"";
    PROPVARIANT pv;
    PropVariantInit(&pv);
    std::wstring name;
    if (SUCCEEDED(props->GetValue(PKEY_Device_FriendlyName, &pv)) && pv.vt == VT_LPWSTR && pv.pwszVal) {
        name = pv.pwszVal;
    }
    PropVariantClear(&pv);
    return name;
}

AudioPassthrough::AudioPassthrough() = default;

AudioPassthrough::~AudioPassthrough() {
    stop();
}

std::vector<AudioDeviceInfo> AudioPassthrough::enumerateCaptureDevices() {
    std::vector<AudioDeviceInfo> list;
    ComPtr<IMMDeviceEnumerator> enumerator;
    if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, IID_PPV_ARGS(&enumerator)))) {
        return list;
    }
    ComPtr<IMMDeviceCollection> col;
    if (FAILED(enumerator->EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE, &col))) {
        return list;
    }
    UINT count = 0;
    col->GetCount(&count);
    for (UINT i = 0; i < count; ++i) {
        ComPtr<IMMDevice> dev;
        if (FAILED(col->Item(i, &dev)) || !dev) continue;
        LPWSTR id = nullptr;
        if (SUCCEEDED(dev->GetId(&id)) && id) {
            AudioDeviceInfo info;
            info.id = id;
            CoTaskMemFree(id);
            info.friendlyName = GetDeviceFriendlyName(dev.Get());
            list.push_back(std::move(info));
        }
    }
    return list;
}

bool AudioPassthrough::start(const std::wstring& preferredCaptureSubstr) {
    stop();
    setLastError(L"");
    activeName_.clear();
    activeId_.clear();

    auto devices = enumerateCaptureDevices();
    if (devices.empty()) {
        setLastError(L"No active audio capture endpoints found");
        return false;
    }

    std::wstring needle = ToLowerW(preferredCaptureSubstr);
    std::wstring chosenId;
    for (const auto& d : devices) {
        std::wstring low = ToLowerW(d.friendlyName);
        if (!needle.empty() && low.find(needle) != std::wstring::npos) {
            chosenId = d.id;
            activeName_ = d.friendlyName;
            break;
        }
    }
    if (chosenId.empty()) {
        // Fallback: search for "avermedia" or "live gamer" or "gc553"
        for (const auto& d : devices) {
            std::wstring low = ToLowerW(d.friendlyName);
            if (low.find(L"live gamer") != std::wstring::npos ||
                low.find(L"avermedia") != std::wstring::npos ||
                low.find(L"gc553") != std::wstring::npos) {
                chosenId = d.id;
                activeName_ = d.friendlyName;
                break;
            }
        }
    }
    if (chosenId.empty()) {
        setLastError(L"AVerMedia audio device not found");
        return false;
    }

    activeId_ = chosenId;
    wantRunning_ = true;
    spawnWorker(activeId_);
    return true;
}

void AudioPassthrough::reapFinished() {
    if (thread_.joinable() && !workerAlive_.load(std::memory_order_acquire)) {
        thread_.join();
    }
}

void AudioPassthrough::spawnWorker(const std::wstring& captureDeviceId) {
    reapFinished();
    if (thread_.joinable()) {
        thread_.join();
    }
    stopRequested_.store(false, std::memory_order_release);
    lastDataMs_.store(0, std::memory_order_relaxed);
    running_.store(true, std::memory_order_release);
    workerAlive_.store(true, std::memory_order_release);
    thread_ = std::thread(&AudioPassthrough::workerLoop, this, captureDeviceId, ++gen_);
}

void AudioPassthrough::restart() {
    if (activeId_.empty()) {
        return;
    }
    setLastError(L"");
    stop();
    wantRunning_ = true;
    spawnWorker(activeId_);
}

void AudioPassthrough::poll() {
    reapFinished();
}

void AudioPassthrough::stop() {
    wantRunning_ = false;
    restartPending_ = false;
    requestWorkerStop();
    if (thread_.joinable()) {
        thread_.join();
    }
    running_.store(false, std::memory_order_release);
}

void AudioPassthrough::workerLoop(std::wstring captureDeviceId, uint32_t gen) {
    const HRESULT hrCoInit = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool comInitialized = SUCCEEDED(hrCoInit);

    DWORD taskIdx = 0;
    HANDLE mmcss = AvSetMmThreadCharacteristicsW(L"Pro Audio", &taskIdx);

    ComPtr<IMMDeviceEnumerator> enumerator;
    ComPtr<IMMDevice> capDev, renDev;
    ComPtr<IAudioClient> capClient, renClient;
    ComPtr<IAudioCaptureClient> capRead;
    ComPtr<IAudioRenderClient> renWrite;
    HANDLE capEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    HANDLE renEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);

    auto cleanup = [&]() {
        if (capClient) capClient->Stop();
        if (renClient) renClient->Stop();
        capRead.Reset(); renWrite.Reset();
        capClient.Reset(); renClient.Reset();
        capDev.Reset(); renDev.Reset();
        enumerator.Reset();
        if (capEvent) CloseHandle(capEvent);
        if (renEvent) CloseHandle(renEvent);
        if (mmcss) AvRevertMmThreadCharacteristics(mmcss);
        if (gen_.load(std::memory_order_acquire) == gen) {
            running_.store(false, std::memory_order_release);
        }
        workerAlive_.store(false, std::memory_order_release);
        if (comInitialized) CoUninitialize();
    };

    if (!capEvent || !renEvent) {
        setLastError(L"Failed to create WASAPI event handles");
        cleanup(); return;
    }
    if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, IID_PPV_ARGS(&enumerator)))) {
        setLastError(L"Failed to create MMDeviceEnumerator");
        cleanup(); return;
    }
    if (FAILED(enumerator->GetDevice(captureDeviceId.c_str(), &capDev)) ||
        FAILED(enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &renDev))) {
        setLastError(L"Failed to open capture or default render audio endpoint");
        cleanup(); return;
    }
    if (FAILED(capDev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void**>(capClient.GetAddressOf()))) ||
        FAILED(renDev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void**>(renClient.GetAddressOf())))) {
        setLastError(L"Failed to activate WASAPI audio client");
        cleanup(); return;
    }

    // Unified 48 kHz Stereo 32-bit IEEE Float format for both ends (Windows auto-converts cleanly)
    WAVEFORMATEXTENSIBLE fmt{};
    fmt.Format.wFormatTag = WAVE_FORMAT_EXTENSIBLE;
    fmt.Format.nChannels = 2;
    fmt.Format.nSamplesPerSec = 48000;
    fmt.Format.wBitsPerSample = 32;
    fmt.Format.nBlockAlign = fmt.Format.nChannels * (fmt.Format.wBitsPerSample / 8);
    fmt.Format.nAvgBytesPerSec = fmt.Format.nSamplesPerSec * fmt.Format.nBlockAlign;
    fmt.Format.cbSize = sizeof(WAVEFORMATEXTENSIBLE) - sizeof(WAVEFORMATEX);
    fmt.Samples.wValidBitsPerSample = 32;
    fmt.dwChannelMask = SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT;
    fmt.SubFormat = KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;

    const REFERENCE_TIME bufDuration = 200000; // 20 ms low-latency buffer
    const DWORD flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK |
                        AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                        AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;

    if (FAILED(capClient->Initialize(AUDCLNT_SHAREMODE_SHARED, flags, bufDuration, 0, &fmt.Format, nullptr)) ||
        FAILED(renClient->Initialize(AUDCLNT_SHAREMODE_SHARED, flags, bufDuration, 0, &fmt.Format, nullptr))) {
        setLastError(L"Failed to initialize WASAPI audio client");
        cleanup(); return;
    }

    if (FAILED(capClient->SetEventHandle(capEvent)) || FAILED(renClient->SetEventHandle(renEvent))) {
        setLastError(L"Failed to bind WASAPI event handle");
        cleanup(); return;
    }

    if (FAILED(capClient->GetService(IID_PPV_ARGS(&capRead))) ||
        FAILED(renClient->GetService(IID_PPV_ARGS(&renWrite)))) {
        setLastError(L"Failed to acquire WASAPI capture/render service");
        cleanup(); return;
    }

    UINT32 renBufFrames = 0;
    if (FAILED(renClient->GetBufferSize(&renBufFrames)) || renBufFrames == 0) {
        setLastError(L"Failed to query WASAPI render buffer size");
        cleanup(); return;
    }

    // Pre-fill render buffer with brief silence to start cleanly
    BYTE* initData = nullptr;
    if (SUCCEEDED(renWrite->GetBuffer(renBufFrames, &initData)) && initData) {
        std::memset(initData, 0, renBufFrames * fmt.Format.nBlockAlign);
        renWrite->ReleaseBuffer(renBufFrames, AUDCLNT_BUFFERFLAGS_SILENT);
    }

    if (FAILED(capClient->Start()) || FAILED(renClient->Start())) {
        setLastError(L"Failed to start WASAPI audio streams");
        cleanup(); return;
    }

    lastDataMs_.store(nowMs(), std::memory_order_relaxed);

    // Ring buffer of stereo float pairs (L, R)
    constexpr size_t kMaxRingFrames = 48000 / 10; // 100 ms max capacity
    constexpr size_t kTargetMaxFrames = 48000 / 25; // 40 ms drift cap
    std::vector<float> ring(kMaxRingFrames * 2, 0.0f);
    size_t rHead = 0, rTail = 0, rCount = 0;

    HANDLE handles[2] = { capEvent, renEvent };

    while (!stopRequested_.load(std::memory_order_acquire) && gen_.load(std::memory_order_acquire) == gen) {
        WaitForMultipleObjects(2, handles, FALSE, 15);

        // Drain all available captured packets
        UINT32 packetLen = 0;
        while (SUCCEEDED(capRead->GetNextPacketSize(&packetLen)) && packetLen > 0) {
            BYTE* pData = nullptr;
            UINT32 numFrames = 0;
            DWORD pktFlags = 0;
            if (FAILED(capRead->GetBuffer(&pData, &numFrames, &pktFlags, nullptr, nullptr))) break;

            if (numFrames > 0) {
                lastDataMs_.store(nowMs(), std::memory_order_relaxed);
            }
            bool silent = (pktFlags & AUDCLNT_BUFFERFLAGS_SILENT) != 0;
            const float* src = reinterpret_cast<const float*>(pData);
            for (UINT32 i = 0; i < numFrames; ++i) {
                float l = (silent || !src) ? 0.0f : src[i * 2 + 0];
                float r = (silent || !src) ? 0.0f : src[i * 2 + 1];
                ring[rTail * 2 + 0] = l;
                ring[rTail * 2 + 1] = r;
                rTail = (rTail + 1) % kMaxRingFrames;
                if (rCount < kMaxRingFrames) {
                    rCount++;
                } else {
                    rHead = (rHead + 1) % kMaxRingFrames;
                }
            }
            capRead->ReleaseBuffer(numFrames);
        }

        // Prevent latency drift: if buffered > 40 ms, trim down to ~15 ms
        if (rCount > kTargetMaxFrames) {
            size_t drop = rCount - (48000 / 65);
            rHead = (rHead + drop) % kMaxRingFrames;
            rCount -= drop;
        }

        // Feed render endpoint
        UINT32 padding = 0;
        if (SUCCEEDED(renClient->GetCurrentPadding(&padding)) && renBufFrames > padding) {
            UINT32 avail = renBufFrames - padding;
            if (avail > 0) {
                BYTE* pOut = nullptr;
                if (SUCCEEDED(renWrite->GetBuffer(avail, &pOut)) && pOut) {
                    float* dst = reinterpret_cast<float*>(pOut);
                    bool muted = muted_.load(std::memory_order_relaxed);
                    float vol = muted ? 0.0f : volume_.load(std::memory_order_relaxed);

                    for (UINT32 i = 0; i < avail; ++i) {
                        if (rCount > 0) {
                            float l = std::clamp(ring[rHead * 2 + 0] * vol, -1.0f, 1.0f);
                            float r = std::clamp(ring[rHead * 2 + 1] * vol, -1.0f, 1.0f);
                            dst[i * 2 + 0] = l;
                            dst[i * 2 + 1] = r;
                            rHead = (rHead + 1) % kMaxRingFrames;
                            rCount--;
                        } else {
                            dst[i * 2 + 0] = 0.0f;
                            dst[i * 2 + 1] = 0.0f;
                        }
                    }
                    renWrite->ReleaseBuffer(avail, 0);
                }
            }
        }
    }

    cleanup();
}
