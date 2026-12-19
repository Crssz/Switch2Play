#include "capture_audio.h"
#include "log.h"
#include "platform_utils.h"

#include <pulse/error.h>
#include <pulse/pulseaudio.h>
#include <pulse/simple.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

namespace {

struct EnumContext {
    pa_threaded_mainloop* ml = nullptr;
    std::vector<AudioDeviceInfo> devices;
    bool done = false;
};

void SourceInfoCb(pa_context*, const pa_source_info* info, int eol, void* userdata) {
    auto* ctx = static_cast<EnumContext*>(userdata);
    if (eol > 0 || !info) {
        ctx->done = true;
        pa_threaded_mainloop_signal(ctx->ml, 0);
        return;
    }
    // Skip output monitor sources so we only list real hardware capture inputs
    if (info->monitor_of_sink != PA_INVALID_INDEX) {
        return;
    }
    AudioDeviceInfo dev;
    dev.id = s2p::Utf8ToWide(info->name ? info->name : "");
    std::string desc = (info->description && info->description[0])
        ? info->description
        : (info->name ? info->name : "Audio Source");
    dev.friendlyName = s2p::Utf8ToWide(desc);
    ctx->devices.push_back(std::move(dev));
}

void ContextStateCb(pa_context* c, void* userdata) {
    auto* ml = static_cast<pa_threaded_mainloop*>(userdata);
    pa_context_state_t st = pa_context_get_state(c);
    if (st == PA_CONTEXT_READY || st == PA_CONTEXT_FAILED || st == PA_CONTEXT_TERMINATED) {
        pa_threaded_mainloop_signal(ml, 0);
    }
}

// Sleep up to ms, waking early when stop is requested. Returns true if the
// full interval elapsed, false if stop was requested.
bool sleepUntilStop(const std::atomic<bool>& stopFlag, int ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (stopFlag.load(std::memory_order_acquire)) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return !stopFlag.load(std::memory_order_acquire);
}

} // namespace

AudioPassthrough::AudioPassthrough() = default;

AudioPassthrough::~AudioPassthrough() {
    stop();
    // Bounded wait for a worker blocked in pa_simple_read. If it still has
    // not exited, detaching is the only remaining option; by this point the
    // object has been a long-lived app member and the process is exiting.
    for (int i = 0; i < 200 && workerAlive_.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    reapFinished();
    if (thread_.joinable()) thread_.detach();
}

void AudioPassthrough::reapFinished() {
    if (thread_.joinable() && !workerAlive_.load(std::memory_order_acquire)) {
        thread_.join();
    }
}

void AudioPassthrough::spawnWorker(const std::wstring& captureDeviceId) {
    reapFinished();
    if (workerAlive_.load(std::memory_order_acquire)) {
        restartPending_ = true;
        return;
    }
    stopRequested_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    workerAlive_.store(true, std::memory_order_release);
    thread_ = std::thread(&AudioPassthrough::workerLoop, this, captureDeviceId, ++gen_);
}

void AudioPassthrough::poll() {
    reapFinished();
    if (restartPending_ && wantRunning_ &&
        !workerAlive_.load(std::memory_order_acquire)) {
        restartPending_ = false;
        spawnWorker(activeId_);
    }
}

std::vector<AudioDeviceInfo> AudioPassthrough::enumerateCaptureDevices() {
    std::vector<AudioDeviceInfo> out;

    pa_threaded_mainloop* ml = pa_threaded_mainloop_new();
    if (!ml) return out;
    pa_mainloop_api* api = pa_threaded_mainloop_get_api(ml);
    pa_context* ctx = pa_context_new(api, "Switch2Play-Enum");
    if (!ctx) {
        pa_threaded_mainloop_free(ml);
        return out;
    }

    pa_context_set_state_callback(ctx, ContextStateCb, ml);
    if (pa_context_connect(ctx, nullptr, PA_CONTEXT_NOFLAGS, nullptr) < 0) {
        pa_context_unref(ctx);
        pa_threaded_mainloop_free(ml);
        return out;
    }

    if (pa_threaded_mainloop_start(ml) < 0) {
        pa_context_disconnect(ctx);
        pa_context_unref(ctx);
        pa_threaded_mainloop_free(ml);
        return out;
    }

    pa_threaded_mainloop_lock(ml);
    for (;;) {
        pa_context_state_t st = pa_context_get_state(ctx);
        if (st == PA_CONTEXT_READY) break;
        if (!PA_CONTEXT_IS_GOOD(st)) {
            pa_threaded_mainloop_unlock(ml);
            pa_threaded_mainloop_stop(ml);
            pa_context_disconnect(ctx);
            pa_context_unref(ctx);
            pa_threaded_mainloop_free(ml);
            return out;
        }
        pa_threaded_mainloop_wait(ml);
    }

    EnumContext ectx{};
    ectx.ml = ml;
    pa_operation* op = pa_context_get_source_info_list(ctx, SourceInfoCb, &ectx);
    if (op) {
        while (!ectx.done) {
            pa_threaded_mainloop_wait(ml);
        }
        pa_operation_unref(op);
    }
    out = std::move(ectx.devices);
    pa_threaded_mainloop_unlock(ml);

    pa_threaded_mainloop_stop(ml);
    pa_context_disconnect(ctx);
    pa_context_unref(ctx);
    pa_threaded_mainloop_free(ml);
    return out;
}

bool AudioPassthrough::start(const std::wstring& preferredCaptureSubstr) {
    stop();
    setLastError(L"");
    activeName_.clear();

    auto devs = enumerateCaptureDevices();
    if (devs.empty()) {
        setLastError(L"No audio capture devices found (PulseAudio/PipeWire)");
        LOGE("%s", s2p::WideToUtf8(lastError()).c_str());
        return false;
    }

    std::wstring pref = s2p::ToLowerW(preferredCaptureSubstr);
    int chosen = -1;
    for (size_t i = 0; i < devs.size(); ++i) {
        std::wstring low = s2p::ToLowerW(devs[i].friendlyName + L" " + devs[i].id);
        if ((!pref.empty() && low.find(pref) != std::wstring::npos) ||
            low.find(L"live gamer") != std::wstring::npos ||
            low.find(L"avermedia") != std::wstring::npos ||
            low.find(L"gc553") != std::wstring::npos) {
            chosen = static_cast<int>(i);
            break;
        }
    }
    if (chosen < 0) {
        setLastError(L"AVerMedia audio input not detected");
        LOGE("%s", s2p::WideToUtf8(lastError()).c_str());
        return false;
    }

    activeName_ = devs[chosen].friendlyName;
    activeId_ = devs[chosen].id;
    wantRunning_ = true;
    // If the previous worker is still alive, poll() spawns this one once it
    // exits; never run two workers (or detach one) at the same time.
    if (workerAlive_.load(std::memory_order_acquire)) {
        restartPending_ = true;
    } else {
        spawnWorker(activeId_);
    }
    return true;
}

void AudioPassthrough::restart() {
    wantRunning_ = true;
    setLastError(L"");
    if (workerAlive_.load(std::memory_order_acquire)) {
        // Old worker may be stuck in pa_simple_read. Ask it to exit and let
        // poll() spawn the replacement after it does; spawning now would
        // either detach it (use-after-free on this object, unbounded blocked
        // threads) or run two workers racing on lastError_.
        if (!restartPending_) {
            requestWorkerStop();
            restartPending_ = true;
        }
        return;
    }
    spawnWorker(activeId_);
}

void AudioPassthrough::stop() {
    wantRunning_ = false;
    restartPending_ = false;
    requestWorkerStop();
    // join() can hang forever on a worker stuck in a starved pa_simple_read,
    // so only reap it once it has exited (poll() does this every frame);
    // the thread stays joinable and owned, never detached while running.
    reapFinished();
    running_.store(false, std::memory_order_release);
}

void AudioPassthrough::workerLoop(std::wstring captureDeviceId, uint32_t gen) {
    std::string srcId = s2p::WideToUtf8(captureDeviceId);

    pa_sample_spec ss{};
    ss.format = PA_SAMPLE_FLOAT32LE;
    ss.rate = 48000;
    ss.channels = 2;

    constexpr uint32_t kBlockFrames = 240; // 5 ms at 48 kHz
    constexpr uint32_t kBytesPerFrame = sizeof(float) * 2;

    pa_buffer_attr recAttr{};
    recAttr.maxlength = static_cast<uint32_t>(-1);
    recAttr.fragsize = kBlockFrames * kBytesPerFrame;

    pa_buffer_attr playAttr{};
    playAttr.maxlength = kBlockFrames * 8 * kBytesPerFrame;
    playAttr.tlength = kBlockFrames * 2 * kBytesPerFrame;
    playAttr.prebuf = static_cast<uint32_t>(-1);
    playAttr.minreq = kBlockFrames * kBytesPerFrame;

    std::vector<float> buf(static_cast<size_t>(kBlockFrames) * 2);
    int backoffMs = 250;

    // pa_simple streams bind to the device they were opened on and do not
    // follow a replacement: unplug/replug of headphones (default sink dies)
    // or suspend/resume kills them. Reopen with backoff instead of exiting.
    while (!stopRequested_.load(std::memory_order_acquire) && gen_.load(std::memory_order_acquire) == gen) {
        int err = 0;
        pa_simple* cap = pa_simple_new(
            nullptr, "Switch2Play", PA_STREAM_RECORD,
            srcId.empty() ? nullptr : srcId.c_str(),
            "HDMI Audio Capture", &ss, nullptr, &recAttr, &err);
        pa_simple* play = nullptr;
        if (cap) {
            play = pa_simple_new(
                nullptr, "Switch2Play", PA_STREAM_PLAYBACK,
                nullptr, "Switch2Play Audio Output", &ss, nullptr, &playAttr, &err);
        }
        if (!cap || !play) {
            if (cap) pa_simple_free(cap);
            if (play) pa_simple_free(play);
            setLastError(L"Audio stream open failed: " + s2p::Utf8ToWide(pa_strerror(err)));
            LOGW("%s (retrying in %d ms)", s2p::WideToUtf8(lastError()).c_str(), backoffMs);
            if (!sleepUntilStop(stopRequested_, backoffMs)) break;
            backoffMs = std::min(backoffMs * 2, 2000);
            continue;
        }
        backoffMs = 250;
        lastDataMs_.store(nowMs(), std::memory_order_relaxed);

        // One block is 5 ms, so a read/write taking >> that means the device
        // stalled: Bluetooth multipoint headsets suspend/vanish their A2DP
        // sink for seconds when a phone grabs them, and pa_simple_write has
        // no timeout. The call eventually returns with a backlog of stale
        // capture frames queued behind it, which would play as a glitch
        // burst. Treat any such stall as a dead stream: reopening drops the
        // stale backlog and resyncs to the (returned) sink.
        constexpr int64_t kStallMs = 100;
        uint32_t blocksSinceLatencyCheck = 0;
        pa_usec_t prevLatency = 0;
        bool streamDead = false;
        while (!stopRequested_.load(std::memory_order_acquire) && gen_.load(std::memory_order_acquire) == gen && !streamDead) {
            const auto readStart = std::chrono::steady_clock::now();
            int readRc = pa_simple_read(cap, buf.data(), buf.size() * sizeof(float), &err);
            const auto writeStart = std::chrono::steady_clock::now();
            int64_t readMs = std::chrono::duration_cast<std::chrono::milliseconds>(writeStart - readStart).count();
            if (readRc < 0) {
                setLastError(L"Audio read error: " + s2p::Utf8ToWide(pa_strerror(err)));
                LOGE("%s", s2p::WideToUtf8(lastError()).c_str());
                streamDead = true;
            } else if (readMs > kStallMs) {
                LOGW("audio capture stalled (%lld ms), resyncing", (long long)readMs);
                streamDead = true;
            } else {
                lastDataMs_.store(nowMs(), std::memory_order_relaxed);
                const bool muted = muted_.load(std::memory_order_relaxed);
                const float vol = volume_.load(std::memory_order_relaxed);
                if (muted || vol <= 0.0001f) {
                    std::memset(buf.data(), 0, buf.size() * sizeof(float));
                } else if (std::abs(vol - 1.0f) > 0.001f) {
                    for (float& s : buf) {
                        s = std::clamp(s * vol, -1.0f, 1.0f);
                    }
                }

                if (pa_simple_write(play, buf.data(), buf.size() * sizeof(float), &err) < 0) {
                    setLastError(L"Audio playback error: " + s2p::Utf8ToWide(pa_strerror(err)));
                    LOGE("%s", s2p::WideToUtf8(lastError()).c_str());
                    streamDead = true;
                } else {
                    int64_t writeMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                          std::chrono::steady_clock::now() - writeStart).count();
                    if (writeMs > kStallMs) {
                        LOGW("audio playback stalled (%lld ms, sink switched/suspended?), resyncing",
                             (long long)writeMs);
                        streamDead = true;
                    } else if (++blocksSinceLatencyCheck >= 100) {  // ~0.5 s
                        blocksSinceLatencyCheck = 0;
                        pa_usec_t latency = pa_simple_get_latency(play, &err);
                        if (err == 0) {
                            // Normal Bluetooth latency is a steady ~0.25 s.
                            // Far above that, or a sudden jump (sink was
                            // recreated while a phone held the headset and
                            // stale audio queued behind it), the queued audio
                            // is old: drop it instead of playing a glitch
                            // burst of delayed sound.
                            bool stale = latency > 750000 ||
                                         (prevLatency > 0 && latency > prevLatency + 200000);
                            if (stale) {
                                LOGW("audio playback latency %llu ms (was %llu ms), flushing stale queue",
                                     (unsigned long long)(latency / 1000),
                                     (unsigned long long)(prevLatency / 1000));
                                pa_simple_flush(play, nullptr);
                            }
                            prevLatency = latency;
                        }
                    }
                }
            }
        }

        if (!streamDead) {
            // Draining a terminated stream can block forever; only flush on
            // a clean stop.
            pa_simple_flush(play, nullptr);
        }
        pa_simple_free(play);
        pa_simple_free(cap);

        if (streamDead && !stopRequested_.load(std::memory_order_acquire)) {
            LOGW("audio stream died, reopening in %d ms", backoffMs);
            if (!sleepUntilStop(stopRequested_, backoffMs)) break;
            backoffMs = std::min(backoffMs * 2, 2000);
        }
    }
    if (gen_.load(std::memory_order_acquire) == gen) {
        running_.store(false, std::memory_order_release);
    }
    // Last member access: poll()/stop() join only after this store.
    workerAlive_.store(false, std::memory_order_release);
}
