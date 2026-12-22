#include "capture_audio.h"
#include "log.h"
#include "platform_utils.h"

#include <pulse/error.h>
#include <pulse/pulseaudio.h>
#include <pulse/simple.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {

struct EnumContext {
    std::mutex mu;
    std::condition_variable cv;
    pa_context_state_t state = PA_CONTEXT_UNCONNECTED;
    std::vector<AudioDeviceInfo> devices;
    bool done = false;
};

void SourceInfoCb(pa_context*, const pa_source_info* info, int eol, void* userdata) {
    auto* ctx = static_cast<EnumContext*>(userdata);
    if (eol > 0 || !info) {
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            ctx->done = true;
        }
        ctx->cv.notify_all();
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
    std::lock_guard<std::mutex> lk(ctx->mu);
    ctx->devices.push_back(std::move(dev));
}

void ContextStateCb(pa_context* c, void* userdata) {
    auto* ctx = static_cast<EnumContext*>(userdata);
    pa_context_state_t st = pa_context_get_state(c);
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->state = st;
    }
    if (st == PA_CONTEXT_READY || st == PA_CONTEXT_FAILED || st == PA_CONTEXT_TERMINATED) {
        ctx->cv.notify_all();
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

struct AudioPassthrough::SharedState {
    std::atomic<bool> running{false};
    std::atomic<bool> stopRequested{false};
    std::atomic<bool> workerAlive{false};
    std::atomic<int64_t> lastDataMs{0};
    std::atomic<uint32_t> gen{0};
    std::atomic<bool> muted{false};
    std::atomic<float> volume{1.0f};
    mutable std::mutex errMutex;
    std::wstring lastError;

    void setLastError(std::wstring err) {
        std::lock_guard<std::mutex> lk(errMutex);
        lastError = std::move(err);
    }
    std::wstring getLastError() const {
        std::lock_guard<std::mutex> lk(errMutex);
        return lastError;
    }
};

AudioPassthrough::AudioPassthrough() : state_(std::make_shared<SharedState>()) {}

AudioPassthrough::~AudioPassthrough() {
    stop();
    // Bounded wait for a worker blocked in pa_simple_read. If it still has
    // not exited, detaching is safe because workerLoop holds a shared_ptr
    // to SharedState rather than raw `this`.
    for (int i = 0; i < 200 && state_->workerAlive.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    reapFinished();
    if (thread_.joinable()) {
        LOGW("AudioPassthrough::~AudioPassthrough() timed out waiting for worker (2000 ms); detaching");
        thread_.detach();
    }
}

bool AudioPassthrough::isRunning() const {
    return state_->running.load(std::memory_order_acquire);
}

void AudioPassthrough::setMuted(bool m) {
    state_->muted.store(m, std::memory_order_relaxed);
}

bool AudioPassthrough::isMuted() const {
    return state_->muted.load(std::memory_order_relaxed);
}

void AudioPassthrough::setVolume(float v) {
    state_->volume.store(v, std::memory_order_relaxed);
}

float AudioPassthrough::volume() const {
    return state_->volume.load(std::memory_order_relaxed);
}

std::wstring AudioPassthrough::lastError() const {
    return state_->getLastError();
}

bool AudioPassthrough::isStalled(int64_t thresholdMs) const {
    if (!state_->running.load(std::memory_order_acquire)) return false;
    const int64_t last = state_->lastDataMs.load(std::memory_order_relaxed);
    if (last == 0) return false;
    return nowMs() - last > thresholdMs;
}

void AudioPassthrough::setLastError(std::wstring err) {
    state_->setLastError(std::move(err));
}

void AudioPassthrough::requestWorkerStop() {
    ++state_->gen;
    state_->stopRequested.store(true, std::memory_order_release);
}

void AudioPassthrough::reapFinished() {
    if (thread_.joinable() && !state_->workerAlive.load(std::memory_order_acquire)) {
        thread_.join();
    }
}

void AudioPassthrough::spawnWorker(const std::wstring& captureDeviceId) {
    reapFinished();
    if (state_->workerAlive.load(std::memory_order_acquire)) {
        restartPending_ = true;
        return;
    }
    state_->stopRequested.store(false, std::memory_order_release);
    state_->running.store(true, std::memory_order_release);
    state_->workerAlive.store(true, std::memory_order_release);
    thread_ = std::thread(&AudioPassthrough::workerLoop, state_, captureDeviceId, ++state_->gen);
}

void AudioPassthrough::poll() {
    reapFinished();
    if (restartPending_ && wantRunning_ &&
        !state_->workerAlive.load(std::memory_order_acquire)) {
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

    EnumContext ectx{};
    pa_context_set_state_callback(ctx, ContextStateCb, &ectx);
    if (pa_context_connect(ctx, nullptr, PA_CONTEXT_NOFLAGS, nullptr) < 0) {
        pa_context_set_state_callback(ctx, nullptr, nullptr);
        pa_context_unref(ctx);
        pa_threaded_mainloop_free(ml);
        return out;
    }

    if (pa_threaded_mainloop_start(ml) < 0) {
        pa_context_set_state_callback(ctx, nullptr, nullptr);
        pa_context_disconnect(ctx);
        pa_context_unref(ctx);
        pa_threaded_mainloop_free(ml);
        return out;
    }

    constexpr auto kEnumTimeout = std::chrono::milliseconds(3000);
    const auto deadline = std::chrono::steady_clock::now() + kEnumTimeout;

    auto cleanup = [&](pa_operation* op) {
        pa_threaded_mainloop_lock(ml);
        if (op) {
            pa_operation_cancel(op);
            pa_operation_unref(op);
        }
        pa_context_set_state_callback(ctx, nullptr, nullptr);
        pa_threaded_mainloop_unlock(ml);
        pa_threaded_mainloop_stop(ml);
        pa_context_disconnect(ctx);
        pa_context_unref(ctx);
        pa_threaded_mainloop_free(ml);
    };

    {
        pa_threaded_mainloop_lock(ml);
        {
            std::lock_guard<std::mutex> initLk(ectx.mu);
            ectx.state = pa_context_get_state(ctx);
        }
        pa_threaded_mainloop_unlock(ml);

        std::unique_lock<std::mutex> lk(ectx.mu);
        bool ready = ectx.cv.wait_until(lk, deadline, [&]() {
            return ectx.state == PA_CONTEXT_READY || !PA_CONTEXT_IS_GOOD(ectx.state);
        });
        if (!ready) {
            LOGE("PulseAudio enumerateCaptureDevices timed out waiting for context ready (3000 ms)");
            lk.unlock();
            cleanup(nullptr);
            return out;
        }
        if (ectx.state != PA_CONTEXT_READY) {
            lk.unlock();
            cleanup(nullptr);
            return out;
        }
    }

    pa_threaded_mainloop_lock(ml);
    pa_operation* op = pa_context_get_source_info_list(ctx, SourceInfoCb, &ectx);
    pa_threaded_mainloop_unlock(ml);
    if (op) {
        std::unique_lock<std::mutex> lk(ectx.mu);
        bool finished = ectx.cv.wait_until(lk, deadline, [&]() {
            return ectx.done || !PA_CONTEXT_IS_GOOD(ectx.state);
        });
        if (!finished) {
            LOGE("PulseAudio enumerateCaptureDevices timed out waiting for source list (3000 ms)");
        }
        out = std::move(ectx.devices);
        lk.unlock();
    }

    cleanup(op);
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
    if (state_->workerAlive.load(std::memory_order_acquire)) {
        restartPending_ = true;
    } else {
        spawnWorker(activeId_);
    }
    return true;
}

void AudioPassthrough::restart() {
    wantRunning_ = true;
    setLastError(L"");
    if (state_->workerAlive.load(std::memory_order_acquire)) {
        // Old worker may be stuck in pa_simple_read. Ask it to exit and let
        // poll() spawn the replacement after it does; spawning now would
        // either detach it (unbounded blocked threads) or run two workers
        // racing on lastError.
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
    state_->running.store(false, std::memory_order_release);
}

void AudioPassthrough::workerLoop(std::shared_ptr<SharedState> state, std::wstring captureDeviceId, uint32_t gen) {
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
    while (!state->stopRequested.load(std::memory_order_acquire) && state->gen.load(std::memory_order_acquire) == gen) {
        int err = 0;
        const auto openStart = std::chrono::steady_clock::now();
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
        const int64_t openMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - openStart).count();
        if (openMs >= 1000) {
            LOGW("pa_simple_new took %lld ms (PulseAudio/PipeWire slow or recovering)", (long long)openMs);
        }
        if (!cap || !play) {
            if (cap) pa_simple_free(cap);
            if (play) pa_simple_free(play);
            std::wstring msg = L"Audio stream open failed: " + s2p::Utf8ToWide(pa_strerror(err));
            state->setLastError(msg);
            LOGW("%s (retrying in %d ms)", s2p::WideToUtf8(msg).c_str(), backoffMs);
            if (!sleepUntilStop(state->stopRequested, backoffMs)) break;
            backoffMs = std::min(backoffMs * 2, 2000);
            continue;
        }
        backoffMs = 250;
        state->lastDataMs.store(nowMs(), std::memory_order_relaxed);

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
        while (!state->stopRequested.load(std::memory_order_acquire) && state->gen.load(std::memory_order_acquire) == gen && !streamDead) {
            const auto readStart = std::chrono::steady_clock::now();
            int readRc = pa_simple_read(cap, buf.data(), buf.size() * sizeof(float), &err);
            const auto writeStart = std::chrono::steady_clock::now();
            int64_t readMs = std::chrono::duration_cast<std::chrono::milliseconds>(writeStart - readStart).count();
            if (readRc < 0) {
                std::wstring msg = L"Audio read error: " + s2p::Utf8ToWide(pa_strerror(err));
                state->setLastError(msg);
                LOGE("%s", s2p::WideToUtf8(msg).c_str());
                streamDead = true;
            } else if (readMs > kStallMs) {
                LOGW("audio capture stalled (%lld ms), resyncing", (long long)readMs);
                streamDead = true;
            } else {
                state->lastDataMs.store(nowMs(), std::memory_order_relaxed);
                const bool muted = state->muted.load(std::memory_order_relaxed);
                const float vol = state->volume.load(std::memory_order_relaxed);
                if (muted || vol <= 0.0001f) {
                    std::memset(buf.data(), 0, buf.size() * sizeof(float));
                } else if (std::abs(vol - 1.0f) > 0.001f) {
                    for (float& s : buf) {
                        s = std::clamp(s * vol, -1.0f, 1.0f);
                    }
                }

                if (pa_simple_write(play, buf.data(), buf.size() * sizeof(float), &err) < 0) {
                    std::wstring msg = L"Audio playback error: " + s2p::Utf8ToWide(pa_strerror(err));
                    state->setLastError(msg);
                    LOGE("%s", s2p::WideToUtf8(msg).c_str());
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
            const auto flushStart = std::chrono::steady_clock::now();
            pa_simple_flush(play, nullptr);
            const int64_t flushMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - flushStart).count();
            if (flushMs >= 500) {
                LOGW("pa_simple_flush took %lld ms", (long long)flushMs);
            }
        }
        pa_simple_free(play);
        pa_simple_free(cap);

        if (streamDead && !state->stopRequested.load(std::memory_order_acquire)) {
            LOGW("audio stream died, reopening in %d ms", backoffMs);
            if (!sleepUntilStop(state->stopRequested, backoffMs)) break;
            backoffMs = std::min(backoffMs * 2, 2000);
        }
    }
    if (state->gen.load(std::memory_order_acquire) == gen) {
        state->running.store(false, std::memory_order_release);
    }
    // Last state update: poll()/stop() join only after this store.
    state->workerAlive.store(false, std::memory_order_release);
}
