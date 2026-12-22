use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::types::{AudioDeviceInfo, CaptureError};

/// Timeout and backoff policy for Linux PulseAudio/PipeWire audio passthrough.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioPolicy {
    pub mainloop_timeout: Duration,
    pub stall_threshold: Duration,
    pub open_slow_threshold: Duration,
    pub flush_slow_threshold: Duration,
    pub drop_timeout: Duration,
    pub initial_backoff: Duration,
    pub max_backoff: Duration,
}

impl Default for AudioPolicy {
    fn default() -> Self {
        Self {
            mainloop_timeout: Duration::from_millis(3000),
            stall_threshold: Duration::from_millis(100),
            open_slow_threshold: Duration::from_millis(1000),
            flush_slow_threshold: Duration::from_millis(500),
            drop_timeout: Duration::from_millis(2000),
            initial_backoff: Duration::from_millis(250),
            max_backoff: Duration::from_millis(2000),
        }
    }
}

/// Returns a monotonic-like millisecond timestamp for stall detection tests/helpers.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Worker-shared audio state owned via `Arc`, eliminating destructor use-after-free
/// even if a worker thread is detached while blocked in an audio driver call.
pub struct AudioSharedState {
    running: AtomicBool,
    stop_requested: AtomicBool,
    worker_alive: AtomicBool,
    last_data_ms: AtomicU64,
    gen: AtomicU32,
    muted: AtomicBool,
    volume_bits: AtomicU32,
    last_error: Mutex<String>,
}

impl Default for AudioSharedState {
    fn default() -> Self {
        Self {
            running: AtomicBool::new(false),
            stop_requested: AtomicBool::new(false),
            worker_alive: AtomicBool::new(false),
            last_data_ms: AtomicU64::new(0),
            gen: AtomicU32::new(0),
            muted: AtomicBool::new(false),
            volume_bits: AtomicU32::new(1.0f32.to_bits()),
            last_error: Mutex::new(String::new()),
        }
    }
}

impl AudioSharedState {
    pub fn stop_requested(&self) -> bool {
        self.stop_requested.load(Ordering::Acquire)
    }

    pub fn current_gen(&self) -> u32 {
        self.gen.load(Ordering::Acquire)
    }

    pub fn is_muted(&self) -> bool {
        self.muted.load(Ordering::Relaxed)
    }

    pub fn volume(&self) -> f32 {
        f32::from_bits(self.volume_bits.load(Ordering::Relaxed))
    }

    pub fn record_data_ms(&self, ms: u64) {
        self.last_data_ms.store(ms, Ordering::Relaxed);
    }

    pub fn set_last_error(&self, err: impl Into<String>) {
        if let Ok(mut guard) = self.last_error.lock() {
            *guard = err.into();
        }
    }

    pub fn get_last_error(&self) -> String {
        self.last_error
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

/// Selects the best matching audio capture device using `preferred_substr`,
/// falling back to known AVerMedia/Live Gamer/GC553 identifiers.
pub fn select_preferred_audio_device(
    devices: &[AudioDeviceInfo],
    preferred_substr: &str,
) -> Option<usize> {
    if devices.is_empty() {
        return None;
    }
    let needle = preferred_substr.to_ascii_lowercase();
    for (idx, dev) in devices.iter().enumerate() {
        let hay = format!("{} {}", dev.friendly_name, dev.id).to_ascii_lowercase();
        if (!needle.is_empty() && hay.contains(&needle))
            || hay.contains("live gamer")
            || hay.contains("avermedia")
            || hay.contains("gc553")
        {
            return Some(idx);
        }
    }
    None
}

/// Safe Rust audio passthrough controller with `Arc`-owned worker state,
/// generation-gated non-blocking `restart()`/`poll()`, and stall detection.
pub struct AudioPassthrough {
    state: Arc<AudioSharedState>,
    worker: Option<JoinHandle<()>>,
    want_running: bool,
    restart_pending: bool,
    active_id: String,
    active_name: String,
    policy: AudioPolicy,
}

impl Default for AudioPassthrough {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioPassthrough {
    pub fn new() -> Self {
        Self::with_policy(AudioPolicy::default())
    }

    pub fn with_policy(policy: AudioPolicy) -> Self {
        Self {
            state: Arc::new(AudioSharedState::default()),
            worker: None,
            want_running: false,
            restart_pending: false,
            active_id: String::new(),
            active_name: String::new(),
            policy,
        }
    }

    pub fn policy(&self) -> AudioPolicy {
        self.policy
    }

    pub fn is_running(&self) -> bool {
        self.state.running.load(Ordering::Acquire)
    }

    pub fn is_worker_alive(&self) -> bool {
        self.state.worker_alive.load(Ordering::Acquire)
    }

    pub fn set_muted(&self, muted: bool) {
        self.state.muted.store(muted, Ordering::Relaxed);
    }

    pub fn is_muted(&self) -> bool {
        self.state.is_muted()
    }

    /// Sets passthrough gain, guarding against NaN/Inf and clamping to `[0.0, 2.0]`.
    pub fn set_volume(&self, volume: f32) {
        let safe = if volume.is_finite() {
            volume.clamp(0.0, 2.0)
        } else {
            1.0
        };
        self.state.volume_bits.store(safe.to_bits(), Ordering::Relaxed);
    }

    pub fn volume(&self) -> f32 {
        self.state.volume()
    }

    pub fn active_device_name(&self) -> &str {
        &self.active_name
    }

    pub fn active_device_id(&self) -> &str {
        &self.active_id
    }

    pub fn last_error(&self) -> String {
        self.state.get_last_error()
    }

    pub fn record_data_ms(&self, ms: u64) {
        self.state.record_data_ms(ms);
    }

    /// Returns `true` when running and no audio data arrived for longer than `threshold_ms`.
    pub fn is_stalled(&self, threshold_ms: u64) -> bool {
        self.is_stalled_at(now_ms(), threshold_ms)
    }

    /// Deterministic variant of [`Self::is_stalled`] using an explicit `current_ms` clock.
    pub fn is_stalled_at(&self, current_ms: u64, threshold_ms: u64) -> bool {
        if !self.state.running.load(Ordering::Acquire) {
            return false;
        }
        let last = self.state.last_data_ms.load(Ordering::Relaxed);
        if last == 0 {
            return false;
        }
        current_ms.saturating_sub(last) > threshold_ms
    }

    /// Starts passthrough for `device` using `worker_fn`.
    /// If a previous worker is still alive, queues a pending restart for [`Self::poll`].
    pub fn start_with_worker<F>(
        &mut self,
        device: AudioDeviceInfo,
        worker_fn: F,
    ) -> Result<(), CaptureError>
    where
        F: FnOnce(Arc<AudioSharedState>, String, u32) + Send + 'static,
    {
        self.stop();
        self.state.set_last_error("");
        self.active_id = device.id;
        self.active_name = device.friendly_name;
        self.want_running = true;

        if self.state.worker_alive.load(Ordering::Acquire) {
            self.restart_pending = true;
            return Ok(());
        }
        self.spawn_worker(worker_fn);
        Ok(())
    }

    /// Non-blocking restart: bumps generation and requests stop; caller calls [`Self::poll`]
    /// to reap the exited worker before spawning a replacement.
    pub fn restart(&mut self) {
        self.want_running = true;
        self.state.set_last_error("");
        if self.state.worker_alive.load(Ordering::Acquire) {
            if !self.restart_pending {
                self.request_worker_stop();
                self.restart_pending = true;
            }
        } else {
            self.restart_pending = true;
        }
    }

    /// Reaps a finished worker thread and reports whether a restart is ready to spawn.
    pub fn poll(&mut self) -> bool {
        self.reap_finished();
        if self.restart_pending
            && self.want_running
            && !self.state.worker_alive.load(Ordering::Acquire)
        {
            self.restart_pending = false;
            return true;
        }
        false
    }

    /// Non-blocking stop: signals the worker to exit and reaps it only if already finished.
    pub fn stop(&mut self) {
        self.want_running = false;
        self.restart_pending = false;
        self.request_worker_stop();
        self.reap_finished();
        self.state.running.store(false, Ordering::Release);
    }

    fn request_worker_stop(&self) {
        self.state.gen.fetch_add(1, Ordering::AcqRel);
        self.state.stop_requested.store(true, Ordering::Release);
    }

    fn reap_finished(&mut self) {
        if !self.state.worker_alive.load(Ordering::Acquire) {
            if let Some(handle) = self.worker.take() {
                let _ = handle.join();
            }
        }
    }

    fn spawn_worker<F>(&mut self, worker_fn: F)
    where
        F: FnOnce(Arc<AudioSharedState>, String, u32) + Send + 'static,
    {
        self.reap_finished();
        if self.state.worker_alive.load(Ordering::Acquire) {
            self.restart_pending = true;
            return;
        }
        let gen = self.state.gen.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        self.state.stop_requested.store(false, Ordering::Release);
        self.state.last_data_ms.store(0, Ordering::Relaxed);
        self.state.running.store(true, Ordering::Release);
        self.state.worker_alive.store(true, Ordering::Release);

        let st = Arc::clone(&self.state);
        let id = self.active_id.clone();
        self.worker = Some(thread::spawn(move || {
            worker_fn(Arc::clone(&st), id, gen);
            if st.current_gen() == gen {
                st.running.store(false, Ordering::Release);
            }
            st.worker_alive.store(false, Ordering::Release);
        }));
    }
}

impl Drop for AudioPassthrough {
    fn drop(&mut self) {
        self.stop();
        let deadline = Instant::now() + self.policy.drop_timeout;
        while self.state.worker_alive.load(Ordering::Acquire) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        self.reap_finished();
        // Safe even if a worker is still blocked: it holds Arc<AudioSharedState>, never `&self`.
        let _ = self.worker.take();
    }
}
