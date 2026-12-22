use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::types::{CaptureError, CaptureMode, VideoFrame};

/// Retry and timeout bounds for Linux V4L2 `ioctl` calls and worker lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XioctlPolicy {
    pub max_eintr_retries: usize,
    pub max_total_duration: Duration,
    pub slow_call_threshold: Duration,
    pub max_enum_formats: u32,
    pub max_enum_sizes: u32,
    pub max_enum_intervals: u32,
    pub max_consecutive_eagain: u32,
    pub stop_timeout: Duration,
    pub drop_timeout: Duration,
}

impl Default for XioctlPolicy {
    fn default() -> Self {
        Self {
            max_eintr_retries: 64,
            max_total_duration: Duration::from_millis(2000),
            slow_call_threshold: Duration::from_millis(500),
            max_enum_formats: 128,
            max_enum_sizes: 256,
            max_enum_intervals: 256,
            max_consecutive_eagain: 500,
            stop_timeout: Duration::from_millis(500),
            drop_timeout: Duration::from_millis(2000),
        }
    }
}

/// Picks the best automatic capture mode (favoring 4K60, then 1440p60/1080p60, then format).
pub fn choose_best_auto_mode(modes: &[CaptureMode]) -> Option<usize> {
    if modes.is_empty() {
        return None;
    }
    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for (idx, m) in modes.iter().enumerate() {
        let mut score = 0.0f64;
        let fps = m.fps();
        if (59.0..=61.0).contains(&fps) {
            score += 260.0;
        } else if fps >= 119.0 {
            score += 210.0;
        } else if fps >= 29.0 {
            score += 60.0;
        }

        if m.width == 3840 && m.height == 2160 {
            score += 200.0;
        } else if m.width == 2560 && m.height == 1440 {
            score += 160.0;
        } else if m.width == 1920 && m.height == 1080 {
            score += 130.0;
        }

        score += f64::from(m.format.priority()) * 2.0;
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }
    Some(best_idx)
}

/// Sorts modes by highest pixel count, then highest fps, then highest format priority.
pub fn sort_modes(modes: &mut [CaptureMode]) {
    modes.sort_by(|a, b| {
        b.pixel_count()
            .cmp(&a.pixel_count())
            .then_with(|| {
                if (a.fps() - b.fps()).abs() > 0.5 {
                    b.fps().total_cmp(&a.fps())
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .then_with(|| b.format.priority().cmp(&a.format.priority()))
    });
}

#[derive(Default)]
struct FrameSlot {
    back_frame: VideoFrame,
    active_mode: CaptureMode,
    last_error: String,
}

/// Worker-shared video state owned via `Arc`, eliminating destructor use-after-free
/// even if a worker thread is detached after timing out on a wedged USB driver.
pub struct VideoSharedState {
    running: AtomicBool,
    stop_requested: AtomicBool,
    worker_alive: AtomicBool,
    standby_mode: AtomicBool,
    latest_seq: AtomicU64,
    measured_fps_bits: AtomicU64,
    smoothed_interval_ns: AtomicU64,
    latest_has_picture: AtomicBool,
    last_sample_ns: AtomicU64,
    last_picture_ns: AtomicU64,
    slot: Mutex<FrameSlot>,
}

impl Default for VideoSharedState {
    fn default() -> Self {
        Self {
            running: AtomicBool::new(false),
            stop_requested: AtomicBool::new(false),
            worker_alive: AtomicBool::new(false),
            standby_mode: AtomicBool::new(false),
            latest_seq: AtomicU64::new(0),
            measured_fps_bits: AtomicU64::new(0.0f64.to_bits()),
            smoothed_interval_ns: AtomicU64::new(16_666_667),
            latest_has_picture: AtomicBool::new(false),
            last_sample_ns: AtomicU64::new(0),
            last_picture_ns: AtomicU64::new(0),
            slot: Mutex::new(FrameSlot::default()),
        }
    }
}

impl VideoSharedState {
    pub fn stop_requested(&self) -> bool {
        self.stop_requested.load(Ordering::Acquire)
    }

    pub fn is_standby(&self) -> bool {
        self.standby_mode.load(Ordering::Acquire)
    }

    pub fn set_last_error(&self, err: impl Into<String>) {
        if let Ok(mut guard) = self.slot.lock() {
            guard.last_error = err.into();
        }
    }

    /// Publishes a newly captured frame and updates sequence / signal atomics.
    pub fn publish_frame(&self, mut frame: VideoFrame) {
        let now_ns = frame.timestamp_ns;
        let prev_sample_ns = self.last_sample_ns.swap(now_ns, Ordering::AcqRel);
        if prev_sample_ns != 0 && now_ns > prev_sample_ns {
            let dt_ns = now_ns - prev_sample_ns;
            if dt_ns > 1_000_000 && dt_ns < 500_000_000 {
                let prev_ns = self.smoothed_interval_ns.load(Ordering::Relaxed) as f64;
                let smoothed_ns = prev_ns * 0.9 + dt_ns as f64 * 0.1;
                self.smoothed_interval_ns
                    .store(smoothed_ns as u64, Ordering::Relaxed);
                let fps = if smoothed_ns > 0.0 {
                    1_000_000_000.0 / smoothed_ns
                } else {
                    0.0
                };
                self.measured_fps_bits
                    .store(fps.to_bits(), Ordering::Relaxed);
            }
        }

        let has_pic = frame.has_picture;
        self.latest_has_picture.store(has_pic, Ordering::Release);
        if has_pic {
            self.last_picture_ns.store(now_ns, Ordering::Release);
        }

        if let Ok(mut guard) = self.slot.lock() {
            let next_seq = self.latest_seq.load(Ordering::Relaxed) + 1;
            frame.sequence = next_seq;
            guard.back_frame = frame;
            self.latest_seq.store(next_seq, Ordering::Release);
        }
    }
}

/// Safe Rust video capture controller with `Arc`-owned worker state and bounded teardown.
pub struct VideoCapture {
    state: Arc<VideoSharedState>,
    worker: Option<JoinHandle<()>>,
    policy: XioctlPolicy,
}

impl Default for VideoCapture {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoCapture {
    pub fn new() -> Self {
        Self::with_policy(XioctlPolicy::default())
    }

    pub fn with_policy(policy: XioctlPolicy) -> Self {
        Self {
            state: Arc::new(VideoSharedState::default()),
            worker: None,
            policy,
        }
    }

    pub fn policy(&self) -> XioctlPolicy {
        self.policy
    }

    pub fn set_policy(&mut self, policy: XioctlPolicy) {
        self.policy = policy;
    }

    pub fn is_running(&self) -> bool {
        self.state.running.load(Ordering::Acquire)
    }

    pub fn is_worker_alive(&self) -> bool {
        self.state.worker_alive.load(Ordering::Acquire)
    }

    pub fn set_standby_mode(&self, standby: bool) {
        self.state.standby_mode.store(standby, Ordering::Release);
    }

    pub fn is_standby_mode(&self) -> bool {
        self.state.standby_mode.load(Ordering::Acquire)
    }

    pub fn latest_sequence(&self) -> u64 {
        self.state.latest_seq.load(Ordering::Acquire)
    }

    pub fn measured_fps(&self) -> f64 {
        f64::from_bits(self.state.measured_fps_bits.load(Ordering::Relaxed))
    }

    pub fn smoothed_interval_sec(&self) -> f64 {
        self.state.smoothed_interval_ns.load(Ordering::Relaxed) as f64 / 1_000_000_000.0
    }

    pub fn latest_frame_has_picture(&self) -> bool {
        self.state.latest_has_picture.load(Ordering::Acquire)
    }

    pub fn last_sample_ns(&self) -> u64 {
        self.state.last_sample_ns.load(Ordering::Acquire)
    }

    pub fn last_picture_ns(&self) -> u64 {
        self.state.last_picture_ns.load(Ordering::Acquire)
    }

    pub fn active_mode(&self) -> CaptureMode {
        self.state
            .slot
            .lock()
            .map(|g| g.active_mode.clone())
            .unwrap_or_default()
    }

    pub fn last_error(&self) -> String {
        self.state
            .slot
            .lock()
            .map(|g| g.last_error.clone())
            .unwrap_or_default()
    }

    /// Transitions into running state for `mode` and spawns `worker_fn`.
    ///
    /// Fails fast with [`CaptureError::AlreadyRunning`] before touching `active_mode`
    /// if a previous worker is still alive (preserving v1.1.0 fix #26).
    pub fn start_with_worker<F>(&mut self, mode: CaptureMode, worker_fn: F) -> Result<(), CaptureError>
    where
        F: FnOnce(Arc<VideoSharedState>, CaptureMode) + Send + 'static,
    {
        self.stop();

        if self.state.worker_alive.load(Ordering::Acquire) {
            self.state
                .set_last_error("Previous capture worker is still stopping, retrying");
            return Err(CaptureError::AlreadyRunning);
        }

        let initial_interval_ns = (1_000_000_000.0 / mode.fps().max(1.0)) as u64;
        if let Ok(mut guard) = self.state.slot.lock() {
            guard.last_error.clear();
            guard.active_mode = mode.clone();
            guard.back_frame = VideoFrame::default();
        }

        self.state.latest_seq.store(0, Ordering::Release);
        self.state
            .measured_fps_bits
            .store(0.0f64.to_bits(), Ordering::Relaxed);
        self.state
            .smoothed_interval_ns
            .store(initial_interval_ns, Ordering::Relaxed);
        self.state
            .latest_has_picture
            .store(false, Ordering::Release);
        self.state.last_sample_ns.store(0, Ordering::Release);
        self.state.last_picture_ns.store(0, Ordering::Release);
        self.state.stop_requested.store(false, Ordering::Release);
        self.state.running.store(true, Ordering::Release);
        self.state.worker_alive.store(true, Ordering::Release);

        let st = Arc::clone(&self.state);
        self.worker = Some(thread::spawn(move || {
            worker_fn(Arc::clone(&st), mode);
            st.running.store(false, Ordering::Release);
            st.worker_alive.store(false, Ordering::Release);
        }));
        Ok(())
    }

    /// Publishes a frame directly into the capture slot (useful for tests/adapters).
    pub fn push_frame(&self, frame: VideoFrame) {
        self.state.publish_frame(frame);
    }

    /// Copies the latest frame into `out` if its sequence exceeds `last_seq`.
    ///
    /// Uses copy semantics (preserving v1.1.0 fix #40) so multiple consumers
    /// or retries with the same `last_seq` observe the same frame consistently.
    pub fn acquire_latest_frame(&self, last_seq: u64, out: &mut VideoFrame) -> bool {
        if self.state.latest_seq.load(Ordering::Acquire) <= last_seq {
            return false;
        }
        let Ok(guard) = self.state.slot.lock() else {
            return false;
        };
        if guard.back_frame.sequence <= last_seq || guard.back_frame.data.is_empty() {
            return false;
        }
        out.clone_from(&guard.back_frame);
        true
    }

    /// Requests worker stop, resets signal/timestamp atomics (fix #38),
    /// and waits up to `policy.stop_timeout` before returning without blocking forever.
    pub fn stop(&mut self) {
        self.state.running.store(false, Ordering::Release);
        self.state
            .latest_has_picture
            .store(false, Ordering::Release);
        self.state.last_sample_ns.store(0, Ordering::Release);
        self.state.last_picture_ns.store(0, Ordering::Release);
        self.state.stop_requested.store(true, Ordering::Release);
        self.wait_and_reap(self.policy.stop_timeout);
    }

    fn wait_and_reap(&mut self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        while self.state.worker_alive.load(Ordering::Acquire) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        if !self.state.worker_alive.load(Ordering::Acquire) {
            if let Some(handle) = self.worker.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for VideoCapture {
    fn drop(&mut self) {
        self.stop();
        self.wait_and_reap(self.policy.drop_timeout);
        // If a worker is still stuck past drop_timeout, dropping the JoinHandle
        // detaches it safely: it only holds Arc<VideoSharedState>, never `&self`.
        let _ = self.worker.take();
    }
}
