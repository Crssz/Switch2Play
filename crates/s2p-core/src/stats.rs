//! Runtime rendering statistics shared between renderer and UI overlay.

/// Snapshot of capture, frame generation, and GPU timing metrics.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RenderStats {
    pub in_width: u32,
    pub in_height: u32,
    pub out_width: u32,
    pub out_height: u32,
    pub win_width: u32,
    pub win_height: u32,
    pub capture_fps: f64,
    pub display_fps: f64,
    pub gpu_time_ms: f64,
    pub frame_gen_active: bool,
    pub temporal_aa_active: bool,
    pub directml_active: bool,
    pub has_signal: bool,
    pub gpu_name: String,
    pub dml_status: String,
}
