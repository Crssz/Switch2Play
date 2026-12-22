use std::fmt;

/// Pixel formats supported by the video capture subsystem.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PixelFormat {
    #[default]
    Unknown,
    Nv12,
    Yuy2,
    P010,
    Bgra32,
    Bgr24,
    MjpgToNv12,
}

impl PixelFormat {
    /// Human-readable display label matching Switch2Play v1.1.0.
    pub fn as_str(self) -> &'static str {
        match self {
            PixelFormat::Nv12 => "NV12",
            PixelFormat::Yuy2 => "YUY2",
            PixelFormat::P010 => "P010 (HDR10)",
            PixelFormat::Bgra32 => "RGB32",
            PixelFormat::Bgr24 => "RGB24",
            PixelFormat::MjpgToNv12 => "MJPEG",
            PixelFormat::Unknown => "Unknown",
        }
    }

    /// Auto-selection priority (higher is preferred).
    pub fn priority(self) -> i32 {
        match self {
            PixelFormat::Yuy2 => 50,
            PixelFormat::Nv12 => 45,
            PixelFormat::P010 => 40,
            PixelFormat::Bgra32 => 38,
            PixelFormat::Bgr24 => 35,
            PixelFormat::MjpgToNv12 => 15,
            PixelFormat::Unknown => 0,
        }
    }

    /// Default tightly-packed row stride in bytes for `width`, if representable.
    pub fn default_stride(self, width: u32) -> Option<u32> {
        let bpp = match self {
            PixelFormat::Nv12 => 1u32,
            PixelFormat::Yuy2 | PixelFormat::P010 => 2u32,
            PixelFormat::Bgr24 => 3u32,
            PixelFormat::Bgra32 => 4u32,
            PixelFormat::MjpgToNv12 | PixelFormat::Unknown => return None,
        };
        width.checked_mul(bpp)
    }

    /// Total number of logical rows in a contiguous frame buffer (including chroma plane).
    pub fn total_rows(self, height: u32) -> Option<u32> {
        match self {
            PixelFormat::Nv12 | PixelFormat::P010 => height.checked_add(height / 2),
            PixelFormat::Unknown => None,
            _ => Some(height),
        }
    }
}

impl fmt::Display for PixelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Metadata for an enumerated video capture device.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CaptureDeviceInfo {
    pub friendly_name: String,
    pub symbolic_link: String,
}

/// Negotiable capture mode (resolution, frame rate, pixel format).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureMode {
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub format: PixelFormat,
    pub native_stream_index: u32,
    pub native_media_type_index: u32,
    pub v4l2_pixel_format: u32,
    pub label: String,
}

impl Default for CaptureMode {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            fps_num: 60,
            fps_den: 1,
            format: PixelFormat::Unknown,
            native_stream_index: 0,
            native_media_type_index: 0,
            v4l2_pixel_format: 0,
            label: String::new(),
        }
    }
}

impl CaptureMode {
    /// Floating-point frame rate; defaults to `60.0` when `fps_den == 0`.
    pub fn fps(&self) -> f64 {
        if self.fps_den == 0 {
            60.0
        } else {
            f64::from(self.fps_num) / f64::from(self.fps_den)
        }
    }

    /// Total pixels per frame (`width * height`).
    pub fn pixel_count(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }
}

/// Captured video frame with owned pixel storage.
#[derive(Debug, Clone, Default)]
pub struct VideoFrame {
    pub sequence: u64,
    pub timestamp_ns: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: PixelFormat,
    pub has_picture: bool,
    pub data: Vec<u8>,
}

/// Metadata for an enumerated audio capture device.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AudioDeviceInfo {
    pub id: String,
    pub friendly_name: String,
}

/// Result of sampling a video frame for active picture vs blank / no-signal banner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SignalAnalysis {
    pub has_picture: bool,
    pub is_no_signal_banner: bool,
    pub min_y: u8,
    pub max_y: u8,
    pub luma_span: u8,
    pub chroma_span: u8,
    pub active_samples: u32,
    pub colored_samples: u32,
    pub pure_black_samples: u32,
    pub total_samples: u32,
}

/// Errors returned by capture operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureError {
    AlreadyRunning,
    DeviceNotFound,
    PermissionDenied(String),
    Busy,
    Timeout(String),
    Disconnected,
    InvalidFormat(String),
    Io(String),
}

impl fmt::Display for CaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CaptureError::AlreadyRunning => f.write_str("Capture worker is already running"),
            CaptureError::DeviceNotFound => f.write_str("Capture device not found"),
            CaptureError::PermissionDenied(msg) => write!(f, "Permission denied: {msg}"),
            CaptureError::Busy => f.write_str("Capture device is busy"),
            CaptureError::Timeout(msg) => write!(f, "Capture operation timed out: {msg}"),
            CaptureError::Disconnected => f.write_str("Capture device disconnected"),
            CaptureError::InvalidFormat(msg) => write!(f, "Invalid capture format: {msg}"),
            CaptureError::Io(msg) => write!(f, "Capture I/O error: {msg}"),
        }
    }
}

impl std::error::Error for CaptureError {}
