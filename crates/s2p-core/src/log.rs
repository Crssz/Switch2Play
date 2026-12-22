//! Thread-safe ring buffer and rotating file logger for Switch2Play 2.0.

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// Maximum number of recent log lines retained in memory for crash dumps.
pub const RING_CAPACITY: usize = 512;

/// Maximum log file size before rotating to `<path>.1` (8 MiB).
pub const MAX_LOG_BYTES: u64 = 8 * 1024 * 1024;

/// Log severity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Level {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
    Off = 4,
}

impl Level {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Debug,
            1 => Self::Info,
            2 => Self::Warn,
            3 => Self::Error,
            _ => Self::Off,
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "debug" => Self::Debug,
            "info" => Self::Info,
            "warn" | "warning" => Self::Warn,
            "error" => Self::Error,
            "off" | "none" => Self::Off,
            _ => Self::Info,
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::Debug => "DEBUG",
            Self::Info => "INFO ",
            Self::Warn => "WARN ",
            Self::Error => "ERROR",
            Self::Off => "OFF  ",
        }
    }
}

/// Bounded FIFO ring buffer storing the most recent formatted log lines.
#[derive(Debug)]
pub struct RingBuffer {
    cap: usize,
    lines: VecDeque<String>,
}

impl RingBuffer {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            lines: VecDeque::with_capacity(cap.max(1)),
        }
    }

    pub fn push(&mut self, line: String) {
        if self.lines.len() >= self.cap {
            self.lines.pop_front();
        }
        self.lines.push_back(line);
    }

    pub fn len(&self) -> usize {
        self.lines.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    pub fn snapshot(&self) -> Vec<String> {
        self.lines.iter().cloned().collect()
    }
}

struct LoggerState {
    ring: RingBuffer,
    file: Option<File>,
    path: Option<PathBuf>,
    written_bytes: u64,
}

impl LoggerState {
    fn new() -> Self {
        Self {
            ring: RingBuffer::new(RING_CAPACITY),
            file: None,
            path: None,
            written_bytes: 0,
        }
    }

    fn open_path(&mut self, path: &Path) {
        rotate_if_oversized(path);
        let initial_len = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .ok();
        self.file = file;
        self.path = Some(path.to_path_buf());
        self.written_bytes = initial_len;
    }

    fn maybe_rotate(&mut self) {
        if self.written_bytes <= MAX_LOG_BYTES {
            return;
        }
        let Some(path) = self.path.clone() else {
            return;
        };
        self.file = None;
        rotate_path(&path);
        self.file = OpenOptions::new().create(true).append(true).open(&path).ok();
        self.written_bytes = 0;
    }
}

fn rotate_path(path: &Path) {
    let mut rotated = path.as_os_str().to_os_string();
    rotated.push(".1");
    let rotated = PathBuf::from(rotated);
    let _ = fs::remove_file(&rotated);
    let _ = fs::rename(path, &rotated);
}

fn rotate_if_oversized(path: &Path) {
    if let Ok(meta) = fs::metadata(path) {
        if meta.len() > MAX_LOG_BYTES {
            rotate_path(path);
        }
    }
}

fn state() -> &'static Mutex<LoggerState> {
    static STATE: OnceLock<Mutex<LoggerState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(LoggerState::new()))
}

static CURRENT_LEVEL: AtomicU8 = AtomicU8::new(Level::Info as u8);

/// Sets the global minimum log level.
pub fn set_level(lvl: Level) {
    CURRENT_LEVEL.store(lvl as u8, Ordering::Relaxed);
}

/// Returns the current global minimum log level.
pub fn level() -> Level {
    Level::from_u8(CURRENT_LEVEL.load(Ordering::Relaxed))
}

/// Initializes the global logger, applying `$S2P_LOG` and `$S2P_LOG_FILE` when unset.
pub fn init(log_path: Option<&Path>, lvl: Option<Level>) {
    let resolved_level = lvl.unwrap_or_else(|| {
        std::env::var("S2P_LOG")
            .ok()
            .map(|s| Level::from_str_lossy(&s))
            .unwrap_or(Level::Info)
    });
    set_level(resolved_level);

    let resolved_path = log_path
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os("S2P_LOG_FILE").map(PathBuf::from));

    if let Ok(mut guard) = state().lock() {
        if let Some(ref p) = resolved_path {
            guard.open_path(p);
        }
        let header = format!(
            "=== {} log started (level={}) ===\n",
            crate::version::full_version(),
            resolved_level.tag()
        );
        if let Some(ref mut f) = guard.file {
            if f.write_all(header.as_bytes()).is_ok() {
                guard.written_bytes = guard.written_bytes.saturating_add(header.len() as u64);
            }
        }
        guard.ring.push(header);
    }
}

fn format_epoch_ms() -> String {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!("{}.{:03}", d.as_secs(), d.subsec_millis())
}

fn base_name(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

/// Writes a structured log entry if `lvl >= level()`.
pub fn write(lvl: Level, file: &str, line: u32, msg: std::fmt::Arguments<'_>) {
    if (lvl as u8) < CURRENT_LEVEL.load(Ordering::Relaxed) {
        return;
    }
    let formatted = format!(
        "{} | {} | {}:{} | {}\n",
        format_epoch_ms(),
        lvl.tag(),
        base_name(file),
        line,
        msg
    );
    if let Ok(mut guard) = state().lock() {
        guard.ring.push(formatted.clone());
        guard.maybe_rotate();
        if let Some(ref mut f) = guard.file {
            if f.write_all(formatted.as_bytes()).is_ok() {
                guard.written_bytes = guard.written_bytes.saturating_add(formatted.len() as u64);
            }
        }
    }
}

/// Returns a snapshot of the most recent log lines from the in-memory ring buffer.
pub fn recent_lines() -> Vec<String> {
    state()
        .lock()
        .map(|g| g.ring.snapshot())
        .unwrap_or_default()
}

#[macro_export]
macro_rules! log_debug {
    ($($arg:tt)*) => {
        $crate::log::write($crate::log::Level::Debug, file!(), line!(), format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! log_info {
    ($($arg:tt)*) => {
        $crate::log::write($crate::log::Level::Info, file!(), line!(), format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! log_warn {
    ($($arg:tt)*) => {
        $crate::log::write($crate::log::Level::Warn, file!(), line!(), format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! log_error {
    ($($arg:tt)*) => {
        $crate::log::write($crate::log::Level::Error, file!(), line!(), format_args!($($arg)*))
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_wraps_at_capacity() {
        let mut rb = RingBuffer::new(3);
        assert!(rb.is_empty());
        rb.push("one".into());
        rb.push("two".into());
        rb.push("three".into());
        rb.push("four".into());
        assert_eq!(rb.len(), 3);
        assert_eq!(rb.snapshot(), vec!["two", "three", "four"]);
    }

    #[test]
    fn level_parsing() {
        assert_eq!(Level::from_str_lossy("DEBUG"), Level::Debug);
        assert_eq!(Level::from_str_lossy("warning"), Level::Warn);
        assert_eq!(Level::from_str_lossy("error"), Level::Error);
        assert_eq!(Level::from_str_lossy("off"), Level::Off);
        assert_eq!(Level::from_str_lossy("bogus"), Level::Info);
    }

    #[test]
    fn write_records_into_global_ring() {
        set_level(Level::Info);
        write(Level::Info, "src/test.rs", 42, format_args!("hello {}", 123));
        let lines = recent_lines();
        assert!(lines.iter().any(|l| l.contains("test.rs:42 | hello 123")));
    }
}
