//! Core library for Switch2Play 2.0 (pure `std`).

pub mod log;
pub mod settings;
pub mod stats;
pub mod version;

pub use log::Level as LogLevel;
pub use settings::{AntiAliasMode, ColorRange, ScaleLayout, Settings, UpscalerMode};
pub use stats::RenderStats;
pub use version::{full_version, BUILD_DATE, GIT_HASH, VERSION};
