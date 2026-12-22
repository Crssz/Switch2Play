//! Application settings and INI persistence for Switch2Play 2.0.
//!
//! All numeric fields are validated with `is_finite()` before clamping so
//! corrupted `NaN`/`Inf` values in `settings.ini` never propagate.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

/// Clamps `v` to `[min, max]`, returning `default` if `v` is `NaN` or infinite.
#[inline]
pub fn clamp_finite(v: f32, min: f32, max: f32, default: f32) -> f32 {
    if v.is_finite() {
        v.clamp(min, max)
    } else {
        default
    }
}

/// Anti-aliasing / neural restoration mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum AntiAliasMode {
    Off = 0,
    #[default]
    ArtCnnSsaa = 1,
    ArtCnnPlusCmaa2 = 2,
    DirectMlOnnx = 3,
    Cmaa2 = 4,
    AiCnnNatural = 5,
    AiCnnCrisp = 6,
    AiCnnPlusSmaa = 7,
    Smaa1x = 8,
}

impl AntiAliasMode {
    pub const COUNT: i32 = 9;

    pub fn from_i32_clamped(v: i32) -> Self {
        match v.clamp(0, Self::COUNT - 1) {
            0 => Self::Off,
            1 => Self::ArtCnnSsaa,
            2 => Self::ArtCnnPlusCmaa2,
            3 => Self::DirectMlOnnx,
            4 => Self::Cmaa2,
            5 => Self::AiCnnNatural,
            6 => Self::AiCnnCrisp,
            7 => Self::AiCnnPlusSmaa,
            _ => Self::Smaa1x,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Off => "Off (Raw)",
            Self::ArtCnnSsaa => "ArtCNN Neural SSAA",
            Self::ArtCnnPlusCmaa2 => "ArtCNN + CMAA2",
            Self::DirectMlOnnx => "DirectML ONNX AI",
            Self::Cmaa2 => "CMAA2 (Analytical)",
            Self::AiCnnNatural => "Anime4K AI (Natural)",
            Self::AiCnnCrisp => "Anime4K AI (Crisp)",
            Self::AiCnnPlusSmaa => "Anime4K + SMAA",
            Self::Smaa1x => "SMAA 1x (Fast)",
        }
    }
}

/// Spatial upscaler mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum UpscalerMode {
    #[default]
    Fsr1Easu = 0,
    ArtCnn2x = 1,
    DirectMl2x = 2,
    Bicubic = 3,
    Bilinear = 4,
}

impl UpscalerMode {
    pub const COUNT: i32 = 5;

    pub fn from_i32_clamped(v: i32) -> Self {
        match v.clamp(0, Self::COUNT - 1) {
            0 => Self::Fsr1Easu,
            1 => Self::ArtCnn2x,
            2 => Self::DirectMl2x,
            3 => Self::Bicubic,
            _ => Self::Bilinear,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Fsr1Easu => "AMD FSR 1.0 (EASU)",
            Self::ArtCnn2x => "ArtCNN 2x Neural SR",
            Self::DirectMl2x => "DirectML ONNX 2x SR",
            Self::Bicubic => "Catmull-Rom Bicubic",
            Self::Bilinear => "Bilinear (Fast)",
        }
    }
}

/// Display scaling layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum ScaleLayout {
    #[default]
    FitAspect = 0,
    Native1to1 = 1,
    FillScreen = 2,
}

impl ScaleLayout {
    pub const COUNT: i32 = 3;

    pub fn from_i32_clamped(v: i32) -> Self {
        match v.clamp(0, Self::COUNT - 1) {
            0 => Self::FitAspect,
            1 => Self::Native1to1,
            _ => Self::FillScreen,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::FitAspect => "Fit Screen (16:9)",
            Self::Native1to1 => "1:1 Native Pixels",
            Self::FillScreen => "Fill Screen",
        }
    }
}

/// HDMI color range interpretation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum ColorRange {
    #[default]
    Auto = 0,
    Limited = 1,
    Full = 2,
}

impl ColorRange {
    pub const COUNT: i32 = 3;

    pub fn from_i32_clamped(v: i32) -> Self {
        match v.clamp(0, Self::COUNT - 1) {
            0 => Self::Auto,
            1 => Self::Limited,
            _ => Self::Full,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Limited => "Limited (16-235)",
            Self::Full => "Full (0-255)",
        }
    }
}

/// Persistent user settings matching `settings.ini` from Switch2Play v1.x.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    // Capture preferences
    pub preferred_video_device: String,
    pub preferred_audio_device: String,
    pub selected_mode_index: i32,

    // Image quality
    pub aa_mode: AntiAliasMode,
    pub ai_strength: f32,
    pub temporal_aa_enabled: bool,
    pub taa_strength: f32,
    pub guided_chroma: bool,
    pub deband_strength: f32,
    pub onnx_model_index: i32,
    pub upscaler: UpscalerMode,
    pub scale_layout: ScaleLayout,
    pub color_range: ColorRange,
    pub rcas_sharpness: f32,
    pub hdr_tonemap: bool,

    // 2x Frame Generation
    pub frame_gen_enabled: bool,
    pub fg_flow_smoothness: f32,
    pub fg_scene_cut_threshold: f32,
    pub fg_hud_protect: bool,

    // Audio
    pub audio_enabled: bool,
    pub audio_muted: bool,
    pub audio_volume: f32,

    // Display / UI
    pub start_fullscreen: bool,
    pub allow_tearing: bool,
    pub show_perf_hud: bool,
    pub split_compare: bool,
    pub split_pos: f32,

    // Auto signal detection & standby
    pub auto_detect_signal: bool,
    pub auto_fullscreen_on_signal: bool,
    pub auto_standby_on_signal_loss: bool,
    pub signal_loss_delay_sec: f32,
    /// Explicit opt-in for launching hidden in the tray (defaults to `false`).
    pub start_in_tray: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            preferred_video_device: "Live Gamer Ultra 2.1".to_string(),
            preferred_audio_device: "Live Gamer Ultra 2.1".to_string(),
            selected_mode_index: -1,

            aa_mode: AntiAliasMode::ArtCnnSsaa,
            ai_strength: 0.85,
            temporal_aa_enabled: true,
            taa_strength: 0.60,
            guided_chroma: true,
            deband_strength: 0.35,
            onnx_model_index: 0,
            upscaler: UpscalerMode::Fsr1Easu,
            scale_layout: ScaleLayout::FitAspect,
            color_range: ColorRange::Auto,
            rcas_sharpness: 0.25,
            hdr_tonemap: true,

            frame_gen_enabled: true,
            fg_flow_smoothness: 0.65,
            fg_scene_cut_threshold: 0.22,
            fg_hud_protect: true,

            audio_enabled: true,
            audio_muted: false,
            audio_volume: 1.0,

            start_fullscreen: false,
            allow_tearing: true,
            show_perf_hud: true,
            split_compare: false,
            split_pos: 0.5,

            auto_detect_signal: true,
            auto_fullscreen_on_signal: true,
            auto_standby_on_signal_loss: true,
            signal_loss_delay_sec: 6.0,
            start_in_tray: false,
        }
    }
}

impl Settings {
    /// Determines whether the app should launch hidden to the system tray.
    ///
    /// Respects `start_in_tray = false` even when `auto_detect_signal` and
    /// `auto_standby_on_signal_loss` are enabled.
    pub fn should_launch_to_tray(&self, force_show: bool, cli_tray: bool, cli_standby: bool) -> bool {
        !force_show && (cli_tray || cli_standby || self.start_in_tray)
    }

    /// Parses settings from an INI string.
    pub fn parse_ini(text: &str) -> Self {
        let mut ini: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
        let mut section = String::new();

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_string();
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                ini.entry(section.clone())
                    .or_default()
                    .insert(k.trim().to_string(), v.trim().to_string());
            }
        }

        let mut s = Self::default();

        let get_str = |sec: &str, key: &str, def: &str| -> String {
            ini.get(sec)
                .and_then(|m| m.get(key))
                .cloned()
                .unwrap_or_else(|| def.to_string())
        };
        let get_i32 = |sec: &str, key: &str, def: i32| -> i32 {
            ini.get(sec)
                .and_then(|m| m.get(key))
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(def)
        };
        let get_bool = |sec: &str, key: &str, def: bool| -> bool {
            ini.get(sec)
                .and_then(|m| m.get(key))
                .and_then(|v| v.parse::<i32>().ok())
                .map(|n| n != 0)
                .unwrap_or(def)
        };
        let get_f32 = |sec: &str, key: &str, min: f32, max: f32, def: f32| -> f32 {
            let raw = ini
                .get(sec)
                .and_then(|m| m.get(key))
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(def);
            clamp_finite(raw, min, max, def)
        };

        s.preferred_video_device = get_str("Capture", "VideoDevice", &s.preferred_video_device);
        s.preferred_audio_device = get_str("Capture", "AudioDevice", &s.preferred_audio_device);
        s.selected_mode_index = get_i32("Capture", "ModeIndex", s.selected_mode_index);

        s.aa_mode = AntiAliasMode::from_i32_clamped(get_i32("Image", "AAMode", s.aa_mode as i32));
        s.ai_strength = get_f32("Image", "AIStrength", 0.0, 1.0, s.ai_strength);
        s.temporal_aa_enabled = get_bool("Image", "TemporalAA", s.temporal_aa_enabled);
        s.taa_strength = get_f32("Image", "TAAStrength", 0.0, 1.0, s.taa_strength);
        s.guided_chroma = get_bool("Image", "GuidedChroma", s.guided_chroma);
        s.deband_strength = get_f32("Image", "DebandStrength", 0.0, 1.0, s.deband_strength);
        s.onnx_model_index = get_i32("Image", "OnnxModelIndex", s.onnx_model_index).max(0);
        s.upscaler = UpscalerMode::from_i32_clamped(get_i32("Image", "Upscaler", s.upscaler as i32));
        s.scale_layout = ScaleLayout::from_i32_clamped(get_i32("Image", "ScaleLayout", s.scale_layout as i32));
        s.color_range = ColorRange::from_i32_clamped(get_i32("Image", "ColorRange", s.color_range as i32));
        s.rcas_sharpness = get_f32("Image", "RCASSharpness", 0.0, 1.0, s.rcas_sharpness);
        s.hdr_tonemap = get_bool("Image", "HDRTonemap", s.hdr_tonemap);

        s.frame_gen_enabled = get_bool("FrameGen", "Enabled", s.frame_gen_enabled);
        s.fg_flow_smoothness = get_f32("FrameGen", "FlowSmoothness", 0.0, 1.0, s.fg_flow_smoothness);
        s.fg_scene_cut_threshold = get_f32("FrameGen", "SceneCutThreshold", 0.05, 0.8, s.fg_scene_cut_threshold);
        s.fg_hud_protect = get_bool("FrameGen", "HudProtect", s.fg_hud_protect);

        s.audio_enabled = get_bool("Audio", "Enabled", s.audio_enabled);
        s.audio_muted = get_bool("Audio", "Muted", s.audio_muted);
        s.audio_volume = get_f32("Audio", "Volume", 0.0, 1.5, s.audio_volume);

        s.start_fullscreen = get_bool("Display", "StartFullscreen", s.start_fullscreen);
        s.allow_tearing = get_bool("Display", "AllowTearing", s.allow_tearing);
        s.show_perf_hud = get_bool("Display", "ShowPerfHud", s.show_perf_hud);

        s.auto_detect_signal = get_bool("AutoSignal", "Enabled", s.auto_detect_signal);
        s.auto_fullscreen_on_signal = get_bool("AutoSignal", "AutoFullscreen", s.auto_fullscreen_on_signal);
        s.auto_standby_on_signal_loss = get_bool("AutoSignal", "AutoStandby", s.auto_standby_on_signal_loss);
        s.signal_loss_delay_sec = get_f32("AutoSignal", "LossDelaySec", 2.0, 30.0, s.signal_loss_delay_sec);
        s.start_in_tray = get_bool("AutoSignal", "StartInTray", s.start_in_tray);

        s
    }

    /// Serializes settings into INI format compatible with Switch2Play v1.x.
    pub fn to_ini(&self) -> String {
        let mut out = String::with_capacity(512);
        let b = |v: bool| if v { 1 } else { 0 };
        let _ = writeln!(out, "[Capture]");
        let _ = writeln!(out, "VideoDevice={}", self.preferred_video_device);
        let _ = writeln!(out, "AudioDevice={}", self.preferred_audio_device);
        let _ = writeln!(out, "ModeIndex={}", self.selected_mode_index);
        let _ = writeln!(out);

        let _ = writeln!(out, "[Image]");
        let _ = writeln!(out, "AAMode={}", self.aa_mode as i32);
        let _ = writeln!(out, "AIStrength={:.3}", self.ai_strength);
        let _ = writeln!(out, "TemporalAA={}", b(self.temporal_aa_enabled));
        let _ = writeln!(out, "TAAStrength={:.3}", self.taa_strength);
        let _ = writeln!(out, "GuidedChroma={}", b(self.guided_chroma));
        let _ = writeln!(out, "DebandStrength={:.3}", self.deband_strength);
        let _ = writeln!(out, "OnnxModelIndex={}", self.onnx_model_index);
        let _ = writeln!(out, "Upscaler={}", self.upscaler as i32);
        let _ = writeln!(out, "ScaleLayout={}", self.scale_layout as i32);
        let _ = writeln!(out, "ColorRange={}", self.color_range as i32);
        let _ = writeln!(out, "RCASSharpness={:.3}", self.rcas_sharpness);
        let _ = writeln!(out, "HDRTonemap={}", b(self.hdr_tonemap));
        let _ = writeln!(out);

        let _ = writeln!(out, "[FrameGen]");
        let _ = writeln!(out, "Enabled={}", b(self.frame_gen_enabled));
        let _ = writeln!(out, "FlowSmoothness={:.3}", self.fg_flow_smoothness);
        let _ = writeln!(out, "SceneCutThreshold={:.3}", self.fg_scene_cut_threshold);
        let _ = writeln!(out, "HudProtect={}", b(self.fg_hud_protect));
        let _ = writeln!(out);

        let _ = writeln!(out, "[Audio]");
        let _ = writeln!(out, "Enabled={}", b(self.audio_enabled));
        let _ = writeln!(out, "Muted={}", b(self.audio_muted));
        let _ = writeln!(out, "Volume={:.3}", self.audio_volume);
        let _ = writeln!(out);

        let _ = writeln!(out, "[Display]");
        let _ = writeln!(out, "StartFullscreen={}", b(self.start_fullscreen));
        let _ = writeln!(out, "AllowTearing={}", b(self.allow_tearing));
        let _ = writeln!(out, "ShowPerfHud={}", b(self.show_perf_hud));
        let _ = writeln!(out);

        let _ = writeln!(out, "[AutoSignal]");
        let _ = writeln!(out, "Enabled={}", b(self.auto_detect_signal));
        let _ = writeln!(out, "AutoFullscreen={}", b(self.auto_fullscreen_on_signal));
        let _ = writeln!(out, "AutoStandby={}", b(self.auto_standby_on_signal_loss));
        let _ = writeln!(out, "LossDelaySec={:.3}", self.signal_loss_delay_sec);
        let _ = writeln!(out, "StartInTray={}", b(self.start_in_tray));
        out
    }

    /// Loads settings from disk. Returns `Settings::default()` if the file does not exist.
    pub fn load(path: &Path) -> io::Result<Self> {
        match fs::read_to_string(path) {
            Ok(text) => Ok(Self::parse_ini(&text)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e),
        }
    }

    /// Atomically saves settings to disk by writing a temp file and renaming.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp = path.with_extension("ini.tmp");
        fs::write(&tmp, self.to_ini())?;
        fs::rename(&tmp, path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_ini_preserves_values() {
        let mut s = Settings::default();
        s.preferred_video_device = "Test Capture".to_string();
        s.selected_mode_index = 3;
        s.aa_mode = AntiAliasMode::Cmaa2;
        s.ai_strength = 0.42;
        s.temporal_aa_enabled = false;
        s.audio_volume = 1.25;
        s.signal_loss_delay_sec = 12.5;
        s.start_in_tray = true;

        let parsed = Settings::parse_ini(&s.to_ini());
        assert_eq!(parsed.preferred_video_device, "Test Capture");
        assert_eq!(parsed.selected_mode_index, 3);
        assert_eq!(parsed.aa_mode, AntiAliasMode::Cmaa2);
        assert!((parsed.ai_strength - 0.42).abs() < 1e-3);
        assert!(!parsed.temporal_aa_enabled);
        assert!((parsed.audio_volume - 1.25).abs() < 1e-3);
        assert!((parsed.signal_loss_delay_sec - 12.5).abs() < 1e-3);
        assert!(parsed.start_in_tray);
    }

    #[test]
    fn nan_and_inf_fall_back_to_defaults() {
        let ini = "\
[Image]
AIStrength=NaN
TAAStrength=inf
DebandStrength=-inf
RCASSharpness=nan
[FrameGen]
FlowSmoothness=NaN
SceneCutThreshold=inf
[Audio]
Volume=NaN
[AutoSignal]
LossDelaySec=nan
";
        let def = Settings::default();
        let parsed = Settings::parse_ini(ini);
        assert_eq!(parsed.ai_strength, def.ai_strength);
        assert_eq!(parsed.taa_strength, def.taa_strength);
        assert_eq!(parsed.deband_strength, def.deband_strength);
        assert_eq!(parsed.rcas_sharpness, def.rcas_sharpness);
        assert_eq!(parsed.fg_flow_smoothness, def.fg_flow_smoothness);
        assert_eq!(parsed.fg_scene_cut_threshold, def.fg_scene_cut_threshold);
        assert_eq!(parsed.audio_volume, def.audio_volume);
        assert_eq!(parsed.signal_loss_delay_sec, def.signal_loss_delay_sec);
    }

    #[test]
    fn out_of_range_values_are_clamped() {
        let ini = "\
[Image]
AAMode=999
Upscaler=-5
ScaleLayout=42
ColorRange=9
AIStrength=2.5
OnnxModelIndex=-3
[Audio]
Volume=9.0
[AutoSignal]
LossDelaySec=0.1
";
        let parsed = Settings::parse_ini(ini);
        assert_eq!(parsed.aa_mode, AntiAliasMode::Smaa1x);
        assert_eq!(parsed.upscaler, UpscalerMode::Fsr1Easu);
        assert_eq!(parsed.scale_layout, ScaleLayout::FillScreen);
        assert_eq!(parsed.color_range, ColorRange::Full);
        assert_eq!(parsed.ai_strength, 1.0);
        assert_eq!(parsed.onnx_model_index, 0);
        assert_eq!(parsed.audio_volume, 1.5);
        assert_eq!(parsed.signal_loss_delay_sec, 2.0);
    }

    #[test]
    fn start_in_tray_semantics_respected() {
        let s = Settings::default();
        assert!(!s.start_in_tray);
        assert!(s.auto_detect_signal && s.auto_standby_on_signal_loss);
        assert!(!s.should_launch_to_tray(false, false, false));
        assert!(s.should_launch_to_tray(false, true, false));
        assert!(s.should_launch_to_tray(false, false, true));
        assert!(!s.should_launch_to_tray(true, true, true));

        let mut opt_in = s;
        opt_in.start_in_tray = true;
        assert!(opt_in.should_launch_to_tray(false, false, false));
        assert!(!opt_in.should_launch_to_tray(true, false, false));
    }

    #[test]
    fn save_and_load_file_round_trip() {
        let path = std::env::temp_dir().join(format!("s2p_settings_test_{}.ini", std::process::id()));
        let mut s = Settings::default();
        s.audio_muted = true;
        s.save(&path).expect("save failed");
        let loaded = Settings::load(&path).expect("load failed");
        assert!(loaded.audio_muted);
        let _ = fs::remove_file(&path);
    }
}
