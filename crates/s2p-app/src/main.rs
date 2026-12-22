//! Switch2Play 2.0 application entry point.
//!
//! Coordinates configuration, runtime policies, single-instance locking, and
//! launches the native desktop runtime provided by `s2p-sys`.

use std::path::PathBuf;
use std::process::ExitCode;

use s2p_capture::{AudioPolicy, XioctlPolicy};
use s2p_core::{log, log_info, version, Settings};
use s2p_render::{required_shader_names, ACQUIRE_TIMEOUT_NS, FENCE_TIMEOUT_NS};
use s2p_sys::{bridge_version_tag, run_native, try_acquire_instance_lock};
use s2p_ui::TrayConfig;

#[derive(Debug, Default, PartialEq, Eq)]
struct CliOptions {
    show_version: bool,
    force_show: bool,
    start_tray: bool,
    start_standby: bool,
    settings_path: Option<PathBuf>,
}

fn parse_args<I: IntoIterator<Item = String>>(args: I) -> CliOptions {
    let mut opts = CliOptions::default();
    let mut iter = args.into_iter().skip(1);
    while let Some(arg) = iter.next() {
        match arg.to_ascii_lowercase().as_str() {
            "--version" | "-v" => opts.show_version = true,
            "--show" => opts.force_show = true,
            "--tray" => opts.start_tray = true,
            "--standby" => opts.start_standby = true,
            "--settings" => opts.settings_path = iter.next().map(PathBuf::from),
            _ => {}
        }
    }
    opts
}

fn lock_file_path() -> PathBuf {
    let base = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join("switch2play.lock")
}

fn default_settings_path() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("settings.ini")))
        .unwrap_or_else(|| PathBuf::from("settings.ini"))
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().collect();
    let opts = parse_args(raw_args.iter().cloned());

    if opts.show_version {
        println!("{}", version::full_version());
        return ExitCode::SUCCESS;
    }

    let lock_path = lock_file_path();
    let lock_path_str = lock_path.to_string_lossy();
    let Some(_instance_lock) = try_acquire_instance_lock(&lock_path_str) else {
        eprintln!("Switch2Play is already running.");
        return ExitCode::SUCCESS;
    };

    // Initialize logging only after acquiring the single-instance lock.
    log::init(None, None);

    let settings_path = opts.settings_path.unwrap_or_else(default_settings_path);
    let settings = Settings::load(&settings_path).unwrap_or_default();
    let launch_to_tray =
        settings.should_launch_to_tray(opts.force_show, opts.start_tray, opts.start_standby);

    let xioctl_policy = XioctlPolicy::default();
    let audio_policy = AudioPolicy::default();
    let tray_cfg = TrayConfig::default();
    let shader_count = required_shader_names().count();
    let full_ver = version::full_version();

    log_info!(
        "{} starting (pid={}, bridge_tag={}, lock={}, launch_to_tray={}, aa={}, fg={}, shaders={}, fence_ns={}, acquire_ns={}, xioctl_timeout_ms={}, audio_timeout_ms={}, tray_timeout_ms={})",
        full_ver,
        std::process::id(),
        bridge_version_tag(),
        lock_path.display(),
        launch_to_tray,
        settings.aa_mode.display_name(),
        settings.frame_gen_enabled,
        shader_count,
        FENCE_TIMEOUT_NS,
        ACQUIRE_TIMEOUT_NS,
        xioctl_policy.max_total_duration.as_millis(),
        audio_policy.mainloop_timeout.as_millis(),
        tray_cfg.dbus_timeout.as_millis()
    );

    let rc = run_native(&raw_args, &full_ver);
    if rc == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(rc.clamp(1, 255) as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cli_flags() {
        let opts = parse_args(vec![
            "switch2play".into(),
            "--version".into(),
            "--show".into(),
            "--tray".into(),
            "--settings".into(),
            "/tmp/test.ini".into(),
        ]);
        assert!(opts.show_version);
        assert!(opts.force_show);
        assert!(opts.start_tray);
        assert!(!opts.start_standby);
        assert_eq!(opts.settings_path, Some(PathBuf::from("/tmp/test.ini")));
    }

    #[test]
    fn lock_path_ends_with_expected_filename() {
        assert_eq!(
            lock_file_path().file_name().and_then(|n| n.to_str()),
            Some("switch2play.lock")
        );
    }
}
