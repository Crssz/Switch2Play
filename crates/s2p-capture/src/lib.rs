//! Safe, zero-dependency Rust capture subsystem for Switch2Play 2.0.
//!
//! Provides:
//! - Core capture types ([`PixelFormat`], [`CaptureMode`], [`VideoFrame`], [`SignalAnalysis`], etc.)
//! - Bounds-checked signal analysis ([`analyze_frame`], [`analyze_video_frame`])
//! - `Arc`-owned [`VideoCapture`] and [`AudioPassthrough`] lifecycle controllers with
//!   explicit timeout/retry policies and copy-semantics frame acquisition.

pub mod analyze;
pub mod audio;
pub mod types;
pub mod video;

pub use analyze::{analyze_frame, analyze_video_frame};
pub use audio::{
    now_ms, select_preferred_audio_device, AudioPassthrough, AudioPolicy, AudioSharedState,
};
pub use types::{
    AudioDeviceInfo, CaptureDeviceInfo, CaptureError, CaptureMode, PixelFormat, SignalAnalysis,
    VideoFrame,
};
pub use video::{
    choose_best_auto_mode, sort_modes, VideoCapture, VideoSharedState, XioctlPolicy,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    fn make_nv12_frame(width: u32, height: u32, y_fill: u8, u_fill: u8, v_fill: u8) -> Vec<u8> {
        let y_bytes = (width * height) as usize;
        let uv_bytes = (width * (height / 2)) as usize;
        let mut buf = vec![y_fill; y_bytes + uv_bytes];
        for i in (y_bytes..buf.len()).step_by(2) {
            buf[i] = u_fill;
            if i + 1 < buf.len() {
                buf[i + 1] = v_fill;
            }
        }
        buf
    }

    #[test]
    fn analyze_empty_and_extreme_pitch_never_panics() {
        assert!(!analyze_frame(&[], 1920, 1080, 1920, PixelFormat::Nv12).has_picture);
        assert!(!analyze_frame(&[0u8; 64], 8, 8, 8, PixelFormat::Nv12).has_picture);
        assert!(!analyze_frame(&[0u8; 64], 64, 64, 0, PixelFormat::Nv12).has_picture);
        assert!(!analyze_frame(&[0u8; 64], 64, 64, i32::MIN, PixelFormat::Nv12).has_picture);
        assert!(!analyze_frame(&[0u8; 16], 64, 64, 64, PixelFormat::Nv12).has_picture);
    }

    #[test]
    fn analyze_black_vs_picture_nv12() {
        let black = make_nv12_frame(64, 36, 0, 128, 128);
        let black_res = analyze_frame(&black, 64, 36, 64, PixelFormat::Nv12);
        assert!(!black_res.has_picture);
        assert!(black_res.total_samples > 0);

        // Varied colored image should be detected as active picture.
        let mut pic = make_nv12_frame(64, 36, 120, 180, 90);
        for y in 0..36u32 {
            for x in 0..64u32 {
                pic[(y * 64 + x) as usize] = ((x * 3 + y * 5) % 256) as u8;
            }
        }
        let pic_res = analyze_frame(&pic, 64, 36, 64, PixelFormat::Nv12);
        assert!(pic_res.has_picture);
        assert!(!pic_res.is_no_signal_banner);
        assert!(pic_res.luma_span > 20);
    }

    #[test]
    fn analyze_negative_pitch_bgra32_bounds_safe() {
        let w = 64u32;
        let h = 36u32;
        let stride = (w * 4) as usize;
        let mut buf = vec![0u8; stride * h as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let off = y * stride + x * 4;
                buf[off] = ((x * 4) % 256) as u8;
                buf[off + 1] = ((y * 7) % 256) as u8;
                buf[off + 2] = (((x + y) * 3) % 256) as u8;
                buf[off + 3] = 255;
            }
        }
        let res = analyze_frame(&buf, w, h, -(stride as i32), PixelFormat::Bgra32);
        assert!(res.has_picture);
        assert!(res.total_samples > 0);
    }

    #[test]
    fn mode_selection_prefers_4k60() {
        let modes = vec![
            CaptureMode {
                width: 1920,
                height: 1080,
                fps_num: 60,
                fps_den: 1,
                format: PixelFormat::Nv12,
                ..CaptureMode::default()
            },
            CaptureMode {
                width: 3840,
                height: 2160,
                fps_num: 60,
                fps_den: 1,
                format: PixelFormat::Yuy2,
                ..CaptureMode::default()
            },
            CaptureMode {
                width: 3840,
                height: 2160,
                fps_num: 30,
                fps_den: 1,
                format: PixelFormat::Nv12,
                ..CaptureMode::default()
            },
        ];
        assert_eq!(choose_best_auto_mode(&modes), Some(1));
        assert_eq!(choose_best_auto_mode(&[]), None);

        let mut sorted = modes.clone();
        sort_modes(&mut sorted);
        assert_eq!(sorted[0].width, 3840);
        assert_eq!(sorted[0].fps_num, 60);
    }

    #[test]
    fn video_capture_copy_semantics_and_stop_resets_atomics() {
        let mut cap = VideoCapture::new();
        let mode = CaptureMode {
            width: 64,
            height: 36,
            fps_num: 60,
            fps_den: 1,
            format: PixelFormat::Nv12,
            ..CaptureMode::default()
        };

        cap.start_with_worker(mode.clone(), |st, _| {
            while !st.stop_requested() {
                thread::sleep(Duration::from_millis(5));
            }
        })
        .expect("start_with_worker should succeed");

        assert!(cap.is_running());
        assert_eq!(cap.active_mode().width, 64);

        let frame = VideoFrame {
            timestamp_ns: 1_000_000_000,
            width: 64,
            height: 36,
            stride: 64,
            format: PixelFormat::Nv12,
            has_picture: true,
            data: make_nv12_frame(64, 36, 128, 128, 128),
            ..VideoFrame::default()
        };
        cap.push_frame(frame);
        assert!(cap.latest_frame_has_picture());
        assert_eq!(cap.last_sample_ns(), 1_000_000_000);
        assert_eq!(cap.last_picture_ns(), 1_000_000_000);

        let mut out1 = VideoFrame::default();
        let mut out2 = VideoFrame::default();
        assert!(cap.acquire_latest_frame(0, &mut out1));
        // Copy semantics: second consumer with same last_seq still receives the frame.
        assert!(cap.acquire_latest_frame(0, &mut out2));
        assert_eq!(out1.sequence, out2.sequence);
        assert_eq!(out1.data, out2.data);
        assert!(!cap.acquire_latest_frame(out1.sequence, &mut out2));

        cap.stop();
        assert!(!cap.is_running());
        assert!(!cap.latest_frame_has_picture());
        assert_eq!(cap.last_sample_ns(), 0);
        assert_eq!(cap.last_picture_ns(), 0);
    }

    #[test]
    fn video_capture_rejects_start_while_old_worker_alive_without_clobbering_mode() {
        let release = Arc::new(AtomicBool::new(false));
        let rel_clone = Arc::clone(&release);
        let policy = XioctlPolicy {
            stop_timeout: Duration::from_millis(20),
            drop_timeout: Duration::from_millis(50),
            ..XioctlPolicy::default()
        };
        let mut cap = VideoCapture::with_policy(policy);
        let mode_a = CaptureMode {
            width: 1920,
            height: 1080,
            fps_num: 60,
            fps_den: 1,
            format: PixelFormat::Nv12,
            ..CaptureMode::default()
        };
        let mode_b = CaptureMode {
            width: 3840,
            height: 2160,
            fps_num: 60,
            fps_den: 1,
            format: PixelFormat::Yuy2,
            ..CaptureMode::default()
        };

        cap.start_with_worker(mode_a.clone(), move |_, _| {
            while !rel_clone.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(5));
            }
        })
        .unwrap();

        let err = cap.start_with_worker(mode_b, |_, _| {}).unwrap_err();
        assert_eq!(err, CaptureError::AlreadyRunning);
        assert_eq!(cap.active_mode().width, 1920);

        release.store(true, Ordering::Release);
        cap.stop();
    }

    #[test]
    fn audio_passthrough_lifecycle_volume_and_stall_detection() {
        let devs = vec![
            AudioDeviceInfo {
                id: "alsa_input.pci".into(),
                friendly_name: "Built-in Audio".into(),
            },
            AudioDeviceInfo {
                id: "alsa_input.usb-avermedia".into(),
                friendly_name: "Live Gamer Ultra 2.1".into(),
            },
        ];
        assert_eq!(select_preferred_audio_device(&devs, ""), Some(1));

        let mut audio = AudioPassthrough::new();
        audio.set_volume(f32::NAN);
        assert_eq!(audio.volume(), 1.0);
        audio.set_volume(5.0);
        assert_eq!(audio.volume(), 2.0);
        audio.set_muted(true);
        assert!(audio.is_muted());

        let dev = devs[1].clone();
        audio
            .start_with_worker(dev, |st, _, gen| {
                st.record_data_ms(1000);
                while !st.stop_requested() && st.current_gen() == gen {
                    thread::sleep(Duration::from_millis(5));
                }
            })
            .unwrap();

        // Wait briefly until worker records initial timestamp.
        thread::sleep(Duration::from_millis(20));
        assert!(audio.is_running());
        assert!(!audio.is_stalled_at(1050, 100));
        assert!(audio.is_stalled_at(1500, 100));

        audio.restart();
        thread::sleep(Duration::from_millis(20));
        assert!(audio.poll());

        audio.stop();
        assert!(!audio.is_running());
    }
}
