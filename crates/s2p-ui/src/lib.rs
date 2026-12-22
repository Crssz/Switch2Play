//! `s2p-ui`: Pure-Rust overlay UI model, layout/hit-testing, and tray state machine.

pub mod layout;
pub mod model;
pub mod tray;

pub use layout::{MenuLayout, Rect, SliderGeometry};
pub use model::{
    clamp_unit_or_default, MenuTab, OverlayState, PerfHudSnapshot, SliderDragState, SliderId,
    ToastMessage, UiAction, DEFAULT_TOAST_DURATION, MAX_TOASTS,
};
pub use tray::{NoopTray, TrayActionOutcome, TrayBackend, TrayCommand, TrayConfig, TrayState};

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn menu_toggle_and_tab_switch_cancel_drag() {
        let mut ui = OverlayState::new();
        assert!(!ui.menu_open);

        assert!(ui.toggle_menu());
        ui.begin_drag(SliderId::AiStrength, 0.4);
        assert!(ui.is_dragging());

        // Switching tabs cancels active drag and returns initial value.
        ui.select_tab(MenuTab::FrameGen);
        assert!(!ui.is_dragging());
        assert_eq!(ui.active_tab, MenuTab::FrameGen);

        // Closing menu also cancels active drag.
        ui.begin_drag(SliderId::RcasSharpness, 0.25);
        assert!(!ui.toggle_menu());
        assert!(!ui.is_dragging());
    }

    #[test]
    fn slider_drag_commit_and_cancel_on_focus_loss() {
        let mut ui = OverlayState::new();
        ui.begin_drag(SliderId::AudioVolume, 0.6);

        let act = ui.update_drag(1.5);
        assert_eq!(
            act,
            UiAction::SetSlider {
                id: SliderId::AudioVolume,
                value: 1.0,
            }
        );

        // Non-finite input preserves current value instead of propagating NaN/Inf.
        let act_nan = ui.update_drag(f32::NAN);
        assert_eq!(
            act_nan,
            UiAction::SetSlider {
                id: SliderId::AudioVolume,
                value: 1.0,
            }
        );

        // Simulating WM_CAPTURECHANGED / focus loss reverts to initial value.
        let reverted = ui.cancel_drag();
        assert_eq!(reverted, Some((SliderId::AudioVolume, 0.6)));
        assert!(!ui.is_dragging());
        assert_eq!(ui.on_mouse_up(), UiAction::None);

        // Normal commit on mouse-up.
        ui.begin_drag(SliderId::TaaStrength, 0.2);
        let _ = ui.update_drag(0.8);
        assert_eq!(
            ui.on_mouse_up(),
            UiAction::SetSlider {
                id: SliderId::TaaStrength,
                value: 0.8,
            }
        );
        assert!(!ui.is_dragging());
    }

    #[test]
    fn clamp_unit_guards_non_finite_values() {
        assert_eq!(clamp_unit_or_default(f32::NAN, 0.5), 0.5);
        assert_eq!(clamp_unit_or_default(f32::INFINITY, 0.3), 0.3);
        assert_eq!(clamp_unit_or_default(f32::NEG_INFINITY, f32::NAN), 0.0);
        assert_eq!(clamp_unit_or_default(-0.2, 0.5), 0.0);
        assert_eq!(clamp_unit_or_default(1.7, 0.5), 1.0);
    }

    #[test]
    fn toast_expiry_and_capacity_limit() {
        let mut ui = OverlayState::new();
        let t0 = Instant::now();

        ui.push_toast("short", t0, Duration::from_secs(1));
        ui.push_toast("long", t0, Duration::from_secs(5));
        assert_eq!(ui.toasts().len(), 2);

        let removed = ui.prune_toasts(t0 + Duration::from_secs(2));
        assert_eq!(removed, 1);
        assert_eq!(ui.toasts().len(), 1);
        assert_eq!(ui.toasts()[0].text, "long");

        for i in 0..(MAX_TOASTS + 3) {
            ui.push_toast(format!("msg-{i}"), t0 + Duration::from_secs(2), Duration::from_secs(10));
        }
        assert_eq!(ui.toasts().len(), MAX_TOASTS);
    }

    #[test]
    fn fatal_error_banner_lifecycle() {
        let mut ui = OverlayState::new();
        assert_eq!(ui.fatal_error(), None);
        ui.set_fatal_error("Vulkan device lost");
        assert_eq!(ui.fatal_error(), Some("Vulkan device lost"));
        ui.clear_fatal_error();
        assert_eq!(ui.fatal_error(), None);
    }

    #[test]
    fn layout_and_slider_hit_testing() {
        let layout = MenuLayout::compute(1280.0, 720.0);
        let (first_tab, first_rect) = layout.tab_rects[0];
        assert_eq!(
            layout.hit_test_tab(first_rect.x + 4.0, first_rect.y + 4.0),
            Some(first_tab)
        );
        assert_eq!(layout.hit_test_tab(f32::NAN, 10.0), None);

        let slider = layout.slider_at_row(SliderId::AiStrength, 0);
        assert_eq!(slider.value_from_x(slider.track.x - 10.0), 0.0);
        assert_eq!(slider.value_from_x(slider.track.right() + 10.0), 1.0);
        assert!((slider.value_from_x(slider.track.x + slider.track.width * 0.5) - 0.5).abs() < 1e-5);
        assert_eq!(slider.value_from_x(f32::NAN), 0.0);
        assert!(slider.hit_test(slider.track.x + 2.0, slider.track.y - 3.0, 4.0));
    }

    #[test]
    fn tray_config_bounds_and_non_destructive_toggle() {
        let cfg = TrayConfig::default();
        assert_eq!(cfg.dbus_timeout, Duration::from_millis(1500));
        assert_eq!(cfg.init_watcher_wait, Duration::from_millis(50));
        assert_eq!(cfg.max_events_per_poll, 64);

        let mut tray = NoopTray::new(cfg);
        for _ in 0..80 {
            tray.state_mut().enqueue(TrayCommand::ToggleShowHide);
        }
        assert_eq!(tray.poll().len(), 64);
        assert_eq!(tray.poll().len(), 16);

        // Hide -> Show when capture is healthy must NOT request rediscovery.
        let mut state = TrayState::new(cfg, true);
        let hidden = state.apply_command(TrayCommand::ToggleShowHide, true, false);
        assert!(!hidden.window_visible);
        assert!(!hidden.should_rediscover_capture);

        let shown_healthy = state.apply_command(TrayCommand::ToggleShowHide, true, false);
        assert!(shown_healthy.window_visible);
        assert!(!shown_healthy.should_rediscover_capture);

        // Show when capture is stopped/fatal SHOULD request rediscovery.
        let _ = state.apply_command(TrayCommand::HideWindow, false, true);
        let shown_fatal = state.apply_command(TrayCommand::ToggleShowHide, false, true);
        assert!(shown_fatal.window_visible);
        assert!(shown_fatal.should_rediscover_capture);

        let quit = state.apply_command(TrayCommand::Quit, true, false);
        assert!(quit.should_quit);
    }
}
