//! Pure-Rust overlay UI state model, actions, toast queue, and fatal error banner.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Tabs available inside the Switch2Play overlay menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MenuTab {
    #[default]
    Video,
    AntiAliasing,
    FrameGen,
    Audio,
    System,
}

impl MenuTab {
    /// All tabs in display order.
    pub const ALL: [MenuTab; 5] = [
        MenuTab::Video,
        MenuTab::AntiAliasing,
        MenuTab::FrameGen,
        MenuTab::Audio,
        MenuTab::System,
    ];

    /// Human-readable tab label.
    pub const fn label(self) -> &'static str {
        match self {
            MenuTab::Video => "Video",
            MenuTab::AntiAliasing => "Anti-Aliasing",
            MenuTab::FrameGen => "Frame Gen",
            MenuTab::Audio => "Audio",
            MenuTab::System => "System",
        }
    }
}

/// Identifiers for interactive sliders in the overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SliderId {
    AiStrength,
    TaaStrength,
    RcasSharpness,
    DebandStrength,
    AudioVolume,
    SplitComparePos,
}

impl SliderId {
    /// Default normalized value (`[0.0, 1.0]`) for this slider.
    pub const fn default_value(self) -> f32 {
        match self {
            SliderId::AiStrength => 0.75,
            SliderId::TaaStrength => 0.50,
            SliderId::RcasSharpness => 0.35,
            SliderId::DebandStrength => 0.25,
            SliderId::AudioVolume => 1.0,
            SliderId::SplitComparePos => 0.50,
        }
    }
}

/// High-level actions emitted by the overlay UI for the host application loop.
#[derive(Debug, Clone, PartialEq)]
pub enum UiAction {
    None,
    ToggleMenu,
    SelectTab(MenuTab),
    SetSlider { id: SliderId, value: f32 },
    DismissFatalError,
    RequestShowWindow,
    RequestHideWindow,
    RequestQuit,
}

/// Snapshot of runtime performance metrics displayed by the HUD.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PerfHudSnapshot {
    pub visible: bool,
    pub capture_fps: f64,
    pub display_fps: f64,
    pub gpu_time_ms: f64,
    pub input_width: u32,
    pub input_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub has_signal: bool,
    pub frame_gen_active: bool,
    pub temporal_aa_active: bool,
    pub directml_active: bool,
    pub gpu_name: String,
    pub status_line: String,
}

/// Transient notification toast with an explicit expiration timestamp.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToastMessage {
    pub text: String,
    pub expires_at: Instant,
}

/// Active slider drag state. Cleared on mouse-up or focus/capture loss (`cancel_drag`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SliderDragState {
    pub id: SliderId,
    pub initial_value: f32,
    pub current_value: f32,
}

/// Maximum number of concurrent toast notifications kept in memory.
pub const MAX_TOASTS: usize = 8;

/// Default lifetime of a toast notification.
pub const DEFAULT_TOAST_DURATION: Duration = Duration::from_secs(3);

/// Pure-Rust state container for the Switch2Play overlay UI.
#[derive(Debug, Clone)]
pub struct OverlayState {
    pub menu_open: bool,
    pub active_tab: MenuTab,
    pub drag: Option<SliderDragState>,
    pub fatal_error: Option<String>,
    pub hud: PerfHudSnapshot,
    toasts: VecDeque<ToastMessage>,
}

impl Default for OverlayState {
    fn default() -> Self {
        Self::new()
    }
}

impl OverlayState {
    /// Creates a new closed overlay state with default tab and empty notifications.
    pub fn new() -> Self {
        Self {
            menu_open: false,
            active_tab: MenuTab::Video,
            drag: None,
            fatal_error: None,
            hud: PerfHudSnapshot::default(),
            toasts: VecDeque::new(),
        }
    }

    /// Toggles menu visibility. Closing the menu cancels any active slider drag.
    pub fn toggle_menu(&mut self) -> bool {
        self.menu_open = !self.menu_open;
        if !self.menu_open {
            self.cancel_drag();
        }
        self.menu_open
    }

    /// Switches the active menu tab and cancels any active slider drag.
    pub fn select_tab(&mut self, tab: MenuTab) {
        if self.active_tab != tab {
            self.active_tab = tab;
            self.cancel_drag();
        }
    }

    /// Begins dragging a slider. Non-finite inputs fall back to `id.default_value()`.
    pub fn begin_drag(&mut self, id: SliderId, current_value: f32) {
        let clamped = clamp_unit_or_default(current_value, id.default_value());
        self.drag = Some(SliderDragState {
            id,
            initial_value: clamped,
            current_value: clamped,
        });
    }

    /// Updates the active slider drag value and returns a `UiAction::SetSlider` if dragging.
    pub fn update_drag(&mut self, value: f32) -> UiAction {
        let Some(drag) = self.drag.as_mut() else {
            return UiAction::None;
        };
        let clamped = clamp_unit_or_default(value, drag.current_value);
        drag.current_value = clamped;
        UiAction::SetSlider {
            id: drag.id,
            value: clamped,
        }
    }

    /// Completes the active slider drag on mouse-up and returns the final committed action.
    pub fn on_mouse_up(&mut self) -> UiAction {
        let Some(drag) = self.drag.take() else {
            return UiAction::None;
        };
        UiAction::SetSlider {
            id: drag.id,
            value: drag.current_value,
        }
    }

    /// Cancels any active slider drag (e.g., on `WM_CAPTURECHANGED` / window focus loss).
    /// Returns the reverted initial value if a drag was active.
    pub fn cancel_drag(&mut self) -> Option<(SliderId, f32)> {
        self.drag.take().map(|d| (d.id, d.initial_value))
    }

    /// Returns `true` if a slider is currently being dragged.
    pub fn is_dragging(&self) -> bool {
        self.drag.is_some()
    }

    /// Sets or replaces the persistent fatal error banner.
    pub fn set_fatal_error(&mut self, message: impl Into<String>) {
        self.fatal_error = Some(message.into());
    }

    /// Clears the fatal error banner.
    pub fn clear_fatal_error(&mut self) {
        self.fatal_error = None;
    }

    /// Returns the current fatal error banner text, if any.
    pub fn fatal_error(&self) -> Option<&str> {
        self.fatal_error.as_deref()
    }

    /// Enqueues a toast notification expiring after `duration` from `now`.
    pub fn push_toast(&mut self, text: impl Into<String>, now: Instant, duration: Duration) {
        self.prune_toasts(now);
        while self.toasts.len() >= MAX_TOASTS {
            self.toasts.pop_front();
        }
        self.toasts.push_back(ToastMessage {
            text: text.into(),
            expires_at: now + duration,
        });
    }

    /// Enqueues a toast notification using `DEFAULT_TOAST_DURATION`.
    pub fn push_toast_default(&mut self, text: impl Into<String>, now: Instant) {
        self.push_toast(text, now, DEFAULT_TOAST_DURATION);
    }

    /// Removes all toasts that have expired as of `now`. Returns the number removed.
    pub fn prune_toasts(&mut self, now: Instant) -> usize {
        let before = self.toasts.len();
        self.toasts.retain(|t| t.expires_at > now);
        before - self.toasts.len()
    }

    /// Returns currently active (unexpired) toasts.
    pub fn toasts(&self) -> &VecDeque<ToastMessage> {
        &self.toasts
    }

    /// Replaces the current performance HUD snapshot.
    pub fn update_hud(&mut self, snapshot: PerfHudSnapshot) {
        self.hud = snapshot;
    }
}

/// Clamps `v` into `[0.0, 1.0]`, returning `fallback` (also clamped) if `v` is NaN or infinite.
pub fn clamp_unit_or_default(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else if fallback.is_finite() {
        fallback.clamp(0.0, 1.0)
    } else {
        0.0
    }
}
