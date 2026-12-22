//! Pure-Rust system tray command queue, bounded IPC config, and state machine.
//!
//! Enforces non-destructive show/hide semantics (matching the v1.1.0 fix #33:
//! toggling window visibility does NOT tear down a healthy capture stream).

use std::collections::VecDeque;
use std::time::Duration;

/// Bounded timeout and polling limits for the platform system tray backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrayConfig {
    /// Maximum time allowed for any synchronous D-Bus / tray IPC call.
    pub dbus_timeout: Duration,
    /// Maximum wall-clock wait during initial tray watcher discovery.
    pub init_watcher_wait: Duration,
    /// Maximum number of pending tray events drained per frame poll.
    pub max_events_per_poll: usize,
}

impl Default for TrayConfig {
    fn default() -> Self {
        Self {
            dbus_timeout: Duration::from_millis(1500),
            init_watcher_wait: Duration::from_millis(50),
            max_events_per_poll: 64,
        }
    }
}

/// Commands emitted by the system tray icon / context menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrayCommand {
    /// Toggle main window visibility without restarting a healthy capture stream.
    ToggleShowHide,
    /// Explicitly show the main window.
    ShowWindow,
    /// Explicitly hide the main window to the tray.
    HideWindow,
    /// Request capture rediscovery (only acted on when capture is stopped/fatal).
    RediscoverCapture,
    /// Quit the application.
    Quit,
}

/// Pure-Rust representation of how the host should respond to a `TrayCommand`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrayActionOutcome {
    pub window_visible: bool,
    pub should_rediscover_capture: bool,
    pub should_quit: bool,
}

/// Tracks tray visibility state and enforces non-destructive show/hide transitions.
#[derive(Debug, Clone)]
pub struct TrayState {
    pub config: TrayConfig,
    pub window_visible: bool,
    pub status_tooltip: String,
    queue: VecDeque<TrayCommand>,
}

impl Default for TrayState {
    fn default() -> Self {
        Self::new(TrayConfig::default(), true)
    }
}

impl TrayState {
    /// Creates a new tray state machine.
    pub fn new(config: TrayConfig, window_visible: bool) -> Self {
        Self {
            config,
            window_visible,
            status_tooltip: String::from("Switch2Play"),
            queue: VecDeque::new(),
        }
    }

    /// Enqueues an incoming tray command.
    pub fn enqueue(&mut self, cmd: TrayCommand) {
        self.queue.push_back(cmd);
    }

    /// Drains up to `config.max_events_per_poll` queued tray commands.
    pub fn drain_poll(&mut self) -> Vec<TrayCommand> {
        let count = self.queue.len().min(self.config.max_events_per_poll);
        self.queue.drain(..count).collect()
    }

    /// Applies a `TrayCommand` using current capture health.
    ///
    /// Showing/hiding the window will only request capture rediscovery when
    /// `!capture_running || capture_fatal` (preventing teardown of healthy streams).
    pub fn apply_command(
        &mut self,
        cmd: TrayCommand,
        capture_running: bool,
        capture_fatal: bool,
    ) -> TrayActionOutcome {
        let needs_rediscover = !capture_running || capture_fatal;
        match cmd {
            TrayCommand::ToggleShowHide => {
                self.window_visible = !self.window_visible;
                TrayActionOutcome {
                    window_visible: self.window_visible,
                    should_rediscover_capture: self.window_visible && needs_rediscover,
                    should_quit: false,
                }
            }
            TrayCommand::ShowWindow => {
                self.window_visible = true;
                TrayActionOutcome {
                    window_visible: true,
                    should_rediscover_capture: needs_rediscover,
                    should_quit: false,
                }
            }
            TrayCommand::HideWindow => {
                self.window_visible = false;
                TrayActionOutcome {
                    window_visible: false,
                    should_rediscover_capture: false,
                    should_quit: false,
                }
            }
            TrayCommand::RediscoverCapture => TrayActionOutcome {
                window_visible: self.window_visible,
                should_rediscover_capture: true,
                should_quit: false,
            },
            TrayCommand::Quit => TrayActionOutcome {
                window_visible: self.window_visible,
                should_rediscover_capture: false,
                should_quit: true,
            },
        }
    }

    /// Updates the tooltip text shown by the tray icon.
    pub fn set_tooltip(&mut self, text: impl Into<String>) {
        self.status_tooltip = text.into();
    }
}

/// Abstract backend trait for platform system tray implementations.
pub trait TrayBackend {
    /// Polls pending tray commands (bounded by `TrayConfig::max_events_per_poll`).
    fn poll(&mut self) -> Vec<TrayCommand>;
    /// Updates the tray tooltip text.
    fn set_tooltip(&mut self, text: &str);
    /// Synchronizes whether the main window is currently visible.
    fn set_window_visible(&mut self, visible: bool);
}

/// Headless / no-op tray backend useful for tests and environments without a tray host.
#[derive(Debug, Clone)]
pub struct NoopTray {
    state: TrayState,
}

impl Default for NoopTray {
    fn default() -> Self {
        Self::new(TrayConfig::default())
    }
}

impl NoopTray {
    /// Creates a new `NoopTray` with the provided config.
    pub fn new(config: TrayConfig) -> Self {
        Self {
            state: TrayState::new(config, true),
        }
    }

    /// Returns a shared reference to the underlying `TrayState`.
    pub fn state(&self) -> &TrayState {
        &self.state
    }

    /// Returns a mutable reference to the underlying `TrayState`.
    pub fn state_mut(&mut self) -> &mut TrayState {
        &mut self.state
    }
}

impl TrayBackend for NoopTray {
    fn poll(&mut self) -> Vec<TrayCommand> {
        self.state.drain_poll()
    }

    fn set_tooltip(&mut self, text: &str) {
        self.state.set_tooltip(text);
    }

    fn set_window_visible(&mut self, visible: bool) {
        self.state.window_visible = visible;
    }
}
