//! Pure-Rust overlay geometry, slider value mapping, and hit-testing.

use crate::model::{clamp_unit_or_default, MenuTab, SliderId};

/// Axis-aligned rectangle in logical pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Rect {
    /// Creates a new rectangle, clamping negative dimensions to `0.0`.
    pub fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x: if x.is_finite() { x } else { 0.0 },
            y: if y.is_finite() { y } else { 0.0 },
            width: if width.is_finite() { width.max(0.0) } else { 0.0 },
            height: if height.is_finite() { height.max(0.0) } else { 0.0 },
        }
    }

    /// Right edge (`x + width`).
    pub fn right(self) -> f32 {
        self.x + self.width
    }

    /// Bottom edge (`y + height`).
    pub fn bottom(self) -> f32 {
        self.y + self.height
    }

    /// Returns `true` if `(px, py)` lies inside this rectangle (half-open `[x, x+w) x [y, y+h)`).
    pub fn contains(self, px: f32, py: f32) -> bool {
        if !px.is_finite() || !py.is_finite() {
            return false;
        }
        px >= self.x && px < self.right() && py >= self.y && py < self.bottom()
    }
}

/// Geometry of a horizontal slider control.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SliderGeometry {
    pub id: SliderId,
    pub track: Rect,
}

impl SliderGeometry {
    /// Creates a new slider geometry descriptor.
    pub const fn new(id: SliderId, track: Rect) -> Self {
        Self { id, track }
    }

    /// Maps a pointer X coordinate to a normalized `[0.0, 1.0]` slider value.
    /// Non-finite pointer coordinates or zero-width tracks safely return `0.0`.
    pub fn value_from_x(self, px: f32) -> f32 {
        if !px.is_finite() || !self.track.width.is_finite() || self.track.width <= 0.0 {
            return 0.0;
        }
        let raw = (px - self.track.x) / self.track.width;
        clamp_unit_or_default(raw, 0.0)
    }

    /// Returns the thumb X center coordinate for a normalized value in `[0.0, 1.0]`.
    pub fn thumb_x(self, value: f32) -> f32 {
        let clamped = clamp_unit_or_default(value, 0.0);
        self.track.x + clamped * self.track.width
    }

    /// Returns `true` if `(px, py)` hits the slider track (with optional vertical padding).
    pub fn hit_test(self, px: f32, py: f32, pad_y: f32) -> bool {
        let p = if pad_y.is_finite() { pad_y.max(0.0) } else { 0.0 };
        let expanded = Rect::new(
            self.track.x,
            self.track.y - p,
            self.track.width,
            self.track.height + p * 2.0,
        );
        expanded.contains(px, py)
    }
}

/// Precomputed layout rectangles for the main overlay menu panel.
#[derive(Debug, Clone, PartialEq)]
pub struct MenuLayout {
    pub panel: Rect,
    pub tab_rects: Vec<(MenuTab, Rect)>,
    pub content: Rect,
    pub fatal_banner: Rect,
}

impl MenuLayout {
    /// Computes a centered overlay panel layout for a viewport of `(viewport_w, viewport_h)`.
    pub fn compute(viewport_w: f32, viewport_h: f32) -> Self {
        let vw = if viewport_w.is_finite() { viewport_w.max(320.0) } else { 1280.0 };
        let vh = if viewport_h.is_finite() { viewport_h.max(240.0) } else { 720.0 };

        let panel_w = (vw * 0.42).clamp(300.0, 620.0).min(vw - 24.0);
        let panel_h = (vh * 0.62).clamp(220.0, 520.0).min(vh - 24.0);
        let panel_x = (vw - panel_w) * 0.5;
        let panel_y = (vh - panel_h) * 0.5;
        let panel = Rect::new(panel_x, panel_y, panel_w, panel_h);

        let tab_h = 34.0;
        let tab_count = MenuTab::ALL.len() as f32;
        let tab_w = panel_w / tab_count;
        let tab_rects = MenuTab::ALL
            .iter()
            .enumerate()
            .map(|(i, &tab)| {
                (
                    tab,
                    Rect::new(panel_x + i as f32 * tab_w, panel_y, tab_w, tab_h),
                )
            })
            .collect();

        let content = Rect::new(
            panel_x + 16.0,
            panel_y + tab_h + 12.0,
            (panel_w - 32.0).max(0.0),
            (panel_h - tab_h - 24.0).max(0.0),
        );

        let banner_h = 40.0;
        let fatal_banner = Rect::new(16.0, 16.0, (vw - 32.0).max(0.0), banner_h);

        Self {
            panel,
            tab_rects,
            content,
            fatal_banner,
        }
    }

    /// Returns the tab under `(px, py)`, if any.
    pub fn hit_test_tab(&self, px: f32, py: f32) -> Option<MenuTab> {
        for &(tab, rect) in &self.tab_rects {
            if rect.contains(px, py) {
                return Some(tab);
            }
        }
        None
    }

    /// Computes a slider track inside `self.content` at the given vertical row index.
    pub fn slider_at_row(&self, id: SliderId, row_index: usize) -> SliderGeometry {
        let row_h = 42.0;
        let track_y = self.content.y + (row_index as f32) * row_h + 20.0;
        let track = Rect::new(self.content.x, track_y, self.content.width, 10.0);
        SliderGeometry::new(id, track)
    }
}
