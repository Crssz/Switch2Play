use crate::types::{PixelFormat, SignalAnalysis, VideoFrame};

const GRID_X: usize = 48;
const GRID_Y: usize = 27;

/// Computes the byte offset of `(row, col)` within `data` using checked arithmetic.
///
/// For negative `pitch` (bottom-up DIB), rows are mapped safely in reverse order
/// relative to `total_rows` inside `data`, avoiding pointer arithmetic and `i32::MIN` overflow.
fn sample_offset(
    data_len: usize,
    row: u32,
    col: u32,
    total_rows: u32,
    abs_pitch: usize,
    bottom_up: bool,
) -> Option<usize> {
    if col >= abs_pitch as u32 {
        return None;
    }
    let physical_row = if bottom_up {
        total_rows.checked_sub(1)?.checked_sub(row)?
    } else {
        row
    };
    let row_start = (physical_row as usize).checked_mul(abs_pitch)?;
    let offset = row_start.checked_add(col as usize)?;
    if offset < data_len {
        Some(offset)
    } else {
        None
    }
}

fn read_u8_at(
    data: &[u8],
    row: u32,
    col: u32,
    total_rows: u32,
    abs_pitch: usize,
    bottom_up: bool,
) -> Option<u8> {
    let off = sample_offset(data.len(), row, col, total_rows, abs_pitch, bottom_up)?;
    data.get(off).copied()
}

/// Safely analyzes a raw video frame buffer for active picture signal vs
/// blank screen or monochrome "No Signal" OSD banners.
///
/// Completely bounds-checked: handles empty slices, truncated buffers,
/// `pitch == 0`, negative `pitch`, and `i32::MIN` without panicking or UB.
pub fn analyze_frame(
    data: &[u8],
    width: u32,
    height: u32,
    pitch: i32,
    format: PixelFormat,
) -> SignalAnalysis {
    let mut out = SignalAnalysis::default();
    if data.is_empty() || width < 16 || height < 16 || pitch == 0 {
        return out;
    }

    let Some(total_rows) = format.total_rows(height) else {
        return out;
    };

    // unsigned_abs() handles i32::MIN without signed overflow.
    let abs_pitch = pitch.unsigned_abs() as usize;
    let bottom_up = pitch < 0;

    let mut min_y: i32 = 255;
    let mut max_y: i32 = 0;
    let mut min_u: i32 = 255;
    let mut max_u: i32 = 0;
    let mut min_v: i32 = 255;
    let mut max_v: i32 = 0;
    let mut active: u32 = 0;
    let mut colored: u32 = 0;
    let mut pure_black: u32 = 0;
    let mut total: u32 = 0;

    for j in 0..GRID_Y {
        let yf = ((j as f64 + 0.5) * 0.98 + 0.01 * GRID_Y as f64) * f64::from(height) / GRID_Y as f64;
        let y = (yf as u32).min(height - 1);
        let uv_row = height.saturating_add(y / 2);

        for i in 0..GRID_X {
            let xf = ((i as f64 + 0.5) * 0.98 + 0.01 * GRID_X as f64) * f64::from(width) / GRID_X as f64;
            let x = (xf as u32).min(width - 1);

            let (yy, uu, vv) = match format {
                PixelFormat::Nv12 => {
                    let uv_x = x & !1u32;
                    let Some(uv_x1) = uv_x.checked_add(1) else {
                        continue;
                    };
                    let (Some(y_val), Some(u_val), Some(v_val)) = (
                        read_u8_at(data, y, x, total_rows, abs_pitch, bottom_up),
                        read_u8_at(data, uv_row, uv_x, total_rows, abs_pitch, bottom_up),
                        read_u8_at(data, uv_row, uv_x1, total_rows, abs_pitch, bottom_up),
                    ) else {
                        continue;
                    };
                    (i32::from(y_val), i32::from(u_val), i32::from(v_val))
                }
                PixelFormat::Yuy2 => {
                    let Some(base) = (x & !1u32).checked_mul(2) else {
                        continue;
                    };
                    let y_off = base.checked_add(if (x & 1u32) != 0 { 2 } else { 0 });
                    let u_off = base.checked_add(1);
                    let v_off = base.checked_add(3);
                    let (Some(y_off), Some(u_off), Some(v_off)) = (y_off, u_off, v_off) else {
                        continue;
                    };
                    let (Some(y_val), Some(u_val), Some(v_val)) = (
                        read_u8_at(data, y, y_off, total_rows, abs_pitch, bottom_up),
                        read_u8_at(data, y, u_off, total_rows, abs_pitch, bottom_up),
                        read_u8_at(data, y, v_off, total_rows, abs_pitch, bottom_up),
                    ) else {
                        continue;
                    };
                    (i32::from(y_val), i32::from(u_val), i32::from(v_val))
                }
                PixelFormat::P010 => {
                    let Some(y_off) = x.checked_mul(2).and_then(|v| v.checked_add(1)) else {
                        continue;
                    };
                    let Some(uv_base) = (x & !1u32).checked_mul(2) else {
                        continue;
                    };
                    let (Some(u_off), Some(v_off)) = (uv_base.checked_add(1), uv_base.checked_add(3)) else {
                        continue;
                    };
                    let (Some(y_val), Some(u_val), Some(v_val)) = (
                        read_u8_at(data, y, y_off, total_rows, abs_pitch, bottom_up),
                        read_u8_at(data, uv_row, u_off, total_rows, abs_pitch, bottom_up),
                        read_u8_at(data, uv_row, v_off, total_rows, abs_pitch, bottom_up),
                    ) else {
                        continue;
                    };
                    (i32::from(y_val), i32::from(u_val), i32::from(v_val))
                }
                PixelFormat::Bgra32 | PixelFormat::Bgr24 => {
                    let bpp = if format == PixelFormat::Bgra32 { 4u32 } else { 3u32 };
                    let Some(base) = x.checked_mul(bpp) else {
                        continue;
                    };
                    let (Some(g_off), Some(r_off)) = (base.checked_add(1), base.checked_add(2)) else {
                        continue;
                    };
                    let (Some(b), Some(g), Some(r)) = (
                        read_u8_at(data, y, base, total_rows, abs_pitch, bottom_up),
                        read_u8_at(data, y, g_off, total_rows, abs_pitch, bottom_up),
                        read_u8_at(data, y, r_off, total_rows, abs_pitch, bottom_up),
                    ) else {
                        continue;
                    };
                    let b = i32::from(b);
                    let g = i32::from(g);
                    let r = i32::from(r);
                    let yv = (77 * r + 150 * g + 29 * b) >> 8;
                    let uv = ((-43 * r - 85 * g + 128 * b) >> 8) + 128;
                    let vv = ((128 * r - 107 * g - 21 * b) >> 8) + 128;
                    (yv, uv, vv)
                }
                PixelFormat::MjpgToNv12 | PixelFormat::Unknown => continue,
            };

            min_y = min_y.min(yy);
            max_y = max_y.max(yy);
            min_u = min_u.min(uu);
            max_u = max_u.max(uu);
            min_v = min_v.min(vv);
            max_v = max_v.max(vv);

            let du = (uu - 128).abs();
            let dv = (vv - 128).abs();
            if yy <= 8 && du <= 4 && dv <= 4 {
                pure_black += 1;
            }
            if du > 8 || dv > 8 {
                colored += 1;
            }
            if yy > 22 || du > 10 || dv > 10 {
                active += 1;
            }
            total += 1;
        }
    }

    if total == 0 {
        return out;
    }

    let luma_span = (max_y - min_y).max(0);
    let chroma_span = (max_u - min_u).max(0).max((max_v - min_v).max(0));
    let is_black = active < 3 && luma_span <= 6 && chroma_span <= 6;
    let is_solid_color = luma_span <= 4 && chroma_span <= 4;
    let is_monochrome_no_signal =
        u64::from(pure_black) * 100 >= u64::from(total) * 88
            && u64::from(active) * 100 <= u64::from(total) * 12
            && colored <= 1
            && chroma_span <= 10;

    out.min_y = min_y.clamp(0, 255) as u8;
    out.max_y = max_y.clamp(0, 255) as u8;
    out.luma_span = luma_span.clamp(0, 255) as u8;
    out.chroma_span = chroma_span.clamp(0, 255) as u8;
    out.active_samples = active;
    out.colored_samples = colored;
    out.pure_black_samples = pure_black;
    out.total_samples = total;
    out.is_no_signal_banner = is_monochrome_no_signal;
    out.has_picture = !is_black && !is_solid_color && !is_monochrome_no_signal;
    out
}

/// Convenience wrapper for analyzing a [`VideoFrame`].
pub fn analyze_video_frame(frame: &VideoFrame) -> SignalAnalysis {
    let Ok(pitch) = i32::try_from(frame.stride) else {
        return SignalAnalysis::default();
    };
    analyze_frame(&frame.data, frame.width, frame.height, pitch, frame.format)
}
