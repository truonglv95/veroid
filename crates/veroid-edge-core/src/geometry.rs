use serde::{Deserialize, Serialize};
use veroid_protocol::{ID1_ASPECT_RATIO, ID1_WARP_HEIGHT, ID1_WARP_WIDTH};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CardQuadValidation {
    pub is_valid: bool,
    pub occupancy_ratio: f32,
    pub estimated_aspect_ratio: f32,
    pub top_tilt_deg: f32,
    pub rejection_reason: Option<&'static str>,
}

fn dist(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    (dx * dx + dy * dy).sqrt()
}

/// Validates 4 card corners `[TL, TR, BR, BL]` in pixel coordinates against frame bounds,
/// area occupancy (`0.22..=0.95`), tilt angle (`<= 22 deg`), and ISO ID-1 aspect ratio sanity.
pub fn validate_card_quad(
    corners: [[f32; 2]; 4],
    frame_width: u32,
    frame_height: u32,
) -> CardQuadValidation {
    let fw = frame_width.max(1) as f32;
    let fh = frame_height.max(1) as f32;

    for [x, y] in corners {
        if x < 4.0 || y < 4.0 || x > fw - 4.0 || y > fh - 4.0 {
            return CardQuadValidation {
                is_valid: false,
                occupancy_ratio: 0.0,
                estimated_aspect_ratio: 0.0,
                top_tilt_deg: 0.0,
                rejection_reason: Some("id_card_touching_frame_border"),
            };
        }
    }

    // Shoelace area of quadrilateral
    let mut area2 = 0.0f32;
    for i in 0..4 {
        let j = (i + 1) % 4;
        area2 += corners[i][0] * corners[j][1] - corners[j][0] * corners[i][1];
    }
    let area = 0.5 * area2.abs();
    let occupancy_ratio = area / (fw * fh);

    let top_w = dist(corners[0], corners[1]);
    let bot_w = dist(corners[3], corners[2]);
    let left_h = dist(corners[0], corners[3]);
    let right_h = dist(corners[1], corners[2]);
    let avg_w = 0.5 * (top_w + bot_w);
    let avg_h = 0.5 * (left_h + right_h).max(1.0);
    let estimated_aspect_ratio = avg_w / avg_h;

    let top_tilt_deg = (corners[1][1] - corners[0][1])
        .atan2((corners[1][0] - corners[0][0]).max(1e-3))
        .to_degrees()
        .abs();

    // Check severe keystone perspective foreshortening
    let perspective_ratio_w = top_w.min(bot_w) / top_w.max(bot_w).max(1.0);
    let perspective_ratio_h = left_h.min(right_h) / left_h.max(right_h).max(1.0);

    let rejection_reason = if occupancy_ratio < 0.20 {
        Some("id_detector_card_too_small")
    } else if occupancy_ratio > 0.95 {
        Some("id_detector_error_incomplete")
    } else if top_tilt_deg > 22.0 || perspective_ratio_w < 0.75 || perspective_ratio_h < 0.75 {
        Some("id_detector_validate_angle_error")
    } else if (estimated_aspect_ratio - ID1_ASPECT_RATIO).abs() > 0.42 {
        Some("invalid_card_aspect_ratio")
    } else {
        None
    };

    CardQuadValidation {
        is_valid: rejection_reason.is_none(),
        occupancy_ratio,
        estimated_aspect_ratio,
        top_tilt_deg,
        rejection_reason,
    }
}

/// Solves 8x8 linear system `A * h = b` via Gaussian elimination with partial pivoting
/// to obtain the 3x3 projective homography mapping `(dst_x, dst_y) -> (src_x, src_y)`.
pub fn compute_inverse_homography(
    src_corners: [[f32; 2]; 4],
    dst_width: u32,
    dst_height: u32,
) -> Option<[f64; 9]> {
    let dw = (dst_width.saturating_sub(1)).max(1) as f64;
    let dh = (dst_height.saturating_sub(1)).max(1) as f64;
    let dst_pts = [[0.0, 0.0], [dw, 0.0], [dw, dh], [0.0, dh]];

    let mut a = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let u = dst_pts[i][0];
        let v = dst_pts[i][1];
        let x = src_corners[i][0] as f64;
        let y = src_corners[i][1] as f64;

        let r0 = i * 2;
        let r1 = r0 + 1;
        a[r0] = [u, v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x, x];
        a[r1] = [0.0, 0.0, 0.0, u, v, 1.0, -u * y, -v * y, y];
    }

    // Forward elimination with partial pivoting
    for col in 0..8 {
        let mut pivot = col;
        let mut max_val = a[col][col].abs();
        for (row, row_vals) in a.iter().enumerate().skip(col + 1) {
            if row_vals[col].abs() > max_val {
                max_val = row_vals[col].abs();
                pivot = row;
            }
        }
        if max_val < 1e-10 {
            return None;
        }
        a.swap(col, pivot);

        let diag = a[col][col];
        for val in a[col].iter_mut().skip(col) {
            *val /= diag;
        }

        for row in 0..8 {
            if row != col {
                let factor = a[row][col];
                if factor.abs() > 0.0 {
                    let pivot_row = a[col];
                    for k in col..9 {
                        a[row][k] -= factor * pivot_row[k];
                    }
                }
            }
        }
    }

    Some([
        a[0][8], a[1][8], a[2][8], a[3][8], a[4][8], a[5][8], a[6][8], a[7][8], 1.0,
    ])
}

/// Rectifies a skewed ID card from `src_rgba` into a flat ISO/IEC 7810 ID-1 RGBA buffer (`856x540` by default)
/// using sub-pixel bilinear interpolation.
pub fn warp_id_card_rgba(
    src_rgba: &[u8],
    src_width: u32,
    src_height: u32,
    corners: [[f32; 2]; 4],
) -> Option<Vec<u8>> {
    warp_perspective_rgba(
        src_rgba,
        src_width,
        src_height,
        corners,
        ID1_WARP_WIDTH,
        ID1_WARP_HEIGHT,
    )
}

pub fn warp_perspective_rgba(
    src_rgba: &[u8],
    src_width: u32,
    src_height: u32,
    corners: [[f32; 2]; 4],
    dst_width: u32,
    dst_height: u32,
) -> Option<Vec<u8>> {
    let expected_src = (src_width as usize)
        .saturating_mul(src_height as usize)
        .saturating_mul(4);
    if src_rgba.len() < expected_src || src_width < 4 || src_height < 4 {
        return None;
    }

    let h = compute_inverse_homography(corners, dst_width, dst_height)?;
    let sw = src_width as usize;
    let sh = src_height as usize;
    let dw = dst_width as usize;
    let dh = dst_height as usize;
    let max_sx = (sw - 1) as f64;
    let max_sy = (sh - 1) as f64;

    let mut out = vec![255u8; dw * dh * 4];

    for v in 0..dh {
        let vf = v as f64;
        for u in 0..dw {
            let uf = u as f64;
            let denom = h[6] * uf + h[7] * vf + h[8];
            if denom.abs() < 1e-9 {
                continue;
            }
            let sx = ((h[0] * uf + h[1] * vf + h[2]) / denom).clamp(0.0, max_sx);
            let sy = ((h[3] * uf + h[4] * vf + h[5]) / denom).clamp(0.0, max_sy);

            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let y1 = (y0 + 1).min(sh - 1);

            let fx = sx - (x0 as f64);
            let fy = sy - (y0 as f64);
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let p00 = (y0 * sw + x0) * 4;
            let p10 = (y0 * sw + x1) * 4;
            let p01 = (y1 * sw + x0) * 4;
            let p11 = (y1 * sw + x1) * 4;
            let dst_idx = (v * dw + u) * 4;

            for c in 0..3 {
                let val = w00 * (src_rgba[p00 + c] as f64)
                    + w10 * (src_rgba[p10 + c] as f64)
                    + w01 * (src_rgba[p01 + c] as f64)
                    + w11 * (src_rgba[p11 + c] as f64);
                out[dst_idx + c] = val.round().clamp(0.0, 255.0) as u8;
            }
            out[dst_idx + 3] = 255;
        }
    }

    Some(out)
}
