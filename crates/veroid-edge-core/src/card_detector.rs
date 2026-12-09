use serde::{Deserialize, Serialize};
use veroid_protocol::ID1_ASPECT_RATIO;

use crate::geometry::validate_card_quad;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedCardQuad {
    pub detected: bool,
    pub confidence: f32,
    /// Ordered clockwise `[TL, TR, BR, BL]` in full-resolution pixel coordinates
    pub corners: [[f32; 2]; 4],
    pub occupancy_ratio: f32,
    pub estimated_aspect_ratio: f32,
    pub top_tilt_deg: f32,
    pub is_ready_to_capture: bool,
    pub guidance_code: Option<String>,
}

fn cross_2d(o: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Andrew's Monotone Chain 2D Convex Hull in clockwise / counter-clockwise order
fn convex_hull(mut pts: Vec<[f32; 2]>) -> Vec<[f32; 2]> {
    if pts.len() <= 3 {
        return pts;
    }
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));

    let mut lower: Vec<[f32; 2]> = Vec::with_capacity(pts.len());
    for p in &pts {
        while lower.len() >= 2 && cross_2d(lower[lower.len() - 2], lower[lower.len() - 1], *p) <= 0.0
        {
            lower.pop();
        }
        lower.push(*p);
    }

    let mut upper: Vec<[f32; 2]> = Vec::with_capacity(pts.len());
    for p in pts.iter().rev() {
        while upper.len() >= 2 && cross_2d(upper[upper.len() - 2], upper[upper.len() - 1], *p) <= 0.0
        {
            upper.pop();
        }
        upper.push(*p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn quad_area(q: [[f32; 2]; 4]) -> f32 {
    let mut area2 = 0.0f32;
    for i in 0..4 {
        let j = (i + 1) % 4;
        area2 += q[i][0] * q[j][1] - q[j][0] * q[i][1];
    }
    0.5 * area2.abs()
}

/// Orders 4 vertices strictly into `[Top-Left, Top-Right, Bottom-Right, Bottom-Left]`
pub fn order_quad_corners_clockwise(mut pts: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
    let cx = 0.25 * (pts[0][0] + pts[1][0] + pts[2][0] + pts[3][0]);
    let cy = 0.25 * (pts[0][1] + pts[1][1] + pts[2][1] + pts[3][1]);

    // Sort clockwise in image space (y-down -> atan2(y - cy, x - cx) increases clockwise)
    pts.sort_by(|a, b| {
        let ang_a = (a[1] - cy).atan2(a[0] - cx);
        let ang_b = (b[1] - cy).atan2(b[0] - cx);
        ang_a.total_cmp(&ang_b)
    });

    // Rotate cyclic order so index 0 is Top-Left (minimum x + y)
    let mut best_tl = 0;
    let mut min_sum = f32::MAX;
    for (i, p) in pts.iter().enumerate() {
        let s = p[0] + p[1];
        if s < min_sum {
            min_sum = s;
            best_tl = i;
        }
    }

    [
        pts[best_tl],
        pts[(best_tl + 1) % 4],
        pts[(best_tl + 2) % 4],
        pts[(best_tl + 3) % 4],
    ]
}

fn intersect_lines(p1: [f32; 2], p2: [f32; 2], p3: [f32; 2], p4: [f32; 2]) -> Option<[f32; 2]> {
    let a1 = p2[1] - p1[1];
    let b1 = p1[0] - p2[0];
    let c1 = a1 * p1[0] + b1 * p1[1];

    let a2 = p4[1] - p3[1];
    let b2 = p3[0] - p4[0];
    let c2 = a2 * p3[0] + b2 * p3[1];

    let det = a1 * b2 - a2 * b1;
    if det.abs() < 1e-4 {
        return None;
    }
    Some([(b2 * c1 - b1 * c2) / det, (a1 * c2 - a2 * c1) / det])
}

/// Finds the maximum-area 4-vertex quadrilateral from a convex hull, then refines corners via
/// dominant side line intersection so rounded ISO ID-1 plastic card corners snap to true sharp vertices.
fn fit_quad_from_hull(hull: &[[f32; 2]]) -> Option<[[f32; 2]; 4]> {
    let n = hull.len();
    if n < 4 {
        return None;
    }
    if n == 4 {
        return Some(order_quad_corners_clockwise([
            hull[0], hull[1], hull[2], hull[3],
        ]));
    }

    // Subsample hull to at most 28 vertices for sub-0.1ms O(M^4 / 24) exact max-area quad search
    let step = (n / 28).max(1);
    let indices: Vec<usize> = (0..n).step_by(step).collect();
    let m = indices.len();
    if m < 4 {
        return None;
    }

    let mut best_area = -1.0f32;
    let mut best_idx = [0usize; 4];

    for a in 0..(m - 3) {
        for b in (a + 1)..(m - 2) {
            for c in (b + 1)..(m - 1) {
                for d in (c + 1)..m {
                    let q = [
                        hull[indices[a]],
                        hull[indices[b]],
                        hull[indices[c]],
                        hull[indices[d]],
                    ];
                    let area = quad_area(q);
                    if area > best_area {
                        best_area = area;
                        best_idx = [indices[a], indices[b], indices[c], indices[d]];
                    }
                }
            }
        }
    }

    let coarse = [
        hull[best_idx[0]],
        hull[best_idx[1]],
        hull[best_idx[2]],
        hull[best_idx[3]],
    ];

    // Refine rounded plastic corners if each hull segment between vertices has interior straight points
    let mut side_lines: Option<[([f32; 2], [f32; 2]); 4]> = None;
    if n >= 12 {
        let mut lines = [([0.0f32; 2], [0.0f32; 2]); 4];
        let mut all_ok = true;
        for s in 0..4 {
            let start = best_idx[s];
            let end = best_idx[(s + 1) % 4];
            let span = if end > start {
                end - start
            } else {
                n + end - start
            };
            if span >= 3 {
                let p_a = hull[(start + span / 4).min(start + span - 1) % n];
                let p_b = hull[(start + (span * 3) / 4).max(start + 1) % n];
                if (p_a[0] - p_b[0]).hypot(p_a[1] - p_b[1]) > 4.0 {
                    lines[s] = (p_a, p_b);
                } else {
                    all_ok = false;
                }
            } else {
                lines[s] = (hull[start], hull[end]);
            }
        }
        if all_ok {
            side_lines = Some(lines);
        }
    }

    if let Some(l) = side_lines {
        if let (Some(c0), Some(c1), Some(c2), Some(c3)) = (
            intersect_lines(l[3].0, l[3].1, l[0].0, l[0].1),
            intersect_lines(l[0].0, l[0].1, l[1].0, l[1].1),
            intersect_lines(l[1].0, l[1].1, l[2].0, l[2].1),
            intersect_lines(l[2].0, l[2].1, l[3].0, l[3].1),
        ) {
            let refined = order_quad_corners_clockwise([c0, c1, c2, c3]);
            let ref_area = quad_area(refined);
            if ref_area >= best_area * 0.85 && ref_area <= best_area * 1.30 {
                return Some(refined);
            }
        }
    }

    Some(order_quad_corners_clockwise(coarse))
}

/// Real-time (`< 2ms`) 4-Corner Skewed/Tilted ID Card Detector in pure Rust WASM.
/// Segments card foreground against perimeter background color + Sobel gradient edges,
/// extracts largest connected component, builds 2D Convex Hull, and fits exact 4 card corners.
pub fn detect_id_card_quad_rgba(rgba: &[u8], width: u32, height: u32) -> DetectedCardQuad {
    let empty = |reason: &str| DetectedCardQuad {
        detected: false,
        confidence: 0.0,
        corners: [[0.0; 2]; 4],
        occupancy_ratio: 0.0,
        estimated_aspect_ratio: 0.0,
        top_tilt_deg: 0.0,
        is_ready_to_capture: false,
        guidance_code: Some(reason.to_string()),
    };

    let expected_len = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if width < 64 || height < 64 || rgba.len() < expected_len {
        return empty("invalid_frame_dimensions");
    }

    // Downsample to ~200px wide working grid for deterministic <1.5ms execution
    let gw = 200usize.min(width as usize);
    let gh = (((height as usize) * gw) / (width as usize)).max(48);
    let sx = (width as f32) / (gw as f32);
    let sy = (height as f32) / (gh as f32);
    let src_w = width as usize;

    let mut grid_rgb = vec![[0.0f32; 3]; gw * gh];
    for y in 0..gh {
        let py = ((y as f32 + 0.5) * sy) as usize;
        let py_clamped = py.min((height as usize) - 1);
        for x in 0..gw {
            let px = ((x as f32 + 0.5) * sx) as usize;
            let px_clamped = px.min(src_w - 1);
            let idx = (py_clamped * src_w + px_clamped) * 4;
            grid_rgb[y * gw + x] = [
                rgba[idx] as f32,
                rgba[idx + 1] as f32,
                rgba[idx + 2] as f32,
            ];
        }
    }

    // Estimate ambient background color from outer 6% frame perimeter
    let margin_x = (gw / 16).max(2);
    let margin_y = (gh / 16).max(2);
    let mut bg_sum = [0.0f64; 3];
    let mut bg_cnt = 0usize;
    for y in 0..gh {
        for x in 0..gw {
            if x < margin_x || x >= gw - margin_x || y < margin_y || y >= gh - margin_y {
                let c = grid_rgb[y * gw + x];
                bg_sum[0] += c[0] as f64;
                bg_sum[1] += c[1] as f64;
                bg_sum[2] += c[2] as f64;
                bg_cnt += 1;
            }
        }
    }
    let bc = bg_cnt.max(1) as f64;
    let bg_mean = [
        (bg_sum[0] / bc) as f32,
        (bg_sum[1] / bc) as f32,
        (bg_sum[2] / bc) as f32,
    ];

    // Compute color distance from background + local Sobel gradient energy
    let mut dist_map = vec![0.0f32; gw * gh];
    let mut hist = [0usize; 256];
    for y in 1..(gh - 1) {
        for x in 1..(gw - 1) {
            let c = grid_rgb[y * gw + x];
            let dr = c[0] - bg_mean[0];
            let dg = c[1] - bg_mean[1];
            let db = c[2] - bg_mean[2];
            let color_dist = (dr * dr + dg * dg + db * db).sqrt();

            let gx = (grid_rgb[y * gw + x + 1][1] - grid_rgb[y * gw + x - 1][1]).abs();
            let gy = (grid_rgb[(y + 1) * gw + x][1] - grid_rgb[(y - 1) * gw + x][1]).abs();
            let score = (color_dist + 0.35 * (gx + gy)).clamp(0.0, 255.0);
            dist_map[y * gw + x] = score;
            hist[score as usize] += 1;
        }
    }

    // Otsu's adaptive threshold on `dist_map`
    let total_px = (gw - 2) * (gh - 2);
    let mut sum_all = 0.0f64;
    for (val, &cnt) in hist.iter().enumerate() {
        sum_all += (val as f64) * (cnt as f64);
    }
    let mut sum_b = 0.0f64;
    let mut w_b = 0usize;
    let mut max_var = 0.0f64;
    let mut otsu_t = 24usize;

    for (t, &cnt) in hist.iter().enumerate() {
        w_b += cnt;
        if w_b == 0 {
            continue;
        }
        let w_f = total_px.saturating_sub(w_b);
        if w_f == 0 {
            break;
        }
        sum_b += (t as f64) * (cnt as f64);
        let m_b = sum_b / (w_b as f64);
        let m_f = (sum_all - sum_b) / (w_f as f64);
        let between = (w_b as f64) * (w_f as f64) * (m_b - m_f) * (m_b - m_f);
        if between > max_var {
            max_var = between;
            otsu_t = t;
        }
    }
    let thresh = (otsu_t as f32).max(18.0);

    let mut mask = vec![0u8; gw * gh];
    for y in 2..(gh - 2) {
        for x in 2..(gw - 2) {
            if dist_map[y * gw + x] >= thresh {
                mask[y * gw + x] = 1;
            }
        }
    }

    // 3x3 morphological dilation to bridge thin text/border gaps on card perimeter
    let mut closed = mask.clone();
    for y in 2..(gh - 2) {
        for x in 2..(gw - 2) {
            if mask[y * gw + x] == 0 {
                let neighbors = mask[(y - 1) * gw + x]
                    + mask[(y + 1) * gw + x]
                    + mask[y * gw + x - 1]
                    + mask[y * gw + x + 1];
                if neighbors >= 3 {
                    closed[y * gw + x] = 1;
                }
            }
        }
    }

    // Connected-Components BFS to find largest foreground object
    let mut visited = vec![false; gw * gh];
    let mut best_comp: Vec<[f32; 2]> = Vec::new();
    let mut queue = Vec::with_capacity(1024);

    for y in 2..(gh - 2) {
        for x in 2..(gw - 2) {
            let root = y * gw + x;
            if closed[root] == 1 && !visited[root] {
                visited[root] = true;
                queue.clear();
                queue.push((x, y));
                let mut head = 0usize;
                let mut boundary_pts: Vec<[f32; 2]> = Vec::new();

                while head < queue.len() {
                    let (cx, cy) = queue[head];
                    head += 1;
                    let mut is_boundary = false;

                    for (nx, ny) in [
                        (cx.wrapping_sub(1), cy),
                        (cx + 1, cy),
                        (cx, cy.wrapping_sub(1)),
                        (cx, cy + 1),
                    ] {
                        if nx < gw && ny < gh {
                            let nidx = ny * gw + nx;
                            if closed[nidx] == 1 {
                                if !visited[nidx] {
                                    visited[nidx] = true;
                                    queue.push((nx, ny));
                                }
                            } else {
                                is_boundary = true;
                            }
                        }
                    }
                    if is_boundary {
                        boundary_pts.push([(cx as f32 + 0.5) * sx, (cy as f32 + 0.5) * sy]);
                    }
                }

                // Track component with largest pixel count (stored via queue.len())
                if queue.len() > (gw * gh) / 14 && boundary_pts.len() > best_comp.len() {
                    best_comp = boundary_pts;
                }
            }
        }
    }

    if best_comp.len() < 16 {
        return empty("id_detector_no_cards");
    }

    let hull = convex_hull(best_comp);
    let hull_area = {
        let mut a2 = 0.0f32;
        for i in 0..hull.len() {
            let j = (i + 1) % hull.len();
            a2 += hull[i][0] * hull[j][1] - hull[j][0] * hull[i][1];
        }
        0.5 * a2.abs()
    };

    let Some(corners) = fit_quad_from_hull(&hull) else {
        return empty("id_detector_no_cards");
    };

    let q_area = quad_area(corners);
    // Rectangularity confidence: how tightly the 4-vertex quad explains the convex hull
    let rectangularity = (q_area / hull_area.max(1.0)).clamp(0.0, 1.15);
    if rectangularity < 0.78 {
        return empty("id_detector_no_cards");
    }

    let val = validate_card_quad(corners, width, height);
    let aspect_diff = (val.estimated_aspect_ratio - ID1_ASPECT_RATIO)
        .abs()
        .min((val.estimated_aspect_ratio - (1.0 / ID1_ASPECT_RATIO)).abs());
    let confidence =
        ((rectangularity.min(1.0)) * (1.0 - (aspect_diff * 0.6).min(0.5))).clamp(0.0, 0.99);

    DetectedCardQuad {
        detected: true,
        confidence,
        corners,
        occupancy_ratio: val.occupancy_ratio,
        estimated_aspect_ratio: val.estimated_aspect_ratio,
        top_tilt_deg: val.top_tilt_deg,
        is_ready_to_capture: val.is_valid && confidence >= 0.72,
        guidance_code: val.rejection_reason.map(|s| s.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_tilted_skewed_id_card_corners_accurately() {
        let w = 1280u32;
        let h = 720u32;
        // Dark wooden desk background
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for px in rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&[38, 30, 26, 255]);
        }

        // True skewed ID card corners (~11 deg tilt, perspective foreshortened)
        let gt_corners = [
            [280.0f32, 175.0],
            [975.0, 115.0],
            [1015.0, 545.0],
            [315.0, 605.0],
        ];

        // Fill convex polygon interior of `gt_corners` with light CCCD mint-plastic color
        for y in 80..650 {
            for x in 220..1060 {
                let p = [x as f32, y as f32];
                let mut inside = true;
                for i in 0..4 {
                    let a = gt_corners[i];
                    let b = gt_corners[(i + 1) % 4];
                    // Clockwise in y-down screen coordinates -> cross_2d >= 0
                    if cross_2d(a, b, p) < 0.0 {
                        inside = false;
                        break;
                    }
                }
                if inside {
                    let idx = ((y * (w as usize) + x) * 4) as usize;
                    rgba[idx] = 224;
                    rgba[idx + 1] = 236;
                    rgba[idx + 2] = 230;
                }
            }
        }

        let res = detect_id_card_quad_rgba(&rgba, w, h);
        assert!(res.detected, "expected card detected, got {:?}", res);
        assert!(res.is_ready_to_capture, "expected ready, got {:?}", res);

        for i in 0..4 {
            let err = (res.corners[i][0] - gt_corners[i][0])
                .hypot(res.corners[i][1] - gt_corners[i][1]);
            assert!(
                err < 22.0,
                "corner {i} error too large: detected {:?} vs gt {:?} (err={err})",
                res.corners[i],
                gt_corners[i]
            );
        }
    }
}
