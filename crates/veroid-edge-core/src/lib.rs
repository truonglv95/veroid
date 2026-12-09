pub mod card_detector;
pub mod forensics;
pub mod geometry;
pub mod head_pose;

use std::cell::RefCell;

use serde::{Deserialize, Serialize};
use veroid_protocol::{
    ChromaticReflectionSample, FrameQualityReport, LivenessSubmissionBundle,
    MIN_IBETA_CONTEXT_MARGIN, MIN_IBETA_FACE_WIDTH_PX, SealedEnvelope, seal_bundle,
    seal_bundle_ecdh,
};

pub use card_detector::{
    DetectedCardQuad, detect_id_card_quad_rgba, order_quad_corners_clockwise,
};
pub use forensics::{
    BestFrameRingBuffer, CandidateFrameSlot, compute_temporal_sensor_noise_stddev,
    extract_5region_chromatic_sample,
};
pub use geometry::{
    CardQuadValidation, compute_inverse_homography, validate_card_quad, warp_id_card_rgba,
    warp_perspective_rgba,
};
pub use head_pose::{GestureStepVerdict, estimate_head_pose_5pt, evaluate_active_gesture};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BoundingBox {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct QualityThresholds {
    pub min_laplacian_variance: f32,
    pub max_glare_ratio: f32,
    pub min_luminance: f32,
    pub max_luminance: f32,
}

impl Default for QualityThresholds {
    fn default() -> Self {
        Self {
            min_laplacian_variance: 85.0,
            max_glare_ratio: 0.045,
            min_luminance: 45.0,
            max_luminance: 230.0,
        }
    }
}

/// Evaluates raw RGBA frame quality (3x3 Laplacian sharpness, HSV specular glare, luminance)
/// and checks Zero-SDK-Lock-in iBeta Level 2 Passive PAD frame geometry requirements.
pub fn analyze_frame_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    face_bbox: Option<BoundingBox>,
    thresholds: QualityThresholds,
) -> FrameQualityReport {
    let expected_len = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if width < 8 || height < 8 || rgba.len() < expected_len {
        return FrameQualityReport {
            width,
            height,
            laplacian_blur_score: 0.0,
            specular_glare_ratio: 1.0,
            mean_luminance: 0.0,
            is_sharp: false,
            is_glare_free: false,
            is_exposure_ok: false,
            ibeta_l2_frame_ready: false,
            rejection_reason: Some("invalid_frame_dimensions".into()),
        };
    }

    let w = width as usize;
    let h = height as usize;
    let step = if w >= 960 { 2 } else { 1 };
    let mut gray = vec![0f32; w * h];
    let mut lum_sum = 0.0f64;
    let mut glare_pixels = 0usize;
    let mut sampled_pixels = 0usize;

    for y in (0..h).step_by(step) {
        for x in (0..w).step_by(step) {
            let idx = (y * w + x) * 4;
            let r = rgba[idx] as f32;
            let g = rgba[idx + 1] as f32;
            let b = rgba[idx + 2] as f32;

            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            gray[y * w + x] = luma;
            lum_sum += luma as f64;
            sampled_pixels += 1;

            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let saturation = if max_c > 0.0 {
                (max_c - min_c) / max_c
            } else {
                0.0
            };
            if max_c > 242.0 && saturation < 0.12 {
                glare_pixels += 1;
            }
        }
    }

    let mut lap_sum = 0.0f64;
    let mut lap_sq_sum = 0.0f64;
    let mut lap_count = 0usize;

    let roi = face_bbox.unwrap_or(BoundingBox {
        x: width / 6,
        y: height / 6,
        width: (width * 2) / 3,
        height: (height * 2) / 3,
    });

    let x_start = (roi.x as usize).max(step);
    let y_start = (roi.y as usize).max(step);
    let x_end = ((roi.x + roi.width) as usize).min(w.saturating_sub(step));
    let y_end = ((roi.y + roi.height) as usize).min(h.saturating_sub(step));

    let mut y = y_start - (y_start % step) + step;
    while y < y_end {
        let mut x = x_start - (x_start % step) + step;
        while x < x_end {
            let center = gray[y * w + x];
            let up = gray[(y - step) * w + x];
            let down = gray[(y + step) * w + x];
            let left = gray[y * w + (x - step)];
            let right = gray[y * w + (x + step)];
            let lap = (up + down + left + right - 4.0 * center) as f64;
            lap_sum += lap;
            lap_sq_sum += lap * lap;
            lap_count += 1;
            x += step;
        }
        y += step;
    }

    let laplacian_blur_score = if lap_count > 1 {
        let mean = lap_sum / (lap_count as f64);
        ((lap_sq_sum / (lap_count as f64)) - mean * mean).max(0.0) as f32
    } else {
        0.0
    };

    let mean_luminance = (lum_sum / (sampled_pixels.max(1) as f64)) as f32;
    let specular_glare_ratio = (glare_pixels as f32) / (sampled_pixels.max(1) as f32);

    let is_sharp = laplacian_blur_score >= thresholds.min_laplacian_variance;
    let is_glare_free = specular_glare_ratio <= thresholds.max_glare_ratio;
    let is_exposure_ok =
        mean_luminance >= thresholds.min_luminance && mean_luminance <= thresholds.max_luminance;

    let (ibeta_geo_ok, geo_reason) = if let Some(b) = face_bbox {
        if b.width < MIN_IBETA_FACE_WIDTH_PX {
            (false, Some("face_too_small_for_ibeta_l2"))
        } else {
            let left_margin = (b.x as f32) / (b.width as f32);
            let right_margin = (width.saturating_sub(b.x + b.width) as f32) / (b.width as f32);
            let top_margin = (b.y as f32) / (b.height as f32);
            if left_margin < MIN_IBETA_CONTEXT_MARGIN
                || right_margin < MIN_IBETA_CONTEXT_MARGIN
                || top_margin < MIN_IBETA_CONTEXT_MARGIN * 0.6
            {
                (false, Some("insufficient_context_margin"))
            } else {
                (true, None)
            }
        }
    } else {
        (true, None)
    };

    let rejection_reason = if !is_exposure_ok {
        Some(
            if mean_luminance < thresholds.min_luminance {
                "frame_too_dark"
            } else {
                "frame_too_bright"
            }
            .to_string(),
        )
    } else if !is_glare_free {
        Some("glare_detected".to_string())
    } else if !is_sharp {
        Some("image_blurry".to_string())
    } else {
        geo_reason.map(|s| s.to_string())
    };

    let ibeta_l2_frame_ready = is_sharp && is_glare_free && is_exposure_ok && ibeta_geo_ok;

    FrameQualityReport {
        width,
        height,
        laplacian_blur_score,
        specular_glare_ratio,
        mean_luminance,
        is_sharp,
        is_glare_free,
        is_exposure_ok,
        ibeta_l2_frame_ready,
        rejection_reason,
    }
}

pub fn extract_chromatic_reflection(
    rgba: &[u8],
    width: u32,
    height: u32,
    face_bbox: BoundingBox,
    step_index: usize,
    expected_rgb: [u8; 3],
    captured_at_ms: u64,
) -> ChromaticReflectionSample {
    extract_5region_chromatic_sample(
        rgba,
        width,
        height,
        face_bbox,
        step_index,
        expected_rgb,
        captured_at_ms,
    )
}

// ============================================================================
// Portable C / WebAssembly Linear-Memory ABI (Rust 2024 Edition, Zero static mut)
// ============================================================================

thread_local! {
    static LAST_RESULT_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[unsafe(no_mangle)]
pub extern "C" fn veroid_alloc(size: usize) -> *mut u8 {
    let mut buf = Vec::with_capacity(size);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// # Safety
/// `ptr` must have been allocated via `veroid_alloc` with capacity `cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn veroid_dealloc(ptr: *mut u8, cap: usize) {
    if !ptr.is_null() && cap > 0 {
        unsafe {
            drop(Vec::from_raw_parts(ptr, 0, cap));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn veroid_result_ptr() -> *const u8 {
    LAST_RESULT_BUF.with(|buf| buf.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn veroid_result_len() -> usize {
    LAST_RESULT_BUF.with(|buf| buf.borrow().len())
}

fn write_result_bytes(bytes: Vec<u8>) -> usize {
    let len = bytes.len();
    LAST_RESULT_BUF.with(|buf| {
        *buf.borrow_mut() = bytes;
    });
    len
}

fn write_result_json<T: Serialize>(value: &T) -> usize {
    write_result_bytes(serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec()))
}

/// # Safety
/// `rgba_ptr` must point to at least `rgba_len` valid bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn veroid_wasm_analyze_rgba(
    rgba_ptr: *const u8,
    rgba_len: usize,
    width: u32,
    height: u32,
    face_x: u32,
    face_y: u32,
    face_w: u32,
    face_h: u32,
) -> usize {
    let slice = unsafe { std::slice::from_raw_parts(rgba_ptr, rgba_len) };
    let bbox = if face_w > 0 && face_h > 0 {
        Some(BoundingBox {
            x: face_x,
            y: face_y,
            width: face_w,
            height: face_h,
        })
    } else {
        None
    };
    let report = analyze_frame_rgba(slice, width, height, bbox, QualityThresholds::default());
    write_result_json(&report)
}

/// Extracts 5-region anatomical chromatic reflectance inside WASM linear memory.
///
/// # Safety
/// `rgba_ptr` must point to `rgba_len` valid bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn veroid_wasm_sample_chromatic_5region(
    rgba_ptr: *const u8,
    rgba_len: usize,
    width: u32,
    height: u32,
    face_x: u32,
    face_y: u32,
    face_w: u32,
    face_h: u32,
    step_index: usize,
    exp_r: u8,
    exp_g: u8,
    exp_b: u8,
    captured_at_ms: f64,
) -> usize {
    let slice = unsafe { std::slice::from_raw_parts(rgba_ptr, rgba_len) };
    let sample = extract_5region_chromatic_sample(
        slice,
        width,
        height,
        BoundingBox {
            x: face_x,
            y: face_y,
            width: face_w,
            height: face_h,
        },
        step_index,
        [exp_r, exp_g, exp_b],
        captured_at_ms as u64,
    );
    write_result_json(&sample)
}

/// Computes 3D Euler head pose from 10 floats `[x0,y0, x1,y1, ..., x4,y4]`.
///
/// # Safety
/// `pts10_ptr` must point to 10 valid `f32` values (40 bytes).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn veroid_wasm_estimate_head_pose(pts10_ptr: *const f32) -> usize {
    let raw = unsafe { std::slice::from_raw_parts(pts10_ptr, 10) };
    let landmarks = [
        [raw[0], raw[1]],
        [raw[2], raw[3]],
        [raw[4], raw[5]],
        [raw[6], raw[7]],
        [raw[8], raw[9]],
    ];
    let pose = estimate_head_pose_5pt(landmarks);
    write_result_json(&pose)
}

/// Computes temporal CMOS sensor noise standard deviation between two RGBA buffers.
///
/// # Safety
/// Both pointers must reference `len` valid bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn veroid_wasm_temporal_noise(
    curr_ptr: *const u8,
    prev_ptr: *const u8,
    len: usize,
) -> f32 {
    let curr = unsafe { std::slice::from_raw_parts(curr_ptr, len) };
    let prev = unsafe { std::slice::from_raw_parts(prev_ptr, len) };
    compute_temporal_sensor_noise_stddev(curr, prev)
}

/// Detects arbitrary skewed/tilted 4-corner ID card quadrilateral inside WASM linear memory.
///
/// # Safety
/// `rgba_ptr` must point to `rgba_len` valid bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn veroid_wasm_detect_id_card(
    rgba_ptr: *const u8,
    rgba_len: usize,
    width: u32,
    height: u32,
) -> usize {
    let slice = unsafe { std::slice::from_raw_parts(rgba_ptr, rgba_len) };
    let detected = detect_id_card_quad_rgba(slice, width, height);
    write_result_json(&detected)
}

/// Warps skewed ID card RGBA frame into canonical `856x540` RGBA pixels inside WASM linear memory.
/// Result buffer contains raw `856 * 540 * 4 = 1,848,960` RGBA bytes (or length 0 on singular quad).
///
/// # Safety
/// `rgba_ptr` must have `rgba_len` bytes; `corners8_ptr` must have 8 `f32` values `[x0,y0..x3,y3]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn veroid_wasm_warp_id_card(
    rgba_ptr: *const u8,
    rgba_len: usize,
    src_width: u32,
    src_height: u32,
    corners8_ptr: *const f32,
) -> usize {
    let slice = unsafe { std::slice::from_raw_parts(rgba_ptr, rgba_len) };
    let c = unsafe { std::slice::from_raw_parts(corners8_ptr, 8) };
    let corners = [[c[0], c[1]], [c[2], c[3]], [c[4], c[5]], [c[6], c[7]]];
    match warp_id_card_rgba(slice, src_width, src_height, corners) {
        Some(warped_rgba) => write_result_bytes(warped_rgba),
        None => write_result_bytes(Vec::new()),
    }
}

/// Seals any JSON payload (`LivenessSubmissionBundle` or `DocumentSubmissionBundle`) using
/// zero-key-exposure **X25519 Ephemeral ECDH + HKDF-SHA256 + AES-256-GCM + HMAC-SHA256** inside WASM!
///
/// # Safety
/// All pointers must reference valid buffers of their declared lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn veroid_wasm_seal_ecdh_json(
    client_sk32_ptr: *const u8,
    server_pk_hex_ptr: *const u8,
    server_pk_hex_len: usize,
    nonce12_ptr: *const u8,
    session_id_ptr: *const u8,
    session_id_len: usize,
    payload_json_ptr: *const u8,
    payload_json_len: usize,
) -> usize {
    let (client_sk_slice, server_pk_hex, nonce_slice, session_id, payload_bytes) = unsafe {
        (
            std::slice::from_raw_parts(client_sk32_ptr, 32),
            std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                server_pk_hex_ptr,
                server_pk_hex_len,
            )),
            std::slice::from_raw_parts(nonce12_ptr, 12),
            std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                session_id_ptr,
                session_id_len,
            )),
            std::slice::from_raw_parts(payload_json_ptr, payload_json_len),
        )
    };

    let mut client_sk = [0u8; 32];
    client_sk.copy_from_slice(client_sk_slice);

    let mut server_pk = [0u8; 32];
    match hex::decode(server_pk_hex) {
        Ok(decoded) if decoded.len() == 32 => server_pk.copy_from_slice(&decoded),
        _ => return write_result_json(&serde_json::json!({ "error": "invalid_server_pk_hex" })),
    }

    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(nonce_slice);

    let raw_value: serde_json::Value = match serde_json::from_slice(payload_bytes) {
        Ok(v) => v,
        Err(e) => {
            return write_result_json(
                &serde_json::json!({ "error": format!("invalid_payload_json: {e}") }),
            );
        }
    };

    match seal_bundle_ecdh(&client_sk, &server_pk, &nonce, session_id, &raw_value) {
        Ok(envelope) => write_result_json::<SealedEnvelope>(&envelope),
        Err(e) => write_result_json(&serde_json::json!({ "error": e.to_string() })),
    }
}

/// Symmetric fallback sealer preserved for direct key tests.
///
/// # Safety
/// All pointers must reference valid UTF-8/byte buffers of their declared lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn veroid_wasm_seal_liveness_json(
    key_hex_ptr: *const u8,
    key_hex_len: usize,
    hmac_ptr: *const u8,
    hmac_len: usize,
    nonce12_ptr: *const u8,
    bundle_json_ptr: *const u8,
    bundle_json_len: usize,
) -> usize {
    let (key_hex, hmac_secret, nonce_slice, bundle_bytes) = unsafe {
        (
            std::str::from_utf8_unchecked(std::slice::from_raw_parts(key_hex_ptr, key_hex_len)),
            std::slice::from_raw_parts(hmac_ptr, hmac_len),
            std::slice::from_raw_parts(nonce12_ptr, 12),
            std::slice::from_raw_parts(bundle_json_ptr, bundle_json_len),
        )
    };

    let mut key = [0u8; 32];
    if let Ok(decoded) = hex::decode(key_hex) {
        if decoded.len() == 32 {
            key.copy_from_slice(&decoded);
        } else {
            return write_result_json(&serde_json::json!({ "error": "invalid_enc_key_len" }));
        }
    } else {
        return write_result_json(&serde_json::json!({ "error": "invalid_enc_key_hex" }));
    }

    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(nonce_slice);

    let bundle: LivenessSubmissionBundle = match serde_json::from_slice(bundle_bytes) {
        Ok(b) => b,
        Err(e) => {
            return write_result_json(
                &serde_json::json!({ "error": format!("invalid_bundle_json: {e}") }),
            );
        }
    };

    match seal_bundle(&key, hmac_secret, &nonce, &bundle.session_id, &bundle) {
        Ok(envelope) => write_result_json::<SealedEnvelope>(&envelope),
        Err(e) => write_result_json(&serde_json::json!({ "error": e.to_string() })),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use veroid_protocol::HeadGesture;

    #[test]
    fn sharp_checkerboard_passes_quality_and_ibeta_l2_geometry() {
        let w = 1280u32;
        let h = 720u32;
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let val = if ((x / 3) + (y / 3)) % 2 == 0 {
                    165u8
                } else {
                    75u8
                };
                rgba[idx] = val;
                rgba[idx + 1] = val;
                rgba[idx + 2] = val;
                rgba[idx + 3] = 255;
            }
        }
        let face = BoundingBox {
            x: 440,
            y: 160,
            width: 360,
            height: 420,
        };
        let report = analyze_frame_rgba(&rgba, w, h, Some(face), QualityThresholds::default());
        assert!(report.ibeta_l2_frame_ready);
    }

    #[test]
    fn homography_perspective_warp_rectifies_skewed_card_to_856x540() {
        let sw = 1280u32;
        let sh = 720u32;
        let mut src = vec![40u8; (sw * sh * 4) as usize];
        // Paint bright card interior
        for y in 140..580 {
            for x in 240..1020 {
                let idx = ((y * sw + x) * 4) as usize;
                src[idx] = 210;
                src[idx + 1] = 200;
                src[idx + 2] = 190;
                src[idx + 3] = 255;
            }
        }
        let corners = [[245.0, 145.0], [1015.0, 152.0], [1010.0, 575.0], [242.0, 570.0]];
        let val = validate_card_quad(corners, sw, sh);
        assert!(val.is_valid, "expected valid card quad, got {:?}", val);

        let warped = warp_id_card_rgba(&src, sw, sh, corners).expect("homography must converge");
        assert_eq!(warped.len(), (856 * 540 * 4) as usize);
        // Center pixel of warped card must reflect painted bright interior
        let center_idx = ((270 * 856 + 428) * 4) as usize;
        assert_eq!(warped[center_idx], 210);
    }

    #[test]
    fn head_pose_and_best_frame_ring_buffer_work_accurately() {
        let frontal_pts = [
            [560.0, 300.0], // left eye
            [720.0, 300.0], // right eye
            [640.0, 375.0], // nose
            [585.0, 440.0], // left mouth
            [695.0, 440.0], // right mouth
        ];
        let verdict = evaluate_active_gesture(frontal_pts, None, 33, HeadGesture::Frontal);
        assert!(verdict.pose.is_frontal);
        assert!(verdict.target_reached);

        // Shifted nose right -> TurnRight
        let right_pts = [
            [560.0, 300.0],
            [720.0, 300.0],
            [682.0, 375.0],
            [595.0, 440.0],
            [705.0, 440.0],
        ];
        let turn_verdict =
            evaluate_active_gesture(right_pts, Some(verdict.pose), 450, HeadGesture::TurnRight);
        assert!(turn_verdict.target_reached);
        assert!(!turn_verdict.too_fast);

        let mut ring = BestFrameRingBuffer::new(3);
        let mk_report = |blur: f32| FrameQualityReport {
            width: 1280,
            height: 720,
            laplacian_blur_score: blur,
            specular_glare_ratio: 0.01,
            mean_luminance: 130.0,
            is_sharp: true,
            is_glare_free: true,
            is_exposure_ok: true,
            ibeta_l2_frame_ready: true,
            rejection_reason: None,
        };
        ring.push(1, mk_report(110.0), vec![1]);
        ring.push(2, mk_report(245.0), vec![2]); // sharpest peak before hand-shake
        ring.push(3, mk_report(130.0), vec![3]);
        assert_eq!(ring.best().unwrap().frame_id, 2);
    }
}
