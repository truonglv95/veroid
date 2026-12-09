use veroid_protocol::{AnatomicalRegionsRgb, ChromaticReflectionSample, FrameQualityReport};

use crate::BoundingBox;

/// Measures inter-frame temporal CMOS micro-noise standard deviation across ambient regions.
/// Static frozen virtual-camera images yield ~0.0; real optical sensors exhibit natural photon shot noise (> 0.45).
pub fn compute_temporal_sensor_noise_stddev(curr_rgba: &[u8], prev_rgba: &[u8]) -> f32 {
    let len = curr_rgba.len().min(prev_rgba.len());
    if len < 64 {
        return 0.0;
    }

    let mut diff_sum = 0.0f64;
    let mut diff_sq_sum = 0.0f64;
    let mut count = 0usize;

    // Sample green channel every 16th pixel for sub-0.3ms execution
    let mut idx = 1usize;
    while idx < len {
        let d = (curr_rgba[idx] as f64) - (prev_rgba[idx] as f64);
        // Ignore macro motion (> 28 intensity jump) so only sensor micro-fluctuation is measured
        if d.abs() <= 28.0 {
            diff_sum += d;
            diff_sq_sum += d * d;
            count += 1;
        }
        idx += 64;
    }

    if count < 8 {
        return 0.0;
    }
    let mean = diff_sum / (count as f64);
    let var = ((diff_sq_sum / (count as f64)) - mean * mean).max(0.0);
    var.sqrt() as f32
}

#[derive(Debug, Clone)]
pub struct CandidateFrameSlot {
    pub frame_id: u64,
    pub composite_score: f32,
    pub quality: FrameQualityReport,
    pub jpeg_or_raw_payload: Vec<u8>,
}

/// Circular Best-Frame selector keeping the sharpest, lowest-glare iBeta-L2-compliant frame
/// across the auto-capture stabilization window to eliminate end-of-motion hand shake.
pub struct BestFrameRingBuffer {
    capacity: usize,
    slots: Vec<CandidateFrameSlot>,
}

impl BestFrameRingBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.clamp(2, 12),
            slots: Vec::new(),
        }
    }

    pub fn score_quality(q: &FrameQualityReport) -> f32 {
        if !q.ibeta_l2_frame_ready {
            return 0.0;
        }
        q.laplacian_blur_score / (1.0 + 30.0 * q.specular_glare_ratio)
    }

    pub fn push(&mut self, frame_id: u64, quality: FrameQualityReport, payload: Vec<u8>) {
        let composite_score = Self::score_quality(&quality);
        if composite_score <= 0.0 {
            return;
        }
        if self.slots.len() >= self.capacity {
            self.slots.remove(0);
        }
        self.slots.push(CandidateFrameSlot {
            frame_id,
            composite_score,
            quality,
            jpeg_or_raw_payload: payload,
        });
    }

    pub fn best(&self) -> Option<&CandidateFrameSlot> {
        self.slots
            .iter()
            .max_by(|a, b| a.composite_score.total_cmp(&b.composite_score))
    }

    pub fn valid_count(&self) -> usize {
        self.slots.len()
    }

    pub fn clear(&mut self) {
        self.slots.clear();
    }
}

fn sample_subbox_rgb(
    rgba: &[u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> [f32; 3] {
    let mut acc = [0.0f64; 3];
    let mut cnt = 0usize;
    let xe = x1.min(w);
    let ye = y1.min(h);
    for y in (y0.min(ye)..ye).step_by(3) {
        for x in (x0.min(xe)..xe).step_by(3) {
            let idx = (y * w + x) * 4;
            if idx + 2 < rgba.len() {
                acc[0] += rgba[idx] as f64;
                acc[1] += rgba[idx + 1] as f64;
                acc[2] += rgba[idx + 2] as f64;
                cnt += 1;
            }
        }
    }
    let c = cnt.max(1) as f64;
    [
        (acc[0] / c) as f32,
        (acc[1] / c) as f32,
        (acc[2] / c) as f32,
    ]
}

/// Extracts 5 anatomical facial sub-regions (`forehead`, `nose_bridge`, `left_cheek`, `right_cheek`, `chin`)
/// plus ambient background corners for 3D Lambertian Chromatic PAD verification.
pub fn extract_5region_chromatic_sample(
    rgba: &[u8],
    width: u32,
    height: u32,
    face_bbox: BoundingBox,
    step_index: usize,
    expected_rgb: [u8; 3],
    captured_at_ms: u64,
) -> ChromaticReflectionSample {
    let w = width as usize;
    let h = height as usize;
    let fx = face_bbox.x as usize;
    let fy = face_bbox.y as usize;
    let fw = (face_bbox.width as usize).max(10);
    let fh = (face_bbox.height as usize).max(10);

    let forehead = sample_subbox_rgb(
        rgba,
        w,
        h,
        fx + (fw * 30) / 100,
        fy + (fh * 12) / 100,
        fx + (fw * 70) / 100,
        fy + (fh * 28) / 100,
    );
    let nose_bridge = sample_subbox_rgb(
        rgba,
        w,
        h,
        fx + (fw * 42) / 100,
        fy + (fh * 36) / 100,
        fx + (fw * 58) / 100,
        fy + (fh * 60) / 100,
    );
    let left_cheek = sample_subbox_rgb(
        rgba,
        w,
        h,
        fx + (fw * 16) / 100,
        fy + (fh * 44) / 100,
        fx + (fw * 36) / 100,
        fy + (fh * 66) / 100,
    );
    let right_cheek = sample_subbox_rgb(
        rgba,
        w,
        h,
        fx + (fw * 64) / 100,
        fy + (fh * 44) / 100,
        fx + (fw * 84) / 100,
        fy + (fh * 66) / 100,
    );
    let chin = sample_subbox_rgb(
        rgba,
        w,
        h,
        fx + (fw * 35) / 100,
        fy + (fh * 74) / 100,
        fx + (fw * 65) / 100,
        fy + (fh * 90) / 100,
    );

    let face_roi_mean_rgb = [
        (forehead[0] + nose_bridge[0] + left_cheek[0] + right_cheek[0] + chin[0]) / 5.0,
        (forehead[1] + nose_bridge[1] + left_cheek[1] + right_cheek[1] + chin[1]) / 5.0,
        (forehead[2] + nose_bridge[2] + left_cheek[2] + right_cheek[2] + chin[2]) / 5.0,
    ];

    let bg_left = sample_subbox_rgb(rgba, w, h, 0, 0, w / 8, h);
    let bg_right = sample_subbox_rgb(rgba, w, h, (w * 7) / 8, 0, w, h);
    let ambient_bg_mean_rgb = [
        0.5 * (bg_left[0] + bg_right[0]),
        0.5 * (bg_left[1] + bg_right[1]),
        0.5 * (bg_left[2] + bg_right[2]),
    ];

    ChromaticReflectionSample {
        step_index,
        expected_rgb,
        face_roi_mean_rgb,
        ambient_bg_mean_rgb,
        regions: Some(AnatomicalRegionsRgb {
            forehead,
            nose_bridge,
            left_cheek,
            right_cheek,
            chin,
        }),
        captured_at_ms,
    }
}
