use serde::{Deserialize, Serialize};
use veroid_protocol::{HeadGesture, HeadPoseEstimate};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GestureStepVerdict {
    pub pose: HeadPoseEstimate,
    pub target_reached: bool,
    pub too_fast: bool,
    pub angular_velocity_deg_per_sec: f32,
}

/// Estimates 3D Euler head pose (`yaw_deg`, `pitch_deg`, `roll_deg`) from 5 facial landmarks:
/// `[left_eye, right_eye, nose_tip, left_mouth, right_mouth]` in image pixel coordinates.
pub fn estimate_head_pose_5pt(landmarks: [[f32; 2]; 5]) -> HeadPoseEstimate {
    let left_eye = landmarks[0];
    let right_eye = landmarks[1];
    let nose = landmarks[2];
    let left_mouth = landmarks[3];
    let right_mouth = landmarks[4];

    let eye_dx = right_eye[0] - left_eye[0];
    let eye_dy = right_eye[1] - left_eye[1];
    let inter_ocular_px = (eye_dx * eye_dx + eye_dy * eye_dy).sqrt().max(1.0);

    let roll_deg = eye_dy.atan2(eye_dx).to_degrees();

    let eye_mid_x = 0.5 * (left_eye[0] + right_eye[0]);
    let eye_mid_y = 0.5 * (left_eye[1] + right_eye[1]);
    let mouth_mid_y = 0.5 * (left_mouth[1] + right_mouth[1]);

    // Normalized horizontal displacement of nose tip relative to eye center
    let yaw_norm = ((nose[0] - eye_mid_x) / (0.5 * inter_ocular_px)).clamp(-1.35, 1.35);
    let yaw_deg = yaw_norm * 48.0;

    // Normalized vertical ratio of nose between eye-line and mouth-line (~0.54 when frontal)
    let eye_to_mouth_y = (mouth_mid_y - eye_mid_y).abs().max(1.0);
    let nose_ratio_y = (nose[1] - eye_mid_y) / eye_to_mouth_y;
    let pitch_deg = ((0.54 - nose_ratio_y) * 90.0).clamp(-55.0, 55.0);

    let is_frontal = yaw_deg.abs() <= 13.0 && pitch_deg.abs() <= 14.0 && roll_deg.abs() <= 16.0;

    HeadPoseEstimate {
        yaw_deg,
        pitch_deg,
        roll_deg,
        inter_ocular_px,
        is_frontal,
    }
}

/// Evaluates an Active Liveness gesture step while guarding against rapid unnatural rotation (`liveness_too_fast`).
pub fn evaluate_active_gesture(
    landmarks: [[f32; 2]; 5],
    prev_pose: Option<HeadPoseEstimate>,
    dt_ms: u32,
    expected_gesture: HeadGesture,
) -> GestureStepVerdict {
    let pose = estimate_head_pose_5pt(landmarks);
    let angular_velocity = if let Some(prev) = prev_pose {
        let dt_sec = (dt_ms.max(16) as f32) / 1000.0;
        let delta = ((pose.yaw_deg - prev.yaw_deg).powi(2)
            + (pose.pitch_deg - prev.pitch_deg).powi(2))
        .sqrt();
        delta / dt_sec
    } else {
        0.0
    };

    let too_fast = angular_velocity > 165.0;
    let target_reached = !too_fast
        && match expected_gesture {
            HeadGesture::Frontal => pose.is_frontal,
            HeadGesture::TurnLeft => pose.yaw_deg <= -20.0,
            HeadGesture::TurnRight => pose.yaw_deg >= 20.0,
            HeadGesture::LookUp => pose.pitch_deg >= 16.0,
        };

    GestureStepVerdict {
        pose,
        target_reached,
        too_fast,
        angular_velocity_deg_per_sec: angular_velocity,
    }
}
