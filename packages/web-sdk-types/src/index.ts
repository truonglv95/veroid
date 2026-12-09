export type VeroIdFlowType = "onboarding" | "face_otp" | "face_deduplication";

export type PadRoutingMode = "in_house_only" | "oem_ibeta_l2" | "shadow_eval";

export type LivenessCaptureMode = "passive" | "active_head_pose" | "flash_chromatic";

export type HeadGesture = "frontal" | "turn_left" | "turn_right" | "look_up";

export type DocumentType = "vn_cccd_chip" | "vn_tcc_2024" | "vn_cmnd" | "passport";

export type CardSide = "front" | "back";

export type SupportedLocale = "vi" | "en";

export interface ClientSettings {
  min_laplacian_variance: number;
  max_glare_ratio: number;
  best_frame_ring_size: number;
  liveness_mode: LivenessCaptureMode;
  active_gestures: HeadGesture[];
  enable_audit_video: boolean;
  allow_document_upload: boolean;
}

export interface FlashChallenge {
  nonce_id: string;
  colors: [number, number, number][];
  step_duration_ms: number;
  issued_at_ms: number;
  expires_at_ms: number;
  signature_hex: string;
}

export interface CreateSessionResponse {
  session_id: string;
  flow_type: VeroIdFlowType;
  pad_routing_mode: PadRoutingMode;
  /** Ephemeral X25519 public key (hex) for zero-key-exposure ECDH inside WASM */
  server_ephemeral_pk_hex: string;
  client_settings: ClientSettings;
  flash_challenge: FlashChallenge;
}

export interface CameraTelemetry {
  device_label: string;
  width: number;
  height: number;
  reported_fps: number;
  measured_fps_jitter_ms: number;
  has_hardware_exposure_caps: boolean;
  get_user_media_native_intact: boolean;
  webgl_renderer: string;
  suspected_virtual_camera: boolean;
  temporal_sensor_noise_stddev: number;
}

export interface FrameQualityReport {
  width: number;
  height: number;
  laplacian_blur_score: number;
  specular_glare_ratio: number;
  mean_luminance: number;
  is_sharp: boolean;
  is_glare_free: boolean;
  is_exposure_ok: boolean;
  ibeta_l2_frame_ready: boolean;
  rejection_reason: string | null;
}

export interface AnatomicalRegionsRgb {
  forehead: [number, number, number];
  nose_bridge: [number, number, number];
  left_cheek: [number, number, number];
  right_cheek: [number, number, number];
  chin: [number, number, number];
}

export interface ChromaticReflectionSample {
  step_index: number;
  expected_rgb: [number, number, number];
  face_roi_mean_rgb: [number, number, number];
  ambient_bg_mean_rgb: [number, number, number];
  regions?: AnatomicalRegionsRgb | null;
  captured_at_ms: number;
}

export interface HeadPoseEstimate {
  yaw_deg: number;
  pitch_deg: number;
  roll_deg: number;
  inter_ocular_px: number;
  is_frontal: boolean;
}

export interface DetectedCardQuad {
  detected: boolean;
  confidence: number;
  corners: [[number, number], [number, number], [number, number], [number, number]];
  occupancy_ratio: number;
  estimated_aspect_ratio: number;
  top_tilt_deg: number;
  is_ready_to_capture: boolean;
  guidance_code: string | null;
}

export interface EdgeDetectedFace {
  score: number;
  box: { x: number; y: number; width: number; height: number };
  landmarks5pt: [[number, number], [number, number], [number, number], [number, number], [number, number]];
}

export interface LivenessSubmissionBundle {
  session_id: string;
  flow_type: VeroIdFlowType;
  transaction_id?: string | null;
  customer_id?: string | null;
  primary_frame_b64: string;
  landmarks_5pt?: [[number, number], [number, number], [number, number], [number, number], [number, number]] | null;
  head_pose?: HeadPoseEstimate | null;
  audit_video_webm_b64?: string | null;
  quality_report: FrameQualityReport;
  camera_telemetry: CameraTelemetry;
  flash_nonce_id?: string | null;
  chromatic_samples: ChromaticReflectionSample[];
  client_timestamp_ms: number;
}

export interface DocumentSubmissionBundle {
  session_id: string;
  document_type: DocumentType;
  card_side: CardSide;
  image_b64: string;
  warped_card_b64?: string | null;
  detected_corners?: [[number, number], [number, number], [number, number], [number, number]] | null;
  qr_raw_payload?: string | null;
  mrz_raw_text?: string | null;
  ocr_hint_fields?: Record<string, unknown> | null;
  quality_report: FrameQualityReport;
  camera_telemetry: CameraTelemetry;
  client_timestamp_ms: number;
}

export interface SealedEnvelope {
  session_id: string;
  nonce_b64: string;
  ciphertext_b64: string;
  hmac_hex: string;
  client_ephemeral_pk_hex?: string | null;
}

export interface BiometricEvaluationResult {
  pad_passed: boolean;
  pad_score: number;
  pad_provider_used: string;
  shadow_inhouse_score: number | null;
  lambertian_3d_score?: number | null;
  face_match_passed: boolean;
  face_match_score: number;
  fido_far_001_compliant: boolean;
  duplicate_customer_hits: string[];
  inference_backend?: string | null;
  id_portrait_match_score?: number | null;
  detected_faces_count?: number | null;
  reason: string | null;
}

export interface FaceAuthVerifyResponse {
  session_id: string;
  verified: boolean;
  injection_guard_passed: boolean;
  needs_manual_review: boolean;
  biometric_result: BiometricEvaluationResult;
  attestation_token: string | null;
}

export interface DocumentVerifyResponse {
  accepted: boolean;
  tamper_passed: boolean;
  tamper_score: number;
  tamper_flags: string[];
  extracted_fields: Record<string, unknown>;
  qr_ocr_cross_checked: boolean;
  mrz_cross_checked?: boolean;
}

export interface VeroIdSdkConfig {
  gatewayUrl: string;
  wasmUrl?: string;
  faceModelUrl?: string;
  locale?: SupportedLocale;
  tenantId?: string;
  enableVoice?: boolean;
  theme?: {
    primaryColor?: string;
    surfaceColor?: string;
    borderRadius?: string;
  };
}
