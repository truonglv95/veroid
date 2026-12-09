use aes_gcm::{
    Aes256Gcm, Nonce,
    aead::{Aead, KeyInit, Payload},
};
use base64::{
    Engine as _,
    engine::general_purpose::{STANDARD as B64, URL_SAFE_NO_PAD as B64_URL},
};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use thiserror::Error;
use x25519_dalek::{PublicKey as X25519PublicKey, StaticSecret as X25519Secret};

type HmacSha256 = Hmac<Sha256>;

/// ISO/IEC 7810 ID-1 standard aspect ratio (85.60mm x 53.98mm = 1.58577)
pub const ID1_ASPECT_RATIO: f32 = 1.5858;
pub const ID1_WARP_WIDTH: u32 = 856;
pub const ID1_WARP_HEIGHT: u32 = 540;
/// Minimum face pixel width required for Zero-SDK-Lock-in iBeta Level 2 Passive PAD compatibility
pub const MIN_IBETA_FACE_WIDTH_PX: u32 = 250;
/// Minimum context margin ratio around face bounding box for Passive PAD boundary inspection
pub const MIN_IBETA_CONTEXT_MARGIN: f32 = 0.25;

/// Client-side hardware/permission errors exempt from metering & billing
pub const NON_BILLABLE_ERROR_CODES: &[&str] = &[
    "no_permission",
    "camera_timeout",
    "not_supported",
    "camera_in_use",
    "unable_to_load_model",
    "wrong_orientation",
];

pub fn is_non_billable_client_error(code: &str) -> bool {
    NON_BILLABLE_ERROR_CODES.contains(&code)
}

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("AES-256-GCM encryption failed")]
    EncryptionFailed,
    #[error("AES-256-GCM decryption or authentication tag verification failed")]
    DecryptionFailed,
    #[error("Invalid base64 encoding: {0}")]
    Base64Error(String),
    #[error("Invalid key, hex, or nonce length")]
    InvalidKeyLength,
    #[error("Low-order or invalid X25519 ECDH shared secret")]
    InvalidEcdhSecret,
    #[error("HMAC or Ed25519 signature mismatch")]
    SignatureMismatch,
    #[error("Serialization error: {0}")]
    SerializationError(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlowType {
    Onboarding,
    FaceOtp,
    FaceDeduplication,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PadRoutingMode {
    InHouseOnly,
    OemIbetaL2,
    ShadowEval,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LivenessCaptureMode {
    Passive,
    ActiveHeadPose,
    FlashChromatic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeadGesture {
    Frontal,
    TurnLeft,
    TurnRight,
    LookUp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DocumentType {
    VnCccdChip,
    #[serde(rename = "vn_tcc_2024")]
    VnTcc2024,
    VnCmnd,
    Passport,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CardSide {
    Front,
    Back,
}

/// Server-driven SDK configuration pushed dynamically at session creation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClientSettings {
    pub min_laplacian_variance: f32,
    pub max_glare_ratio: f32,
    pub best_frame_ring_size: usize,
    pub liveness_mode: LivenessCaptureMode,
    pub active_gestures: Vec<HeadGesture>,
    pub enable_audit_video: bool,
    pub allow_document_upload: bool,
}

impl Default for ClientSettings {
    fn default() -> Self {
        Self {
            min_laplacian_variance: 85.0,
            max_glare_ratio: 0.045,
            best_frame_ring_size: 5,
            liveness_mode: LivenessCaptureMode::FlashChromatic,
            active_gestures: vec![HeadGesture::Frontal, HeadGesture::TurnLeft, HeadGesture::TurnRight],
            enable_audit_video: false,
            allow_document_upload: true,
        }
    }
}

/// Cryptographically signed screen-flash chromatic challenge issued by API Gateway
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlashChallenge {
    pub nonce_id: String,
    pub colors: Vec<[u8; 3]>,
    pub step_duration_ms: u32,
    pub issued_at_ms: u64,
    pub expires_at_ms: u64,
    pub signature_hex: String,
}

impl FlashChallenge {
    pub fn canonical_message(&self) -> String {
        let colors_compact: Vec<String> = self
            .colors
            .iter()
            .map(|c| format!("{:02x}{:02x}{:02x}", c[0], c[1], c[2]))
            .collect();
        format!(
            "{}|{}|{}|{}|{}",
            self.nonce_id,
            colors_compact.join(","),
            self.step_duration_ms,
            self.issued_at_ms,
            self.expires_at_ms
        )
    }

    pub fn sign(&mut self, secret: &[u8]) -> Result<(), ProtocolError> {
        self.signature_hex = sign_hmac_hex(secret, self.canonical_message().as_bytes())?;
        Ok(())
    }

    pub fn verify(&self, secret: &[u8], now_ms: u64) -> Result<bool, ProtocolError> {
        if now_ms > self.expires_at_ms {
            return Ok(false);
        }
        verify_hmac_hex(
            secret,
            self.canonical_message().as_bytes(),
            &self.signature_hex,
        )?;
        Ok(true)
    }
}

/// Anti-Injection & Virtual Camera hardware + temporal sensor forensics telemetry
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraTelemetry {
    pub device_label: String,
    pub width: u32,
    pub height: u32,
    pub reported_fps: f32,
    pub measured_fps_jitter_ms: f32,
    pub has_hardware_exposure_caps: bool,
    pub get_user_media_native_intact: bool,
    pub webgl_renderer: String,
    pub suspected_virtual_camera: bool,
    #[serde(default = "default_sensor_entropy")]
    pub temporal_sensor_noise_stddev: f32,
}

fn default_sensor_entropy() -> f32 {
    2.4
}

/// Edge-computed image quality & iBeta L2 readiness metrics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameQualityReport {
    pub width: u32,
    pub height: u32,
    pub laplacian_blur_score: f32,
    pub specular_glare_ratio: f32,
    pub mean_luminance: f32,
    pub is_sharp: bool,
    pub is_glare_free: bool,
    pub is_exposure_ok: bool,
    pub ibeta_l2_frame_ready: bool,
    pub rejection_reason: Option<String>,
}

/// 5-region facial surface RGB readings for 3D Lambertian Chromatic PAD verification
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnatomicalRegionsRgb {
    pub forehead: [f32; 3],
    pub nose_bridge: [f32; 3],
    pub left_cheek: [f32; 3],
    pub right_cheek: [f32; 3],
    pub chin: [f32; 3],
}

/// Measured skin-vs-background RGB reflection delta per Flash challenge step
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChromaticReflectionSample {
    pub step_index: usize,
    pub expected_rgb: [u8; 3],
    pub face_roi_mean_rgb: [f32; 3],
    pub ambient_bg_mean_rgb: [f32; 3],
    #[serde(default)]
    pub regions: Option<AnatomicalRegionsRgb>,
    pub captured_at_ms: u64,
}

/// 3D Euler head pose computed from facial landmarks
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct HeadPoseEstimate {
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub inter_ocular_px: f32,
    pub is_frontal: bool,
}

/// Complete liveness & face verification bundle sealed inside Edge WASM before leaving browser
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LivenessSubmissionBundle {
    pub session_id: String,
    pub flow_type: FlowType,
    pub transaction_id: Option<String>,
    pub customer_id: Option<String>,
    pub primary_frame_b64: String,
    #[serde(default)]
    pub landmarks_5pt: Option<[[f32; 2]; 5]>,
    #[serde(default)]
    pub head_pose: Option<HeadPoseEstimate>,
    #[serde(default)]
    pub audit_video_webm_b64: Option<String>,
    pub quality_report: FrameQualityReport,
    pub camera_telemetry: CameraTelemetry,
    pub flash_nonce_id: Option<String>,
    pub chromatic_samples: Vec<ChromaticReflectionSample>,
    pub client_timestamp_ms: u64,
}

/// Document capture submission bundle for FINCO / Securities eKYC
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentSubmissionBundle {
    pub session_id: String,
    pub document_type: DocumentType,
    pub card_side: CardSide,
    /// Full-frame uncropped capture for Tamper / Moiré / Bezel inspection
    pub image_b64: String,
    /// Perspective-warped ISO ID-1 856x540 card image computed in Rust WASM
    #[serde(default)]
    pub warped_card_b64: Option<String>,
    #[serde(default)]
    pub detected_corners: Option<[[f32; 2]; 4]>,
    pub qr_raw_payload: Option<String>,
    #[serde(default)]
    pub mrz_raw_text: Option<String>,
    #[serde(default)]
    pub ocr_hint_fields: Option<serde_json::Value>,
    pub quality_report: FrameQualityReport,
    pub camera_telemetry: CameraTelemetry,
    pub client_timestamp_ms: u64,
}

/// ICAO 9303 eMRTD / Vietnamese CCCD NFC Chip submission bundle from iOS/Android Native SDKs
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NfcChipSubmissionBundle {
    pub session_id: String,
    #[serde(default)]
    pub handoff_token: Option<String>,
    /// Base64-encoded DG1 (ICAO MRZ) or raw MRZ text
    pub dg1_mrz_b64: String,
    /// Base64-encoded DG2 high-resolution JPEG/JPEG2000 portrait from chip
    pub dg2_face_jpeg_b64: String,
    /// Optional DG13 Vietnamese Citizen Identity fields (Số CCCD, Họ tên, Ngày sinh, Quê quán, Nơi thường trú...)
    #[serde(default)]
    pub dg13_vn_citizen_json: Option<serde_json::Value>,
    /// Base64-encoded EF.SOD (PKCS#7 / CMS SignedData signed by Vietnamese Ministry of Public Security CSCA/DS)
    pub sod_pkcs7_b64: String,
    #[serde(default)]
    pub bac_or_pace_protocol: Option<String>,
    #[serde(default)]
    pub device_platform: Option<String>,
    #[serde(default)]
    pub comparison_selfie_b64: Option<String>,
    #[serde(default)]
    pub rar_c06_consent_token: Option<String>,
}

/// AES-256-GCM authenticated envelope binding ciphertext to `session_id` via AAD.
/// Supports zero-key-exposure X25519 ECDH when `client_ephemeral_pk_hex` is populated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SealedEnvelope {
    pub session_id: String,
    pub nonce_b64: String,
    pub ciphertext_b64: String,
    pub hmac_hex: String,
    #[serde(default)]
    pub client_ephemeral_pk_hex: Option<String>,
}

/// Offline Ed25519-signed On-Premise license file (`license.vrd`)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OfflineLicenseClaims {
    pub license_id: String,
    pub tenant_id: String,
    pub max_tps: u32,
    pub issued_at_ms: u64,
    pub expires_at_ms: u64,
    pub allowed_features: Vec<String>,
    pub model_vault_salt_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedOfflineLicense {
    pub claims: OfflineLicenseClaims,
    pub signature_hex: String,
}

pub fn sign_hmac_hex(secret: &[u8], message: &[u8]) -> Result<String, ProtocolError> {
    let mut mac =
        HmacSha256::new_from_slice(secret).map_err(|_| ProtocolError::InvalidKeyLength)?;
    mac.update(message);
    Ok(hex::encode(mac.finalize().into_bytes()))
}

pub fn verify_hmac_hex(
    secret: &[u8],
    message: &[u8],
    expected_hex: &str,
) -> Result<(), ProtocolError> {
    let expected_bytes =
        hex::decode(expected_hex).map_err(|_| ProtocolError::SignatureMismatch)?;
    let mut mac =
        HmacSha256::new_from_slice(secret).map_err(|_| ProtocolError::InvalidKeyLength)?;
    mac.update(message);
    mac.verify_slice(&expected_bytes)
        .map_err(|_| ProtocolError::SignatureMismatch)
}

// ============================================================================
// X25519 Ephemeral ECDH + HKDF-SHA256 Key Agreement
// ============================================================================

pub fn x25519_public_from_secret(secret_bytes: &[u8; 32]) -> [u8; 32] {
    let sk = X25519Secret::from(*secret_bytes);
    let pk = X25519PublicKey::from(&sk);
    pk.to_bytes()
}

/// Derives `(aes_256_gcm_key, hmac_sha256_key)` from X25519 ECDH shared secret bound to `session_id`
pub fn derive_ecdh_session_keys(
    my_secret_bytes: &[u8; 32],
    peer_public_bytes: &[u8; 32],
    session_id: &str,
) -> Result<([u8; 32], [u8; 32]), ProtocolError> {
    let sk = X25519Secret::from(*my_secret_bytes);
    let peer_pk = X25519PublicKey::from(*peer_public_bytes);
    let shared = sk.diffie_hellman(&peer_pk);

    if !shared.was_contributory() {
        return Err(ProtocolError::InvalidEcdhSecret);
    }

    let hk = Hkdf::<Sha256>::new(Some(session_id.as_bytes()), shared.as_bytes());
    let mut okm = [0u8; 64];
    hk.expand(b"veroid-v2-ecdh-aead-hmac", &mut okm)
        .map_err(|_| ProtocolError::InvalidKeyLength)?;

    let mut enc_key = [0u8; 32];
    let mut hmac_key = [0u8; 32];
    enc_key.copy_from_slice(&okm[0..32]);
    hmac_key.copy_from_slice(&okm[32..64]);
    Ok((enc_key, hmac_key))
}

pub fn seal_bundle_ecdh<T: Serialize>(
    client_ephemeral_secret: &[u8; 32],
    server_ephemeral_public: &[u8; 32],
    nonce_bytes: &[u8; 12],
    session_id: &str,
    bundle: &T,
) -> Result<SealedEnvelope, ProtocolError> {
    let client_pk = x25519_public_from_secret(client_ephemeral_secret);
    let (enc_key, hmac_key) =
        derive_ecdh_session_keys(client_ephemeral_secret, server_ephemeral_public, session_id)?;
    let mut env = seal_bundle(&enc_key, &hmac_key, nonce_bytes, session_id, bundle)?;
    env.client_ephemeral_pk_hex = Some(hex::encode(client_pk));
    Ok(env)
}

pub fn unseal_bundle_ecdh<T: for<'de> Deserialize<'de>>(
    server_ephemeral_secret: &[u8; 32],
    envelope: &SealedEnvelope,
) -> Result<T, ProtocolError> {
    let client_pk_hex = envelope
        .client_ephemeral_pk_hex
        .as_deref()
        .ok_or(ProtocolError::InvalidKeyLength)?;
    let client_pk_vec =
        hex::decode(client_pk_hex).map_err(|_| ProtocolError::InvalidKeyLength)?;
    let client_pk: [u8; 32] = client_pk_vec
        .try_into()
        .map_err(|_| ProtocolError::InvalidKeyLength)?;

    let (enc_key, hmac_key) =
        derive_ecdh_session_keys(server_ephemeral_secret, &client_pk, &envelope.session_id)?;
    unseal_bundle(&enc_key, &hmac_key, envelope)
}

// ============================================================================
// Symmetric Envelope Sealing (Used internally by ECDH and direct tests)
// ============================================================================

pub fn seal_bundle<T: Serialize>(
    enc_key: &[u8; 32],
    hmac_secret: &[u8],
    nonce_bytes: &[u8; 12],
    session_id: &str,
    bundle: &T,
) -> Result<SealedEnvelope, ProtocolError> {
    let plaintext = serde_json::to_vec(bundle)
        .map_err(|e| ProtocolError::SerializationError(e.to_string()))?;

    let cipher = Aes256Gcm::new_from_slice(enc_key).map_err(|_| ProtocolError::InvalidKeyLength)?;
    let nonce = Nonce::from(*nonce_bytes);
    let ciphertext = cipher
        .encrypt(
            &nonce,
            Payload {
                msg: &plaintext,
                aad: session_id.as_bytes(),
            },
        )
        .map_err(|_| ProtocolError::EncryptionFailed)?;

    let nonce_b64 = B64.encode(nonce_bytes);
    let ciphertext_b64 = B64.encode(&ciphertext);
    let signing_input = format!("{}.{}.{}", session_id, nonce_b64, ciphertext_b64);
    let hmac_hex = sign_hmac_hex(hmac_secret, signing_input.as_bytes())?;

    Ok(SealedEnvelope {
        session_id: session_id.to_string(),
        nonce_b64,
        ciphertext_b64,
        hmac_hex,
        client_ephemeral_pk_hex: None,
    })
}

pub fn unseal_bundle<T: for<'de> Deserialize<'de>>(
    enc_key: &[u8; 32],
    hmac_secret: &[u8],
    envelope: &SealedEnvelope,
) -> Result<T, ProtocolError> {
    let signing_input = format!(
        "{}.{}.{}",
        envelope.session_id, envelope.nonce_b64, envelope.ciphertext_b64
    );
    verify_hmac_hex(hmac_secret, signing_input.as_bytes(), &envelope.hmac_hex)?;

    let nonce_vec = B64
        .decode(&envelope.nonce_b64)
        .map_err(|e| ProtocolError::Base64Error(e.to_string()))?;
    let nonce =
        Nonce::try_from(nonce_vec.as_slice()).map_err(|_| ProtocolError::InvalidKeyLength)?;
    let ciphertext = B64
        .decode(&envelope.ciphertext_b64)
        .map_err(|e| ProtocolError::Base64Error(e.to_string()))?;

    let cipher = Aes256Gcm::new_from_slice(enc_key).map_err(|_| ProtocolError::InvalidKeyLength)?;
    let plaintext = cipher
        .decrypt(
            &nonce,
            Payload {
                msg: &ciphertext,
                aad: envelope.session_id.as_bytes(),
            },
        )
        .map_err(|_| ProtocolError::DecryptionFailed)?;

    serde_json::from_slice(&plaintext)
        .map_err(|e| ProtocolError::SerializationError(e.to_string()))
}

// ============================================================================
// Ed25519 (EdDSA) RFC 8037 JWS Attestation & JWKS Public Key Export
// ============================================================================

pub fn ed25519_public_from_seed(seed: &[u8; 32]) -> [u8; 32] {
    let sk = SigningKey::from_bytes(seed);
    sk.verifying_key().to_bytes()
}

pub fn sign_ed25519_jws(
    signing_seed: &[u8; 32],
    kid: &str,
    claims: &serde_json::Value,
) -> Result<String, ProtocolError> {
    let sk = SigningKey::from_bytes(signing_seed);
    let header = serde_json::json!({
        "alg": "EdDSA",
        "typ": "vrd+jwt",
        "kid": kid,
    });
    let header_b64 = B64_URL.encode(
        serde_json::to_vec(&header)
            .map_err(|e| ProtocolError::SerializationError(e.to_string()))?,
    );
    let payload_b64 = B64_URL.encode(
        serde_json::to_vec(claims)
            .map_err(|e| ProtocolError::SerializationError(e.to_string()))?,
    );
    let signing_input = format!("{header_b64}.{payload_b64}");
    let sig: Signature = sk.sign(signing_input.as_bytes());
    let sig_b64 = B64_URL.encode(sig.to_bytes());
    Ok(format!("{signing_input}.{sig_b64}"))
}

pub fn verify_ed25519_jws(
    public_key_bytes: &[u8; 32],
    jws_compact: &str,
) -> Result<serde_json::Value, ProtocolError> {
    let parts: Vec<&str> = jws_compact.split('.').collect();
    if parts.len() != 3 {
        return Err(ProtocolError::SignatureMismatch);
    }
    let vk = VerifyingKey::from_bytes(public_key_bytes)
        .map_err(|_| ProtocolError::InvalidKeyLength)?;
    let sig_bytes = B64_URL
        .decode(parts[2])
        .map_err(|e| ProtocolError::Base64Error(e.to_string()))?;
    let sig = Signature::from_slice(&sig_bytes).map_err(|_| ProtocolError::SignatureMismatch)?;

    let signing_input = format!("{}.{}", parts[0], parts[1]);
    vk.verify(signing_input.as_bytes(), &sig)
        .map_err(|_| ProtocolError::SignatureMismatch)?;

    let payload_bytes = B64_URL
        .decode(parts[1])
        .map_err(|e| ProtocolError::Base64Error(e.to_string()))?;
    serde_json::from_slice(&payload_bytes)
        .map_err(|e| ProtocolError::SerializationError(e.to_string()))
}

pub fn export_ed25519_jwk(public_key_bytes: &[u8; 32], kid: &str) -> serde_json::Value {
    serde_json::json!({
        "kty": "OKP",
        "crv": "Ed25519",
        "alg": "EdDSA",
        "use": "sig",
        "kid": kid,
        "x": B64_URL.encode(public_key_bytes),
    })
}

pub fn sign_offline_license(
    vendor_root_seed: &[u8; 32],
    claims: OfflineLicenseClaims,
) -> Result<SignedOfflineLicense, ProtocolError> {
    let sk = SigningKey::from_bytes(vendor_root_seed);
    let canonical = serde_json::to_vec(&claims)
        .map_err(|e| ProtocolError::SerializationError(e.to_string()))?;
    let sig = sk.sign(&canonical);
    Ok(SignedOfflineLicense {
        claims,
        signature_hex: hex::encode(sig.to_bytes()),
    })
}

pub fn verify_offline_license(
    vendor_public_key: &[u8; 32],
    license: &SignedOfflineLicense,
    now_ms: u64,
) -> Result<bool, ProtocolError> {
    if now_ms > license.claims.expires_at_ms {
        return Ok(false);
    }
    let vk = VerifyingKey::from_bytes(vendor_public_key)
        .map_err(|_| ProtocolError::InvalidKeyLength)?;
    let sig_bytes =
        hex::decode(&license.signature_hex).map_err(|_| ProtocolError::SignatureMismatch)?;
    let sig = Signature::from_slice(&sig_bytes).map_err(|_| ProtocolError::SignatureMismatch)?;
    let canonical = serde_json::to_vec(&license.claims)
        .map_err(|e| ProtocolError::SerializationError(e.to_string()))?;
    vk.verify(&canonical, &sig)
        .map_err(|_| ProtocolError::SignatureMismatch)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_x25519_ecdh_envelope_zero_key_exposure() {
        let server_sk = [11u8; 32];
        let server_pk = x25519_public_from_secret(&server_sk);
        let client_sk = [29u8; 32];
        let nonce = [5u8; 12];

        let settings = ClientSettings::default();
        let sealed =
            seal_bundle_ecdh(&client_sk, &server_pk, &nonce, "vrd_ecdh_01", &settings).unwrap();
        assert!(sealed.client_ephemeral_pk_hex.is_some());

        let unsealed: ClientSettings = unseal_bundle_ecdh(&server_sk, &sealed).unwrap();
        assert_eq!(unsealed.best_frame_ring_size, 5);

        // Wrong server secret must fail authentication tag
        let wrong_server_sk = [99u8; 32];
        assert!(unseal_bundle_ecdh::<ClientSettings>(&wrong_server_sk, &sealed).is_err());
    }

    #[test]
    fn roundtrip_ed25519_jws_and_offline_license() {
        let seed = [42u8; 32];
        let pubkey = ed25519_public_from_seed(&seed);
        let claims = serde_json::json!({
            "sub": "cust_bank_01",
            "txn": "TXN_500M",
            "fido_tt50": true
        });
        let jws = sign_ed25519_jws(&seed, "veroid-key-2026-01", &claims).unwrap();
        let verified = verify_ed25519_jws(&pubkey, &jws).unwrap();
        assert_eq!(verified["txn"], "TXN_500M");

        let lic = sign_offline_license(
            &seed,
            OfflineLicenseClaims {
                license_id: "lic_bank_01".into(),
                tenant_id: "tcb_onprem".into(),
                max_tps: 200,
                issued_at_ms: 1_000,
                expires_at_ms: 90_000,
                allowed_features: vec!["face_otp".into(), "onboarding".into()],
                model_vault_salt_hex: "aa55".into(),
            },
        )
        .unwrap();
        assert!(verify_offline_license(&pubkey, &lic, 50_000).unwrap());
        assert!(!verify_offline_license(&pubkey, &lic, 120_000).unwrap());
    }
}
