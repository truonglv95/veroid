pub mod auth_ratelimit;
pub mod license;
pub mod object_vault;
pub mod storage;

use std::{
    net::SocketAddr,
    path::PathBuf,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path as AxumPath, Query, State},
    http::{HeaderMap, StatusCode},
    routing::{get, post},
};
use rand::Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::Mutex;
use tower_http::cors::CorsLayer;
use tracing::{info, warn};
use veroid_protocol::{
    ChromaticReflectionSample, ClientSettings, DocumentSubmissionBundle, FlashChallenge, FlowType,
    HeadPoseEstimate, LivenessSubmissionBundle, NfcChipSubmissionBundle, PadRoutingMode,
    SealedEnvelope, ed25519_public_from_seed, export_ed25519_jwk, is_non_billable_client_error,
    sign_ed25519_jws, unseal_bundle_ecdh, x25519_public_from_secret,
};

use crate::{
    auth_ratelimit::{TenantRateLimiter, verify_tenant_hmac_request},
    license::{LicenseManager, LicenseStatusReport},
    object_vault::{AuditEvidencePayload, EncryptedObjectVault},
    storage::{
        BillingLedgerEntry, DurableGatewayStore, ManualReviewItem, QrHandoffRecord, SessionRecord,
        TenantConfigRecord,
    },
};

pub const JWS_KEY_ID: &str = "veroid-ed25519-2026-01";

#[derive(Clone)]
pub struct AppState {
    pub store: Arc<DurableGatewayStore>,
    pub rate_limiter: Arc<Mutex<TenantRateLimiter>>,
    pub object_vault: EncryptedObjectVault,
    pub challenge_hmac_key: Vec<u8>,
    pub jws_signing_seed: [u8; 32],
    pub jws_public_key: [u8; 32],
    pub license_mgr: LicenseManager,
    pub ai_engine_url: String,
    pub http_client: reqwest::Client,
}

#[derive(Debug, Deserialize)]
pub struct CreateSessionRequest {
    pub tenant_id: Option<String>,
    pub flow_type: FlowType,
    pub pad_routing_mode: Option<PadRoutingMode>,
    pub transaction_id: Option<String>,
    pub customer_id: Option<String>,
    pub flash_color_steps: Option<usize>,
    pub enable_audit_video: Option<bool>,
}

#[derive(Debug, Serialize)]
pub struct CreateSessionResponse {
    pub session_id: String,
    pub tenant_id: String,
    pub flow_type: FlowType,
    pub pad_routing_mode: PadRoutingMode,
    pub server_ephemeral_pk_hex: String,
    pub client_settings: ClientSettings,
    pub flash_challenge: FlashChallenge,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum VerifyFaceInput {
    Sealed(SealedEnvelope),
    Plain(LivenessSubmissionBundle),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum VerifyDocumentInput {
    Sealed(SealedEnvelope),
    Plain(DocumentSubmissionBundle),
}

#[derive(Debug, Deserialize)]
pub struct ClientErrorTelemetryRequest {
    pub session_id: String,
    pub tenant_id: Option<String>,
    pub error_code: String,
}

#[derive(Debug, Deserialize)]
pub struct CreateTenantRequest {
    pub tenant_id: String,
    pub display_name: String,
    pub rate_limit_rps: Option<u32>,
    pub require_hmac_auth: Option<bool>,
    pub default_pad_mode: Option<PadRoutingMode>,
}

#[derive(Debug, Deserialize)]
pub struct ReviewDecisionRequest {
    pub decision: String, // "approved" | "rejected"
    pub reviewer_note: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ReviewListQuery {
    pub status: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct WatchlistEnrollRequest {
    pub tenant_id: Option<String>,
    pub suspect_id: String,
    pub label: Option<String>,
    pub image_b64: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct AiEngineBiometricRequest {
    pub session_id: String,
    pub tenant_id: String,
    pub flow_type: FlowType,
    pub pad_routing_mode: PadRoutingMode,
    pub customer_id: Option<String>,
    pub primary_frame_b64: String,
    pub landmarks_5pt: Option<[[f32; 2]; 5]>,
    pub head_pose: Option<HeadPoseEstimate>,
    pub flash_colors_expected: Vec<[u8; 3]>,
    pub chromatic_samples: Vec<ChromaticReflectionSample>,
    pub laplacian_blur_score: f32,
    pub specular_glare_ratio: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiEngineBiometricResponse {
    pub pad_passed: bool,
    pub pad_score: f32,
    pub pad_provider_used: String,
    pub shadow_inhouse_score: Option<f32>,
    #[serde(default)]
    pub lambertian_3d_score: Option<f32>,
    pub face_match_passed: bool,
    pub face_match_score: f32,
    pub fido_far_001_compliant: bool,
    pub duplicate_customer_hits: Vec<String>,
    #[serde(default)]
    pub inference_backend: Option<String>,
    #[serde(default)]
    pub id_portrait_match_score: Option<f32>,
    #[serde(default)]
    pub detected_faces_count: Option<usize>,
    pub reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct FaceAuthVerifyResponse {
    pub session_id: String,
    pub verified: bool,
    pub injection_guard_passed: bool,
    pub needs_manual_review: bool,
    pub manual_review_id: Option<String>,
    pub biometric_result: AiEngineBiometricResponse,
    pub attestation_token: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct AiEngineDocumentRequest {
    pub session_id: String,
    pub document_type: veroid_protocol::DocumentType,
    pub card_side: veroid_protocol::CardSide,
    pub image_b64: String,
    pub warped_card_b64: Option<String>,
    pub qr_raw_payload: Option<String>,
    pub mrz_raw_text: Option<String>,
    pub ocr_hint_fields: Option<serde_json::Value>,
    pub laplacian_blur_score: f32,
    pub specular_glare_ratio: f32,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct AiEngineDocumentResponse {
    pub accepted: bool,
    pub tamper_passed: bool,
    pub tamper_score: f32,
    pub tamper_flags: Vec<String>,
    pub extracted_fields: serde_json::Value,
    pub qr_ocr_cross_checked: bool,
    #[serde(default)]
    pub mrz_cross_checked: bool,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn random_bytes_32() -> [u8; 32] {
    let mut buf = [0u8; 32];
    rand::rng().fill_bytes(&mut buf);
    buf
}

fn random_hex(bytes_len: usize) -> String {
    let mut buf = vec![0u8; bytes_len];
    rand::rng().fill_bytes(&mut buf);
    hex::encode(&buf)
}

fn generate_flash_challenge(steps: usize, signing_key: &[u8]) -> FlashChallenge {
    const PALETTE: [[u8; 3]; 6] = [
        [255, 36, 66],
        [20, 235, 115],
        [35, 110, 255],
        [255, 210, 25],
        [235, 45, 245],
        [25, 235, 245],
    ];
    let clamped_steps = steps.clamp(4, 16);
    let mut rng = rand::rng();
    let mut colors = Vec::with_capacity(clamped_steps);
    let mut prev_idx = usize::MAX;
    for _ in 0..clamped_steps {
        let mut idx = (rng.next_u32() as usize) % PALETTE.len();
        if idx == prev_idx {
            idx = (idx + 1) % PALETTE.len();
        }
        prev_idx = idx;
        colors.push(PALETTE[idx]);
    }

    let nonce_hex = random_hex(12);
    let issued = now_ms();
    let mut challenge = FlashChallenge {
        nonce_id: format!("fl_{nonce_hex}"),
        colors,
        step_duration_ms: 110,
        issued_at_ms: issued,
        expires_at_ms: issued + 180_000,
        signature_hex: String::new(),
    };
    challenge
        .sign(signing_key)
        .expect("HMAC signing key must be valid");
    challenge
}

async fn healthz(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "service": "veroid-api-gateway",
        "status": "ok",
        "version": "1.0.0",
        "persistence": state.store.persistence_label(),
        "object_vault": state.object_vault.backend_label(),
        "total_sessions": state.store.active_session_count().await,
        "license_valid": state.license_mgr.is_valid(now_ms()),
        "jws_alg": "EdDSA",
        "jws_kid": JWS_KEY_ID,
        "ai_engine_url": state.ai_engine_url,
    }))
}

async fn jwks_endpoint(State(state): State<AppState>) -> Json<serde_json::Value> {
    let jwk = export_ed25519_jwk(&state.jws_public_key, JWS_KEY_ID);
    Json(serde_json::json!({ "keys": [jwk] }))
}

async fn license_status(State(state): State<AppState>) -> Json<LicenseStatusReport> {
    Json(state.license_mgr.status_report(now_ms()))
}

async fn billing_summary(State(state): State<AppState>) -> Json<serde_json::Value> {
    let (total_events, tenants) = state.store.get_billing_summary().await;
    Json(serde_json::json!({
        "total_ledger_events": total_events,
        "tenants": tenants,
    }))
}

async fn list_tenants(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({ "tenants": state.store.list_tenants().await }))
}

async fn create_tenant(
    State(state): State<AppState>,
    Json(req): Json<CreateTenantRequest>,
) -> Result<(StatusCode, Json<serde_json::Value>), (StatusCode, Json<serde_json::Value>)> {
    let access_key = format!("vrd_ak_{}", random_hex(10));
    let secret_key = format!("vrd_sk_{}", random_hex(20));
    let rec = TenantConfigRecord {
        tenant_id: req.tenant_id.clone(),
        display_name: req.display_name,
        access_key: access_key.clone(),
        secret_key: secret_key.clone(),
        rate_limit_rps: req.rate_limit_rps.unwrap_or(100),
        require_hmac_auth: req.require_hmac_auth.unwrap_or(true),
        default_pad_mode: req.default_pad_mode.unwrap_or(PadRoutingMode::ShadowEval),
        created_at_ms: now_ms(),
    };
    state.store.upsert_tenant(&rec).await.map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": "db_upsert_failed", "detail": e })),
        )
    })?;

    // Return `secret_key` ONCE upon creation (just like AWS IAM / Stripe API keys)
    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({
            "tenant_id": rec.tenant_id,
            "access_key": access_key,
            "secret_key_once": secret_key,
            "rate_limit_rps": rec.rate_limit_rps,
            "require_hmac_auth": rec.require_hmac_auth,
            "default_pad_mode": rec.default_pad_mode,
        })),
    ))
}

async fn list_manual_reviews(
    State(state): State<AppState>,
    Query(query): Query<ReviewListQuery>,
) -> Json<serde_json::Value> {
    let items = state.store.list_manual_reviews(query.status.as_deref()).await;
    Json(serde_json::json!({
        "count": items.len(),
        "items": items,
    }))
}

async fn get_review_evidence(
    State(state): State<AppState>,
    AxumPath(review_id): AxumPath<String>,
) -> Result<Json<AuditEvidencePayload>, (StatusCode, Json<serde_json::Value>)> {
    let item = state.store.get_manual_review(&review_id).await.ok_or_else(|| {
        (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": "review_not_found" })),
        )
    })?;
    let key = item.audit_object_key.ok_or_else(|| {
        (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": "no_audit_evidence_attached" })),
        )
    })?;
    let decrypted = state.object_vault.get_evidence(&key).await.map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": "vault_decrypt_failed", "detail": e })),
        )
    })?;
    Ok(Json(decrypted))
}

async fn decide_manual_review(
    State(state): State<AppState>,
    AxumPath(review_id): AxumPath<String>,
    Json(req): Json<ReviewDecisionRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let decision = req.decision.to_lowercase();
    if decision != "approved" && decision != "rejected" {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "decision_must_be_approved_or_rejected" })),
        ));
    }
    let updated = state
        .store
        .decide_manual_review(&review_id, &decision, req.reviewer_note.as_deref(), now_ms())
        .await
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({ "error": "review_not_found" })),
            )
        })?;

    let manual_attestation_token = if decision == "approved" {
        let now_sec = now_ms() / 1000;
        let claims = serde_json::json!({
            "iss": "veroid-api-gateway",
            "sid": updated.session_id,
            "tid": updated.tenant_id,
            "sub": updated.customer_id,
            "manual_review_approved": true,
            "review_id": updated.review_id,
            "iat": now_sec,
            "exp": now_sec + 600,
        });
        sign_ed25519_jws(&state.jws_signing_seed, JWS_KEY_ID, &claims).ok()
    } else {
        None
    };

    Ok(Json(serde_json::json!({
        "review": updated,
        "attestation_token": manual_attestation_token,
    })))
}

async fn enroll_watchlist(
    State(state): State<AppState>,
    Json(req): Json<WatchlistEnrollRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let endpoint = format!("{}/internal/v1/watchlist/enroll", state.ai_engine_url);
    let resp = state
        .http_client
        .post(&endpoint)
        .json(&serde_json::json!({
            "tenant_id": req.tenant_id.unwrap_or_else(|| "finco_vn_demo".into()),
            "suspect_id": req.suspect_id,
            "label": req.label.unwrap_or_else(|| "fraud_suspect".into()),
            "image_b64": req.image_b64,
        }))
        .send()
        .await
        .map_err(|e| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": "ai_engine_unreachable", "detail": e.to_string() })),
            )
        })?;
    let val: serde_json::Value = resp.json().await.unwrap_or_else(|_| serde_json::json!({}));
    Ok(Json(val))
}

async fn models_status(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let endpoint = format!("{}/internal/v1/models/status", state.ai_engine_url);
    let resp = state
        .http_client
        .get(&endpoint)
        .send()
        .await
        .map_err(|e| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": "ai_engine_unreachable", "detail": e.to_string() })),
            )
        })?;
    let val: serde_json::Value = resp.json().await.unwrap_or_else(|_| serde_json::json!({}));
    Ok(Json(val))
}

async fn pad_shadow_stats(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let endpoint = format!("{}/internal/v1/pad/shadow-stats", state.ai_engine_url);
    let resp = state
        .http_client
        .get(&endpoint)
        .send()
        .await
        .map_err(|e| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": "ai_engine_unreachable", "detail": e.to_string() })),
            )
        })?;
    let val: serde_json::Value = resp.json().await.unwrap_or_else(|_| serde_json::json!({}));
    Ok(Json(val))
}

async fn record_client_error_telemetry(
    State(state): State<AppState>,
    Json(req): Json<ClientErrorTelemetryRequest>,
) -> Json<serde_json::Value> {
    let exempt = is_non_billable_client_error(&req.error_code);
    let tenant_id = req.tenant_id.unwrap_or_else(|| "finco_vn_demo".into());
    state.store.record_billing(&BillingLedgerEntry {
        session_id: req.session_id,
        tenant_id,
        service_unit: req.error_code.clone(),
        billable: !exempt,
        status: "client_error".into(),
        timestamp_ms: now_ms(),
    }).await;
    Json(serde_json::json!({
        "recorded": true,
        "billable": !exempt,
        "error_code": req.error_code,
    }))
}

async fn create_session(
    State(state): State<AppState>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Result<(StatusCode, Json<CreateSessionResponse>), (StatusCode, Json<serde_json::Value>)> {
    let now = now_ms();
    if !state.license_mgr.is_valid(now) {
        return Err((
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({ "error": "onprem_license_expired_or_invalid" })),
        ));
    }

    let req: CreateSessionRequest = serde_json::from_slice(&raw_body).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "invalid_json", "detail": e.to_string() })),
        )
    })?;

    // Resolve Tenant via `X-VeroID-Access-Key` header OR `req.tenant_id` (fallback to `finco_vn_demo`)
    let ak_header = headers
        .get("x-veroid-access-key")
        .and_then(|v| v.to_str().ok());
    let sig_header = headers
        .get("x-veroid-signature")
        .and_then(|v| v.to_str().ok());
    let ts_header = headers
        .get("x-veroid-timestamp")
        .and_then(|v| v.to_str().ok());

    let tenant = if let Some(ak) = ak_header {
        state.store.get_tenant_by_access_key(ak).await.ok_or_else(|| {
            (
                StatusCode::UNAUTHORIZED,
                Json(serde_json::json!({ "error": "invalid_access_key" })),
            )
        })?
    } else if let Some(ref tid) = req.tenant_id {
        state.store.get_tenant_by_id(tid).await.unwrap_or(TenantConfigRecord {
            tenant_id: tid.clone(),
            display_name: tid.clone(),
            access_key: "ephemeral".into(),
            secret_key: String::new(),
            rate_limit_rps: 100,
            require_hmac_auth: false,
            default_pad_mode: PadRoutingMode::ShadowEval,
            created_at_ms: now,
        })
    } else {
        state
            .store
            .get_tenant_by_id("finco_vn_demo")
            .await
            .expect("default tenant seeded")
    };

    // Enforce Server-to-Server HMAC-SHA256 authentication when required by tenant policy or when signature header is supplied
    if tenant.require_hmac_auth || sig_header.is_some() {
        let sig = sig_header.ok_or_else(|| {
            (
                StatusCode::UNAUTHORIZED,
                Json(serde_json::json!({ "error": "missing_x_veroid_signature_header" })),
            )
        })?;
        let ts = ts_header.ok_or_else(|| {
            (
                StatusCode::UNAUTHORIZED,
                Json(serde_json::json!({ "error": "missing_x_veroid_timestamp_header" })),
            )
        })?;
        verify_tenant_hmac_request(&tenant.secret_key, ts, sig, &raw_body, now).map_err(
            |reason| {
                (
                    StatusCode::UNAUTHORIZED,
                    Json(serde_json::json!({ "error": reason })),
                )
            },
        )?;
    }

    // Enforce Per-Tenant Token-Bucket Rate Limit
    {
        let mut limiter = state.rate_limiter.lock().await;
        if !limiter.check_and_consume(&tenant.tenant_id, tenant.rate_limit_rps, now) {
            return Err((
                StatusCode::TOO_MANY_REQUESTS,
                Json(serde_json::json!({
                    "error": "rate_limit_exceeded",
                    "tenant_id": tenant.tenant_id,
                    "limit_rps": tenant.rate_limit_rps,
                })),
            ));
        }
    }

    let session_id = format!("vrd_{}", random_hex(16));
    let server_ephemeral_sk = random_bytes_32();
    let server_ephemeral_pk = x25519_public_from_secret(&server_ephemeral_sk);
    let server_ephemeral_pk_hex = hex::encode(server_ephemeral_pk);

    let pad_routing_mode = req.pad_routing_mode.unwrap_or(match req.flow_type {
        FlowType::FaceOtp => PadRoutingMode::ShadowEval,
        _ => tenant.default_pad_mode,
    });

    let mut client_settings = ClientSettings::default();
    if let Some(audit) = req.enable_audit_video {
        client_settings.enable_audit_video = audit;
    }

    let steps = req.flash_color_steps.unwrap_or(6);
    let flash_challenge = generate_flash_challenge(steps, &state.challenge_hmac_key);

    let record = SessionRecord {
        session_id: session_id.clone(),
        tenant_id: tenant.tenant_id.clone(),
        flow_type: req.flow_type,
        pad_routing_mode,
        transaction_id: req.transaction_id,
        customer_id: req.customer_id,
        server_ephemeral_sk,
        server_ephemeral_pk_hex: server_ephemeral_pk_hex.clone(),
        client_settings: client_settings.clone(),
        flash_challenge: flash_challenge.clone(),
        liveness_consumed: false,
        document_verified: false,
        extracted_id_number: None,
    };

    state.store.insert_session(&record, now).await.map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": "session_persist_failed", "detail": e })),
        )
    })?;

    info!(session_id = %session_id, tenant = %tenant.tenant_id, ?pad_routing_mode, "Created durable VeroID session");

    Ok((
        StatusCode::CREATED,
        Json(CreateSessionResponse {
            session_id,
            tenant_id: tenant.tenant_id,
            flow_type: req.flow_type,
            pad_routing_mode,
            server_ephemeral_pk_hex,
            client_settings,
            flash_challenge,
        }),
    ))
}

async fn verify_face_auth(
    State(state): State<AppState>,
    Json(input): Json<VerifyFaceInput>,
) -> Result<Json<FaceAuthVerifyResponse>, (StatusCode, Json<serde_json::Value>)> {
    let session_id = match &input {
        VerifyFaceInput::Sealed(env) => env.session_id.clone(),
        VerifyFaceInput::Plain(b) => b.session_id.clone(),
    };

    let session = match state.store.consume_session_liveness_once(&session_id).await {
        Ok(rec) => rec,
        Err("not_found") => {
            return Err((
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({ "error": "session_not_found" })),
            ));
        }
        Err("replay_detected") => {
            return Err((
                StatusCode::CONFLICT,
                Json(serde_json::json!({ "error": "replay_detected_session_already_consumed" })),
            ));
        }
        Err(e) => {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": e })),
            ));
        }
    };

    let bundle: LivenessSubmissionBundle = match input {
        VerifyFaceInput::Sealed(env) => {
            unseal_bundle_ecdh(&session.server_ephemeral_sk, &env).map_err(|e| {
                warn!(session_id = %session_id, error = %e, "Failed to unseal X25519 ECDH envelope");
                (
                    StatusCode::UNAUTHORIZED,
                    Json(serde_json::json!({ "error": "ecdh_envelope_integrity_failed", "detail": e.to_string() })),
                )
            })?
        }
        VerifyFaceInput::Plain(b) => b,
    };

    let frozen_synthetic_stream = bundle.camera_telemetry.temporal_sensor_noise_stddev < 0.08;
    if bundle.camera_telemetry.suspected_virtual_camera
        || !bundle.camera_telemetry.get_user_media_native_intact
        || frozen_synthetic_stream
    {
        let reason = if frozen_synthetic_stream {
            "frozen_frame_or_zero_sensor_noise_injected"
        } else {
            "stream_injection_or_virtual_camera_detected"
        };
        return Ok(Json(FaceAuthVerifyResponse {
            session_id,
            verified: false,
            injection_guard_passed: false,
            needs_manual_review: false,
            manual_review_id: None,
            biometric_result: AiEngineBiometricResponse {
                pad_passed: false,
                pad_score: 0.0,
                pad_provider_used: "gateway_anti_injection_shield_v2".into(),
                shadow_inhouse_score: None,
                lambertian_3d_score: None,
                face_match_passed: false,
                face_match_score: 0.0,
                fido_far_001_compliant: false,
                duplicate_customer_hits: vec![],
                inference_backend: Some("gateway_anti_injection".into()),
                id_portrait_match_score: None,
                detected_faces_count: None,
                reason: Some(reason.into()),
            },
            attestation_token: None,
        }));
    }

    if !session
        .flash_challenge
        .verify(&state.challenge_hmac_key, now_ms())
        .unwrap_or(false)
    {
        return Err((
            StatusCode::GONE,
            Json(serde_json::json!({ "error": "flash_challenge_expired" })),
        ));
    }

    let customer_id = bundle.customer_id.or(session.customer_id.clone());
    let primary_frame_copy = bundle.primary_frame_b64.clone();
    let audit_video_copy = bundle.audit_video_webm_b64.clone();

    let ai_req = AiEngineBiometricRequest {
        session_id: session.session_id.clone(),
        tenant_id: session.tenant_id.clone(),
        flow_type: session.flow_type,
        pad_routing_mode: session.pad_routing_mode,
        customer_id: customer_id.clone(),
        primary_frame_b64: bundle.primary_frame_b64,
        landmarks_5pt: bundle.landmarks_5pt,
        head_pose: bundle.head_pose,
        flash_colors_expected: session.flash_challenge.colors.clone(),
        chromatic_samples: bundle.chromatic_samples,
        laplacian_blur_score: bundle.quality_report.laplacian_blur_score,
        specular_glare_ratio: bundle.quality_report.specular_glare_ratio,
    };

    let endpoint = format!("{}/internal/v1/biometrics/evaluate", state.ai_engine_url);
    let resp = state
        .http_client
        .post(&endpoint)
        .json(&ai_req)
        .send()
        .await
        .map_err(|e| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": "ai_engine_unreachable", "detail": e.to_string() })),
            )
        })?;

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err((
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({ "error": "ai_engine_error", "status": status.as_u16(), "detail": text })),
        ));
    }

    let ai_resp: AiEngineBiometricResponse = resp.json().await.map_err(|e| {
        (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({ "error": "ai_engine_decode_error", "detail": e.to_string() })),
        )
    })?;

    let verified = ai_resp.pad_passed && ai_resp.face_match_passed;
    let has_duplicates = !ai_resp.duplicate_customer_hits.is_empty();
    let grey_zone = (0.36..0.50).contains(&ai_resp.face_match_score)
        || (0.50..0.72).contains(&ai_resp.pad_score);
    let needs_manual_review = has_duplicates || grey_zone || !verified;

    let unit = match session.flow_type {
        FlowType::FaceOtp => "face_otp",
        _ if session.pad_routing_mode == PadRoutingMode::InHouseOnly => "liveness_inhouse",
        _ => "liveness_oem",
    };
    state.store.record_billing(&BillingLedgerEntry {
        session_id: session.session_id.clone(),
        tenant_id: session.tenant_id.clone(),
        service_unit: unit.into(),
        billable: true,
        status: if verified { "verified" } else { "rejected" }.into(),
        timestamp_ms: now_ms(),
    }).await;

    // Store encrypted biometric audit evidence & enqueue Manual Review when flagged
    let mut manual_review_id: Option<String> = None;
    if needs_manual_review {
        let audit_key = state
            .object_vault
            .put_evidence(&AuditEvidencePayload {
                session_id: session.session_id.clone(),
                tenant_id: session.tenant_id.clone(),
                customer_id: customer_id.clone(),
                primary_frame_b64: primary_frame_copy,
                audit_video_webm_b64: audit_video_copy,
                stored_at_ms: now_ms(),
            })
            .await
            .ok();

        let rev_id = format!("rev_{}", random_hex(10));
        state.store.enqueue_manual_review(&ManualReviewItem {
            review_id: rev_id.clone(),
            session_id: session.session_id.clone(),
            tenant_id: session.tenant_id.clone(),
            customer_id: customer_id.clone(),
            reason: if has_duplicates {
                "duplicate_or_watchlist_hit".into()
            } else if !verified {
                ai_resp
                    .reason
                    .clone()
                    .unwrap_or_else(|| "verification_rejected".into())
            } else {
                "borderline_biometric_confidence".into()
            },
            status: "pending".into(),
            reviewer_note: None,
            pad_score: ai_resp.pad_score,
            face_match_score: ai_resp.face_match_score,
            duplicate_hits: ai_resp.duplicate_customer_hits.clone(),
            audit_object_key: audit_key,
            created_at_ms: now_ms(),
            decided_at_ms: None,
        }).await;
        manual_review_id = Some(rev_id);
    }

    let attestation_token = if verified {
        let now_sec = now_ms() / 1000;
        let claims = serde_json::json!({
            "iss": "veroid-api-gateway",
            "sid": session.session_id,
            "tid": session.tenant_id,
            "txn": bundle.transaction_id.or(session.transaction_id),
            "sub": customer_id,
            "doc_verified": session.document_verified,
            "id_num": session.extracted_id_number,
            "pad_provider": ai_resp.pad_provider_used,
            "pad_score": ai_resp.pad_score,
            "face_score": ai_resp.face_match_score,
            "fido_tt50_compliant": ai_resp.fido_far_001_compliant,
            "iat": now_sec,
            "exp": now_sec + 300,
        });
        sign_ed25519_jws(&state.jws_signing_seed, JWS_KEY_ID, &claims).ok()
    } else {
        None
    };

    Ok(Json(FaceAuthVerifyResponse {
        session_id: session.session_id,
        verified,
        injection_guard_passed: true,
        needs_manual_review,
        manual_review_id,
        biometric_result: ai_resp,
        attestation_token,
    }))
}

async fn verify_document(
    State(state): State<AppState>,
    Json(input): Json<VerifyDocumentInput>,
) -> Result<Json<AiEngineDocumentResponse>, (StatusCode, Json<serde_json::Value>)> {
    let session_id = match &input {
        VerifyDocumentInput::Sealed(env) => env.session_id.clone(),
        VerifyDocumentInput::Plain(b) => b.session_id.clone(),
    };

    let session = state.store.get_session(&session_id).await.ok_or_else(|| {
        (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": "session_not_found" })),
        )
    })?;

    let bundle: DocumentSubmissionBundle = match input {
        VerifyDocumentInput::Sealed(env) => {
            unseal_bundle_ecdh(&session.server_ephemeral_sk, &env).map_err(|e| {
                (
                    StatusCode::UNAUTHORIZED,
                    Json(serde_json::json!({ "error": "ecdh_envelope_integrity_failed", "detail": e.to_string() })),
                )
            })?
        }
        VerifyDocumentInput::Plain(b) => b,
    };

    let ai_req = AiEngineDocumentRequest {
        session_id: bundle.session_id.clone(),
        document_type: bundle.document_type,
        card_side: bundle.card_side,
        image_b64: bundle.image_b64,
        warped_card_b64: bundle.warped_card_b64,
        qr_raw_payload: bundle.qr_raw_payload,
        mrz_raw_text: bundle.mrz_raw_text,
        ocr_hint_fields: bundle.ocr_hint_fields,
        laplacian_blur_score: bundle.quality_report.laplacian_blur_score,
        specular_glare_ratio: bundle.quality_report.specular_glare_ratio,
    };

    let endpoint = format!("{}/internal/v1/document/analyze", state.ai_engine_url);
    let resp = state
        .http_client
        .post(&endpoint)
        .json(&ai_req)
        .send()
        .await
        .map_err(|e| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": "ai_engine_unreachable", "detail": e.to_string() })),
            )
        })?;

    if !resp.status().is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err((
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({ "error": "ai_engine_document_failed", "detail": text })),
        ));
    }

    let doc_result: AiEngineDocumentResponse = resp.json().await.map_err(|e| {
        (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({ "error": "ai_engine_decode_failed", "detail": e.to_string() })),
        )
    })?;

    if doc_result.accepted {
        let id_num = doc_result
            .extracted_fields
            .get("id_number")
            .and_then(|v| v.as_str());
        state
            .store
            .mark_session_document_verified(&session_id, id_num)
            .await;
    }

    state.store.record_billing(&BillingLedgerEntry {
        session_id,
        tenant_id: session.tenant_id,
        service_unit: "onboarding_ocr".into(),
        billable: true,
        status: if doc_result.accepted {
            "accepted"
        } else {
            "rejected"
        }
        .into(),
        timestamp_ms: now_ms(),
    }).await;

    Ok(Json(doc_result))
}

#[derive(Debug, Deserialize)]
struct CreateHandoffRequest {
    session_id: String,
    gateway_public_url: Option<String>,
}

async fn create_qr_handoff(
    State(state): State<AppState>,
    Json(req): Json<CreateHandoffRequest>,
) -> Result<(StatusCode, Json<serde_json::Value>), (StatusCode, Json<serde_json::Value>)> {
    let session = state.store.get_session(&req.session_id).await.ok_or_else(|| {
        (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": "session_not_found" })),
        )
    })?;

    let token = format!("qh_{}", random_hex(12));
    let now = now_ms();
    let expires_at_ms = now + 300_000;
    let rec = QrHandoffRecord {
        handoff_token: token.clone(),
        session_id: session.session_id.clone(),
        tenant_id: session.tenant_id.clone(),
        status: "waiting_mobile".into(),
        nfc_result_json: None,
        attestation_jws: None,
        created_at_ms: now,
        expires_at_ms,
    };
    state.store.insert_handoff(&rec).await.map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": "handoff_persist_failed", "detail": e })),
        )
    })?;

    let gw = req
        .gateway_public_url
        .unwrap_or_else(|| "http://127.0.0.1:8080".into());
    let qr_uri = format!(
        "veroid://handoff?sid={}&token={}&gateway={}",
        session.session_id, token, gw
    );

    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({
            "handoff_token": token,
            "session_id": session.session_id,
            "status": rec.status,
            "qr_uri": qr_uri,
            "expires_at_ms": expires_at_ms,
        })),
    ))
}

async fn get_qr_handoff_status(
    State(state): State<AppState>,
    AxumPath(token): AxumPath<String>,
) -> Result<Json<QrHandoffRecord>, (StatusCode, Json<serde_json::Value>)> {
    let mut rec = state.store.get_handoff(&token).await.ok_or_else(|| {
        (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": "handoff_not_found" })),
        )
    })?;
    if rec.status == "waiting_mobile" && now_ms() > rec.expires_at_ms {
        rec.status = "expired".into();
    }
    Ok(Json(rec))
}

async fn scan_qr_handoff(
    State(state): State<AppState>,
    AxumPath(token): AxumPath<String>,
) -> Json<serde_json::Value> {
    let updated = state.store.mark_handoff_scanned(&token).await;
    Json(serde_json::json!({ "handoff_token": token, "marked_scanned": updated }))
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum VerifyNfcInput {
    Sealed(SealedEnvelope),
    Plain(NfcChipSubmissionBundle),
}

async fn verify_nfc_chip(
    State(state): State<AppState>,
    Json(input): Json<VerifyNfcInput>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let session_id = match &input {
        VerifyNfcInput::Sealed(env) => env.session_id.clone(),
        VerifyNfcInput::Plain(b) => b.session_id.clone(),
    };
    let session = state.store.get_session(&session_id).await.ok_or_else(|| {
        (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": "session_not_found" })),
        )
    })?;

    let bundle: NfcChipSubmissionBundle = match input {
        VerifyNfcInput::Sealed(env) => {
            unseal_bundle_ecdh(&session.server_ephemeral_sk, &env).map_err(|e| {
                (
                    StatusCode::UNAUTHORIZED,
                    Json(serde_json::json!({ "error": "ecdh_envelope_integrity_failed", "detail": e.to_string() })),
                )
            })?
        }
        VerifyNfcInput::Plain(b) => b,
    };

    let endpoint = format!("{}/internal/v1/nfc/verify", state.ai_engine_url);
    let resp = state
        .http_client
        .post(&endpoint)
        .json(&bundle)
        .send()
        .await
        .map_err(|e| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": "ai_engine_unreachable", "detail": e.to_string() })),
            )
        })?;

    if !resp.status().is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err((
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({ "error": "ai_engine_nfc_failed", "detail": text })),
        ));
    }

    let nfc_result: serde_json::Value = resp.json().await.map_err(|e| {
        (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({ "error": "ai_engine_decode_failed", "detail": e.to_string() })),
        )
    })?;

    let accepted = nfc_result
        .get("accepted")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let attestation_jws = if accepted {
        let now_sec = now_ms() / 1000;
        let claims = serde_json::json!({
            "iss": "veroid-api-gateway",
            "sid": session.session_id,
            "tid": session.tenant_id,
            "nfc_verified": true,
            "c06": nfc_result.get("rar_c06"),
            "iat": now_sec,
            "exp": now_sec + 300,
        });
        sign_ed25519_jws(&state.jws_signing_seed, JWS_KEY_ID, &claims).ok()
    } else {
        None
    };

    if let Some(ref token) = bundle.handoff_token {
        state
            .store
            .complete_handoff_nfc(token, accepted, &nfc_result, attestation_jws.as_deref())
            .await;
    }

    state
        .store
        .record_billing(&BillingLedgerEntry {
            session_id: session.session_id.clone(),
            tenant_id: session.tenant_id.clone(),
            service_unit: "nfc_c06_verify".into(),
            billable: true,
            status: if accepted { "accepted" } else { "rejected" }.into(),
            timestamp_ms: now_ms(),
        })
        .await;

    Ok(Json(serde_json::json!({
        "session_id": session.session_id,
        "accepted": accepted,
        "attestation_jws": attestation_jws,
        "nfc_result": nfc_result,
    })))
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/.well-known/jwks.json", get(jwks_endpoint))
        .route("/v1/sessions", post(create_session))
        .route("/v1/face-auth/verify", post(verify_face_auth))
        .route("/v1/ekyc/document", post(verify_document))
        .route("/v1/kyc/nfc/verify", post(verify_nfc_chip))
        .route("/v1/handoff/create", post(create_qr_handoff))
        .route("/v1/handoff/{token}/status", get(get_qr_handoff_status))
        .route("/v1/handoff/{token}/scan", post(scan_qr_handoff))
        .route("/v1/telemetry/client-error", post(record_client_error_telemetry))
        .route("/v1/admin/license/status", get(license_status))
        .route("/v1/admin/billing/summary", get(billing_summary))
        .route("/v1/admin/tenants", get(list_tenants).post(create_tenant))
        .route("/v1/admin/reviews", get(list_manual_reviews))
        .route("/v1/admin/reviews/{review_id}/evidence", get(get_review_evidence))
        .route("/v1/admin/reviews/{review_id}/decide", post(decide_manual_review))
        .route("/v1/admin/watchlist/enroll", post(enroll_watchlist))
        .route("/v1/admin/pad/shadow-stats", get(pad_shadow_stats))
        .route("/v1/admin/models/status", get(models_status))
        .layer(DefaultBodyLimit::max(24 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            std::env::var("RUST_LOG")
                .unwrap_or_else(|_| "veroid_api_gateway=info,axum=info".into()),
        )
        .init();

    let ai_engine_url =
        std::env::var("VEROID_AI_ENGINE_URL").unwrap_or_else(|_| "http://127.0.0.1:8090".into());
    let master_secret = std::env::var("VEROID_MASTER_KEY")
        .unwrap_or_else(|_| "veroid-onprem-bank-master-key-change-in-prod-2026".into());

    let mut hasher = Sha256::new();
    hasher.update(master_secret.as_bytes());
    let jws_signing_seed: [u8; 32] = hasher.finalize().into();
    let jws_public_key = ed25519_public_from_seed(&jws_signing_seed);

    let mut vault_hasher = Sha256::new();
    vault_hasher.update(b"veroid-audit-vault-aes256:");
    vault_hasher.update(master_secret.as_bytes());
    let vault_key: [u8; 32] = vault_hasher.finalize().into();

    let data_dir = PathBuf::from(
        std::env::var("VEROID_DATA_DIR").unwrap_or_else(|_| "data".into()),
    );
    let database_url = std::env::var("VEROID_DATABASE_URL").ok();
    let sqlite_path = std::env::var("VEROID_SQLITE_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| data_dir.join("veroid_gateway.db"));
    let redis_url = std::env::var("VEROID_REDIS_URL").ok();

    let store = DurableGatewayStore::open(
        database_url.as_deref(),
        &sqlite_path,
        redis_url.as_deref(),
        now_ms(),
    )
    .await
    .expect("Failed to open durable PostgreSQL/SQLite/Redis Gateway store");
    let object_vault = EncryptedObjectVault::from_env(data_dir.join("audit_vault"), vault_key);

    let license_path = std::env::var("VEROID_LICENSE_PATH").ok();
    let license_mgr =
        LicenseManager::load_or_init_eval(license_path.as_deref(), &jws_signing_seed, now_ms());

    let bind_addr: SocketAddr = std::env::var("VEROID_GATEWAY_BIND")
        .unwrap_or_else(|_| "127.0.0.1:8080".into())
        .parse()
        .expect("Invalid VEROID_GATEWAY_BIND address");

    let state = AppState {
        store: Arc::new(store),
        rate_limiter: Arc::new(Mutex::new(TenantRateLimiter::new())),
        object_vault,
        challenge_hmac_key: master_secret.into_bytes(),
        jws_signing_seed,
        jws_public_key,
        license_mgr,
        ai_engine_url: ai_engine_url.clone(),
        http_client: reqwest::Client::new(),
    };

    let app = build_router(state);
    info!(
        %bind_addr,
        %ai_engine_url,
        db = %sqlite_path.display(),
        kid = JWS_KEY_ID,
        "VeroID Enterprise Rust Gateway v1.0 listening"
    );

    let listener = tokio::net::TcpListener::bind(bind_addr)
        .await
        .expect("Failed to bind TCP listener");
    axum::serve(listener, app)
        .await
        .expect("Axum server exited unexpectedly");
}
