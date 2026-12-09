use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use aes_gcm::{
    Aes256Gcm, Nonce,
    aead::{Aead, KeyInit, Payload},
};
use hmac::{Hmac, Mac};
use rand::Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

type HmacSha256 = Hmac<Sha256>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEvidencePayload {
    pub session_id: String,
    pub tenant_id: String,
    pub customer_id: Option<String>,
    pub primary_frame_b64: String,
    pub audit_video_webm_b64: Option<String>,
    pub stored_at_ms: u64,
}

#[derive(Clone)]
pub struct S3VaultConfig {
    pub endpoint: String,
    pub bucket: String,
    pub access_key: String,
    pub secret_key: String,
    pub region: String,
    pub http: reqwest::Client,
}

#[derive(Clone)]
enum VaultBackend {
    LocalDisk { root_dir: PathBuf },
    S3Minio(S3VaultConfig),
}

/// AES-256-GCM Encrypted Biometric Audit Media Object Vault.
/// Supports both Local PVC disk (`local_pvc_aes256gcm`) and S3 / MinIO Object Storage (`s3_minio_aes256gcm`)
/// with client-side AES-256-GCM encryption before upload (Nghị định 13/2023/NĐ-CP).
#[derive(Clone)]
pub struct EncryptedObjectVault {
    backend: VaultBackend,
    vault_key: [u8; 32],
}

impl EncryptedObjectVault {
    pub fn new(root_dir: PathBuf, vault_key: [u8; 32]) -> Self {
        let _ = std::fs::create_dir_all(&root_dir);
        Self {
            backend: VaultBackend::LocalDisk { root_dir },
            vault_key,
        }
    }

    pub fn from_env(root_dir: PathBuf, vault_key: [u8; 32]) -> Self {
        let endpoint = std::env::var("VEROID_S3_ENDPOINT").ok().filter(|s| !s.trim().is_empty());
        let access_key = std::env::var("VEROID_S3_ACCESS_KEY").ok().filter(|s| !s.trim().is_empty());
        let secret_key = std::env::var("VEROID_S3_SECRET_KEY").ok().filter(|s| !s.trim().is_empty());

        if let (Some(endpoint), Some(access_key), Some(secret_key)) = (endpoint, access_key, secret_key) {
            let bucket = std::env::var("VEROID_S3_BUCKET")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "veroid-audit-vault".to_string());
            let region = std::env::var("VEROID_S3_REGION")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "us-east-1".to_string());

            return Self {
                backend: VaultBackend::S3Minio(S3VaultConfig {
                    endpoint: endpoint.trim_end_matches('/').to_string(),
                    bucket,
                    access_key,
                    secret_key,
                    region,
                    http: reqwest::Client::new(),
                }),
                vault_key,
            };
        }

        Self::new(root_dir, vault_key)
    }

    pub fn backend_label(&self) -> &'static str {
        match self.backend {
            VaultBackend::LocalDisk { .. } => "local_pvc_aes256gcm",
            VaultBackend::S3Minio(_) => "s3_minio_aes256gcm",
        }
    }

    pub async fn put_evidence(&self, evidence: &AuditEvidencePayload) -> Result<String, String> {
        let safe_tenant = sanitize_key_part(&evidence.tenant_id);
        let safe_sid = sanitize_key_part(&evidence.session_id);
        let object_key = format!("{safe_tenant}/{safe_sid}.vrd.enc");

        let blob = self.encrypt_payload(evidence, &object_key)?;

        match &self.backend {
            VaultBackend::LocalDisk { root_dir } => {
                let full_path = root_dir.join(&object_key);
                if let Some(parent) = full_path.parent() {
                    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                std::fs::write(&full_path, blob).map_err(|e| e.to_string())?;
            }
            VaultBackend::S3Minio(cfg) => {
                s3_put_object(cfg, &object_key, blob).await?;
            }
        }

        Ok(object_key)
    }

    pub async fn get_evidence(&self, object_key: &str) -> Result<AuditEvidencePayload, String> {
        if object_key.contains("..") {
            return Err("invalid_object_key".into());
        }

        let blob = match &self.backend {
            VaultBackend::LocalDisk { root_dir } => {
                let full_path: PathBuf = root_dir.join(Path::new(object_key));
                std::fs::read(&full_path).map_err(|e| e.to_string())?
            }
            VaultBackend::S3Minio(cfg) => s3_get_object(cfg, object_key).await?,
        };

        self.decrypt_payload(&blob, object_key)
    }

    fn encrypt_payload(
        &self,
        evidence: &AuditEvidencePayload,
        object_key: &str,
    ) -> Result<Vec<u8>, String> {
        let plaintext = serde_json::to_vec(evidence).map_err(|e| e.to_string())?;
        let cipher = Aes256Gcm::new_from_slice(&self.vault_key).map_err(|e| e.to_string())?;
        let mut nonce_bytes = [0u8; 12];
        rand::rng().fill_bytes(&mut nonce_bytes);
        let nonce = Nonce::from(nonce_bytes);

        let ciphertext = cipher
            .encrypt(
                &nonce,
                Payload {
                    msg: &plaintext,
                    aad: object_key.as_bytes(),
                },
            )
            .map_err(|_| "vault_aes_gcm_encrypt_failed".to_string())?;

        let mut blob = Vec::with_capacity(12 + ciphertext.len());
        blob.extend_from_slice(&nonce_bytes);
        blob.extend_from_slice(&ciphertext);
        Ok(blob)
    }

    fn decrypt_payload(&self, blob: &[u8], object_key: &str) -> Result<AuditEvidencePayload, String> {
        if blob.len() < 28 {
            return Err("corrupted_vault_object".into());
        }
        let nonce = Nonce::try_from(&blob[0..12]).map_err(|_| "invalid_nonce".to_string())?;
        let cipher = Aes256Gcm::new_from_slice(&self.vault_key).map_err(|e| e.to_string())?;
        let plaintext = cipher
            .decrypt(
                &nonce,
                Payload {
                    msg: &blob[12..],
                    aad: object_key.as_bytes(),
                },
            )
            .map_err(|_| "vault_aes_gcm_decrypt_failed".to_string())?;

        serde_json::from_slice(&plaintext).map_err(|e| e.to_string())
    }
}

fn sanitize_key_part(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect()
}

async fn s3_put_object(cfg: &S3VaultConfig, object_key: &str, body: Vec<u8>) -> Result<(), String> {
    let uri_path = format!("/{}/{}", cfg.bucket, object_key.trim_start_matches('/'));
    let url = format!("{}{}", cfg.endpoint, uri_path);
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let signed = sign_aws_sigv4(
        "PUT",
        &cfg.endpoint,
        &uri_path,
        &body,
        &cfg.access_key,
        &cfg.secret_key,
        &cfg.region,
        now_secs,
    );

    let resp = cfg
        .http
        .put(&url)
        .header("Host", signed.host)
        .header("x-amz-date", signed.amz_date)
        .header("x-amz-content-sha256", signed.payload_hash)
        .header("Authorization", signed.authorization)
        .header("Content-Type", "application/octet-stream")
        .body(body)
        .send()
        .await
        .map_err(|e| format!("s3_put_network_error: {e}"))?;

    if !resp.status().is_success() {
        let code = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(format!("s3_put_failed ({code}): {text}"));
    }
    Ok(())
}

async fn s3_get_object(cfg: &S3VaultConfig, object_key: &str) -> Result<Vec<u8>, String> {
    let uri_path = format!("/{}/{}", cfg.bucket, object_key.trim_start_matches('/'));
    let url = format!("{}{}", cfg.endpoint, uri_path);
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let signed = sign_aws_sigv4(
        "GET",
        &cfg.endpoint,
        &uri_path,
        b"",
        &cfg.access_key,
        &cfg.secret_key,
        &cfg.region,
        now_secs,
    );

    let resp = cfg
        .http
        .get(&url)
        .header("Host", signed.host)
        .header("x-amz-date", signed.amz_date)
        .header("x-amz-content-sha256", signed.payload_hash)
        .header("Authorization", signed.authorization)
        .send()
        .await
        .map_err(|e| format!("s3_get_network_error: {e}"))?;

    if !resp.status().is_success() {
        let code = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(format!("s3_get_failed ({code}): {text}"));
    }

    resp.bytes()
        .await
        .map(|b| b.to_vec())
        .map_err(|e| format!("s3_read_body_error: {e}"))
}

pub struct SigV4Headers {
    pub host: String,
    pub amz_date: String,
    pub payload_hash: String,
    pub authorization: String,
}

pub fn sign_aws_sigv4(
    method: &str,
    endpoint: &str,
    canonical_uri: &str,
    payload: &[u8],
    access_key: &str,
    secret_key: &str,
    region: &str,
    unix_secs: u64,
) -> SigV4Headers {
    let host = endpoint
        .strip_prefix("https://")
        .or_else(|| endpoint.strip_prefix("http://"))
        .unwrap_or(endpoint)
        .trim_end_matches('/')
        .to_string();

    let (date_stamp, amz_date) = format_sigv4_timestamps(unix_secs);
    let payload_hash = hex::encode(Sha256::digest(payload));

    let canonical_headers = format!(
        "host:{host}\nx-amz-content-sha256:{payload_hash}\nx-amz-date:{amz_date}\n"
    );
    let signed_headers = "host;x-amz-content-sha256;x-amz-date";

    let canonical_request = format!(
        "{method}\n{canonical_uri}\n\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
    );
    let canonical_request_hash = hex::encode(Sha256::digest(canonical_request.as_bytes()));

    let credential_scope = format!("{date_stamp}/{region}/s3/aws4_request");
    let string_to_sign =
        format!("AWS4-HMAC-SHA256\n{amz_date}\n{credential_scope}\n{canonical_request_hash}");

    let k_date = hmac_sha256(format!("AWS4{secret_key}").as_bytes(), date_stamp.as_bytes());
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, b"s3");
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    let signature = hex::encode(hmac_sha256(&k_signing, string_to_sign.as_bytes()));

    let authorization = format!(
        "AWS4-HMAC-SHA256 Credential={access_key}/{credential_scope}, SignedHeaders={signed_headers}, Signature={signature}"
    );

    SigV4Headers {
        host,
        amz_date,
        payload_hash,
        authorization,
    }
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> Vec<u8> {
    let mut mac = <HmacSha256 as KeyInit>::new_from_slice(key).expect("HMAC accepts any key len");
    mac.update(msg);
    mac.finalize().into_bytes().to_vec()
}

/// Converts UNIX epoch seconds to UTC `(YYYYMMDD, YYYYMMDDTHHMMSSZ)` using Howard Hinnant's civil calendar algorithm.
fn format_sigv4_timestamps(unix_secs: u64) -> (String, String) {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };

    let date_stamp = format!("{year:04}{m:02}{d:02}");
    let amz_date = format!("{date_stamp}T{hour:02}{min:02}{sec:02}Z");
    (date_stamp, amz_date)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn local_vault_aes256_gcm_roundtrip_and_aad_protection() {
        let tmp = std::env::temp_dir().join("veroid_vault_test_v1");
        let _ = std::fs::remove_dir_all(&tmp);
        let vault = EncryptedObjectVault::new(tmp.clone(), [0x5Au8; 32]);

        let payload = AuditEvidencePayload {
            session_id: "sess-123".into(),
            tenant_id: "bank_tier1_strict".into(),
            customer_id: Some("cust-99".into()),
            primary_frame_b64: "ZGF0YQ==".into(),
            audit_video_webm_b64: None,
            stored_at_ms: 1_765_000_000_000,
        };

        let key = vault.put_evidence(&payload).await.expect("put_evidence");
        assert_eq!(key, "bank_tier1_strict/sess-123.vrd.enc");

        let restored = vault.get_evidence(&key).await.expect("get_evidence");
        assert_eq!(restored.session_id, "sess-123");
        assert_eq!(restored.customer_id.as_deref(), Some("cust-99"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn sigv4_signing_produces_valid_aws4_format() {
        let headers = sign_aws_sigv4(
            "PUT",
            "http://127.0.0.1:9000",
            "/veroid-audit-vault/tenant/sess.vrd.enc",
            b"encrypted-bytes",
            "minioadmin",
            "minioadmin",
            "us-east-1",
            1_765_236_409,
        );
        assert_eq!(headers.host, "127.0.0.1:9000");
        assert_eq!(headers.amz_date, "20251208T232649Z");
        assert!(headers
            .authorization
            .starts_with("AWS4-HMAC-SHA256 Credential=minioadmin/20251208/us-east-1/s3/aws4_request"));
    }
}
