use std::path::Path;

use serde::Serialize;
use veroid_protocol::{
    OfflineLicenseClaims, SignedOfflineLicense, ed25519_public_from_seed, sign_offline_license,
    verify_offline_license,
};

#[derive(Debug, Clone)]
pub struct LicenseManager {
    pub vendor_public_key: [u8; 32],
    pub active_license: SignedOfflineLicense,
}

#[derive(Debug, Serialize)]
pub struct LicenseStatusReport {
    pub valid: bool,
    pub license_id: String,
    pub tenant_id: String,
    pub max_tps: u32,
    pub expires_at_ms: u64,
    pub allowed_features: Vec<String>,
}

impl LicenseManager {
    /// Loads `license.vrd` from disk if present; otherwise generates a signed 90-day On-Premise Evaluation License.
    pub fn load_or_init_eval(license_path: Option<&str>, eval_seed: &[u8; 32], now_ms: u64) -> Self {
        let vendor_public_key = ed25519_public_from_seed(eval_seed);

        if let Some(p) = license_path {
            if Path::new(p).exists() {
                if let Ok(raw) = std::fs::read_to_string(p) {
                    if let Ok(parsed) = serde_json::from_str::<SignedOfflineLicense>(&raw) {
                        return Self {
                            vendor_public_key,
                            active_license: parsed,
                        };
                    }
                }
            }
        }

        let claims = OfflineLicenseClaims {
            license_id: "lic_onprem_eval_2026".into(),
            tenant_id: "enterprise_onprem_cluster".into(),
            max_tps: 500,
            issued_at_ms: now_ms,
            expires_at_ms: now_ms + 90 * 24 * 3600 * 1000,
            allowed_features: vec![
                "face_otp".into(),
                "onboarding".into(),
                "face_deduplication".into(),
                "pluggable_pad_oem".into(),
                "shadow_eval".into(),
            ],
            model_vault_salt_hex: "aa55cc77".into(),
        };
        let active_license =
            sign_offline_license(eval_seed, claims).expect("Ed25519 evaluation license signing");

        Self {
            vendor_public_key,
            active_license,
        }
    }

    pub fn is_valid(&self, now_ms: u64) -> bool {
        verify_offline_license(&self.vendor_public_key, &self.active_license, now_ms)
            .unwrap_or(false)
    }

    pub fn status_report(&self, now_ms: u64) -> LicenseStatusReport {
        LicenseStatusReport {
            valid: self.is_valid(now_ms),
            license_id: self.active_license.claims.license_id.clone(),
            tenant_id: self.active_license.claims.tenant_id.clone(),
            max_tps: self.active_license.claims.max_tps,
            expires_at_ms: self.active_license.claims.expires_at_ms,
            allowed_features: self.active_license.claims.allowed_features.clone(),
        }
    }
}
