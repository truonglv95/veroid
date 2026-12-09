use std::collections::HashMap;

use veroid_protocol::verify_hmac_hex;

/// Server-to-Server HMAC-SHA256 request signature verification (`X-VeroID-Timestamp` + `X-VeroID-Signature`).
/// Canonical message: `"{timestamp_ms}.{raw_body_utf8}"` with max clock skew `+-30_000ms`.
pub fn verify_tenant_hmac_request(
    secret_key: &str,
    timestamp_header: &str,
    signature_hex: &str,
    raw_body: &[u8],
    now_ms: u64,
) -> Result<(), &'static str> {
    let ts: u64 = timestamp_header
        .parse()
        .map_err(|_| "invalid_timestamp_header")?;
    let skew = ts.abs_diff(now_ms);
    if skew > 30_000 {
        return Err("timestamp_skew_exceeded_30s");
    }

    let prefix = format!("{ts}.");
    let mut msg = Vec::with_capacity(prefix.len() + raw_body.len());
    msg.extend_from_slice(prefix.as_bytes());
    msg.extend_from_slice(raw_body);

    verify_hmac_hex(secret_key.as_bytes(), &msg, signature_hex)
        .map_err(|_| "hmac_signature_mismatch")
}

#[derive(Debug, Clone)]
struct Bucket {
    tokens: f64,
    last_refill_ms: u64,
}

/// Token-Bucket Per-Tenant Rate Limiter protecting AI GPU cluster from traffic spikes.
pub struct TenantRateLimiter {
    buckets: HashMap<String, Bucket>,
}

impl Default for TenantRateLimiter {
    fn default() -> Self {
        Self::new()
    }
}

impl TenantRateLimiter {
    pub fn new() -> Self {
        Self {
            buckets: HashMap::new(),
        }
    }

    pub fn check_and_consume(&mut self, tenant_id: &str, max_rps: u32, now_ms: u64) -> bool {
        let rate = (max_rps.max(1)) as f64;
        // Allow 2x burst capacity for short concurrent banking peaks
        let capacity = (rate * 2.0).max(5.0);

        let bucket = self
            .buckets
            .entry(tenant_id.to_string())
            .or_insert(Bucket {
                tokens: capacity,
                last_refill_ms: now_ms,
            });

        let elapsed_sec = (now_ms.saturating_sub(bucket.last_refill_ms) as f64) / 1000.0;
        bucket.tokens = (bucket.tokens + elapsed_sec * rate).min(capacity);
        bucket.last_refill_ms = now_ms;

        if bucket.tokens >= 1.0 {
            bucket.tokens -= 1.0;
            true
        } else {
            false
        }
    }
}
