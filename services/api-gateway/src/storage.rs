use std::{collections::HashMap, path::Path, sync::Mutex};

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use sqlx::{PgPool, Row, postgres::PgPoolOptions};
use veroid_protocol::{ClientSettings, FlashChallenge, FlowType, PadRoutingMode};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TenantConfigRecord {
    pub tenant_id: String,
    pub display_name: String,
    pub access_key: String,
    #[serde(skip_serializing)]
    pub secret_key: String,
    pub rate_limit_rps: u32,
    pub require_hmac_auth: bool,
    pub default_pad_mode: PadRoutingMode,
    pub created_at_ms: u64,
}

#[derive(Debug, Clone)]
pub struct SessionRecord {
    pub session_id: String,
    pub tenant_id: String,
    pub flow_type: FlowType,
    pub pad_routing_mode: PadRoutingMode,
    pub transaction_id: Option<String>,
    pub customer_id: Option<String>,
    pub server_ephemeral_sk: [u8; 32],
    pub server_ephemeral_pk_hex: String,
    pub client_settings: ClientSettings,
    pub flash_challenge: FlashChallenge,
    pub liveness_consumed: bool,
    pub document_verified: bool,
    pub extracted_id_number: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BillingLedgerEntry {
    pub session_id: String,
    pub tenant_id: String,
    pub service_unit: String,
    pub billable: bool,
    pub status: String,
    pub timestamp_ms: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TenantBillingSummary {
    pub billable_face_otp: u64,
    pub billable_onboarding_ocr: u64,
    pub billable_liveness_inhouse: u64,
    pub billable_liveness_oem: u64,
    pub exempt_client_hardware_errors: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManualReviewItem {
    pub review_id: String,
    pub session_id: String,
    pub tenant_id: String,
    pub customer_id: Option<String>,
    pub reason: String,
    pub status: String, // "pending" | "approved" | "rejected"
    pub reviewer_note: Option<String>,
    pub pad_score: f32,
    pub face_match_score: f32,
    pub duplicate_hits: Vec<String>,
    pub audit_object_key: Option<String>,
    pub created_at_ms: u64,
    pub decided_at_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QrHandoffRecord {
    pub handoff_token: String,
    pub session_id: String,
    pub tenant_id: String,
    pub status: String, // "waiting_mobile" | "mobile_scanned" | "nfc_verified" | "nfc_rejected" | "expired"
    pub nfc_result_json: Option<serde_json::Value>,
    pub attestation_jws: Option<String>,
    pub created_at_ms: u64,
    pub expires_at_ms: u64,
}

enum DbBackend {
    Sqlite(Mutex<Connection>),
    Postgres(PgPool),
}

/// Durable Enterprise Store supporting PostgreSQL (`VEROID_DATABASE_URL=postgres://...`),
/// zero-daemon ACID SQLite WAL fallback, and optional Distributed Redis (`VEROID_REDIS_URL`) anti-replay.
pub struct DurableGatewayStore {
    backend: DbBackend,
    redis_client: Option<redis::Client>,
}

impl DurableGatewayStore {
    pub async fn open(
        database_url: Option<&str>,
        sqlite_fallback_path: &Path,
        redis_url: Option<&str>,
        now_ms: u64,
    ) -> Result<Self, String> {
        let redis_client = redis_url
            .filter(|u| !u.trim().is_empty())
            .and_then(|u| redis::Client::open(u).ok());

        if let Some(pg_url) = database_url
            .map(str::trim)
            .filter(|u| u.starts_with("postgres://") || u.starts_with("postgresql://"))
        {
            let pool = PgPoolOptions::new()
                .max_connections(20)
                .connect(pg_url)
                .await
                .map_err(|e| format!("postgres_connect_error: {e}"))?;

            Self::init_postgres_schema(&pool, now_ms).await?;
            return Ok(Self {
                backend: DbBackend::Postgres(pool),
                redis_client,
            });
        }

        if let Some(parent) = sqlite_fallback_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let conn = Connection::open(sqlite_fallback_path).map_err(|e| e.to_string())?;
        Self::init_sqlite_schema(&conn, now_ms)?;

        Ok(Self {
            backend: DbBackend::Sqlite(Mutex::new(conn)),
            redis_client,
        })
    }

    fn init_sqlite_schema(conn: &Connection, now_ms: u64) -> Result<(), String> {
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;

            CREATE TABLE IF NOT EXISTS tenants (
                tenant_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                access_key TEXT NOT NULL UNIQUE,
                secret_key TEXT NOT NULL,
                rate_limit_rps INTEGER NOT NULL,
                require_hmac_auth INTEGER NOT NULL,
                default_pad_mode TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                flow_type_json TEXT NOT NULL,
                pad_mode_json TEXT NOT NULL,
                transaction_id TEXT,
                customer_id TEXT,
                server_sk_hex TEXT NOT NULL,
                server_pk_hex TEXT NOT NULL,
                client_settings_json TEXT NOT NULL,
                flash_challenge_json TEXT NOT NULL,
                liveness_consumed INTEGER NOT NULL DEFAULT 0,
                document_verified INTEGER NOT NULL DEFAULT 0,
                extracted_id_number TEXT,
                created_at_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS billing_ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                service_unit TEXT NOT NULL,
                billable INTEGER NOT NULL,
                status TEXT NOT NULL,
                timestamp_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS manual_reviews (
                review_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                customer_id TEXT,
                reason TEXT NOT NULL,
                status TEXT NOT NULL,
                reviewer_note TEXT,
                pad_score REAL NOT NULL,
                face_match_score REAL NOT NULL,
                duplicate_hits_json TEXT NOT NULL,
                audit_object_key TEXT,
                created_at_ms INTEGER NOT NULL,
                decided_at_ms INTEGER
            );

            CREATE TABLE IF NOT EXISTS qr_handoffs (
                handoff_token TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                status TEXT NOT NULL,
                nfc_result_json TEXT,
                attestation_jws TEXT,
                created_at_ms INTEGER NOT NULL,
                expires_at_ms INTEGER NOT NULL
            );
            ",
        )
        .map_err(|e| e.to_string())?;

        for (tid, name, ak, sk, rps, hmac_req, mode) in default_tenants() {
            conn.execute(
                "INSERT OR IGNORE INTO tenants (tenant_id, display_name, access_key, secret_key, rate_limit_rps, require_hmac_auth, default_pad_mode, created_at_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![tid, name, ak, sk, rps, hmac_req, mode, now_ms as i64],
            )
            .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    async fn init_postgres_schema(pool: &PgPool, now_ms: u64) -> Result<(), String> {
        let statements = [
            "CREATE TABLE IF NOT EXISTS tenants (
                tenant_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                access_key TEXT NOT NULL UNIQUE,
                secret_key TEXT NOT NULL,
                rate_limit_rps INTEGER NOT NULL,
                require_hmac_auth INTEGER NOT NULL,
                default_pad_mode TEXT NOT NULL,
                created_at_ms BIGINT NOT NULL
            )",
            "CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                flow_type_json TEXT NOT NULL,
                pad_mode_json TEXT NOT NULL,
                transaction_id TEXT,
                customer_id TEXT,
                server_sk_hex TEXT NOT NULL,
                server_pk_hex TEXT NOT NULL,
                client_settings_json TEXT NOT NULL,
                flash_challenge_json TEXT NOT NULL,
                liveness_consumed INTEGER NOT NULL DEFAULT 0,
                document_verified INTEGER NOT NULL DEFAULT 0,
                extracted_id_number TEXT,
                created_at_ms BIGINT NOT NULL
            )",
            "CREATE TABLE IF NOT EXISTS billing_ledger (
                id BIGSERIAL PRIMARY KEY,
                session_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                service_unit TEXT NOT NULL,
                billable INTEGER NOT NULL,
                status TEXT NOT NULL,
                timestamp_ms BIGINT NOT NULL
            )",
            "CREATE TABLE IF NOT EXISTS manual_reviews (
                review_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                customer_id TEXT,
                reason TEXT NOT NULL,
                status TEXT NOT NULL,
                reviewer_note TEXT,
                pad_score DOUBLE PRECISION NOT NULL,
                face_match_score DOUBLE PRECISION NOT NULL,
                duplicate_hits_json TEXT NOT NULL,
                audit_object_key TEXT,
                created_at_ms BIGINT NOT NULL,
                decided_at_ms BIGINT
            )",
            "CREATE TABLE IF NOT EXISTS qr_handoffs (
                handoff_token TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                status TEXT NOT NULL,
                nfc_result_json TEXT,
                attestation_jws TEXT,
                created_at_ms BIGINT NOT NULL,
                expires_at_ms BIGINT NOT NULL
            )",
        ];

        for ddl in statements {
            sqlx::query(ddl)
                .execute(pool)
                .await
                .map_err(|e| format!("postgres_ddl_error: {e}"))?;
        }

        for (tid, name, ak, sk, rps, hmac_req, mode) in default_tenants() {
            sqlx::query(
                "INSERT INTO tenants (tenant_id, display_name, access_key, secret_key, rate_limit_rps, require_hmac_auth, default_pad_mode, created_at_ms)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                 ON CONFLICT (tenant_id) DO NOTHING",
            )
            .bind(tid)
            .bind(name)
            .bind(ak)
            .bind(sk)
            .bind(rps as i32)
            .bind(hmac_req)
            .bind(mode)
            .bind(now_ms as i64)
            .execute(pool)
            .await
            .map_err(|e| format!("postgres_seed_error: {e}"))?;
        }

        Ok(())
    }

    pub fn has_redis(&self) -> bool {
        self.redis_client.is_some()
    }

    pub fn persistence_label(&self) -> &'static str {
        match (&self.backend, self.has_redis()) {
            (DbBackend::Postgres(_), true) => "postgres+redis",
            (DbBackend::Postgres(_), false) => "postgres",
            (DbBackend::Sqlite(_), true) => "sqlite_wal+redis",
            (DbBackend::Sqlite(_), false) => "sqlite_wal_acid",
        }
    }

    pub async fn active_session_count(&self) -> usize {
        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                guard
                    .query_row("SELECT COUNT(*) FROM sessions", [], |row| row.get::<_, i64>(0))
                    .unwrap_or(0) as usize
            }
            DbBackend::Postgres(pool) => sqlx::query_scalar::<_, i64>("SELECT COUNT(*) FROM sessions")
                .fetch_one(pool)
                .await
                .unwrap_or(0) as usize,
        }
    }

    pub async fn get_tenant_by_id(&self, tenant_id: &str) -> Option<TenantConfigRecord> {
        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                guard
                    .query_row(
                        "SELECT tenant_id, display_name, access_key, secret_key, rate_limit_rps, require_hmac_auth, default_pad_mode, created_at_ms
                         FROM tenants WHERE tenant_id = ?1",
                        params![tenant_id],
                        Self::map_sqlite_tenant_row,
                    )
                    .optional()
                    .ok()
                    .flatten()
            }
            DbBackend::Postgres(pool) => sqlx::query(
                "SELECT tenant_id, display_name, access_key, secret_key, rate_limit_rps, require_hmac_auth, default_pad_mode, created_at_ms
                 FROM tenants WHERE tenant_id = $1",
            )
            .bind(tenant_id)
            .fetch_optional(pool)
            .await
            .ok()
            .flatten()
            .and_then(|r| Self::map_pg_tenant_row(&r).ok()),
        }
    }

    pub async fn get_tenant_by_access_key(&self, access_key: &str) -> Option<TenantConfigRecord> {
        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                guard
                    .query_row(
                        "SELECT tenant_id, display_name, access_key, secret_key, rate_limit_rps, require_hmac_auth, default_pad_mode, created_at_ms
                         FROM tenants WHERE access_key = ?1",
                        params![access_key],
                        Self::map_sqlite_tenant_row,
                    )
                    .optional()
                    .ok()
                    .flatten()
            }
            DbBackend::Postgres(pool) => sqlx::query(
                "SELECT tenant_id, display_name, access_key, secret_key, rate_limit_rps, require_hmac_auth, default_pad_mode, created_at_ms
                 FROM tenants WHERE access_key = $1",
            )
            .bind(access_key)
            .fetch_optional(pool)
            .await
            .ok()
            .flatten()
            .and_then(|r| Self::map_pg_tenant_row(&r).ok()),
        }
    }

    pub async fn list_tenants(&self) -> Vec<TenantConfigRecord> {
        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                let mut stmt = guard
                    .prepare(
                        "SELECT tenant_id, display_name, access_key, secret_key, rate_limit_rps, require_hmac_auth, default_pad_mode, created_at_ms
                         FROM tenants ORDER BY created_at_ms ASC",
                    )
                    .unwrap();
                stmt.query_map([], Self::map_sqlite_tenant_row)
                    .unwrap()
                    .filter_map(Result::ok)
                    .collect()
            }
            DbBackend::Postgres(pool) => sqlx::query(
                "SELECT tenant_id, display_name, access_key, secret_key, rate_limit_rps, require_hmac_auth, default_pad_mode, created_at_ms
                 FROM tenants ORDER BY created_at_ms ASC",
            )
            .fetch_all(pool)
            .await
            .unwrap_or_default()
            .iter()
            .filter_map(|r| Self::map_pg_tenant_row(r).ok())
            .collect(),
        }
    }

    pub async fn upsert_tenant(&self, rec: &TenantConfigRecord) -> Result<(), String> {
        let mode_json = serde_json::to_string(&rec.default_pad_mode).unwrap();
        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                guard
                    .execute(
                        "INSERT INTO tenants (tenant_id, display_name, access_key, secret_key, rate_limit_rps, require_hmac_auth, default_pad_mode, created_at_ms)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                         ON CONFLICT(tenant_id) DO UPDATE SET
                           display_name = excluded.display_name,
                           access_key = excluded.access_key,
                           secret_key = excluded.secret_key,
                           rate_limit_rps = excluded.rate_limit_rps,
                           require_hmac_auth = excluded.require_hmac_auth,
                           default_pad_mode = excluded.default_pad_mode",
                        params![
                            rec.tenant_id,
                            rec.display_name,
                            rec.access_key,
                            rec.secret_key,
                            rec.rate_limit_rps,
                            i32::from(rec.require_hmac_auth),
                            mode_json,
                            rec.created_at_ms as i64
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            }
            DbBackend::Postgres(pool) => {
                sqlx::query(
                    "INSERT INTO tenants (tenant_id, display_name, access_key, secret_key, rate_limit_rps, require_hmac_auth, default_pad_mode, created_at_ms)
                     VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                     ON CONFLICT (tenant_id) DO UPDATE SET
                       display_name = EXCLUDED.display_name,
                       access_key = EXCLUDED.access_key,
                       secret_key = EXCLUDED.secret_key,
                       rate_limit_rps = EXCLUDED.rate_limit_rps,
                       require_hmac_auth = EXCLUDED.require_hmac_auth,
                       default_pad_mode = EXCLUDED.default_pad_mode",
                )
                .bind(&rec.tenant_id)
                .bind(&rec.display_name)
                .bind(&rec.access_key)
                .bind(&rec.secret_key)
                .bind(rec.rate_limit_rps as i32)
                .bind(i32::from(rec.require_hmac_auth))
                .bind(mode_json)
                .bind(rec.created_at_ms as i64)
                .execute(pool)
                .await
                .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    pub async fn insert_session(&self, rec: &SessionRecord, now_ms: u64) -> Result<(), String> {
        let flow_json = serde_json::to_string(&rec.flow_type).unwrap();
        let pad_json = serde_json::to_string(&rec.pad_routing_mode).unwrap();
        let sk_hex = hex::encode(rec.server_ephemeral_sk);
        let settings_json = serde_json::to_string(&rec.client_settings).unwrap();
        let flash_json = serde_json::to_string(&rec.flash_challenge).unwrap();

        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                guard
                    .execute(
                        "INSERT INTO sessions (
                            session_id, tenant_id, flow_type_json, pad_mode_json, transaction_id, customer_id,
                            server_sk_hex, server_pk_hex, client_settings_json, flash_challenge_json,
                            liveness_consumed, document_verified, extracted_id_number, created_at_ms
                         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 0, 0, NULL, ?11)",
                        params![
                            rec.session_id,
                            rec.tenant_id,
                            flow_json,
                            pad_json,
                            rec.transaction_id,
                            rec.customer_id,
                            sk_hex,
                            rec.server_ephemeral_pk_hex,
                            settings_json,
                            flash_json,
                            now_ms as i64
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            }
            DbBackend::Postgres(pool) => {
                sqlx::query(
                    "INSERT INTO sessions (
                        session_id, tenant_id, flow_type_json, pad_mode_json, transaction_id, customer_id,
                        server_sk_hex, server_pk_hex, client_settings_json, flash_challenge_json,
                        liveness_consumed, document_verified, extracted_id_number, created_at_ms
                     ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, 0, 0, NULL, $11)",
                )
                .bind(&rec.session_id)
                .bind(&rec.tenant_id)
                .bind(flow_json)
                .bind(pad_json)
                .bind(&rec.transaction_id)
                .bind(&rec.customer_id)
                .bind(sk_hex)
                .bind(&rec.server_ephemeral_pk_hex)
                .bind(settings_json)
                .bind(flash_json)
                .bind(now_ms as i64)
                .execute(pool)
                .await
                .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    pub async fn get_session(&self, session_id: &str) -> Option<SessionRecord> {
        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                guard
                    .query_row(
                        "SELECT session_id, tenant_id, flow_type_json, pad_mode_json, transaction_id, customer_id,
                                server_sk_hex, server_pk_hex, client_settings_json, flash_challenge_json,
                                liveness_consumed, document_verified, extracted_id_number
                         FROM sessions WHERE session_id = ?1",
                        params![session_id],
                        Self::map_sqlite_session_row,
                    )
                    .optional()
                    .ok()
                    .flatten()
            }
            DbBackend::Postgres(pool) => sqlx::query(
                "SELECT session_id, tenant_id, flow_type_json, pad_mode_json, transaction_id, customer_id,
                        server_sk_hex, server_pk_hex, client_settings_json, flash_challenge_json,
                        liveness_consumed, document_verified, extracted_id_number
                 FROM sessions WHERE session_id = $1",
            )
            .bind(session_id)
            .fetch_optional(pool)
            .await
            .ok()
            .flatten()
            .and_then(|r| Self::map_pg_session_row(&r).ok()),
        }
    }

    /// Atomically marks session liveness consumed across distributed Redis (if configured) and SQLite/PostgreSQL.
    pub async fn consume_session_liveness_once(
        &self,
        session_id: &str,
    ) -> Result<SessionRecord, &'static str> {
        if let Some(ref client) = self.redis_client {
            if let Ok(mut con) = client.get_multiplexed_async_connection().await {
                let key = format!("veroid:replay:{session_id}");
                let set_ok: Option<String> = redis::cmd("SET")
                    .arg(&key)
                    .arg("1")
                    .arg("NX")
                    .arg("EX")
                    .arg(600)
                    .query_async(&mut con)
                    .await
                    .unwrap_or(None);
                if set_ok.is_none() {
                    return Err("replay_detected");
                }
            }
        }

        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                let rec = guard
                    .query_row(
                        "SELECT session_id, tenant_id, flow_type_json, pad_mode_json, transaction_id, customer_id,
                                server_sk_hex, server_pk_hex, client_settings_json, flash_challenge_json,
                                liveness_consumed, document_verified, extracted_id_number
                         FROM sessions WHERE session_id = ?1",
                        params![session_id],
                        Self::map_sqlite_session_row,
                    )
                    .optional()
                    .map_err(|_| "db_error")?
                    .ok_or("not_found")?;

                if rec.liveness_consumed {
                    return Err("replay_detected");
                }

                let changed = guard
                    .execute(
                        "UPDATE sessions SET liveness_consumed = 1 WHERE session_id = ?1 AND liveness_consumed = 0",
                        params![session_id],
                    )
                    .unwrap_or(0);
                if changed != 1 {
                    return Err("replay_detected");
                }
                Ok(rec)
            }
            DbBackend::Postgres(pool) => {
                let row_opt = sqlx::query(
                    "UPDATE sessions SET liveness_consumed = 1
                     WHERE session_id = $1 AND liveness_consumed = 0
                     RETURNING session_id, tenant_id, flow_type_json, pad_mode_json, transaction_id, customer_id,
                               server_sk_hex, server_pk_hex, client_settings_json, flash_challenge_json,
                               liveness_consumed, document_verified, extracted_id_number",
                )
                .bind(session_id)
                .fetch_optional(pool)
                .await
                .map_err(|_| "db_error")?;

                if let Some(row) = row_opt {
                    return Self::map_pg_session_row(&row).map_err(|_| "db_error");
                }

                let exists: Option<i32> = sqlx::query_scalar(
                    "SELECT liveness_consumed FROM sessions WHERE session_id = $1",
                )
                .bind(session_id)
                .fetch_optional(pool)
                .await
                .map_err(|_| "db_error")?;

                match exists {
                    None => Err("not_found"),
                    Some(_) => Err("replay_detected"),
                }
            }
        }
    }

    pub async fn mark_session_document_verified(&self, session_id: &str, id_num: Option<&str>) {
        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                let _ = guard.execute(
                    "UPDATE sessions SET document_verified = 1, extracted_id_number = COALESCE(?2, extracted_id_number)
                     WHERE session_id = ?1",
                    params![session_id, id_num],
                );
            }
            DbBackend::Postgres(pool) => {
                let _ = sqlx::query(
                    "UPDATE sessions SET document_verified = 1, extracted_id_number = COALESCE($2, extracted_id_number)
                     WHERE session_id = $1",
                )
                .bind(session_id)
                .bind(id_num)
                .execute(pool)
                .await;
            }
        }
    }

    pub async fn record_billing(&self, entry: &BillingLedgerEntry) {
        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                let _ = guard.execute(
                    "INSERT INTO billing_ledger (session_id, tenant_id, service_unit, billable, status, timestamp_ms)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![
                        entry.session_id,
                        entry.tenant_id,
                        entry.service_unit,
                        i32::from(entry.billable),
                        entry.status,
                        entry.timestamp_ms as i64
                    ],
                );
            }
            DbBackend::Postgres(pool) => {
                let _ = sqlx::query(
                    "INSERT INTO billing_ledger (session_id, tenant_id, service_unit, billable, status, timestamp_ms)
                     VALUES ($1, $2, $3, $4, $5, $6)",
                )
                .bind(&entry.session_id)
                .bind(&entry.tenant_id)
                .bind(&entry.service_unit)
                .bind(i32::from(entry.billable))
                .bind(&entry.status)
                .bind(entry.timestamp_ms as i64)
                .execute(pool)
                .await;
            }
        }
    }

    pub async fn get_billing_summary(&self) -> (usize, HashMap<String, TenantBillingSummary>) {
        let records: Vec<(String, String, bool)> = match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                let mut stmt = guard
                    .prepare("SELECT tenant_id, service_unit, billable FROM billing_ledger")
                    .unwrap();
                stmt.query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i32>(2)? != 0,
                    ))
                })
                .unwrap()
                .flatten()
                .collect()
            }
            DbBackend::Postgres(pool) => sqlx::query(
                "SELECT tenant_id, service_unit, billable FROM billing_ledger",
            )
            .fetch_all(pool)
            .await
            .unwrap_or_default()
            .iter()
            .filter_map(|r| {
                Some((
                    r.try_get::<String, _>(0).ok()?,
                    r.try_get::<String, _>(1).ok()?,
                    r.try_get::<i32, _>(2).ok()? != 0,
                ))
            })
            .collect(),
        };

        let total_events = records.len();
        let mut map: HashMap<String, TenantBillingSummary> = HashMap::new();
        for (tid, unit, billable) in records {
            let s = map.entry(tid).or_default();
            if !billable {
                s.exempt_client_hardware_errors += 1;
            } else {
                match unit.as_str() {
                    "face_otp" => s.billable_face_otp += 1,
                    "onboarding_ocr" => s.billable_onboarding_ocr += 1,
                    "liveness_oem" => s.billable_liveness_oem += 1,
                    _ => s.billable_liveness_inhouse += 1,
                }
            }
        }
        (total_events, map)
    }

    pub async fn enqueue_manual_review(&self, item: &ManualReviewItem) {
        let dup_json = serde_json::to_string(&item.duplicate_hits).unwrap();
        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                let _ = guard.execute(
                    "INSERT INTO manual_reviews (
                        review_id, session_id, tenant_id, customer_id, reason, status, reviewer_note,
                        pad_score, face_match_score, duplicate_hits_json, audit_object_key, created_at_ms, decided_at_ms
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
                    params![
                        item.review_id,
                        item.session_id,
                        item.tenant_id,
                        item.customer_id,
                        item.reason,
                        item.status,
                        item.reviewer_note,
                        item.pad_score as f64,
                        item.face_match_score as f64,
                        dup_json,
                        item.audit_object_key,
                        item.created_at_ms as i64,
                        item.decided_at_ms.map(|v| v as i64)
                    ],
                );
            }
            DbBackend::Postgres(pool) => {
                let _ = sqlx::query(
                    "INSERT INTO manual_reviews (
                        review_id, session_id, tenant_id, customer_id, reason, status, reviewer_note,
                        pad_score, face_match_score, duplicate_hits_json, audit_object_key, created_at_ms, decided_at_ms
                     ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)",
                )
                .bind(&item.review_id)
                .bind(&item.session_id)
                .bind(&item.tenant_id)
                .bind(&item.customer_id)
                .bind(&item.reason)
                .bind(&item.status)
                .bind(&item.reviewer_note)
                .bind(item.pad_score as f64)
                .bind(item.face_match_score as f64)
                .bind(dup_json)
                .bind(&item.audit_object_key)
                .bind(item.created_at_ms as i64)
                .bind(item.decided_at_ms.map(|v| v as i64))
                .execute(pool)
                .await;
            }
        }
    }

    pub async fn list_manual_reviews(&self, status_filter: Option<&str>) -> Vec<ManualReviewItem> {
        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                let sql = if status_filter.is_some() {
                    "SELECT review_id, session_id, tenant_id, customer_id, reason, status, reviewer_note,
                            pad_score, face_match_score, duplicate_hits_json, audit_object_key, created_at_ms, decided_at_ms
                     FROM manual_reviews WHERE status = ?1 ORDER BY created_at_ms DESC"
                } else {
                    "SELECT review_id, session_id, tenant_id, customer_id, reason, status, reviewer_note,
                            pad_score, face_match_score, duplicate_hits_json, audit_object_key, created_at_ms, decided_at_ms
                     FROM manual_reviews ORDER BY created_at_ms DESC"
                };

                let mut stmt = guard.prepare(sql).unwrap();
                if let Some(st) = status_filter {
                    stmt.query_map(params![st], Self::map_sqlite_review_row)
                        .unwrap()
                        .filter_map(Result::ok)
                        .collect()
                } else {
                    stmt.query_map([], Self::map_sqlite_review_row)
                        .unwrap()
                        .filter_map(Result::ok)
                        .collect()
                }
            }
            DbBackend::Postgres(pool) => {
                let rows = if let Some(st) = status_filter {
                    sqlx::query(
                        "SELECT review_id, session_id, tenant_id, customer_id, reason, status, reviewer_note,
                                pad_score, face_match_score, duplicate_hits_json, audit_object_key, created_at_ms, decided_at_ms
                         FROM manual_reviews WHERE status = $1 ORDER BY created_at_ms DESC",
                    )
                    .bind(st)
                    .fetch_all(pool)
                    .await
                    .unwrap_or_default()
                } else {
                    sqlx::query(
                        "SELECT review_id, session_id, tenant_id, customer_id, reason, status, reviewer_note,
                                pad_score, face_match_score, duplicate_hits_json, audit_object_key, created_at_ms, decided_at_ms
                         FROM manual_reviews ORDER BY created_at_ms DESC",
                    )
                    .fetch_all(pool)
                    .await
                    .unwrap_or_default()
                };
                rows.iter()
                    .filter_map(|r| Self::map_pg_review_row(r).ok())
                    .collect()
            }
        }
    }

    pub async fn get_manual_review(&self, review_id: &str) -> Option<ManualReviewItem> {
        self.list_manual_reviews(None)
            .await
            .into_iter()
            .find(|r| r.review_id == review_id)
    }

    pub async fn decide_manual_review(
        &self,
        review_id: &str,
        decision: &str,
        note: Option<&str>,
        now_ms: u64,
    ) -> Option<ManualReviewItem> {
        let updated = match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                guard
                    .execute(
                        "UPDATE manual_reviews SET status = ?2, reviewer_note = ?3, decided_at_ms = ?4
                         WHERE review_id = ?1",
                        params![review_id, decision, note, now_ms as i64],
                    )
                    .unwrap_or(0)
            }
            DbBackend::Postgres(pool) => sqlx::query(
                "UPDATE manual_reviews SET status = $2, reviewer_note = $3, decided_at_ms = $4
                 WHERE review_id = $1",
            )
            .bind(review_id)
            .bind(decision)
            .bind(note)
            .bind(now_ms as i64)
            .execute(pool)
            .await
            .map(|r| r.rows_affected() as usize)
            .unwrap_or(0),
        };

        if updated == 0 {
            return None;
        }
        self.get_manual_review(review_id).await
    }

    pub async fn insert_handoff(&self, rec: &QrHandoffRecord) -> Result<(), String> {
        let res_str = rec
            .nfc_result_json
            .as_ref()
            .map(|v| serde_json::to_string(v).unwrap_or_default());
        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                guard
                    .execute(
                        "INSERT INTO qr_handoffs (handoff_token, session_id, tenant_id, status, nfc_result_json, attestation_jws, created_at_ms, expires_at_ms)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                        params![
                            rec.handoff_token,
                            rec.session_id,
                            rec.tenant_id,
                            rec.status,
                            res_str,
                            rec.attestation_jws,
                            rec.created_at_ms as i64,
                            rec.expires_at_ms as i64
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            }
            DbBackend::Postgres(pool) => {
                sqlx::query(
                    "INSERT INTO qr_handoffs (handoff_token, session_id, tenant_id, status, nfc_result_json, attestation_jws, created_at_ms, expires_at_ms)
                     VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
                )
                .bind(&rec.handoff_token)
                .bind(&rec.session_id)
                .bind(&rec.tenant_id)
                .bind(&rec.status)
                .bind(res_str)
                .bind(&rec.attestation_jws)
                .bind(rec.created_at_ms as i64)
                .bind(rec.expires_at_ms as i64)
                .execute(pool)
                .await
                .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    pub async fn get_handoff(&self, token: &str) -> Option<QrHandoffRecord> {
        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                guard
                    .query_row(
                        "SELECT handoff_token, session_id, tenant_id, status, nfc_result_json, attestation_jws, created_at_ms, expires_at_ms
                         FROM qr_handoffs WHERE handoff_token = ?1",
                        params![token],
                        |r| {
                            let res_str: Option<String> = r.get(4)?;
                            Ok(QrHandoffRecord {
                                handoff_token: r.get(0)?,
                                session_id: r.get(1)?,
                                tenant_id: r.get(2)?,
                                status: r.get(3)?,
                                nfc_result_json: res_str.and_then(|s| serde_json::from_str(&s).ok()),
                                attestation_jws: r.get(5)?,
                                created_at_ms: r.get::<_, i64>(6)? as u64,
                                expires_at_ms: r.get::<_, i64>(7)? as u64,
                            })
                        },
                    )
                    .optional()
                    .ok()
                    .flatten()
            }
            DbBackend::Postgres(pool) => sqlx::query(
                "SELECT handoff_token, session_id, tenant_id, status, nfc_result_json, attestation_jws, created_at_ms, expires_at_ms
                 FROM qr_handoffs WHERE handoff_token = $1",
            )
            .bind(token)
            .fetch_optional(pool)
            .await
            .ok()
            .flatten()
            .and_then(|r| {
                let res_str: Option<String> = r.try_get(4).ok().flatten();
                Some(QrHandoffRecord {
                    handoff_token: r.try_get(0).ok()?,
                    session_id: r.try_get(1).ok()?,
                    tenant_id: r.try_get(2).ok()?,
                    status: r.try_get(3).ok()?,
                    nfc_result_json: res_str.and_then(|s| serde_json::from_str(&s).ok()),
                    attestation_jws: r.try_get(5).ok().flatten(),
                    created_at_ms: r.try_get::<i64, _>(6).ok()? as u64,
                    expires_at_ms: r.try_get::<i64, _>(7).ok()? as u64,
                })
            }),
        }
    }

    pub async fn mark_handoff_scanned(&self, token: &str) -> bool {
        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                guard
                    .execute(
                        "UPDATE qr_handoffs SET status = 'mobile_scanned' WHERE handoff_token = ?1 AND status = 'waiting_mobile'",
                        params![token],
                    )
                    .unwrap_or(0)
                    > 0
            }
            DbBackend::Postgres(pool) => sqlx::query(
                "UPDATE qr_handoffs SET status = 'mobile_scanned' WHERE handoff_token = $1 AND status = 'waiting_mobile'",
            )
            .bind(token)
            .execute(pool)
            .await
            .map(|r| r.rows_affected() > 0)
            .unwrap_or(false),
        }
    }

    pub async fn complete_handoff_nfc(
        &self,
        token: &str,
        accepted: bool,
        nfc_result: &serde_json::Value,
        attestation_jws: Option<&str>,
    ) {
        let status = if accepted { "nfc_verified" } else { "nfc_rejected" };
        let res_str = serde_json::to_string(nfc_result).unwrap_or_default();
        match &self.backend {
            DbBackend::Sqlite(conn) => {
                let guard = conn.lock().unwrap();
                let _ = guard.execute(
                    "UPDATE qr_handoffs SET status = ?2, nfc_result_json = ?3, attestation_jws = ?4 WHERE handoff_token = ?1",
                    params![token, status, res_str, attestation_jws],
                );
            }
            DbBackend::Postgres(pool) => {
                let _ = sqlx::query(
                    "UPDATE qr_handoffs SET status = $2, nfc_result_json = $3, attestation_jws = $4 WHERE handoff_token = $1",
                )
                .bind(token)
                .bind(status)
                .bind(res_str)
                .bind(attestation_jws)
                .execute(pool)
                .await;
            }
        }
    }

    fn map_sqlite_tenant_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<TenantConfigRecord> {
        let mode_str: String = row.get(6)?;
        let default_pad_mode: PadRoutingMode =
            serde_json::from_str(&mode_str).unwrap_or(PadRoutingMode::ShadowEval);
        Ok(TenantConfigRecord {
            tenant_id: row.get(0)?,
            display_name: row.get(1)?,
            access_key: row.get(2)?,
            secret_key: row.get(3)?,
            rate_limit_rps: row.get::<_, u32>(4)?,
            require_hmac_auth: row.get::<_, i32>(5)? != 0,
            default_pad_mode,
            created_at_ms: row.get::<_, i64>(7)? as u64,
        })
    }

    fn map_pg_tenant_row(row: &sqlx::postgres::PgRow) -> Result<TenantConfigRecord, sqlx::Error> {
        let mode_str: String = row.try_get(6)?;
        let default_pad_mode: PadRoutingMode =
            serde_json::from_str(&mode_str).unwrap_or(PadRoutingMode::ShadowEval);
        Ok(TenantConfigRecord {
            tenant_id: row.try_get(0)?,
            display_name: row.try_get(1)?,
            access_key: row.try_get(2)?,
            secret_key: row.try_get(3)?,
            rate_limit_rps: row.try_get::<i32, _>(4)? as u32,
            require_hmac_auth: row.try_get::<i32, _>(5)? != 0,
            default_pad_mode,
            created_at_ms: row.try_get::<i64, _>(7)? as u64,
        })
    }

    fn map_sqlite_session_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<SessionRecord> {
        Ok(build_session_record(
            row.get(0)?,
            row.get(1)?,
            row.get(2)?,
            row.get(3)?,
            row.get(4)?,
            row.get(5)?,
            row.get(6)?,
            row.get(7)?,
            row.get(8)?,
            row.get(9)?,
            row.get::<_, i32>(10)? != 0,
            row.get::<_, i32>(11)? != 0,
            row.get(12)?,
        ))
    }

    fn map_pg_session_row(row: &sqlx::postgres::PgRow) -> Result<SessionRecord, sqlx::Error> {
        Ok(build_session_record(
            row.try_get(0)?,
            row.try_get(1)?,
            row.try_get(2)?,
            row.try_get(3)?,
            row.try_get(4)?,
            row.try_get(5)?,
            row.try_get(6)?,
            row.try_get(7)?,
            row.try_get(8)?,
            row.try_get(9)?,
            row.try_get::<i32, _>(10)? != 0,
            row.try_get::<i32, _>(11)? != 0,
            row.try_get(12)?,
        ))
    }

    fn map_sqlite_review_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<ManualReviewItem> {
        Ok(ManualReviewItem {
            review_id: r.get(0)?,
            session_id: r.get(1)?,
            tenant_id: r.get(2)?,
            customer_id: r.get(3)?,
            reason: r.get(4)?,
            status: r.get(5)?,
            reviewer_note: r.get(6)?,
            pad_score: r.get::<_, f64>(7)? as f32,
            face_match_score: r.get::<_, f64>(8)? as f32,
            duplicate_hits: serde_json::from_str(&r.get::<_, String>(9)?).unwrap_or_default(),
            audit_object_key: r.get(10)?,
            created_at_ms: r.get::<_, i64>(11)? as u64,
            decided_at_ms: r.get::<_, Option<i64>>(12)?.map(|v| v as u64),
        })
    }

    fn map_pg_review_row(r: &sqlx::postgres::PgRow) -> Result<ManualReviewItem, sqlx::Error> {
        Ok(ManualReviewItem {
            review_id: r.try_get(0)?,
            session_id: r.try_get(1)?,
            tenant_id: r.try_get(2)?,
            customer_id: r.try_get(3)?,
            reason: r.try_get(4)?,
            status: r.try_get(5)?,
            reviewer_note: r.try_get(6)?,
            pad_score: r.try_get::<f64, _>(7)? as f32,
            face_match_score: r.try_get::<f64, _>(8)? as f32,
            duplicate_hits: serde_json::from_str(&r.try_get::<String, _>(9)?).unwrap_or_default(),
            audit_object_key: r.try_get(10)?,
            created_at_ms: r.try_get::<i64, _>(11)? as u64,
            decided_at_ms: r.try_get::<Option<i64>, _>(12)?.map(|v| v as u64),
        })
    }
}

fn default_tenants() -> [(&'static str, &'static str, &'static str, &'static str, u32, i32, &'static str); 2] {
    [
        (
            "finco_vn_demo",
            "FINCO / Demo Sandbox Tenant",
            "vrd_ak_demo_public",
            "vrd_sk_demo_secret_2026",
            100,
            0,
            "\"in_house_only\"",
        ),
        (
            "bank_tier1_strict",
            "Tier-1 Commercial Bank (Strict HMAC)",
            "vrd_ak_bank_tier1",
            "vrd_sk_bank_tier1_secret_2026",
            250,
            1,
            "\"shadow_eval\"",
        ),
    ]
}

#[allow(clippy::too_many_arguments)]
fn build_session_record(
    session_id: String,
    tenant_id: String,
    flow_json: String,
    pad_json: String,
    transaction_id: Option<String>,
    customer_id: Option<String>,
    sk_hex: String,
    server_ephemeral_pk_hex: String,
    settings_json: String,
    flash_json: String,
    liveness_consumed: bool,
    document_verified: bool,
    extracted_id_number: Option<String>,
) -> SessionRecord {
    let mut sk = [0u8; 32];
    if let Ok(dec) = hex::decode(sk_hex) {
        if dec.len() == 32 {
            sk.copy_from_slice(&dec);
        }
    }
    SessionRecord {
        session_id,
        tenant_id,
        flow_type: serde_json::from_str(&flow_json).unwrap_or(FlowType::FaceOtp),
        pad_routing_mode: serde_json::from_str(&pad_json).unwrap_or(PadRoutingMode::ShadowEval),
        transaction_id,
        customer_id,
        server_ephemeral_sk: sk,
        server_ephemeral_pk_hex,
        client_settings: serde_json::from_str(&settings_json).unwrap_or_default(),
        flash_challenge: serde_json::from_str(&flash_json).unwrap(),
        liveness_consumed,
        document_verified,
        extracted_id_number,
    }
}
