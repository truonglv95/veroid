const GATEWAY_URL = "http://127.0.0.1:8080";

interface ReviewItem {
  review_id: string;
  session_id: string;
  tenant_id: string;
  customer_id: string | null;
  reason: string;
  status: string;
  pad_score: number;
  face_match_score: number;
  duplicate_hits: string[];
  audit_object_key: string | null;
}

interface TenantItem {
  tenant_id: string;
  display_name: string;
  access_key: string;
  rate_limit_rps: number;
  require_hmac_auth: boolean;
  default_pad_mode: string;
}

let activeReviewId: string | null = null;
const logEl = document.getElementById("adminLog");

function writeLog(title: string, payload: unknown): void {
  if (logEl) {
    logEl.textContent = `${title}\n${JSON.stringify(payload, null, 2)}`;
  }
}

async function refreshDashboard(): Promise<void> {
  try {
    const [reviewsRes, tenantsRes, billingRes, shadowRes, modelsRes] = await Promise.all([
      fetch(`${GATEWAY_URL}/v1/admin/reviews`).then((r) => r.json()),
      fetch(`${GATEWAY_URL}/v1/admin/tenants`).then((r) => r.json()),
      fetch(`${GATEWAY_URL}/v1/admin/billing/summary`).then((r) => r.json()),
      fetch(`${GATEWAY_URL}/v1/admin/pad/shadow-stats`).then((r) => r.json()),
      fetch(`${GATEWAY_URL}/v1/admin/models/status`).then((r) => r.json()),
    ]);

    const items = (reviewsRes.items || []) as ReviewItem[];
    const pendingCount = items.filter((i) => i.status === "pending").length;
    document.getElementById("kpiPending")!.textContent = String(pendingCount);

    const qd = modelsRes.qdrant || {};
    document.getElementById("kpiVectors")!.textContent = `${qd.customers_vectors_count ?? 0} / ${qd.watchlist_vectors_count ?? 0}`;
    document.getElementById("kpiShadow")!.textContent = `${((shadowRes.agreement_rate ?? 1) * 100).toFixed(0)}% (${shadowRes.total_shadow_runs ?? 0})`;
    document.getElementById("kpiBilling")!.textContent = String(billingRes.total_ledger_events ?? 0);

    const reviewsTbody = document.getElementById("reviewsTbody")!;
    reviewsTbody.innerHTML = items
      .map(
        (it) => `
        <tr>
          <td><code>${it.review_id.slice(0, 12)}</code></td>
          <td>${it.tenant_id}<br/><small style="color:#94a3b8">${it.customer_id || "-"}</small></td>
          <td>${it.reason}</td>
          <td>${it.pad_score.toFixed(2)} / ${it.face_match_score.toFixed(2)}</td>
          <td><span class="pill ${it.status}">${it.status}</span></td>
          <td><button class="ghost" data-inspect="${it.review_id}">Xem bằng chứng</button></td>
        </tr>
      `
      )
      .join("");

    reviewsTbody.querySelectorAll<HTMLButtonElement>("button[data-inspect]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rid = btn.dataset.inspect;
        if (rid) void inspectEvidence(rid);
      });
    });

    const tenants = (tenantsRes.tenants || []) as TenantItem[];
    document.getElementById("tenantsTbody")!.innerHTML = tenants
      .map(
        (t) => `
        <tr>
          <td><strong>${t.tenant_id}</strong><br/><small style="color:#94a3b8">${t.display_name}</small></td>
          <td><code>${t.access_key}</code></td>
          <td>${t.require_hmac_auth ? "Strict HMAC" : "Public SDK"}</td>
          <td>${t.rate_limit_rps} RPS</td>
          <td>${t.default_pad_mode}</td>
        </tr>
      `
      )
      .join("");
  } catch (err) {
    writeLog("Không thể kết nối Gateway :8080", String(err));
  }
}

async function inspectEvidence(reviewId: string): Promise<void> {
  activeReviewId = reviewId;
  const box = document.getElementById("evidenceInspector")!;
  const img = document.getElementById("evidenceImg") as HTMLImageElement;
  const title = document.getElementById("evidenceTitle")!;
  title.textContent = `Đang giải mã AES-256-GCM bằng chứng cho ${reviewId}...`;
  box.style.display = "block";

  const resp = await fetch(`${GATEWAY_URL}/v1/admin/reviews/${reviewId}/evidence`);
  const data = await resp.json();
  if (resp.ok && data.primary_frame_b64) {
    title.textContent = `Bằng chứng phiên ${data.session_id} (KH: ${data.customer_id || "-"})`;
    img.src = `data:image/jpeg;base64,${data.primary_frame_b64}`;
  } else {
    writeLog(`Lỗi tải bằng chứng ${reviewId}`, data);
  }
}

async function submitReviewDecision(decision: "approved" | "rejected"): Promise<void> {
  if (!activeReviewId) return;
  const note = (document.getElementById("reviewerNoteInput") as HTMLInputElement).value;
  const resp = await fetch(`${GATEWAY_URL}/v1/admin/reviews/${activeReviewId}/decide`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ decision, reviewer_note: note }),
  });
  const data = await resp.json();
  writeLog(`Đã cập nhật quyết định hậu kiểm (${decision}):`, data);
  await refreshDashboard();
}

document.getElementById("approveBtn")?.addEventListener("click", () => void submitReviewDecision("approved"));
document.getElementById("rejectBtn")?.addEventListener("click", () => void submitReviewDecision("rejected"));
document.getElementById("refreshAllBtn")?.addEventListener("click", () => void refreshDashboard());

document.getElementById("createTenantBtn")?.addEventListener("click", async () => {
  const tenantId = (document.getElementById("newTenantId") as HTMLInputElement).value.trim();
  const displayName = (document.getElementById("newTenantName") as HTMLInputElement).value.trim();
  const rps = Number((document.getElementById("newTenantRps") as HTMLInputElement).value || "100");
  const pad = (document.getElementById("newTenantPad") as HTMLSelectElement).value;
  if (!tenantId || !displayName) return;

  const resp = await fetch(`${GATEWAY_URL}/v1/admin/tenants`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      tenant_id: tenantId,
      display_name: displayName,
      rate_limit_rps: rps,
      require_hmac_auth: true,
      default_pad_mode: pad,
    }),
  });
  const data = await resp.json();
  writeLog("Đã cấp cặp khóa API Key & Secret Key (Lưu lại secret_key_once ngay!):", data);
  await refreshDashboard();
});

document.getElementById("enrollWatchlistBtn")?.addEventListener("click", async () => {
  const tenantId = (document.getElementById("wlTenant") as HTMLInputElement).value.trim();
  const suspectId = (document.getElementById("wlSuspectId") as HTMLInputElement).value.trim();
  const fileInput = document.getElementById("wlFile") as HTMLInputElement;
  const file = fileInput.files?.[0];
  if (!suspectId || !file) return;

  const buf = await file.arrayBuffer();
  let binary = "";
  const bytes = new Uint8Array(buf);
  for (let i = 0; i < bytes.byteLength; i++) binary += String.fromCharCode(bytes[i]);
  const b64 = btoa(binary);

  const resp = await fetch(`${GATEWAY_URL}/v1/admin/watchlist/enroll`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      tenant_id: tenantId,
      suspect_id: suspectId,
      label: "fraud_watchlist_portal",
      image_b64: b64,
    }),
  });
  const data = await resp.json();
  writeLog("Đã trích AdaFace 512-D & lưu vào Qdrant Fraud Watchlist:", data);
  await refreshDashboard();
});

void refreshDashboard();
