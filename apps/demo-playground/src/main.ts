import { VeroIdEdgeWasmBridge } from "@veroid/web-sdk";
import type { CreateSessionResponse } from "@veroid/web-sdk";

const GATEWAY_URL = "http://127.0.0.1:8080";
const WASM_URL = "/wasm/veroid_edge_core.wasm";

const widget = document.getElementById("veroidWidget");
const outputLog = document.getElementById("outputLog");
const flowSelect = document.getElementById("flowSelect") as HTMLSelectElement | null;
const padSelect = document.getElementById("padSelect") as HTMLSelectElement | null;
const custInput = document.getElementById("custInput") as HTMLInputElement | null;

const labWasm = new VeroIdEdgeWasmBridge();
let labSession: CreateSessionResponse | null = null;

flowSelect?.addEventListener("change", () => {
  widget?.setAttribute("flow-type", flowSelect.value);
});

padSelect?.addEventListener("change", () => {
  widget?.setAttribute("pad-mode", padSelect.value);
});

custInput?.addEventListener("input", () => {
  widget?.setAttribute("customer-id", custInput.value);
});

widget?.addEventListener("veroid-document-step", (event: Event) => {
  const custom = event as CustomEvent<unknown>;
  if (outputLog) {
    outputLog.textContent = `DOCUMENT STEP VERIFIED (ONNX VietOCR + SCRFD):\n${JSON.stringify(custom.detail, null, 2)}`;
  }
});

widget?.addEventListener("veroid-complete", (event: Event) => {
  const custom = event as CustomEvent<unknown>;
  if (outputLog) {
    outputLog.textContent = JSON.stringify(custom.detail, null, 2);
  }
});

widget?.addEventListener("veroid-error", (event: Event) => {
  const custom = event as CustomEvent<{ message: string }>;
  if (outputLog) {
    outputLog.textContent = `ERROR:\n${JSON.stringify(custom.detail, null, 2)}`;
  }
});

async function ensureLabSession(): Promise<CreateSessionResponse> {
  await labWasm.init(WASM_URL);
  if (labSession) return labSession;
  const resp = await fetch(`${GATEWAY_URL}/v1/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      tenant_id: "playground_onnx_lab",
      flow_type: "onboarding",
      pad_routing_mode: padSelect?.value || "shadow_eval",
      customer_id: custInput?.value || "cust_bank_001",
      transaction_id: `TXN_LAB_${Date.now()}`,
    }),
  });
  labSession = (await resp.json()) as CreateSessionResponse;
  return labSession;
}

async function fileToImageDataAndJpegB64(file: File): Promise<{
  b64: string;
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
}> {
  const bmp = await createImageBitmap(file);
  const canvas = document.createElement("canvas");
  canvas.width = bmp.width;
  canvas.height = bmp.height;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(bmp, 0, 0);
  const imgData = ctx.getImageData(0, 0, bmp.width, bmp.height);
  const b64 = canvas.toDataURL("image/jpeg", 0.95).split(",")[1] || "";
  return { b64, rgba: imgData.data, width: bmp.width, height: bmp.height };
}

const cccdInput = document.getElementById("labCccdFile") as HTMLInputElement | null;
const selfieInput = document.getElementById("labSelfieFile") as HTMLInputElement | null;

document.getElementById("uploadCccdTestBtn")?.addEventListener("click", () => cccdInput?.click());
document.getElementById("uploadSelfieTestBtn")?.addEventListener("click", () => selfieInput?.click());

cccdInput?.addEventListener("change", async () => {
  const file = cccdInput.files?.[0];
  if (!file || !outputLog) return;
  outputLog.textContent = "Đang chạy WASM Quality + X25519 ECDH -> PP-OCRv4 + VietOCR + SCRFD trên ảnh thật...";
  try {
    // Start a fresh session when uploading a new ID card so portrait cache binds cleanly
    labSession = null;
    const session = await ensureLabSession();
    const img = await fileToImageDataAndJpegB64(file);
    const quality = labWasm.analyzeFrameRgba(img.rgba, img.width, img.height);
    const sealed = labWasm.sealBundleEcdh(session.server_ephemeral_pk_hex, session.session_id, {
      session_id: session.session_id,
      document_type: "vn_cccd_chip",
      card_side: "front",
      image_b64: img.b64,
      quality_report: quality,
      camera_telemetry: {
        device_label: "playground_lab_upload",
        width: img.width,
        height: img.height,
        reported_fps: 30,
        measured_fps_jitter_ms: 0.5,
        has_hardware_exposure_caps: true,
        get_user_media_native_intact: true,
        webgl_renderer: "lab",
        suspected_virtual_camera: false,
        temporal_sensor_noise_stddev: 2.2,
      },
      client_timestamp_ms: Date.now(),
    });
    const res = await fetch(`${GATEWAY_URL}/v1/ekyc/document`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(sealed),
    });
    const data = await res.json();
    outputLog.textContent = `REAL ONNX DOCUMENT OCR & PORTRAIT EXTRACTION:\n${JSON.stringify(data, null, 2)}\n\n-> Bấm nút "2. Upload Ảnh Selfie" để so khớp khuôn mặt 1:1 với ảnh chân dung vừa trích xuất từ thẻ này!`;
  } catch (err) {
    outputLog.textContent = `Lab CCCD Error: ${String(err)}`;
  }
});

selfieInput?.addEventListener("change", async () => {
  const file = selfieInput.files?.[0];
  if (!file || !outputLog) return;
  outputLog.textContent = "Đang chạy SCRFD 2.5G + MiniFASNet-V2 PAD + AdaFace IR-50 (512-D) trên ảnh Selfie thật...";
  try {
    const session = await ensureLabSession();
    const img = await fileToImageDataAndJpegB64(file);
    const quality = labWasm.analyzeFrameRgba(img.rgba, img.width, img.height);
    const sealed = labWasm.sealBundleEcdh(session.server_ephemeral_pk_hex, session.session_id, {
      session_id: session.session_id,
      flow_type: "onboarding",
      customer_id: custInput?.value || "cust_bank_001",
      transaction_id: `TXN_LAB_${Date.now()}`,
      primary_frame_b64: img.b64,
      quality_report: quality,
      camera_telemetry: {
        device_label: "playground_lab_upload",
        width: img.width,
        height: img.height,
        reported_fps: 30,
        measured_fps_jitter_ms: 0.5,
        has_hardware_exposure_caps: true,
        get_user_media_native_intact: true,
        webgl_renderer: "lab",
        suspected_virtual_camera: false,
        temporal_sensor_noise_stddev: 2.2,
      },
      chromatic_samples: [],
      client_timestamp_ms: Date.now(),
    });
    const res = await fetch(`${GATEWAY_URL}/v1/face-auth/verify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(sealed),
    });
    const data = await res.json();
    // Session liveness is single-use (Anti-Replay); clear labSession so next test creates a new one
    labSession = null;
    outputLog.textContent = `REAL ONNX SELFIE VERIFICATION (MiniFASNet-V2 + AdaFace IR-50 512-D):\n${JSON.stringify(data, null, 2)}`;
  } catch (err) {
    labSession = null;
    outputLog.textContent = `Lab Selfie Error: ${String(err)}`;
  }
});

document.querySelectorAll<HTMLButtonElement>(".admin-bar button[data-ep]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const ep = btn.dataset.ep;
    if (!ep || !outputLog) return;
    try {
      const resp = await fetch(`${GATEWAY_URL}${ep}`);
      const data = await resp.json();
      outputLog.textContent = `GET ${ep} -> HTTP ${resp.status}\n${JSON.stringify(data, null, 2)}`;
    } catch (err) {
      outputLog.textContent = `Failed calling ${ep}: ${String(err)}`;
    }
  });
});
