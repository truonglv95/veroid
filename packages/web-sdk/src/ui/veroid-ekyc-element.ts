import type {
  CardSide,
  ChromaticReflectionSample,
  CreateSessionResponse,
  DetectedCardQuad,
  DocumentSubmissionBundle,
  DocumentType,
  DocumentVerifyResponse,
  EdgeDetectedFace,
  FaceAuthVerifyResponse,
  FrameQualityReport,
  HeadPoseEstimate,
  LivenessSubmissionBundle,
  PadRoutingMode,
  SupportedLocale,
  VeroIdFlowType,
} from "@veroid/web-sdk-types";
import { YuNetEdgeDetector } from "../onnx/yunet-detector.js";
import { inspectCameraStreamSecurity } from "../security/anti-injection.js";
import { AuditVideoRecorder } from "../security/audit-recorder.js";
import {
  ID1_WARP_HEIGHT,
  ID1_WARP_WIDTH,
  VeroIdEdgeWasmBridge,
} from "../wasm/edge-bridge.js";
import {
  scanQrPayloadFromCanvas,
  VeroIdEdgeWorkerClient,
} from "../worker/edge-worker-client.js";
import { VEROID_MESSAGES } from "./i18n.js";
import { VoiceGuide } from "./voice-guide.js";

interface BestFrameCandidate {
  score: number;
  quality: FrameQualityReport;
  jpegDataUrl: string;
  face: EdgeDetectedFace | null;
  pose: HeadPoseEstimate | null;
}

/**
 * `<veroid-ekyc>` Enterprise Shadow DOM Web Component (v0.4).
 * - Dynamic Edge Neural Face & 5-Landmark Tracking (`YuNet` ONNX Runtime Web) + 3D Head Pose (`Yaw/Pitch/Roll`)
 * - Dynamic 4-Corner Skewed ID Card Quad Tracking + Auto-Capture & Homography Rectification (`856x540`)
 * - Live SVG Polygon & Landmark Tracking Overlay
 */
export class VeroIdEkycElement extends HTMLElement {
  static get observedAttributes(): string[] {
    return [
      "gateway-url",
      "wasm-url",
      "face-model-url",
      "flow-type",
      "pad-mode",
      "locale",
      "customer-id",
      "transaction-id",
      "enable-voice",
    ];
  }

  private readonly shadow: ShadowRoot;
  private readonly wasmBridge = new VeroIdEdgeWasmBridge();
  private readonly workerClient = new VeroIdEdgeWorkerClient();
  private readonly yunetDetector = new YuNetEdgeDetector();
  private readonly auditRecorder = new AuditVideoRecorder();
  private readonly voiceGuide = new VoiceGuide();

  private stream: MediaStream | null = null;
  private activeSession: CreateSessionResponse | null = null;
  private rafId: number | null = null;
  private workerBusy = false;
  private isCapturingFlash = false;
  private isSubmittingDoc = false;
  private stableCardFrames = 0;
  private latestDetectedCorners: [[number, number], [number, number], [number, number], [number, number]] | null =
    null;
  private lastTemporalNoise = 2.4;
  private bestFrameRing: BestFrameCandidate[] = [];
  private onboardingStage: "front_doc" | "back_doc" | "selfie" = "selfie";
  private documentResults: DocumentVerifyResponse[] = [];

  constructor() {
    super();
    this.shadow = this.attachShadow({ mode: "open" });
  }

  connectedCallback(): void {
    this.voiceGuide.enabled = this.getAttribute("enable-voice") === "true";
    this.renderShell();
  }

  attributeChangedCallback(name: string): void {
    if (name === "flow-type" || name === "pad-mode" || name === "locale") {
      if (!this.stream) this.renderShell();
    }
    if (name === "enable-voice") {
      this.voiceGuide.enabled = this.getAttribute("enable-voice") === "true";
    }
  }

  disconnectedCallback(): void {
    this.stopCamera();
    this.workerClient.terminate();
  }

  private get gatewayUrl(): string {
    return this.getAttribute("gateway-url") || "http://127.0.0.1:8080";
  }

  private get wasmUrl(): string {
    return this.getAttribute("wasm-url") || "/wasm/veroid_edge_core.wasm";
  }

  private get faceModelUrl(): string {
    return (
      this.getAttribute("face-model-url") ||
      "/models/edge/face_detection_yunet_2023mar.onnx"
    );
  }

  private get flowType(): VeroIdFlowType {
    return (this.getAttribute("flow-type") as VeroIdFlowType) || "face_otp";
  }

  private get padMode(): PadRoutingMode {
    return (this.getAttribute("pad-mode") as PadRoutingMode) || "shadow_eval";
  }

  private get locale(): SupportedLocale {
    return (this.getAttribute("locale") as SupportedLocale) === "en" ? "en" : "vi";
  }

  private get docType(): DocumentType {
    return (this.getAttribute("document-type") as DocumentType) || "vn_cccd_chip";
  }

  private t(key: string): string {
    return VEROID_MESSAGES[this.locale][key] || key;
  }

  private renderShell(): void {
    const isOnboarding = this.flowType === "onboarding";
    this.onboardingStage = isOnboarding ? "front_doc" : "selfie";
    const title = isOnboarding ? this.t("title_onboarding") : this.t("title_face_otp");

    this.shadow.innerHTML = `
      <style>
        :host {
          --veroid-primary: #0f62fe;
          --veroid-surface: #0b1120;
          --veroid-border: rgba(148, 163, 184, 0.22);
          --veroid-radius: 20px;
          display: block;
          font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          color: #f8fafc;
          max-width: 460px;
        }
        .card {
          position: relative;
          background: var(--veroid-surface);
          border: 1px solid var(--veroid-border);
          border-radius: var(--veroid-radius);
          padding: 20px;
          overflow: hidden;
          box-shadow: 0 20px 45px rgba(2, 6, 23, 0.55);
          transition: background-color 80ms linear;
        }
        .header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          margin-bottom: 10px;
        }
        .brand { font-size: 15px; font-weight: 600; }
        .badge {
          font-size: 11px;
          font-weight: 600;
          padding: 3px 8px;
          border-radius: 999px;
          background: rgba(15, 98, 254, 0.18);
          color: #93c5fd;
          border: 1px solid rgba(59, 130, 246, 0.35);
        }
        .step-pill {
          font-size: 12px;
          color: #38bdf8;
          margin-bottom: 10px;
          font-weight: 500;
        }
        .viewport {
          position: relative;
          width: 100%;
          aspect-ratio: 4 / 3;
          background: #020617;
          border-radius: 14px;
          overflow: hidden;
          border: 2px solid rgba(148, 163, 184, 0.25);
        }
        video {
          width: 100%;
          height: 100%;
          object-fit: cover;
        }
        video.mirror, svg.mirror { transform: scaleX(-1); }
        svg.tracking-overlay {
          position: absolute;
          inset: 0;
          width: 100%;
          height: 100%;
          pointer-events: none;
        }
        .flash-ring {
          position: absolute;
          inset: 0;
          pointer-events: none;
          opacity: 0;
          mix-blend-mode: screen;
          transition: opacity 60ms linear;
        }
        .metrics {
          display: flex;
          gap: 8px;
          margin-top: 10px;
          font-size: 11px;
          color: #94a3b8;
          justify-content: space-between;
        }
        .status {
          margin-top: 10px;
          font-size: 13px;
          line-height: 1.45;
          text-align: center;
          min-height: 36px;
          color: #e2e8f0;
        }
        .btn-row {
          display: flex;
          gap: 8px;
          margin-top: 10px;
          flex-wrap: wrap;
        }
        .qr-panel {
          margin-top: 12px;
          padding: 12px;
          border-radius: 10px;
          background: rgba(15, 23, 42, 0.9);
          border: 1px solid rgba(56, 189, 248, 0.35);
          display: flex;
          gap: 12px;
          align-items: center;
        }
        .qr-uri {
          font-family: ui-monospace, monospace;
          font-size: 11px;
          color: #7dd3fc;
          word-break: break-all;
        }
        button {
          flex: 1;
          padding: 10px 14px;
          border: 0;
          border-radius: 10px;
          font-weight: 600;
          font-size: 13px;
          cursor: pointer;
        }
        button.primary { background: var(--veroid-primary); color: #fff; }
        button.secondary {
          background: rgba(148, 163, 184, 0.16);
          color: #e2e8f0;
          border: 1px solid rgba(148, 163, 184, 0.28);
        }
        button:disabled { opacity: 0.45; cursor: not-allowed; }
        .hidden { display: none !important; }
      </style>
      <div class="card" id="cardRoot">
        <div class="header">
          <div class="brand">${title}</div>
          <div class="badge" id="modeBadge">YuNet + WASM</div>
        </div>
        <div class="step-pill ${isOnboarding ? "" : "hidden"}" id="stepPill">${this.t("step_doc_front")}</div>
        <div class="viewport">
          <video id="videoEl" class="${isOnboarding ? "" : "mirror"}" playsinline muted autoplay></video>
          <svg id="trackingSvg" class="tracking-overlay ${isOnboarding ? "" : "mirror"}" viewBox="0 0 1280 720" preserveAspectRatio="xMidYMid slice"></svg>
          <div class="flash-ring" id="flashRing"></div>
        </div>
        <div class="metrics">
          <span id="sharpMetric">Blur: --</span>
          <span id="poseMetric">Pose: --</span>
          <span id="shieldMetric">Tracker: Idle</span>
        </div>
        <div class="status" id="statusText">${isOnboarding ? this.t("status_position_card_front") : this.t("status_position_face")}</div>
        <div class="btn-row">
          <button class="primary" id="startBtn">${this.t("btn_start")}</button>
          <button class="primary hidden" id="captureDocBtn">${this.t("btn_capture_card")}</button>
          <button class="secondary ${isOnboarding ? "" : "hidden"}" id="uploadDocBtn">${this.t("btn_upload_card")}</button>
          <button class="secondary ${isOnboarding ? "" : "hidden"}" id="qrNfcBtn">${this.t("btn_qr_nfc")}</button>
        </div>
        <div class="qr-panel hidden" id="qrHandoffPanel">
          <svg id="qrMatrixSvg" width="84" height="84" viewBox="0 0 21 21" style="background:#fff;padding:4px;border-radius:6px;flex-shrink:0;"></svg>
          <div>
            <div style="font-size:12px;font-weight:600;margin-bottom:4px;">Cross-Device NFC / RAR C06 Handoff</div>
            <div class="qr-uri" id="qrUriText">--</div>
          </div>
        </div>
        <input type="file" id="fileInput" accept="image/jpeg,image/png,image/webp" class="hidden" />
      </div>
    `;

    this.shadow.getElementById("startBtn")?.addEventListener("click", () => {
      void this.startFlow();
    });
    this.shadow.getElementById("captureDocBtn")?.addEventListener("click", () => {
      void this.captureCurrentDocumentStep();
    });
    const fileInput = this.shadow.getElementById("fileInput") as HTMLInputElement;
    this.shadow.getElementById("uploadDocBtn")?.addEventListener("click", () => {
      fileInput?.click();
    });
    this.shadow.getElementById("qrNfcBtn")?.addEventListener("click", () => {
      void this.startQrNfcHandoff();
    });
    fileInput?.addEventListener("change", () => {
      if (fileInput.files?.[0]) {
        void this.handleUploadedDocument(fileInput.files[0]);
      }
    });
  }

  private setStatus(msg: string, voiceKey?: string): void {
    const el = this.shadow.getElementById("statusText");
    if (el) el.textContent = msg;
    if (voiceKey) this.voiceGuide.speak(voiceKey, msg, this.locale);
  }

  private renderQrMatrixSvg(payload: string): string {
    const size = 21;
    let rects = "";
    let hash = 2166136261;
    for (let i = 0; i < payload.length; i++) {
      hash ^= payload.charCodeAt(i);
      hash = Math.imul(hash, 16777619);
    }
    const isFinder = (r: number, c: number) =>
      (r < 7 && c < 7) || (r < 7 && c >= size - 7) || (r >= size - 7 && c < 7);

    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        let dark = false;
        if (isFinder(r, c)) {
          const lr = r >= size - 7 ? r - (size - 7) : r;
          const lc = c >= size - 7 ? c - (size - 7) : c;
          dark = lr === 0 || lr === 6 || lc === 0 || lc === 6 || (lr >= 2 && lr <= 4 && lc >= 2 && lc <= 4);
        } else {
          const bit = ((hash >>> ((r * 7 + c * 13) & 31)) ^ (r * c + payload.charCodeAt((r + c) % payload.length))) & 1;
          dark = bit === 1;
        }
        if (dark) rects += `<rect x="${c}" y="${r}" width="1" height="1" fill="#0f172a"/>`;
      }
    }
    return rects;
  }

  private async startQrNfcHandoff(): Promise<void> {
    try {
      const session = await this.ensureSessionAndEngines();
      const res = await fetch(`${this.gatewayUrl}/v1/handoff/create`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: session.session_id,
          gateway_public_url: this.gatewayUrl,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const handoff = (await res.json()) as {
        handoff_token: string;
        qr_uri: string;
      };

      const panel = this.shadow.getElementById("qrHandoffPanel");
      const svg = this.shadow.getElementById("qrMatrixSvg");
      const uriEl = this.shadow.getElementById("qrUriText");
      panel?.classList.remove("hidden");
      if (svg) svg.innerHTML = this.renderQrMatrixSvg(handoff.qr_uri);
      if (uriEl) uriEl.textContent = handoff.qr_uri;
      this.setStatus(this.t("status_qr_waiting"));

      const poll = async () => {
        for (let attempt = 0; attempt < 90; attempt++) {
          await new Promise((r) => setTimeout(r, 1500));
          const stRes = await fetch(`${this.gatewayUrl}/v1/handoff/${handoff.handoff_token}/status`);
          if (!stRes.ok) continue;
          const st = (await stRes.json()) as {
            status: string;
            nfc_result_json?: Record<string, unknown>;
            attestation_jws?: string;
          };
          if (st.status === "mobile_scanned") {
            this.setStatus(this.t("status_qr_scanned"));
          } else if (st.status === "nfc_verified") {
            this.setStatus(this.t("status_nfc_verified"));
            this.dispatchEvent(
              new CustomEvent("veroid:nfc-verified", {
                detail: st,
                bubbles: true,
                composed: true,
              })
            );
            return;
          } else if (st.status === "nfc_rejected" || st.status === "expired") {
            this.setStatus(`NFC Handoff: ${st.status}`);
            return;
          }
        }
      };
      void poll();
    } catch (err) {
      this.setStatus(`QR Handoff error: ${(err as Error).message}`);
    }
  }

  private renderFaceTrackingSvg(
    w: number,
    h: number,
    face: EdgeDetectedFace | null,
    ready: boolean
  ): void {
    const svg = this.shadow.getElementById("trackingSvg");
    if (!svg) return;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    if (!face) {
      svg.innerHTML = `<ellipse cx="${w / 2}" cy="${h / 2}" rx="${w * 0.18}" ry="${h * 0.32}" fill="none" stroke="rgba(148,163,184,0.5)" stroke-width="3" stroke-dasharray="10 8" />`;
      return;
    }
    const color = ready ? "#22c55e" : "#38bdf8";
    const { x, y, width, height } = face.box;
    const dots = face.landmarks5pt
      .map(
        ([lx, ly]) =>
          `<circle cx="${lx.toFixed(1)}" cy="${ly.toFixed(1)}" r="4.5" fill="${color}" />`
      )
      .join("");
    svg.innerHTML = `
      <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${width.toFixed(1)}" height="${height.toFixed(1)}" rx="22" fill="none" stroke="${color}" stroke-width="4" />
      ${dots}
    `;
  }

  private renderCardQuadSvg(w: number, h: number, quad: DetectedCardQuad | null, ready: boolean): void {
    const svg = this.shadow.getElementById("trackingSvg");
    if (!svg) return;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    if (!quad || !quad.detected) {
      svg.innerHTML = `<rect x="${w * 0.12}" y="${h * 0.16}" width="${w * 0.76}" height="${h * 0.68}" rx="18" fill="none" stroke="rgba(148,163,184,0.45)" stroke-width="3" stroke-dasharray="12 8" />`;
      return;
    }
    const color = ready ? "#22c55e" : "#f59e0b";
    const pts = quad.corners.map(([cx, cy]) => `${cx.toFixed(1)},${cy.toFixed(1)}`).join(" ");
    const corners = quad.corners
      .map(
        ([cx, cy]) =>
          `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="7" fill="${color}" stroke="#020617" stroke-width="2" />`
      )
      .join("");
    svg.innerHTML = `
      <polygon points="${pts}" fill="rgba(34,197,94,0.08)" stroke="${color}" stroke-width="4" />
      ${corners}
    `;
  }

  private async ensureSessionAndEngines(): Promise<CreateSessionResponse> {
    await Promise.all([
      this.wasmBridge.init(this.wasmUrl),
      this.workerClient.init(this.wasmUrl),
      this.yunetDetector.init(this.faceModelUrl).catch(() => {
        // Non-fatal if faceModelUrl is offline in custom host environment
      }),
    ]);
    if (this.activeSession) return this.activeSession;

    const sessRes = await fetch(`${this.gatewayUrl}/v1/sessions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        tenant_id: this.getAttribute("tenant-id") || "finco_vn_demo",
        flow_type: this.flowType,
        pad_routing_mode: this.padMode,
        customer_id: this.getAttribute("customer-id") || "cust_demo_01",
        transaction_id: this.getAttribute("transaction-id") || `txn_${Date.now()}`,
        flash_color_steps: 6,
      }),
    });
    if (!sessRes.ok) {
      throw new Error(`Gateway session error: HTTP ${sessRes.status}`);
    }
    this.activeSession = (await sessRes.json()) as CreateSessionResponse;
    return this.activeSession;
  }

  async startFlow(): Promise<void> {
    const startBtn = this.shadow.getElementById("startBtn") as HTMLButtonElement;
    startBtn.disabled = true;
    this.activeSession = null;
    this.bestFrameRing = [];
    this.documentResults = [];
    this.stableCardFrames = 0;
    this.latestDetectedCorners = null;
    this.isCapturingFlash = false;
    this.isSubmittingDoc = false;

    try {
      this.setStatus(this.t("status_initializing"));
      const session = await this.ensureSessionAndEngines();

      const facingMode =
        this.flowType === "onboarding" && this.onboardingStage !== "selfie"
          ? { ideal: "environment" }
          : "user";

      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode,
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      });

      const video = this.shadow.getElementById("videoEl") as HTMLVideoElement;
      video.srcObject = this.stream;
      await video.play();

      if (session.client_settings.enable_audit_video) {
        this.auditRecorder.start(this.stream);
      }

      const telemetry = inspectCameraStreamSecurity(this.stream);
      const shieldEl = this.shadow.getElementById("shieldMetric");
      if (shieldEl) {
        shieldEl.textContent = telemetry.suspected_virtual_camera
          ? "Anti-Cam: BLOCKED"
          : this.yunetDetector.isReady
            ? "YuNet ONNX: Active"
            : "WASM Edge: Active";
      }

      if (this.flowType === "onboarding" && this.onboardingStage !== "selfie") {
        startBtn.classList.add("hidden");
        this.shadow.getElementById("captureDocBtn")?.classList.remove("hidden");
        this.setStatus(this.t("status_position_card_front"), "card_front");
      } else {
        this.setStatus(this.t("status_position_face"), "pos_face");
      }

      this.runDynamicTrackingLoop(video, session);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.setStatus(`Error: ${message}`);
      startBtn.disabled = false;
      this.dispatchEvent(new CustomEvent("veroid-error", { detail: { message } }));
    }
  }

  private runDynamicTrackingLoop(
    video: HTMLVideoElement,
    session: CreateSessionResponse
  ): void {
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;

    const sharpEl = this.shadow.getElementById("sharpMetric");
    const poseEl = this.shadow.getElementById("poseMetric");
    const ringTarget = Math.max(3, session.client_settings.best_frame_ring_size || 4);

    const tick = (): void => {
      if (!this.stream || this.isCapturingFlash) return;

      if (!this.workerBusy && !this.isSubmittingDoc && video.videoWidth > 0) {
        this.workerBusy = true;
        const w = video.videoWidth;
        const h = video.videoHeight;
        canvas.width = w;
        canvas.height = h;
        ctx.drawImage(video, 0, 0, w, h);
        const imageData = ctx.getImageData(0, 0, w, h);
        const isSelfieStage = this.onboardingStage === "selfie";

        void (async () => {
          try {
            let primaryFace: EdgeDetectedFace | null = null;
            let pose: HeadPoseEstimate | null = null;
            let faceCount = 1;

            if (isSelfieStage && this.yunetDetector.isReady) {
              const faces = await this.yunetDetector.detectRgba(imageData.data, w, h);
              faceCount = faces.length;
              primaryFace = faces[0] || null;
              if (primaryFace) {
                pose = this.wasmBridge.estimateHeadPose(primaryFace.landmarks5pt);
                if (poseEl) {
                  poseEl.textContent = `Yaw:${pose.yaw_deg.toFixed(0)}° Pitch:${pose.pitch_deg.toFixed(0)}°`;
                }
              } else if (poseEl) {
                poseEl.textContent = "Face: None";
              }
            }

            const faceBoxForWasm = primaryFace
              ? {
                  x: Math.round(primaryFace.box.x),
                  y: Math.round(primaryFace.box.y),
                  width: Math.round(primaryFace.box.width),
                  height: Math.round(primaryFace.box.height),
                }
              : isSelfieStage
                ? {
                    x: Math.floor(w * 0.31),
                    y: Math.floor(h * 0.15),
                    width: Math.floor(w * 0.38),
                    height: Math.floor(h * 0.65),
                  }
                : undefined;

            const { quality, temporalNoise, cardQuad } =
              await this.workerClient.analyzeFrameOffThread(
                imageData.data,
                w,
                h,
                faceBoxForWasm,
                !isSelfieStage
              );

            this.lastTemporalNoise = temporalNoise;
            if (sharpEl) sharpEl.textContent = `Blur: ${quality.laplacian_blur_score.toFixed(0)}`;

            if (isSelfieStage) {
              // Dynamic Neural Face Tracking + 3D Head Pose Gate
              if (this.yunetDetector.isReady && faceCount === 0) {
                this.bestFrameRing = [];
                this.renderFaceTrackingSvg(w, h, null, false);
                this.setStatus(this.t("err_no_face"), "no_face");
              } else if (this.yunetDetector.isReady && faceCount > 1) {
                this.bestFrameRing = [];
                this.renderFaceTrackingSvg(w, h, primaryFace, false);
                this.setStatus(this.t("err_multiple_faces"), "multiple_faces");
              } else if (pose && !pose.is_frontal) {
                this.bestFrameRing = [];
                this.renderFaceTrackingSvg(w, h, primaryFace, false);
                this.setStatus(this.t("err_not_frontal_face"), "not_frontal_face");
              } else if (quality.ibeta_l2_frame_ready) {
                this.renderFaceTrackingSvg(w, h, primaryFace, true);
                const score =
                  quality.laplacian_blur_score / (1 + 30 * quality.specular_glare_ratio);
                this.bestFrameRing.push({
                  score,
                  quality,
                  jpegDataUrl: canvas.toDataURL("image/jpeg", 0.95),
                  face: primaryFace,
                  pose,
                });
                if (this.bestFrameRing.length >= ringTarget && !this.isCapturingFlash) {
                  this.isCapturingFlash = true;
                  void this.executeFlashAndSubmit(video, canvas, ctx, session);
                }
              } else {
                this.bestFrameRing = [];
                this.renderFaceTrackingSvg(w, h, primaryFace, false);
                if (quality.rejection_reason) {
                  this.setStatus(
                    this.t(`err_${quality.rejection_reason}`),
                    quality.rejection_reason
                  );
                }
              }
            } else {
              // Dynamic 4-Corner Skewed ID Card Tracking & Auto-Capture
              if (cardQuad?.detected) {
                this.latestDetectedCorners = cardQuad.corners;
                if (poseEl) {
                  poseEl.textContent = `Tilt:${cardQuad.top_tilt_deg.toFixed(0)}° (${(cardQuad.occupancy_ratio * 100).toFixed(0)}%)`;
                }
              }
              const cardReady = Boolean(
                cardQuad?.is_ready_to_capture && quality.is_sharp && quality.is_glare_free
              );
              this.renderCardQuadSvg(w, h, cardQuad, cardReady);

              if (cardReady && cardQuad) {
                this.stableCardFrames += 1;
                if (this.stableCardFrames >= 5 && !this.isSubmittingDoc) {
                  this.isSubmittingDoc = true;
                  this.stableCardFrames = 0;
                  await this.processAndSubmitDocumentCanvas(canvas, cardQuad.corners);
                  this.isSubmittingDoc = false;
                }
              } else {
                this.stableCardFrames = 0;
                const reason = cardQuad?.guidance_code || quality.rejection_reason;
                if (reason) {
                  this.setStatus(this.t(`err_${reason}`), reason);
                }
              }
            }
          } finally {
            this.workerBusy = false;
          }
        })();
      }

      this.rafId = requestAnimationFrame(tick);
    };

    this.rafId = requestAnimationFrame(tick);
  }

  private async captureCurrentDocumentStep(): Promise<void> {
    const video = this.shadow.getElementById("videoEl") as HTMLVideoElement;
    if (!video || !video.videoWidth || this.isSubmittingDoc) return;
    this.isSubmittingDoc = true;
    try {
      const canvas = document.createElement("canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) return;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      await this.processAndSubmitDocumentCanvas(canvas, this.latestDetectedCorners || undefined);
    } finally {
      this.isSubmittingDoc = false;
    }
  }

  private async handleUploadedDocument(file: File): Promise<void> {
    this.setStatus(this.t("status_initializing"));
    await this.ensureSessionAndEngines();
    const bitmap = await createImageBitmap(file);
    const canvas = document.createElement("canvas");
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    ctx.drawImage(bitmap, 0, 0);
    await this.processAndSubmitDocumentCanvas(canvas);
  }

  private async processAndSubmitDocumentCanvas(
    canvas: HTMLCanvasElement,
    explicitCorners?: [[number, number], [number, number], [number, number], [number, number]]
  ): Promise<void> {
    const session = await this.ensureSessionAndEngines();
    const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
    const w = canvas.width;
    const h = canvas.height;
    const imgData = ctx.getImageData(0, 0, w, h);

    const quality = this.wasmBridge.analyzeFrameRgba(imgData.data, w, h);

    // Dynamically detect skewed 4 corners in WASM if not already tracked!
    let corners = explicitCorners || null;
    if (!corners) {
      const detected = this.wasmBridge.detectIdCardQuad(imgData.data, w, h);
      if (detected.detected) {
        corners = detected.corners;
      }
    }

    let warpedB64: string | null = null;
    if (corners) {
      const warpedRgba = this.wasmBridge.warpIdCardRgba(imgData.data, w, h, corners);
      if (warpedRgba) {
        const warpCanvas = document.createElement("canvas");
        warpCanvas.width = ID1_WARP_WIDTH;
        warpCanvas.height = ID1_WARP_HEIGHT;
        const wCtx = warpCanvas.getContext("2d");
        if (wCtx) {
          const clamped = new Uint8ClampedArray(warpedRgba.length);
          clamped.set(warpedRgba);
          wCtx.putImageData(new ImageData(clamped, ID1_WARP_WIDTH, ID1_WARP_HEIGHT), 0, 0);
          warpedB64 = warpCanvas.toDataURL("image/jpeg", 0.94).split(",")[1] || null;
        }
      }
    }

    const qrPayload = await scanQrPayloadFromCanvas(canvas);
    const side: CardSide = this.onboardingStage === "front_doc" ? "front" : "back";
    const fullB64 = canvas.toDataURL("image/jpeg", 0.94).split(",")[1] || "";

    const telemetry = this.stream
      ? inspectCameraStreamSecurity(this.stream, 0, this.lastTemporalNoise)
      : {
          device_label: "device_file_upload",
          width: w,
          height: h,
          reported_fps: 0,
          measured_fps_jitter_ms: 0,
          has_hardware_exposure_caps: true,
          get_user_media_native_intact: true,
          webgl_renderer: "upload",
          suspected_virtual_camera: false,
          temporal_sensor_noise_stddev: 2.0,
        };

    const docBundle: DocumentSubmissionBundle = {
      session_id: session.session_id,
      document_type: this.docType,
      card_side: side,
      image_b64: fullB64,
      warped_card_b64: warpedB64,
      detected_corners: corners,
      qr_raw_payload: qrPayload,
      quality_report: quality,
      camera_telemetry: telemetry,
      client_timestamp_ms: Date.now(),
    };

    const sealedDoc = this.wasmBridge.sealBundleEcdh(
      session.server_ephemeral_pk_hex,
      session.session_id,
      docBundle
    );

    const res = await fetch(`${this.gatewayUrl}/v1/ekyc/document`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(sealedDoc),
    });
    const docResult = (await res.json()) as DocumentVerifyResponse;
    this.documentResults.push(docResult);
    this.dispatchEvent(new CustomEvent("veroid-document-step", { detail: { side, docResult } }));

    const stepPill = this.shadow.getElementById("stepPill");
    if (this.onboardingStage === "front_doc") {
      this.onboardingStage = "back_doc";
      this.latestDetectedCorners = null;
      if (stepPill) stepPill.textContent = this.t("step_doc_back");
      this.setStatus(this.t("status_position_card_back"), "card_back");
    } else {
      this.onboardingStage = "selfie";
      if (stepPill) stepPill.textContent = this.t("step_selfie");
      (this.shadow.getElementById("videoEl") as HTMLVideoElement)?.classList.add("mirror");
      this.shadow.getElementById("trackingSvg")?.classList.add("mirror");
      this.shadow.getElementById("captureDocBtn")?.classList.add("hidden");
      this.shadow.getElementById("uploadDocBtn")?.classList.add("hidden");
      this.setStatus(this.t("status_position_face"), "pos_face");

      if (!this.stream) {
        const startBtn = this.shadow.getElementById("startBtn") as HTMLButtonElement;
        startBtn.classList.remove("hidden");
        startBtn.disabled = false;
      }
    }
  }

  private async executeFlashAndSubmit(
    video: HTMLVideoElement,
    canvas: HTMLCanvasElement,
    ctx: CanvasRenderingContext2D,
    session: CreateSessionResponse
  ): Promise<void> {
    this.setStatus(this.t("status_flashing"), "flashing");
    const cardRoot = this.shadow.getElementById("cardRoot") as HTMLElement;
    const flashRing = this.shadow.getElementById("flashRing") as HTMLElement;

    this.bestFrameRing.sort((a, b) => b.score - a.score);
    const peak = this.bestFrameRing[0];
    const primaryFrameB64 = peak.jpegDataUrl.split(",")[1] || "";

    // Sample 5 anatomical chromatic zones directly from the tracked YuNet face bounding box!
    const faceBox = peak.face
      ? {
          x: Math.round(peak.face.box.x),
          y: Math.round(peak.face.box.y),
          width: Math.round(peak.face.box.width),
          height: Math.round(peak.face.box.height),
        }
      : {
          x: Math.floor(canvas.width * 0.31),
          y: Math.floor(canvas.height * 0.15),
          width: Math.floor(canvas.width * 0.38),
          height: Math.floor(canvas.height * 0.65),
        };

    const chromaticSamples: ChromaticReflectionSample[] = [];
    flashRing.style.opacity = "0.65";

    for (let i = 0; i < session.flash_challenge.colors.length; i++) {
      const [r, g, b] = session.flash_challenge.colors[i];
      const cssColor = `rgb(${r}, ${g}, ${b})`;
      cardRoot.style.backgroundColor = cssColor;
      flashRing.style.background = `radial-gradient(circle, transparent 34%, ${cssColor} 96%)`;

      await new Promise((resolve) =>
        setTimeout(resolve, session.flash_challenge.step_duration_ms)
      );

      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const frame = ctx.getImageData(0, 0, canvas.width, canvas.height);
      chromaticSamples.push(
        this.wasmBridge.sampleChromatic5Region(
          frame.data,
          canvas.width,
          canvas.height,
          faceBox,
          i,
          [r, g, b]
        )
      );
    }

    flashRing.style.opacity = "0";
    cardRoot.style.backgroundColor = "";

    this.setStatus(this.t("status_verifying"));
    const auditVideoB64 = await this.auditRecorder.stopAndEncodeBase64();

    const telemetry = this.stream
      ? inspectCameraStreamSecurity(this.stream, 0, this.lastTemporalNoise)
      : {
          device_label: "closed",
          width: canvas.width,
          height: canvas.height,
          reported_fps: 30,
          measured_fps_jitter_ms: 0,
          has_hardware_exposure_caps: false,
          get_user_media_native_intact: false,
          webgl_renderer: "unknown",
          suspected_virtual_camera: true,
          temporal_sensor_noise_stddev: 0,
        };

    const bundle: LivenessSubmissionBundle = {
      session_id: session.session_id,
      flow_type: session.flow_type,
      transaction_id: this.getAttribute("transaction-id"),
      customer_id: this.getAttribute("customer-id") || "cust_demo_01",
      primary_frame_b64: primaryFrameB64,
      landmarks_5pt: peak.face?.landmarks5pt ?? null,
      head_pose: peak.pose,
      audit_video_webm_b64: auditVideoB64,
      quality_report: peak.quality,
      camera_telemetry: telemetry,
      flash_nonce_id: session.flash_challenge.nonce_id,
      chromatic_samples: chromaticSamples,
      client_timestamp_ms: Date.now(),
    };

    const sealedEnvelope = this.wasmBridge.sealBundleEcdh(
      session.server_ephemeral_pk_hex,
      session.session_id,
      bundle
    );

    this.stopCamera();

    const verifyRes = await fetch(`${this.gatewayUrl}/v1/face-auth/verify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(sealedEnvelope),
    });

    const result = (await verifyRes.json()) as FaceAuthVerifyResponse;
    if (result.verified) {
      this.setStatus(
        `${this.t("status_verified")} (PAD: ${result.biometric_result.pad_score} via ${result.biometric_result.pad_provider_used})`,
        "verified"
      );
    } else {
      this.setStatus(
        `Rejected: ${result.biometric_result.reason || "verification_failed"}`,
        "rejected"
      );
    }

    const startBtn = this.shadow.getElementById("startBtn") as HTMLButtonElement;
    startBtn.classList.remove("hidden");
    startBtn.disabled = false;
    this.dispatchEvent(
      new CustomEvent("veroid-complete", {
        detail: {
          faceAuth: result,
          documents: this.documentResults,
        },
      })
    );
  }

  stopCamera(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
  }
}

export function registerVeroIdElements(tagName = "veroid-ekyc"): void {
  if (typeof customElements !== "undefined" && !customElements.get(tagName)) {
    customElements.define(tagName, VeroIdEkycElement);
  }
}
