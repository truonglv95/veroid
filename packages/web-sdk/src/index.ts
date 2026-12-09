import type {
  CreateSessionResponse,
  PadRoutingMode,
  VeroIdFlowType,
  VeroIdSdkConfig,
} from "@veroid/web-sdk-types";
import { YuNetEdgeDetector } from "./onnx/yunet-detector.js";
import { inspectCameraStreamSecurity, isNativeMediaPipelineIntact } from "./security/anti-injection.js";
import { AuditVideoRecorder } from "./security/audit-recorder.js";
import { registerVeroIdElements, VeroIdEkycElement } from "./ui/veroid-ekyc-element.js";
import { VoiceGuide } from "./ui/voice-guide.js";
import {
  ID1_WARP_HEIGHT,
  ID1_WARP_WIDTH,
  VeroIdEdgeWasmBridge,
} from "./wasm/edge-bridge.js";
import {
  scanQrPayloadFromCanvas,
  VeroIdEdgeWorkerClient,
} from "./worker/edge-worker-client.js";

registerVeroIdElements();

export class VeroID {
  private readonly config: Required<
    Pick<VeroIdSdkConfig, "gatewayUrl" | "wasmUrl" | "locale" | "enableVoice">
  > &
    VeroIdSdkConfig;

  constructor(config: VeroIdSdkConfig) {
    this.config = {
      wasmUrl: "/wasm/veroid_edge_core.wasm",
      locale: "vi",
      enableVoice: false,
      ...config,
    };
  }

  async createSession(params: {
    flowType: VeroIdFlowType;
    padRoutingMode?: PadRoutingMode;
    customerId?: string;
    transactionId?: string;
  }): Promise<CreateSessionResponse> {
    const resp = await fetch(`${this.config.gatewayUrl}/v1/sessions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        tenant_id: this.config.tenantId || "default_finco",
        flow_type: params.flowType,
        pad_routing_mode: params.padRoutingMode,
        customer_id: params.customerId,
        transaction_id: params.transactionId,
      }),
    });
    if (!resp.ok) {
      throw new Error(`Failed to create VeroID session: HTTP ${resp.status}`);
    }
    return (await resp.json()) as CreateSessionResponse;
  }

  mount(
    container: HTMLElement,
    options: {
      flowType?: VeroIdFlowType;
      padRoutingMode?: PadRoutingMode;
      customerId?: string;
      transactionId?: string;
    } = {}
  ): VeroIdEkycElement {
    registerVeroIdElements();
    const el = document.createElement("veroid-ekyc") as VeroIdEkycElement;
    el.setAttribute("gateway-url", this.config.gatewayUrl);
    el.setAttribute("wasm-url", this.config.wasmUrl);
    el.setAttribute("locale", this.config.locale);
    el.setAttribute("enable-voice", String(this.config.enableVoice));
    el.setAttribute("flow-type", options.flowType || "face_otp");
    el.setAttribute("pad-mode", options.padRoutingMode || "shadow_eval");
    if (options.customerId) el.setAttribute("customer-id", options.customerId);
    if (options.transactionId) el.setAttribute("transaction-id", options.transactionId);

    container.innerHTML = "";
    container.appendChild(el);
    return el;
  }
}

export {
  AuditVideoRecorder,
  ID1_WARP_HEIGHT,
  ID1_WARP_WIDTH,
  VeroIdEdgeWasmBridge,
  VeroIdEdgeWorkerClient,
  VeroIdEkycElement,
  VoiceGuide,
  YuNetEdgeDetector,
  inspectCameraStreamSecurity,
  isNativeMediaPipelineIntact,
  registerVeroIdElements,
  scanQrPayloadFromCanvas,
};
export type * from "@veroid/web-sdk-types";
