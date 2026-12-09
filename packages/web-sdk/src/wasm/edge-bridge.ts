import type {
  ChromaticReflectionSample,
  DetectedCardQuad,
  DocumentSubmissionBundle,
  FrameQualityReport,
  HeadPoseEstimate,
  LivenessSubmissionBundle,
  SealedEnvelope,
} from "@veroid/web-sdk-types";

interface VeroIdWasmExports extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  veroid_alloc(size: number): number;
  veroid_dealloc(ptr: number, cap: number): void;
  veroid_result_ptr(): number;
  veroid_result_len(): number;
  veroid_wasm_analyze_rgba(
    rgbaPtr: number,
    rgbaLen: number,
    width: number,
    height: number,
    faceX: number,
    faceY: number,
    faceW: number,
    faceH: number
  ): number;
  veroid_wasm_sample_chromatic_5region(
    rgbaPtr: number,
    rgbaLen: number,
    width: number,
    height: number,
    faceX: number,
    faceY: number,
    faceW: number,
    faceH: number,
    stepIndex: number,
    expR: number,
    expG: number,
    expB: number,
    capturedAtMs: number
  ): number;
  veroid_wasm_estimate_head_pose(pts10Ptr: number): number;
  veroid_wasm_temporal_noise(currPtr: number, prevPtr: number, len: number): number;
  veroid_wasm_detect_id_card(
    rgbaPtr: number,
    rgbaLen: number,
    width: number,
    height: number
  ): number;
  veroid_wasm_warp_id_card(
    rgbaPtr: number,
    rgbaLen: number,
    srcWidth: number,
    srcHeight: number,
    corners8Ptr: number
  ): number;
  veroid_wasm_seal_ecdh_json(
    clientSk32Ptr: number,
    serverPkHexPtr: number,
    serverPkHexLen: number,
    nonce12Ptr: number,
    sessionIdPtr: number,
    sessionIdLen: number,
    payloadJsonPtr: number,
    payloadJsonLen: number
  ): number;
  veroid_wasm_seal_liveness_json(
    keyHexPtr: number,
    keyHexLen: number,
    hmacPtr: number,
    hmacLen: number,
    nonce12Ptr: number,
    bundleJsonPtr: number,
    bundleJsonLen: number
  ): number;
}

export interface FaceBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export const ID1_WARP_WIDTH = 856;
export const ID1_WARP_HEIGHT = 540;

/**
 * High-speed Linear-Memory Bridge to `veroid_edge_core.wasm` (Rust 2024 Edition).
 * Supports X25519 ECDH zero-key-exposure sealing, 4-point Homography ID card rectification,
 * 5-region 3D chromatic sampling, 3D Euler head pose, and temporal CMOS noise forensics.
 */
export class VeroIdEdgeWasmBridge {
  private exports: VeroIdWasmExports | null = null;
  private readonly encoder = new TextEncoder();
  private readonly decoder = new TextDecoder();

  async init(wasmUrl: string): Promise<void> {
    if (this.exports) return;
    const response = await fetch(wasmUrl);
    if (!response.ok) {
      throw new Error(`Failed to fetch VeroID Edge WASM from ${wasmUrl}: HTTP ${response.status}`);
    }
    const instantiated = WebAssembly.instantiateStreaming
      ? await WebAssembly.instantiateStreaming(response, {})
      : await WebAssembly.instantiate(await response.arrayBuffer(), {});

    this.exports = instantiated.instance.exports as VeroIdWasmExports;
  }

  get isReady(): boolean {
    return this.exports !== null;
  }

  private readResultJson<T>(): T {
    if (!this.exports) throw new Error("VeroID WASM core not initialized");
    const ptr = this.exports.veroid_result_ptr();
    const len = this.exports.veroid_result_len();
    const view = new Uint8Array(this.exports.memory.buffer, ptr, len);
    return JSON.parse(this.decoder.decode(view)) as T;
  }

  analyzeFrameRgba(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    faceBox?: FaceBox
  ): FrameQualityReport {
    if (!this.exports) throw new Error("VeroID WASM core not initialized");
    const len = rgba.byteLength;
    const ptr = this.exports.veroid_alloc(len);
    try {
      new Uint8Array(this.exports.memory.buffer, ptr, len).set(rgba);
      this.exports.veroid_wasm_analyze_rgba(
        ptr,
        len,
        width,
        height,
        faceBox?.x ?? 0,
        faceBox?.y ?? 0,
        faceBox?.width ?? 0,
        faceBox?.height ?? 0
      );
      return this.readResultJson<FrameQualityReport>();
    } finally {
      this.exports.veroid_dealloc(ptr, len);
    }
  }

  sampleChromatic5Region(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    faceBox: FaceBox,
    stepIndex: number,
    expectedRgb: [number, number, number],
    capturedAtMs = Date.now()
  ): ChromaticReflectionSample {
    if (!this.exports) throw new Error("VeroID WASM core not initialized");
    const len = rgba.byteLength;
    const ptr = this.exports.veroid_alloc(len);
    try {
      new Uint8Array(this.exports.memory.buffer, ptr, len).set(rgba);
      this.exports.veroid_wasm_sample_chromatic_5region(
        ptr,
        len,
        width,
        height,
        faceBox.x,
        faceBox.y,
        faceBox.width,
        faceBox.height,
        stepIndex,
        expectedRgb[0],
        expectedRgb[1],
        expectedRgb[2],
        capturedAtMs
      );
      return this.readResultJson<ChromaticReflectionSample>();
    } finally {
      this.exports.veroid_dealloc(ptr, len);
    }
  }

  estimateHeadPose(
    landmarks5pt: [[number, number], [number, number], [number, number], [number, number], [number, number]]
  ): HeadPoseEstimate {
    if (!this.exports) throw new Error("VeroID WASM core not initialized");
    const flat = new Float32Array(10);
    for (let i = 0; i < 5; i++) {
      flat[i * 2] = landmarks5pt[i][0];
      flat[i * 2 + 1] = landmarks5pt[i][1];
    }
    const byteLen = flat.byteLength;
    const ptr = this.exports.veroid_alloc(byteLen);
    try {
      new Uint8Array(this.exports.memory.buffer, ptr, byteLen).set(
        new Uint8Array(flat.buffer)
      );
      this.exports.veroid_wasm_estimate_head_pose(ptr);
      return this.readResultJson<HeadPoseEstimate>();
    } finally {
      this.exports.veroid_dealloc(ptr, byteLen);
    }
  }

  computeTemporalNoise(currRgba: Uint8ClampedArray, prevRgba: Uint8ClampedArray): number {
    if (!this.exports) throw new Error("VeroID WASM core not initialized");
    const len = Math.min(currRgba.byteLength, prevRgba.byteLength);
    const currPtr = this.exports.veroid_alloc(len);
    const prevPtr = this.exports.veroid_alloc(len);
    try {
      new Uint8Array(this.exports.memory.buffer, currPtr, len).set(currRgba.subarray(0, len));
      new Uint8Array(this.exports.memory.buffer, prevPtr, len).set(prevRgba.subarray(0, len));
      return this.exports.veroid_wasm_temporal_noise(currPtr, prevPtr, len);
    } finally {
      this.exports.veroid_dealloc(currPtr, len);
      this.exports.veroid_dealloc(prevPtr, len);
    }
  }

  detectIdCardQuad(
    rgba: Uint8ClampedArray,
    width: number,
    height: number
  ): DetectedCardQuad {
    if (!this.exports) throw new Error("VeroID WASM core not initialized");
    const len = rgba.byteLength;
    const ptr = this.exports.veroid_alloc(len);
    try {
      new Uint8Array(this.exports.memory.buffer, ptr, len).set(rgba);
      this.exports.veroid_wasm_detect_id_card(ptr, len, width, height);
      return this.readResultJson<DetectedCardQuad>();
    } finally {
      this.exports.veroid_dealloc(ptr, len);
    }
  }

  warpIdCardRgba(
    srcRgba: Uint8ClampedArray,
    srcWidth: number,
    srcHeight: number,
    corners: [[number, number], [number, number], [number, number], [number, number]]
  ): Uint8ClampedArray | null {
    if (!this.exports) throw new Error("VeroID WASM core not initialized");
    const rgbaLen = srcRgba.byteLength;
    const flatCorners = new Float32Array([
      corners[0][0], corners[0][1],
      corners[1][0], corners[1][1],
      corners[2][0], corners[2][1],
      corners[3][0], corners[3][1],
    ]);
    const rgbaPtr = this.exports.veroid_alloc(rgbaLen);
    const cornersPtr = this.exports.veroid_alloc(flatCorners.byteLength);

    try {
      new Uint8Array(this.exports.memory.buffer, rgbaPtr, rgbaLen).set(srcRgba);
      new Uint8Array(this.exports.memory.buffer, cornersPtr, flatCorners.byteLength).set(
        new Uint8Array(flatCorners.buffer)
      );
      const outLen = this.exports.veroid_wasm_warp_id_card(
        rgbaPtr,
        rgbaLen,
        srcWidth,
        srcHeight,
        cornersPtr
      );
      if (outLen === 0) return null;
      const outPtr = this.exports.veroid_result_ptr();
      const copy = new Uint8ClampedArray(outLen);
      copy.set(new Uint8Array(this.exports.memory.buffer, outPtr, outLen));
      return copy;
    } finally {
      this.exports.veroid_dealloc(rgbaPtr, rgbaLen);
      this.exports.veroid_dealloc(cornersPtr, flatCorners.byteLength);
    }
  }

  /**
   * Seals any Liveness or Document bundle using ephemeral **X25519 ECDH + HKDF-SHA256 + AES-256-GCM**
   * inside WASM linear memory, immediately zeroing the client ephemeral private key!
   */
  sealBundleEcdh(
    serverEphemeralPkHex: string,
    sessionId: string,
    payload: LivenessSubmissionBundle | DocumentSubmissionBundle
  ): SealedEnvelope {
    if (!this.exports) throw new Error("VeroID WASM core not initialized");

    const clientSk = new Uint8Array(32);
    crypto.getRandomValues(clientSk);
    const nonceBytes = new Uint8Array(12);
    crypto.getRandomValues(nonceBytes);

    const pkHexBytes = this.encoder.encode(serverEphemeralPkHex);
    const sidBytes = this.encoder.encode(sessionId);
    const payloadBytes = this.encoder.encode(JSON.stringify(payload));

    const skPtr = this.exports.veroid_alloc(32);
    const pkPtr = this.exports.veroid_alloc(pkHexBytes.length);
    const noncePtr = this.exports.veroid_alloc(12);
    const sidPtr = this.exports.veroid_alloc(sidBytes.length);
    const payloadPtr = this.exports.veroid_alloc(payloadBytes.length);

    try {
      new Uint8Array(this.exports.memory.buffer, skPtr, 32).set(clientSk);
      new Uint8Array(this.exports.memory.buffer, pkPtr, pkHexBytes.length).set(pkHexBytes);
      new Uint8Array(this.exports.memory.buffer, noncePtr, 12).set(nonceBytes);
      new Uint8Array(this.exports.memory.buffer, sidPtr, sidBytes.length).set(sidBytes);
      new Uint8Array(this.exports.memory.buffer, payloadPtr, payloadBytes.length).set(payloadBytes);

      this.exports.veroid_wasm_seal_ecdh_json(
        skPtr,
        pkPtr,
        pkHexBytes.length,
        noncePtr,
        sidPtr,
        sidBytes.length,
        payloadPtr,
        payloadBytes.length
      );

      // Wipe ephemeral secret key from both JS and WASM heap before returning
      clientSk.fill(0);
      new Uint8Array(this.exports.memory.buffer, skPtr, 32).fill(0);

      const res = this.readResultJson<SealedEnvelope & { error?: string }>();
      if (res.error) {
        throw new Error(`WASM ECDH sealing error: ${res.error}`);
      }
      return res;
    } finally {
      this.exports.veroid_dealloc(skPtr, 32);
      this.exports.veroid_dealloc(pkPtr, pkHexBytes.length);
      this.exports.veroid_dealloc(noncePtr, 12);
      this.exports.veroid_dealloc(sidPtr, sidBytes.length);
      this.exports.veroid_dealloc(payloadPtr, payloadBytes.length);
    }
  }

  sealLivenessBundle(
    sessionEncKeyHex: string,
    sessionHmacSecret: string,
    bundle: LivenessSubmissionBundle
  ): SealedEnvelope {
    if (!this.exports) throw new Error("VeroID WASM core not initialized");

    const keyBytes = this.encoder.encode(sessionEncKeyHex);
    const hmacBytes = this.encoder.encode(sessionHmacSecret);
    const nonceBytes = new Uint8Array(12);
    crypto.getRandomValues(nonceBytes);
    const bundleBytes = this.encoder.encode(JSON.stringify(bundle));

    const keyPtr = this.exports.veroid_alloc(keyBytes.length);
    const hmacPtr = this.exports.veroid_alloc(hmacBytes.length);
    const noncePtr = this.exports.veroid_alloc(12);
    const bundlePtr = this.exports.veroid_alloc(bundleBytes.length);

    try {
      new Uint8Array(this.exports.memory.buffer, keyPtr, keyBytes.length).set(keyBytes);
      new Uint8Array(this.exports.memory.buffer, hmacPtr, hmacBytes.length).set(hmacBytes);
      new Uint8Array(this.exports.memory.buffer, noncePtr, 12).set(nonceBytes);
      new Uint8Array(this.exports.memory.buffer, bundlePtr, bundleBytes.length).set(bundleBytes);

      this.exports.veroid_wasm_seal_liveness_json(
        keyPtr,
        keyBytes.length,
        hmacPtr,
        hmacBytes.length,
        noncePtr,
        bundlePtr,
        bundleBytes.length
      );

      const res = this.readResultJson<SealedEnvelope & { error?: string }>();
      if (res.error) {
        throw new Error(`WASM envelope sealing error: ${res.error}`);
      }
      return res;
    } finally {
      this.exports.veroid_dealloc(keyPtr, keyBytes.length);
      this.exports.veroid_dealloc(hmacPtr, hmacBytes.length);
      this.exports.veroid_dealloc(noncePtr, 12);
      this.exports.veroid_dealloc(bundlePtr, bundleBytes.length);
    }
  }
}
