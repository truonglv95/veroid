import type { DetectedCardQuad, FrameQualityReport } from "@veroid/web-sdk-types";
import { type FaceBox, VeroIdEdgeWasmBridge } from "../wasm/edge-bridge.js";

export interface WorkerFrameAnalysis {
  quality: FrameQualityReport;
  temporalNoise: number;
  cardQuad: DetectedCardQuad | null;
}

/**
 * Self-contained Off-Main-Thread Web Worker Client.
 * Executes `veroid_edge_core.wasm` (Laplacian sharpness, HSV glare, Temporal CMOS noise,
 * and 4-Corner Skewed ID Card Quad Detection) off the UI thread at 60 FPS.
 */
export class VeroIdEdgeWorkerClient {
  private worker: Worker | null = null;
  private fallbackBridge: VeroIdEdgeWasmBridge | null = null;
  private reqSeq = 0;
  private readonly pending = new Map<
    number,
    { resolve: (val: unknown) => void; reject: (err: Error) => void }
  >();

  async init(wasmUrl: string): Promise<void> {
    const resolvedUrl =
      typeof window !== "undefined" ? new URL(wasmUrl, window.location.href).href : wasmUrl;

    if (
      typeof Worker !== "undefined" &&
      typeof Blob !== "undefined" &&
      typeof URL.createObjectURL === "function"
    ) {
      try {
        const workerCode = `
          let wasmExports = null;
          let prevFrameBuf = null;
          const decoder = new TextDecoder();

          function readJson() {
            const ptr = wasmExports.veroid_result_ptr();
            const len = wasmExports.veroid_result_len();
            return JSON.parse(decoder.decode(new Uint8Array(wasmExports.memory.buffer, ptr, len)));
          }

          self.onmessage = async (e) => {
            const { id, op, payload } = e.data;
            try {
              if (op === "init") {
                const resp = await fetch(payload.wasmUrl);
                const inst = WebAssembly.instantiateStreaming
                  ? await WebAssembly.instantiateStreaming(resp, {})
                  : await WebAssembly.instantiate(await resp.arrayBuffer(), {});
                wasmExports = inst.instance.exports;
                self.postMessage({ id, ok: true, result: true });
                return;
              }

              if (op === "analyze") {
                const rgba = new Uint8Array(payload.buffer);
                const len = rgba.byteLength;
                const ptr = wasmExports.veroid_alloc(len);
                let temporalNoise = 2.4;
                let cardQuad = null;
                try {
                  new Uint8Array(wasmExports.memory.buffer, ptr, len).set(rgba);
                  wasmExports.veroid_wasm_analyze_rgba(
                    ptr, len, payload.width, payload.height,
                    payload.faceX, payload.faceY, payload.faceW, payload.faceH
                  );
                  const quality = readJson();

                  if (payload.detectCard) {
                    wasmExports.veroid_wasm_detect_id_card(ptr, len, payload.width, payload.height);
                    cardQuad = readJson();
                  }

                  if (prevFrameBuf && prevFrameBuf.byteLength === len) {
                    const prevPtr = wasmExports.veroid_alloc(len);
                    try {
                      new Uint8Array(wasmExports.memory.buffer, prevPtr, len).set(new Uint8Array(prevFrameBuf));
                      temporalNoise = wasmExports.veroid_wasm_temporal_noise(ptr, prevPtr, len);
                    } finally {
                      wasmExports.veroid_dealloc(prevPtr, len);
                    }
                  }
                  prevFrameBuf = payload.buffer;
                  self.postMessage({ id, ok: true, result: { quality, temporalNoise, cardQuad } });
                } finally {
                  wasmExports.veroid_dealloc(ptr, len);
                }
                return;
              }
            } catch (err) {
              self.postMessage({ id, ok: false, error: err && err.message ? err.message : String(err) });
            }
          };
        `;
        const blobUrl = URL.createObjectURL(
          new Blob([workerCode], { type: "application/javascript" })
        );
        this.worker = new Worker(blobUrl);
        this.worker.onmessage = (
          ev: MessageEvent<{ id: number; ok: boolean; result?: unknown; error?: string }>
        ) => {
          const entry = this.pending.get(ev.data.id);
          if (!entry) return;
          this.pending.delete(ev.data.id);
          if (ev.data.ok) {
            entry.resolve(ev.data.result);
          } else {
            entry.reject(new Error(ev.data.error || "Worker execution error"));
          }
        };
        await this.callWorker("init", { wasmUrl: resolvedUrl });
        return;
      } catch {
        this.worker = null;
      }
    }

    this.fallbackBridge = new VeroIdEdgeWasmBridge();
    await this.fallbackBridge.init(resolvedUrl);
  }

  private callWorker<T>(
    op: string,
    payload: Record<string, unknown>,
    transfer: Transferable[] = []
  ): Promise<T> {
    if (!this.worker) return Promise.reject(new Error("Worker unavailable"));
    const id = ++this.reqSeq;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (val: unknown) => void, reject });
      this.worker!.postMessage({ id, op, payload }, transfer);
    });
  }

  async analyzeFrameOffThread(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    faceBox?: FaceBox,
    detectCard = false
  ): Promise<WorkerFrameAnalysis> {
    if (this.worker) {
      const copy = new Uint8Array(rgba.byteLength);
      copy.set(rgba);
      return this.callWorker(
        "analyze",
        {
          buffer: copy.buffer,
          width,
          height,
          faceX: faceBox?.x ?? 0,
          faceY: faceBox?.y ?? 0,
          faceW: faceBox?.width ?? 0,
          faceH: faceBox?.height ?? 0,
          detectCard,
        },
        [copy.buffer]
      );
    }

    if (!this.fallbackBridge) throw new Error("Edge worker client not initialized");
    const quality = this.fallbackBridge.analyzeFrameRgba(rgba, width, height, faceBox);
    const cardQuad = detectCard
      ? this.fallbackBridge.detectIdCardQuad(rgba, width, height)
      : null;
    return { quality, temporalNoise: 2.4, cardQuad };
  }

  terminate(): void {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.pending.clear();
  }
}

export async function scanQrPayloadFromCanvas(
  canvas: HTMLCanvasElement
): Promise<string | null> {
  const BarcodeDetectorCtor = (
    globalThis as unknown as {
      BarcodeDetector?: new (opts: { formats: string[] }) => {
        detect(source: HTMLCanvasElement): Promise<Array<{ rawValue?: string }>>;
      };
    }
  ).BarcodeDetector;

  if (!BarcodeDetectorCtor) return null;
  try {
    const detector = new BarcodeDetectorCtor({ formats: ["qr_code"] });
    const hits = await detector.detect(canvas);
    return hits[0]?.rawValue || null;
  } catch {
    return null;
  }
}
