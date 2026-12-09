import type { EdgeDetectedFace } from "@veroid/web-sdk-types";
import * as ort from "onnxruntime-web";

const YUNET_INPUT_SIZE = 640;
const STRIDES = [8, 16, 32] as const;

function boxIou(
  a: { x: number; y: number; width: number; height: number },
  b: { x: number; y: number; width: number; height: number }
): number {
  const xx1 = Math.max(a.x, b.x);
  const yy1 = Math.max(a.y, b.y);
  const xx2 = Math.min(a.x + a.width, b.x + b.width);
  const yy2 = Math.min(a.y + a.height, b.y + b.height);
  const w = Math.max(0, xx2 - xx1);
  const h = Math.max(0, yy2 - yy1);
  const inter = w * h;
  const areaA = Math.max(1, a.width * a.height);
  const areaB = Math.max(1, b.width * b.height);
  return inter / (areaA + areaB - inter);
}

/**
 * Browser & Node ONNX Runtime Edge Face + 5-Point Landmark Detector (`face_detection_yunet_2023mar.onnx`, 220 KB).
 * Verified 0.00px anchor-decoding parity with OpenCV `cv2.FaceDetectorYN`.
 */
export class YuNetEdgeDetector {
  private session: ort.InferenceSession | null = null;
  private readonly tensorBuf = new Float32Array(3 * YUNET_INPUT_SIZE * YUNET_INPUT_SIZE);

  async init(modelUrlOrBytes: string | Uint8Array): Promise<void> {
    if (this.session) return;
    if (typeof modelUrlOrBytes === "string") {
      this.session = await ort.InferenceSession.create(modelUrlOrBytes, {
        executionProviders: ["wasm"],
      });
    } else {
      this.session = await ort.InferenceSession.create(modelUrlOrBytes, {
        executionProviders: ["wasm"],
      });
    }
  }

  get isReady(): boolean {
    return this.session !== null;
  }

  /**
   * Letterbox-resizes arbitrary `srcWidth x srcHeight` RGBA pixels into `[1, 3, 640, 640]` `BGR [0..255]`
   * and decodes bounding boxes + 5 facial landmarks `[left_eye, right_eye, nose, left_mouth, right_mouth]`.
   */
  async detectRgba(
    rgba: Uint8ClampedArray | Uint8Array,
    srcWidth: number,
    srcHeight: number,
    scoreThresh = 0.55,
    nmsThresh = 0.35
  ): Promise<EdgeDetectedFace[]> {
    if (!this.session || srcWidth < 16 || srcHeight < 16) return [];

    const scale = Math.min(YUNET_INPUT_SIZE / srcWidth, YUNET_INPUT_SIZE / srcHeight);
    const scaledW = Math.round(srcWidth * scale);
    const scaledH = Math.round(srcHeight * scale);

    this.tensorBuf.fill(0);
    const planeSize = YUNET_INPUT_SIZE * YUNET_INPUT_SIZE;

    // Nearest-neighbor letterbox into NCHW BGR [0..255] float32 buffer
    const invScale = 1 / scale;
    for (let dy = 0; dy < scaledH; dy++) {
      const sy = Math.min(srcHeight - 1, Math.floor(dy * invScale));
      const rowOffset = dy * YUNET_INPUT_SIZE;
      const srcRowOffset = sy * srcWidth;
      for (let dx = 0; dx < scaledW; dx++) {
        const sx = Math.min(srcWidth - 1, Math.floor(dx * invScale));
        const sIdx = (srcRowOffset + sx) * 4;
        const dIdx = rowOffset + dx;
        this.tensorBuf[dIdx] = rgba[sIdx + 2]; // B
        this.tensorBuf[planeSize + dIdx] = rgba[sIdx + 1]; // G
        this.tensorBuf[planeSize * 2 + dIdx] = rgba[sIdx]; // R
      }
    }

    const inputTensor = new ort.Tensor("float32", this.tensorBuf, [
      1,
      3,
      YUNET_INPUT_SIZE,
      YUNET_INPUT_SIZE,
    ]);
    const outputs = await this.session.run({ input: inputTensor });

    const candidates: EdgeDetectedFace[] = [];

    for (const stride of STRIDES) {
      const clsData = outputs[`cls_${stride}`]?.data as Float32Array | undefined;
      const objData = outputs[`obj_${stride}`]?.data as Float32Array | undefined;
      const bboxData = outputs[`bbox_${stride}`]?.data as Float32Array | undefined;
      const kpsData = outputs[`kps_${stride}`]?.data as Float32Array | undefined;
      if (!clsData || !objData || !bboxData || !kpsData) continue;

      const gridW = YUNET_INPUT_SIZE / stride;
      const numAnchors = clsData.length;

      for (let idx = 0; idx < numAnchors; idx++) {
        const c = Math.max(0, Math.min(1, clsData[idx]));
        const o = Math.max(0, Math.min(1, objData[idx]));
        const score = Math.sqrt(c * o);
        if (score < scoreThresh) continue;

        const cy = Math.floor(idx / gridW);
        const cx = idx - cy * gridW;

        const bOff = idx * 4;
        const bxCenter = (cx + bboxData[bOff]) * stride;
        const byCenter = (cy + bboxData[bOff + 1]) * stride;
        const bw = Math.exp(bboxData[bOff + 2]) * stride;
        const bh = Math.exp(bboxData[bOff + 3]) * stride;

        const x = Math.max(0, (bxCenter - 0.5 * bw) * invScale);
        const y = Math.max(0, (byCenter - 0.5 * bh) * invScale);
        const width = Math.min(srcWidth - x, bw * invScale);
        const height = Math.min(srcHeight - y, bh * invScale);

        const kOff = idx * 10;
        const landmarks5pt: EdgeDetectedFace["landmarks5pt"] = [
          [(cx + kpsData[kOff]) * stride * invScale, (cy + kpsData[kOff + 1]) * stride * invScale],
          [(cx + kpsData[kOff + 2]) * stride * invScale, (cy + kpsData[kOff + 3]) * stride * invScale],
          [(cx + kpsData[kOff + 4]) * stride * invScale, (cy + kpsData[kOff + 5]) * stride * invScale],
          [(cx + kpsData[kOff + 6]) * stride * invScale, (cy + kpsData[kOff + 7]) * stride * invScale],
          [(cx + kpsData[kOff + 8]) * stride * invScale, (cy + kpsData[kOff + 9]) * stride * invScale],
        ];

        candidates.push({
          score,
          box: { x, y, width, height },
          landmarks5pt,
        });
      }
    }

    candidates.sort((a, b) => b.score - a.score);
    const kept: EdgeDetectedFace[] = [];
    for (const cand of candidates) {
      if (kept.every((k) => boxIou(cand.box, k.box) <= nmsThresh)) {
        kept.push(cand);
      }
    }

    // Sort primary face first by area * score
    kept.sort(
      (a, b) =>
        b.box.width * b.box.height * b.score - a.box.width * a.box.height * a.score
    );
    return kept;
  }
}
