import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { YuNetEdgeDetector } from "../src/onnx/yunet-detector.js";
import {
  ID1_WARP_HEIGHT,
  ID1_WARP_WIDTH,
  VeroIdEdgeWasmBridge,
} from "../src/wasm/edge-bridge.js";

const repoRoot = path.resolve(import.meta.dirname, "../../..");
const wasmPath = path.join(
  repoRoot,
  "target/wasm32-unknown-unknown/release/veroid_edge_core.wasm"
);
const yunetPath = path.join(repoRoot, "models/edge/face_detection_yunet_2023mar.onnx");
const selfieRgbaPath = path.join(repoRoot, "models/fixtures/sample_selfie_320x320.rgba");

describe("@veroid/web-sdk v0.2 Rust WASM Bridge", () => {
  it("runs quality gate, 856x540 Homography warp, 3D head pose, 5-region chromatic & X25519 ECDH sealing", async () => {
    const wasmBytes = fs.readFileSync(wasmPath);
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (async () =>
      new Response(wasmBytes, {
        status: 200,
        headers: { "Content-Type": "application/wasm" },
      })) as typeof fetch;

    try {
      const bridge = new VeroIdEdgeWasmBridge();
      await bridge.init("http://local.test/veroid_edge_core.wasm");
      expect(bridge.isReady).toBe(true);

      const width = 1280;
      const height = 720;
      const rgba = new Uint8ClampedArray(width * height * 4);
      const prevRgba = new Uint8ClampedArray(width * height * 4);
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const idx = (y * width + x) * 4;
          const v = ((x >> 2) + (y >> 2)) % 2 === 0 ? 175 : 65;
          rgba[idx] = v;
          rgba[idx + 1] = v;
          rgba[idx + 2] = v;
          rgba[idx + 3] = 255;

          // Slight natural sensor shot noise delta (+2/-2)
          const jitter = (x + y) % 2 === 0 ? 2 : -2;
          prevRgba[idx] = v + jitter;
          prevRgba[idx + 1] = v + jitter;
          prevRgba[idx + 2] = v + jitter;
          prevRgba[idx + 3] = 255;
        }
      }

      const faceBox = { x: 420, y: 150, width: 380, height: 430 };
      const report = bridge.analyzeFrameRgba(rgba, width, height, faceBox);
      expect(report.ibeta_l2_frame_ready).toBe(true);

      // 1. Temporal CMOS sensor noise forensics
      const noise = bridge.computeTemporalNoise(rgba, prevRgba);
      expect(noise).toBeGreaterThan(1.5);

      // 2. 4-Point Homography Perspective Warp -> 856x540 RGBA
      const warped = bridge.warpIdCardRgba(rgba, width, height, [
        [200, 120],
        [1080, 130],
        [1070, 600],
        [195, 595],
      ]);
      expect(warped).not.toBeNull();
      expect(warped!.byteLength).toBe(ID1_WARP_WIDTH * ID1_WARP_HEIGHT * 4);

      // 3. 5-Point 3D Euler Head Pose estimation
      const pose = bridge.estimateHeadPose([
        [560, 300],
        [720, 300],
        [640, 375],
        [585, 440],
        [695, 440],
      ]);
      expect(pose.is_frontal).toBe(true);

      // 4. 5-Region Anatomical Chromatic Reflectance sampling
      const sample = bridge.sampleChromatic5Region(
        rgba,
        width,
        height,
        faceBox,
        0,
        [255, 36, 66]
      );
      expect(sample.regions?.nose_bridge.length).toBe(3);

      // 5. X25519 Ephemeral ECDH zero-key-exposure envelope sealing
      // Valid non-low-order X25519 public key (basepoint scalar=9)
      const serverPkHex =
        "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a";
      const envelope = bridge.sealBundleEcdh(serverPkHex, "vrd_ecdh_vitest", {
        session_id: "vrd_ecdh_vitest",
        flow_type: "face_otp",
        customer_id: "cust_01",
        primary_frame_b64: Buffer.from("jpeg_q95_frame_bytes").toString("base64"),
        head_pose: pose,
        quality_report: report,
        camera_telemetry: {
          device_label: "Built-in Camera",
          width,
          height,
          reported_fps: 30,
          measured_fps_jitter_ms: 1.1,
          has_hardware_exposure_caps: true,
          get_user_media_native_intact: true,
          webgl_renderer: "Apple GPU",
          suspected_virtual_camera: false,
          temporal_sensor_noise_stddev: noise,
        },
        chromatic_samples: [sample],
        client_timestamp_ms: Date.now(),
      });

      expect(envelope.client_ephemeral_pk_hex).toMatch(/^[0-9a-f]{64}$/);
      expect(envelope.ciphertext_b64.length).toBeGreaterThan(32);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it("detects real face + 5 landmarks with onnxruntime-web YuNet and detects skewed 4-corner ID card in WASM", async () => {
    const wasmBytes = fs.readFileSync(wasmPath);
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (async () =>
      new Response(wasmBytes, {
        status: 200,
        headers: { "Content-Type": "application/wasm" },
      })) as typeof fetch;

    try {
      const bridge = new VeroIdEdgeWasmBridge();
      await bridge.init("http://local.test/veroid_edge_core.wasm");

      // 1. Run real YuNet ONNX (220 KB) via onnxruntime-web on 320x320 portrait RGBA
      const detector = new YuNetEdgeDetector();
      await detector.init(new Uint8Array(fs.readFileSync(yunetPath)));
      const faceRgba = new Uint8ClampedArray(fs.readFileSync(selfieRgbaPath));
      const faces = await detector.detectRgba(faceRgba, 320, 320);

      expect(faces.length).toBe(1);
      expect(faces[0].score).toBeGreaterThan(0.8);
      expect(faces[0].box.width).toBeGreaterThan(70);

      const pose = bridge.estimateHeadPose(faces[0].landmarks5pt);
      expect(pose.inter_ocular_px).toBeGreaterThan(30);

      // 2. Run skewed 4-corner ID card detection on dark desk background inside WASM
      const dw = 1280;
      const dh = 720;
      const deskRgba = new Uint8ClampedArray(dw * dh * 4);
      for (let i = 0; i < deskRgba.length; i += 4) {
        deskRgba[i] = 32;
        deskRgba[i + 1] = 28;
        deskRgba[i + 2] = 25;
        deskRgba[i + 3] = 255;
      }
      const gt = [
        [270, 170],
        [980, 120],
        [1015, 550],
        [305, 600],
      ];
      const cross = (o: number[], a: number[], b: number[]) =>
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
      for (let y = 100; y < 620; y++) {
        for (let x = 250; x < 1030; x++) {
          let inside = true;
          for (let k = 0; k < 4; k++) {
            if (cross(gt[k], gt[(k + 1) % 4], [x, y]) < 0) {
              inside = false;
              break;
            }
          }
          if (inside) {
            const idx = (y * dw + x) * 4;
            deskRgba[idx] = 228;
            deskRgba[idx + 1] = 238;
            deskRgba[idx + 2] = 232;
          }
        }
      }

      const quad = bridge.detectIdCardQuad(deskRgba, dw, dh);
      expect(quad.detected).toBe(true);
      expect(quad.is_ready_to_capture).toBe(true);

      const warped = bridge.warpIdCardRgba(deskRgba, dw, dh, quad.corners);
      expect(warped).not.toBeNull();
      expect(warped!.byteLength).toBe(ID1_WARP_WIDTH * ID1_WARP_HEIGHT * 4);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });
});
