import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");

async function waitForHealth(url, timeoutMs = 15000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const r = await fetch(url);
      if (r.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 120));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

function mrzCheckDigit(str) {
  const w = [7, 3, 1];
  let sum = 0;
  for (let i = 0; i < str.length; i++) {
    const ch = str[i];
    const v =
      ch === "<"
        ? 0
        : ch >= "0" && ch <= "9"
          ? ch.charCodeAt(0) - 48
          : ch.charCodeAt(0) - 55;
    sum += v * w[i % 3];
  }
  return sum % 10;
}

async function main() {
  const aiPort = 18092;
  const gwPort = 18082;
  const tmpDataDir = fs.mkdtempSync(path.join(repoRoot, "target/e2e_data_"));

  const venvPy = path.join(repoRoot, "services/ai-engine/.venv/bin/python");
  const pyBin = fs.existsSync(venvPy) ? venvPy : "python3";

  const aiProc = spawn(pyBin, ["-m", "veroid_ai.app"], {
    cwd: path.join(repoRoot, "services/ai-engine"),
    env: {
      ...process.env,
      VEROID_AI_HOST: "127.0.0.1",
      VEROID_AI_PORT: String(aiPort),
      VEROID_QDRANT_PATH: ":memory:",
    },
    stdio: "pipe",
  });

  const gwBin = path.join(repoRoot, "target/debug/veroid-api-gateway");
  const gwProc = spawn(gwBin, [], {
    cwd: repoRoot,
    env: {
      ...process.env,
      VEROID_AI_ENGINE_URL: `http://127.0.0.1:${aiPort}`,
      VEROID_GATEWAY_BIND: `127.0.0.1:${gwPort}`,
      VEROID_DATA_DIR: tmpDataDir,
    },
    stdio: "pipe",
  });

  try {
    await waitForHealth(`http://127.0.0.1:${aiPort}/healthz`);
    await waitForHealth(`http://127.0.0.1:${gwPort}/healthz`);

    // 1. Fetch Asymmetric Ed25519 JWKS Public Key & Verify On-Premise Offline License
    const jwks = await (await fetch(`http://127.0.0.1:${gwPort}/.well-known/jwks.json`)).json();
    assert.equal(jwks.keys[0].crv, "Ed25519");
    assert.equal(jwks.keys[0].alg, "EdDSA");
    const bankVerifyKey = crypto.createPublicKey({ key: jwks.keys[0], format: "jwk" });

    const licStatus = await (
      await fetch(`http://127.0.0.1:${gwPort}/v1/admin/license/status`)
    ).json();
    assert.equal(licStatus.valid, true);

    // 2. Instantiate actual compiled Rust 2024 WASM (`veroid_edge_core.wasm`)
    const wasmBytes = fs.readFileSync(
      path.join(repoRoot, "target/wasm32-unknown-unknown/release/veroid_edge_core.wasm")
    );
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    const exports = instance.exports;
    const enc = new TextEncoder();
    const dec = new TextDecoder();
    const readWasmJson = () => {
      const ptr = exports.veroid_result_ptr();
      const len = exports.veroid_result_len();
      return JSON.parse(dec.decode(new Uint8Array(exports.memory.buffer, ptr, len)));
    };

    const sealWithWasmEcdh = (serverPkHex, sessionId, payloadObj) => {
      const clientSk = crypto.randomBytes(32);
      const nonce = crypto.randomBytes(12);
      const pkBytes = enc.encode(serverPkHex);
      const sidBytes = enc.encode(sessionId);
      const jsonBytes = enc.encode(JSON.stringify(payloadObj));

      const skPtr = exports.veroid_alloc(32);
      const pkPtr = exports.veroid_alloc(pkBytes.length);
      const nPtr = exports.veroid_alloc(12);
      const sPtr = exports.veroid_alloc(sidBytes.length);
      const pPtr = exports.veroid_alloc(jsonBytes.length);

      new Uint8Array(exports.memory.buffer, skPtr, 32).set(clientSk);
      new Uint8Array(exports.memory.buffer, pkPtr, pkBytes.length).set(pkBytes);
      new Uint8Array(exports.memory.buffer, nPtr, 12).set(nonce);
      new Uint8Array(exports.memory.buffer, sPtr, sidBytes.length).set(sidBytes);
      new Uint8Array(exports.memory.buffer, pPtr, jsonBytes.length).set(jsonBytes);

      exports.veroid_wasm_seal_ecdh_json(
        skPtr,
        pkPtr,
        pkBytes.length,
        nPtr,
        sPtr,
        sidBytes.length,
        pPtr,
        jsonBytes.length
      );
      exports.veroid_dealloc(skPtr, 32);
      exports.veroid_dealloc(pkPtr, pkBytes.length);
      exports.veroid_dealloc(nPtr, 12);
      exports.veroid_dealloc(sPtr, sidBytes.length);
      exports.veroid_dealloc(pPtr, jsonBytes.length);
      return readWasmJson();
    };

    // 3. Run WASM Quality Gate & 4-Point Homography Warp (1280x720 -> 856x540)
    const w = 1280;
    const h = 720;
    const rgba = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4;
        const v = ((x >> 2) + (y >> 2)) % 2 === 0 ? 170 : 70;
        rgba[idx] = v;
        rgba[idx + 1] = v;
        rgba[idx + 2] = v;
        rgba[idx + 3] = 255;
      }
    }
    const framePtr = exports.veroid_alloc(rgba.byteLength);
    new Uint8Array(exports.memory.buffer, framePtr, rgba.byteLength).set(rgba);
    exports.veroid_wasm_analyze_rgba(framePtr, rgba.byteLength, w, h, 440, 140, 380, 440);
    const qualityReport = readWasmJson();
    assert.equal(qualityReport.ibeta_l2_frame_ready, true);

    const corners = new Float32Array([200, 120, 1080, 125, 1075, 595, 195, 590]);
    const cPtr = exports.veroid_alloc(corners.byteLength);
    new Uint8Array(exports.memory.buffer, cPtr, corners.byteLength).set(
      new Uint8Array(corners.buffer)
    );
    const warpedLen = exports.veroid_wasm_warp_id_card(framePtr, rgba.byteLength, w, h, cPtr);
    exports.veroid_dealloc(cPtr, corners.byteLength);
    exports.veroid_dealloc(framePtr, rgba.byteLength);
    assert.equal(warpedLen, 856 * 540 * 4, "WASM Homography warp must produce 856x540 RGBA");

    // 4. Provision Strict HMAC Bank Tenant & Verify HMAC-SHA256 Authentication Enforcement!
    const newTenantResp = await fetch(`http://127.0.0.1:${gwPort}/v1/admin/tenants`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        tenant_id: "bank_ib_vn",
        display_name: "Ngân Hàng TMCP Quốc Tế Demo",
        rate_limit_rps: 120,
        require_hmac_auth: true,
        default_pad_mode: "shadow_eval",
      }),
    });
    assert.equal(newTenantResp.status, 201);
    const tenantCreds = await newTenantResp.json();

    const sessBodyStr = JSON.stringify({
      tenant_id: "bank_ib_vn",
      flow_type: "face_otp",
      pad_routing_mode: "shadow_eval",
      customer_id: "cust_ib_999",
      transaction_id: "TXN_900M_VND",
      flash_color_steps: 4,
    });

    // Unsigned request to strict bank tenant MUST be rejected with 401
    const unsignedResp = await fetch(`http://127.0.0.1:${gwPort}/v1/sessions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-VeroID-Access-Key": tenantCreds.access_key,
      },
      body: sessBodyStr,
    });
    assert.equal(unsignedResp.status, 401, "Strict bank tenant must block unsigned requests");

    // Properly signed HMAC-SHA256 request (`ts + "." + raw_body`) succeeds with 201
    const nowTs = String(Date.now());
    const reqSig = crypto
      .createHmac("sha256", tenantCreds.secret_key_once)
      .update(`${nowTs}.${sessBodyStr}`)
      .digest("hex");

    const sessResp = await fetch(`http://127.0.0.1:${gwPort}/v1/sessions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-VeroID-Access-Key": tenantCreds.access_key,
        "X-VeroID-Timestamp": nowTs,
        "X-VeroID-Signature": reqSig,
      },
      body: sessBodyStr,
    });
    assert.equal(sessResp.status, 201);
    const session = await sessResp.json();
    assert.equal("session_enc_key_hex" in session, false, "Symmetric key must NOT cross wire!");
    assert.equal(session.server_ephemeral_pk_hex.length, 64);

    // 5. Submit X25519 ECDH WASM-Sealed 3-Way Document Bundle (Thẻ Căn cước 2024 + QR + TD1 MRZ)
    const serial = "095012345";
    const l1 = `IDVNM${serial}${mrzCheckDigit(serial)}079095012345<<<`;
    const dob = "950815";
    const exp = "350815";
    const opt2 = "<".repeat(11);
    const compIn = l1.slice(5, 30) + `${dob}${mrzCheckDigit(dob)}` + `${exp}${mrzCheckDigit(exp)}` + opt2;
    const l2 = `${dob}${mrzCheckDigit(dob)}M${exp}${mrzCheckDigit(exp)}VNM${opt2}${mrzCheckDigit(compIn)}`;
    const l3 = "NGUYEN<<VAN<A<<<<<<<<<<<<<<<<<";

    const cccdJpegB64 = fs
      .readFileSync(path.join(repoRoot, "models/fixtures/sample_cccd_front.jpg"))
      .toString("base64");
    const selfieJpegB64 = fs
      .readFileSync(path.join(repoRoot, "models/fixtures/sample_selfie.jpg"))
      .toString("base64");
    const telemetry = {
      device_label: "FaceTime HD Camera (Built-in)",
      width: 1280,
      height: 720,
      reported_fps: 30,
      measured_fps_jitter_ms: 1.4,
      has_hardware_exposure_caps: true,
      get_user_media_native_intact: true,
      webgl_renderer: "Apple M-Series GPU",
      suspected_virtual_camera: false,
      temporal_sensor_noise_stddev: 2.1,
    };

    const sealedDoc = sealWithWasmEcdh(session.server_ephemeral_pk_hex, session.session_id, {
      session_id: session.session_id,
      document_type: "vn_tcc_2024",
      card_side: "front",
      image_b64: cccdJpegB64,
      warped_card_b64: cccdJpegB64,
      qr_raw_payload: "079095012345|025123456|Nguyễn Văn A|15081995|Nam|Quận 1, TP.HCM|10102022",
      mrz_raw_text: `${l1}\n${l2}\n${l3}`,
      quality_report: qualityReport,
      camera_telemetry: telemetry,
      client_timestamp_ms: Date.now(),
    });

    const docResp = await fetch(`http://127.0.0.1:${gwPort}/v1/ekyc/document`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(sealedDoc),
    });
    assert.equal(docResp.status, 200);
    const docJson = await docResp.json();
    assert.equal(docJson.accepted, true);
    assert.equal(docJson.qr_ocr_cross_checked, true);
    assert.equal(docJson.mrz_cross_checked, true);
    assert.equal(
      docJson.extracted_fields.ocr_engine,
      "ppocr_v4_det+vietocr_vgg_transformer_onnx",
      "Document must be decoded by real PP-OCRv4 + VietOCR ONNX!"
    );
    assert.equal(docJson.extracted_fields.id_portrait_biometrics?.portrait_detected, true);

    // 6. Submit X25519 ECDH WASM-Sealed 5-Region 3D Lambertian Face OTP Bundle
    const chromaticSamples = session.flash_challenge.colors.map((rgb, idx) => ({
      step_index: idx,
      expected_rgb: rgb,
      face_roi_mean_rgb: [110 + rgb[0] * 0.18, 105 + rgb[1] * 0.18, 105 + rgb[2] * 0.18],
      ambient_bg_mean_rgb: [35, 35, 35],
      regions: {
        forehead: [110 + rgb[0] * 0.19, 105 + rgb[1] * 0.19, 105 + rgb[2] * 0.19],
        nose_bridge: [112 + rgb[0] * 0.23, 107 + rgb[1] * 0.23, 107 + rgb[2] * 0.23],
        left_cheek: [108 + rgb[0] * 0.17, 104 + rgb[1] * 0.17, 104 + rgb[2] * 0.17],
        right_cheek: [108 + rgb[0] * 0.17, 104 + rgb[1] * 0.17, 104 + rgb[2] * 0.17],
        chin: [107 + rgb[0] * 0.15, 103 + rgb[1] * 0.15, 103 + rgb[2] * 0.15],
      },
      captured_at_ms: Date.now() + idx * 110,
    }));

    const sealedFace = sealWithWasmEcdh(session.server_ephemeral_pk_hex, session.session_id, {
      session_id: session.session_id,
      flow_type: "face_otp",
      transaction_id: "TXN_900M_VND",
      customer_id: "cust_ib_999",
      primary_frame_b64: selfieJpegB64,
      quality_report: qualityReport,
      camera_telemetry: telemetry,
      flash_nonce_id: session.flash_challenge.nonce_id,
      chromatic_samples: chromaticSamples,
      client_timestamp_ms: Date.now(),
    });

    const verifyResp = await fetch(`http://127.0.0.1:${gwPort}/v1/face-auth/verify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(sealedFace),
    });
    assert.equal(verifyResp.status, 200);
    const verified = await verifyResp.json();
    assert.equal(verified.verified, true);
    assert.equal(verified.biometric_result.inference_backend, "scrfd+adaface_ir50_onnx");
    assert.ok(verified.biometric_result.id_portrait_match_score > 0.80);
    assert.ok(verified.biometric_result.lambertian_3d_score > 0.85);

    // 7. Cryptographically Verify Ed25519 (`EdDSA`) JWS Attestation Token using JWKS Public Key!
    const [hdrB64, payB64, sigB64] = verified.attestation_token.split(".");
    const sigValid = crypto.verify(
      null,
      Buffer.from(`${hdrB64}.${payB64}`),
      bankVerifyKey,
      Buffer.from(sigB64, "base64url")
    );
    assert.equal(sigValid, true, "Core Banking Ed25519 JWKS signature verification must pass!");
    const claims = JSON.parse(Buffer.from(payB64, "base64url").toString("utf8"));
    assert.equal(claims.doc_verified, true);
    assert.equal(claims.id_num, "079095012345");

    // 8. Verify Anti-Replay (`HTTP 409`) & Non-Billable Client Error Exemption & Shadow PAD Stats
    const replayResp = await fetch(`http://127.0.0.1:${gwPort}/v1/face-auth/verify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(sealedFace),
    });
    assert.equal(replayResp.status, 409);

    const errTelem = await (
      await fetch(`http://127.0.0.1:${gwPort}/v1/telemetry/client-error`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: session.session_id,
          tenant_id: "bank_ib_vn",
          error_code: "no_permission",
        }),
      })
    ).json();
    assert.equal(errTelem.billable, false);

    const billing = await (
      await fetch(`http://127.0.0.1:${gwPort}/v1/admin/billing/summary`)
    ).json();
    assert.equal(billing.tenants.bank_ib_vn.billable_face_otp, 1);
    assert.equal(billing.tenants.bank_ib_vn.billable_onboarding_ocr, 1);
    assert.equal(billing.tenants.bank_ib_vn.exempt_client_hardware_errors, 1);

    const shadowStats = await (
      await fetch(`http://127.0.0.1:${gwPort}/v1/admin/pad/shadow-stats`)
    ).json();
    assert.equal(shadowStats.total_shadow_runs, 1);
    assert.equal(shadowStats.agreement_rate, 1.0);

    // 9. Verify Real Qdrant 512-D Fraud Watchlist Hit -> Encrypted Vault Evidence -> Manual Review Decision!
    const wlEnroll = await (
      await fetch(`http://127.0.0.1:${gwPort}/v1/admin/watchlist/enroll`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tenant_id: "finco_vn_demo",
          suspect_id: "fraud_ring_suspect_07",
          label: "blacklisted_syndicate",
          image_b64: selfieJpegB64,
        }),
      })
    ).json();
    assert.equal(wlEnroll.enrolled, true);
    assert.ok(String(wlEnroll.vector_db).startsWith("qdrant_"), "Watchlist must use Qdrant engine");

    const wlSess = await (
      await fetch(`http://127.0.0.1:${gwPort}/v1/sessions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tenant_id: "finco_vn_demo",
          flow_type: "onboarding",
          pad_routing_mode: "oem_ibeta_l2",
          customer_id: "applicant_under_watch",
        }),
      })
    ).json();

    const sealedWatchlistTry = sealWithWasmEcdh(
      wlSess.server_ephemeral_pk_hex,
      wlSess.session_id,
      {
        session_id: wlSess.session_id,
        flow_type: "onboarding",
        customer_id: "applicant_under_watch",
        primary_frame_b64: selfieJpegB64,
        quality_report: qualityReport,
        camera_telemetry: telemetry,
        chromatic_samples: [],
        client_timestamp_ms: Date.now(),
      }
    );
    const wlVerify = await (
      await fetch(`http://127.0.0.1:${gwPort}/v1/face-auth/verify`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(sealedWatchlistTry),
      })
    ).json();

    assert.equal(wlVerify.verified, false, "Fraud watchlist match must block auto-approval");
    assert.equal(wlVerify.needs_manual_review, true);
    assert.ok(wlVerify.manual_review_id, "Must enqueue durable Manual Review item");
    assert.ok(
      wlVerify.biometric_result.duplicate_customer_hits.includes("watchlist:fraud_ring_suspect_07")
    );

    // Officer decrypts evidence from AES-256-GCM EncryptedObjectVault & records decision
    const evidence = await (
      await fetch(
        `http://127.0.0.1:${gwPort}/v1/admin/reviews/${wlVerify.manual_review_id}/evidence`
      )
    ).json();
    assert.equal(evidence.primary_frame_b64, selfieJpegB64);

    const decisionRes = await (
      await fetch(
        `http://127.0.0.1:${gwPort}/v1/admin/reviews/${wlVerify.manual_review_id}/decide`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            decision: "rejected",
            reviewer_note: "Confirmed syndicate watchlist match",
          }),
        }
      )
    ).json();
    assert.equal(decisionRes.review.status, "rejected");

    // 7. Cross-Device QR Handoff + Mobile NFC CCCD (ICAO 9303 DG1/DG2/DG13/SOD + RAR C06)
    const handoffRes = await (
      await fetch(`http://127.0.0.1:${gwPort}/v1/handoff/create`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: session.session_id,
          gateway_public_url: `http://127.0.0.1:${gwPort}`,
        }),
      })
    ).json();
    assert.ok(handoffRes.qr_uri.startsWith("veroid://handoff?sid="));

    await fetch(`http://127.0.0.1:${gwPort}/v1/handoff/${handoffRes.handoff_token}/scan`, {
      method: "POST",
    });

    const mrzText = `${l1}\n${l2}\n${l3}`;
    const dg1Buf = Buffer.from(mrzText, "utf-8");
    const dg2Buf = Buffer.from(selfieJpegB64, "base64");
    const sodObj = Buffer.from(
      JSON.stringify({
        dg1_sha256: crypto.createHash("sha256").update(dg1Buf).digest("hex"),
        dg2_sha256: crypto.createHash("sha256").update(dg2Buf).digest("hex"),
      }),
      "utf-8"
    );

    const nfcSubmit = await (
      await fetch(`http://127.0.0.1:${gwPort}/v1/kyc/nfc/verify`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: session.session_id,
          handoff_token: handoffRes.handoff_token,
          dg1_mrz_b64: dg1Buf.toString("base64"),
          dg2_face_jpeg_b64: selfieJpegB64,
          dg13_vn_citizen_json: { id_number: "079095012345", full_name: "NGUYEN VAN A" },
          sod_pkcs7_b64: sodObj.toString("base64"),
          bac_or_pace_protocol: "BAC",
          device_platform: "ios",
          comparison_selfie_b64: selfieJpegB64,
        }),
      })
    ).json();
    assert.equal(nfcSubmit.accepted, true);
    assert.ok(nfcSubmit.attestation_jws);

    const handoffStatus = await (
      await fetch(`http://127.0.0.1:${gwPort}/v1/handoff/${handoffRes.handoff_token}/status`)
    ).json();
    assert.equal(handoffStatus.status, "nfc_verified");

    console.log("VEROID_V1_ENTERPRISE_E2E_PASSED:", {
      wasmSizeKb: Math.round(wasmBytes.byteLength / 1024),
      persistence: "SQLite-WAL ACID + AES-256-GCM Object Vault",
      tenantHmacAuth: "Enforced (401 unsigned / 201 signed)",
      vectorDb: wlEnroll.vector_db,
      ocrEngine: docJson.extracted_fields.ocr_engine,
      faceEngine: verified.biometric_result.inference_backend,
      padScore: verified.biometric_result.pad_score,
      selfieVsIdPortraitScore: verified.biometric_result.id_portrait_match_score,
      nfcC06Status: handoffStatus.status,
      watchlistHitBlockedAndReviewed: decisionRes.review.status,
    });
  } finally {
    gwProc.kill("SIGTERM");
    aiProc.kill("SIGTERM");
    fs.rmSync(tmpDataDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error("E2E_VERIFICATION_FAILED:", err);
  process.exit(1);
});
