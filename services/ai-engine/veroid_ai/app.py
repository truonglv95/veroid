from __future__ import annotations

import base64
import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Tuple

from .card_aligner import auto_align_document_bgr
from .face_service import BiometricFaceService
from .nfc_c06_service import NfcC06VerificationService
from .ocr_service import DocumentOcrService
from .onnx_runtime_zoo import HAS_ONNX_STACK, OnnxModelZoo, decode_base64_image_bgr
from .pad_router import PadEvaluationInput, PluggablePadRouter
from .tamper_service import DocumentTamperService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("veroid_ai.server")


class VeroIdAiEngineCore:
    """Unified AI Engine coordinator shared by FastAPI (production) and stdlib HTTP server."""

    def __init__(self) -> None:
        self.pad_router = PluggablePadRouter()
        self.ocr_service = DocumentOcrService()
        self.tamper_service = DocumentTamperService()
        self.face_service = BiometricFaceService()
        self.nfc_service = NfcC06VerificationService(self.face_service)

    def evaluate_biometrics(self, body: Dict[str, Any]) -> Dict[str, Any]:
        tenant_id = body.get("tenant_id", "default_finco")
        pad_input = PadEvaluationInput(
            session_id=body["session_id"],
            tenant_id=tenant_id,
            primary_frame_b64=body["primary_frame_b64"],
            flash_colors_expected=body.get("flash_colors_expected", []),
            chromatic_samples=body.get("chromatic_samples", []),
            laplacian_blur_score=float(body.get("laplacian_blur_score", 0.0)),
            specular_glare_ratio=float(body.get("specular_glare_ratio", 0.0)),
        )
        mode = body.get("pad_routing_mode", "shadow_eval")
        routed_pad = self.pad_router.route(mode, pad_input)

        face_res = self.face_service.verify_and_search(
            primary_frame_b64=body["primary_frame_b64"],
            customer_id=body.get("customer_id"),
            tenant_id=tenant_id,
            session_id=body["session_id"],
            landmarks_5pt=body.get("landmarks_5pt"),
        )

        reason = routed_pad.authoritative.reason
        if reason is None and face_res.failure_reason:
            reason = face_res.failure_reason
        elif reason is None and face_res.watchlist_hits:
            reason = f"fraud_watchlist_hit:{','.join(face_res.watchlist_hits)}"
        elif reason is None and not face_res.match_passed:
            reason = "face_1_to_1_mismatch_below_fido_threshold"

        all_dups = list(face_res.duplicate_customer_hits) + [
            f"watchlist:{w}" for w in face_res.watchlist_hits
        ]

        return {
            "pad_passed": routed_pad.authoritative.passed,
            "pad_score": routed_pad.authoritative.score,
            "pad_provider_used": routed_pad.authoritative.provider_name,
            "shadow_inhouse_score": routed_pad.shadow_inhouse_score,
            "lambertian_3d_score": routed_pad.lambertian_3d_score,
            "face_match_passed": face_res.match_passed,
            "face_match_score": face_res.match_score,
            "fido_far_001_compliant": face_res.fido_far_001_compliant,
            "duplicate_customer_hits": all_dups,
            "inference_backend": face_res.inference_backend,
            "id_portrait_match_score": face_res.id_portrait_match_score,
            "detected_faces_count": face_res.detected_faces_count,
            "reason": reason,
        }

    def analyze_document(self, body: Dict[str, Any]) -> Dict[str, Any]:
        raw_img_b64 = body.get("image_b64", "")
        target_img = body.get("warped_card_b64") or raw_img_b64
        side = body.get("card_side", "front")
        alignment_meta: Dict[str, Any] = {}

        # Auto-detect skewed 4 corners, warp to 856x540, and fix 90/180/270° rotation on real images!
        decoded_bgr = decode_base64_image_bgr(target_img)
        if decoded_bgr is not None and HAS_ONNX_STACK:
            import cv2

            zoo = OnnxModelZoo.instance()
            align_rep = auto_align_document_bgr(decoded_bgr, zoo, card_side=side)
            alignment_meta = {
                "was_cropped_and_warped": align_rep.was_cropped_and_warped,
                "rotation_applied_deg": align_rep.rotation_applied_deg,
                "detected_corners": align_rep.detected_corners,
            }
            if align_rep.was_cropped_and_warped or align_rep.rotation_applied_deg != 0:
                ok, enc_buf = cv2.imencode(
                    ".jpg", align_rep.aligned_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
                )
                if ok:
                    target_img = base64.b64encode(enc_buf.tobytes()).decode("ascii")

        tamper = self.tamper_service.inspect(
            image_b64=raw_img_b64,
            laplacian_blur_score=float(body.get("laplacian_blur_score", 0.0)),
            specular_glare_ratio=float(body.get("specular_glare_ratio", 0.0)),
            mean_color_saturation=body.get("mean_color_saturation"),
            scanline_luma_samples=body.get("scanline_luma_samples"),
        )
        ocr = self.ocr_service.analyze(
            document_type=body.get("document_type", "vn_cccd_chip"),
            card_side=side,
            image_b64=target_img,
            qr_raw_payload=body.get("qr_raw_payload"),
            mrz_raw_text=body.get("mrz_raw_text"),
            ocr_hint_fields=body.get("ocr_hint_fields"),
        )
        if alignment_meta:
            ocr.extracted_fields["auto_alignment"] = alignment_meta

        # Extract & cache ID card portrait via SCRFD + AdaFace on front-side capture for 1:1 Selfie-ID Match!
        if side == "front":
            portrait_meta = self.face_service.try_extract_and_cache_id_card_portrait(
                session_id=body["session_id"],
                card_image_b64=target_img,
            )
            if portrait_meta:
                ocr.extracted_fields["id_portrait_biometrics"] = portrait_meta

        all_flags = list(tamper.flags) + list(ocr.validation_errors)
        return {
            "accepted": tamper.passed and ocr.accepted,
            "tamper_passed": tamper.passed,
            "tamper_score": tamper.tamper_score,
            "tamper_flags": all_flags,
            "extracted_fields": ocr.extracted_fields,
            "qr_ocr_cross_checked": ocr.qr_ocr_cross_checked,
            "mrz_cross_checked": ocr.mrz_cross_checked,
        }

    def get_models_status(self) -> Dict[str, Any]:
        st = OnnxModelZoo.instance().status()
        st["qdrant"] = self.face_service.store.stats()
        return st

    def enroll_watchlist(self, body: Dict[str, Any]) -> Dict[str, Any]:
        return self.face_service.enroll_watchlist_face(
            tenant_id=body.get("tenant_id", "default_finco"),
            suspect_id=body["suspect_id"],
            image_b64=body["image_b64"],
            label=body.get("label", "fraud_suspect"),
        )

    def get_shadow_stats(self) -> Dict[str, Any]:
        return self.pad_router.shadow_store.summary()

    def verify_nfc_chip(self, body: Dict[str, Any]) -> Dict[str, Any]:
        return self.nfc_service.verify_nfc_bundle(body)


ENGINE_CORE = VeroIdAiEngineCore()

try:
    from fastapi import FastAPI, Request

    fastapi_app = FastAPI(title="VeroID AI Engine", version="0.2.0")

    @fastapi_app.get("/healthz")
    async def healthz() -> Dict[str, Any]:
        return {
            "service": "veroid-ai-engine",
            "status": "ok",
            "version": "0.3.0",
            "runtime": "fastapi",
            "onnx": ENGINE_CORE.get_models_status(),
        }

    @fastapi_app.get("/internal/v1/models/status")
    async def models_status() -> Dict[str, Any]:
        return ENGINE_CORE.get_models_status()

    @fastapi_app.get("/internal/v1/pad/shadow-stats")
    async def pad_shadow_stats() -> Dict[str, Any]:
        return ENGINE_CORE.get_shadow_stats()

    @fastapi_app.post("/internal/v1/biometrics/evaluate")
    async def biometrics_evaluate(request: Request) -> Dict[str, Any]:
        return ENGINE_CORE.evaluate_biometrics(await request.json())

    @fastapi_app.post("/internal/v1/document/analyze")
    async def document_analyze(request: Request) -> Dict[str, Any]:
        return ENGINE_CORE.analyze_document(await request.json())

    @fastapi_app.post("/internal/v1/watchlist/enroll")
    async def watchlist_enroll(request: Request) -> Dict[str, Any]:
        return ENGINE_CORE.enroll_watchlist(await request.json())

    @fastapi_app.post("/internal/v1/nfc/verify")
    async def nfc_verify(request: Request) -> Dict[str, Any]:
        return ENGINE_CORE.verify_nfc_chip(await request.json())

except ImportError:
    fastapi_app = None  # type: ignore[assignment]


class _StdlibAiRequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, data: Dict[str, Any]) -> None:
        encoded = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/healthz":
            self._send_json(
                200,
                {
                    "service": "veroid-ai-engine",
                    "status": "ok",
                    "version": "0.3.0",
                    "runtime": "stdlib+onnx",
                    "onnx": ENGINE_CORE.get_models_status(),
                },
            )
        elif self.path == "/internal/v1/models/status":
            self._send_json(200, ENGINE_CORE.get_models_status())
        elif self.path == "/internal/v1/pad/shadow-stats":
            self._send_json(200, ENGINE_CORE.get_shadow_stats())
        else:
            self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": "invalid_json", "detail": str(exc)})
            return

        if self.path == "/internal/v1/biometrics/evaluate":
            self._send_json(200, ENGINE_CORE.evaluate_biometrics(body))
        elif self.path == "/internal/v1/document/analyze":
            self._send_json(200, ENGINE_CORE.analyze_document(body))
        elif self.path == "/internal/v1/watchlist/enroll":
            self._send_json(200, ENGINE_CORE.enroll_watchlist(body))
        elif self.path == "/internal/v1/nfc/verify":
            self._send_json(200, ENGINE_CORE.verify_nfc_chip(body))
        else:
            self._send_json(404, {"error": "not_found"})

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.info(fmt, *args)


def run_stdlib_server(host: str = "127.0.0.1", port: int = 8090) -> Tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer((host, port), _StdlibAiRequestHandler)
    return server, f"http://{host}:{server.server_port}"


if __name__ == "__main__":
    host = os.environ.get("VEROID_AI_HOST", "127.0.0.1")
    port = int(os.environ.get("VEROID_AI_PORT", "8090"))
    srv, url = run_stdlib_server(host, port)
    logger.info("VeroID AI Engine v0.2 listening on %s", url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.server_close()
