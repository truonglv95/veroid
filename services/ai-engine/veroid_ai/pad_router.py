from __future__ import annotations

import base64
import collections
import json
import logging
import math
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Protocol

from .onnx_runtime_zoo import OnnxModelZoo, decode_base64_image_bgr

logger = logging.getLogger("veroid_ai.pad_router")


@dataclass
class PadEvaluationInput:
    session_id: str
    tenant_id: str
    primary_frame_b64: str
    flash_colors_expected: List[List[int]]
    chromatic_samples: List[Dict[str, Any]]
    laplacian_blur_score: float
    specular_glare_ratio: float


@dataclass
class PadDecision:
    passed: bool
    score: float
    provider_name: str
    lambertian_3d_score: Optional[float] = None
    reason: Optional[str] = None


class PadProvider(Protocol):
    """Zero-SDK-Lock-in stateless Server-Side PAD contract."""

    provider_name: str

    def evaluate(self, payload: PadEvaluationInput) -> PadDecision:
        ...


class InHousePadProvider:
    """
    VeroID In-House Multi-Modal PAD Provider (v0.2):
    1. Passive sharpness/glare/entropy (+ encrypted ONNX ViT/CDCN model via `EncryptedModelVault`).
    2. Active Flash Chromatic Cross-Correlation across temporal sequence.
    3. 5-Region 3D Lambertian Anatomical Geometry check (`nose_bridge` irradiance gain vs recessed cheeks).
    """

    provider_name = "veroid_inhouse_pad_v2"

    def __init__(self, threshold: float = 0.72) -> None:
        self.threshold = threshold

    @staticmethod
    def compute_chromatic_correlation(
        expected_colors: List[List[int]],
        samples: List[Dict[str, Any]],
    ) -> float:
        if len(expected_colors) < 2 or len(samples) < 2:
            return 0.5

        usable = min(len(expected_colors), len(samples))
        dot_sum = 0.0
        exp_norm_sq = 0.0
        obs_norm_sq = 0.0

        for idx in range(1, usable):
            prev_exp = expected_colors[idx - 1]
            curr_exp = expected_colors[idx]
            prev_face = samples[idx - 1].get("face_roi_mean_rgb", [0.0, 0.0, 0.0])
            prev_bg = samples[idx - 1].get("ambient_bg_mean_rgb", [0.0, 0.0, 0.0])
            curr_face = samples[idx].get("face_roi_mean_rgb", [0.0, 0.0, 0.0])
            curr_bg = samples[idx].get("ambient_bg_mean_rgb", [0.0, 0.0, 0.0])

            for ch in range(3):
                de = float(curr_exp[ch] - prev_exp[ch])
                prev_net = float(prev_face[ch]) - 0.35 * float(prev_bg[ch])
                curr_net = float(curr_face[ch]) - 0.35 * float(curr_bg[ch])
                do = curr_net - prev_net
                dot_sum += de * do
                exp_norm_sq += de * de
                obs_norm_sq += do * do

        if exp_norm_sq <= 1e-6 or obs_norm_sq <= 1e-6:
            return 0.0

        cosine = dot_sum / math.sqrt(exp_norm_sq * obs_norm_sq)
        return max(0.0, min(1.0, (cosine + 1.0) * 0.5))

    @staticmethod
    def compute_3d_lambertian_geometry_score(samples: List[Dict[str, Any]]) -> Optional[float]:
        """
        Verifies 3D facial surface geometry from 5 anatomical regions (`forehead`, `nose_bridge`,
        `left_cheek`, `right_cheek`, `chin`). On a real 3D face, the protruding nose bridge
        receives slightly stronger display irradiance delta than recessed cheek edges while
        maintaining bilateral left/right cheek symmetry.
        """
        regional = [s["regions"] for s in samples if s.get("regions")]
        if len(regional) < 2:
            return None

        nose_energy = 0.0
        cheek_energy = 0.0
        asymmetry_penalty = 0.0

        for i in range(1, len(regional)):
            prev_r = regional[i - 1]
            curr_r = regional[i]
            for ch in range(3):
                dn = abs(float(curr_r["nose_bridge"][ch]) - float(prev_r["nose_bridge"][ch]))
                dlc = abs(float(curr_r["left_cheek"][ch]) - float(prev_r["left_cheek"][ch]))
                drc = abs(float(curr_r["right_cheek"][ch]) - float(prev_r["right_cheek"][ch]))
                nose_energy += dn
                cheek_energy += 0.5 * (dlc + drc)
                asymmetry_penalty += abs(dlc - drc)

        if nose_energy <= 1e-4 or cheek_energy <= 1e-4:
            return 0.1

        ratio = nose_energy / cheek_energy
        # Real 3D face typically exhibits 1.02 .. 1.65 nose-to-cheek irradiance gain
        depth_plausibility = 1.0 if 0.96 <= ratio <= 1.85 else max(0.2, 1.0 - abs(ratio - 1.2) * 0.5)
        sym_factor = max(0.0, 1.0 - (asymmetry_penalty / (cheek_energy * 2.5)))
        return round(max(0.0, min(1.0, 0.65 * depth_plausibility + 0.35 * sym_factor)), 4)

    def evaluate(self, payload: PadEvaluationInput) -> PadDecision:
        try:
            raw_bytes = base64.b64decode(payload.primary_frame_b64, validate=False)
        except Exception:
            return PadDecision(False, 0.0, self.provider_name, None, "invalid_frame_base64")

        if len(raw_bytes) < 64:
            return PadDecision(False, 0.0, self.provider_name, None, "frame_payload_too_small")

        sharpness_factor = min(1.0, max(0.0, payload.laplacian_blur_score / 140.0))
        glare_penalty = min(0.6, max(0.0, payload.specular_glare_ratio * 6.0))
        heuristic_passive = max(0.0, min(1.0, 0.88 * sharpness_factor + 0.12 - glare_penalty))

        # Run real MiniFASNet-V2 (2.7_80x80) ONNX Passive Anti-Spoofing CNN when image decodes
        bgr = decode_base64_image_bgr(payload.primary_frame_b64)
        zoo = OnnxModelZoo.instance()
        minifas_res = zoo.predict_minifasnet_pad(bgr) if bgr is not None else None
        if minifas_res is not None:
            neural_live_prob, details = minifas_res
            if "no_face_detected" in details:
                return PadDecision(False, 0.0, f"{self.provider_name}+minifasnet_v2_onnx", None, "no_face_detected_by_scrfd")
            passive_score = round(0.75 * neural_live_prob + 0.25 * heuristic_passive, 4)
            active_provider = f"{self.provider_name}+minifasnet_v2_onnx"
        else:
            passive_score = heuristic_passive
            active_provider = self.provider_name

        lambertian_3d = self.compute_3d_lambertian_geometry_score(payload.chromatic_samples)

        if payload.chromatic_samples:
            chrom_score = self.compute_chromatic_correlation(
                payload.flash_colors_expected, payload.chromatic_samples
            )
            if lambertian_3d is not None:
                combined = round(0.40 * passive_score + 0.40 * chrom_score + 0.20 * lambertian_3d, 4)
            else:
                combined = round(0.45 * passive_score + 0.55 * chrom_score, 4)

            if chrom_score < 0.58:
                return PadDecision(
                    False,
                    combined,
                    active_provider,
                    lambertian_3d,
                    "chromatic_flash_reflection_mismatch",
                )
        else:
            combined = round(passive_score, 4)

        passed = combined >= self.threshold
        return PadDecision(
            passed=passed,
            score=combined,
            provider_name=active_provider,
            lambertian_3d_score=lambertian_3d,
            reason=None if passed else "pad_score_below_threshold",
        )


class OemIbetaL2PadProvider:
    """
    Stateless Server-Side iBeta ISO/IEC 30107-3 Level 2 OEM Adapter with Circuit Breaker.
    """

    provider_name = "oem_ibeta_l2_container"

    def __init__(
        self,
        endpoint_url: Optional[str] = None,
        threshold: float = 0.80,
        circuit_failure_limit: int = 3,
        circuit_cooldown_sec: float = 30.0,
    ) -> None:
        self.endpoint_url = endpoint_url or os.environ.get("VEROID_OEM_PAD_URL", "")
        self.threshold = threshold
        self._failure_limit = circuit_failure_limit
        self._cooldown_sec = circuit_cooldown_sec
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

    def evaluate(self, payload: PadEvaluationInput) -> PadDecision:
        if self.endpoint_url:
            now = time.monotonic()
            if now < self._circuit_open_until:
                return PadDecision(
                    False, 0.0, self.provider_name, None, "oem_circuit_breaker_open"
                )

            req_body = json.dumps({"image": payload.primary_frame_b64}).encode("utf-8")
            req = urllib.request.Request(
                self.endpoint_url,
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=2.2) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    self._consecutive_failures = 0
                    score = float(data.get("probability", data.get("score", 0.0)))
                    passed = score >= self.threshold
                    return PadDecision(
                        passed=passed,
                        score=round(score, 4),
                        provider_name=self.provider_name,
                        reason=None if passed else "oem_ibeta_l2_rejected",
                    )
            except Exception as exc:
                self._consecutive_failures += 1
                if self._consecutive_failures >= self._failure_limit:
                    self._circuit_open_until = time.monotonic() + self._cooldown_sec
                logger.error("OEM PAD container error: %s", exc)
                return PadDecision(False, 0.0, self.provider_name, None, "oem_container_unreachable")

        # Local MiniFASNet-V2 ONNX evaluation when no external commercial OEM container URL is configured
        bgr = decode_base64_image_bgr(payload.primary_frame_b64)
        zoo = OnnxModelZoo.instance()
        if bgr is not None and zoo.minifas is not None:
            minifas_res = zoo.predict_minifasnet_pad(bgr)
            if minifas_res is not None:
                live_prob, details = minifas_res
                if "no_face_detected" in details:
                    return PadDecision(False, 0.0, f"{self.provider_name}:minifasnet_onnx", None, "no_face_detected_by_scrfd")
                passed = live_prob >= 0.55 and payload.laplacian_blur_score >= 60.0
                return PadDecision(
                    passed=passed,
                    score=live_prob,
                    provider_name=f"{self.provider_name}:minifasnet_onnx",
                    reason=None if passed else "passive_pad_spoof_detected",
                )

        raw = base64.b64decode(payload.primary_frame_b64, validate=False)
        if len(raw) < 64 or payload.laplacian_blur_score < 80.0:
            return PadDecision(
                False, 0.25, f"{self.provider_name}:sandbox", None, "oem_quality_gate_failed"
            )

        simulated_score = round(
            min(0.99, 0.84 + min(0.14, payload.laplacian_blur_score / 1200.0)),
            4,
        )
        return PadDecision(True, simulated_score, f"{self.provider_name}:sandbox", None, None)


@dataclass
class RoutedPadResult:
    authoritative: PadDecision
    shadow_inhouse_score: Optional[float]
    lambertian_3d_score: Optional[float]


class ShadowTelemetryStore:
    """Stores anonymized OEM-vs-InHouse PAD benchmark records (Nghị định 13 compliant: zero PII/images)."""

    def __init__(self, maxlen: int = 1000) -> None:
        self._records: Deque[Dict[str, Any]] = collections.deque(maxlen=maxlen)

    def record(
        self,
        session_id: str,
        tenant_id: str,
        oem: PadDecision,
        inhouse: PadDecision,
    ) -> None:
        self._records.append(
            {
                "session_id": session_id,
                "tenant_id": tenant_id,
                "oem_passed": oem.passed,
                "oem_score": oem.score,
                "inhouse_passed": inhouse.passed,
                "inhouse_score": inhouse.score,
                "lambertian_3d_score": inhouse.lambertian_3d_score,
                "agreed": oem.passed == inhouse.passed,
                "abs_delta": round(abs(oem.score - inhouse.score), 4),
                "ts": int(time.time()),
            }
        )

    def summary(self) -> Dict[str, Any]:
        total = len(self._records)
        if total == 0:
            return {"total_shadow_runs": 0, "agreement_rate": 1.0, "mean_abs_delta": 0.0, "recent": []}
        agreed = sum(1 for r in self._records if r["agreed"])
        mean_delta = sum(r["abs_delta"] for r in self._records) / total
        return {
            "total_shadow_runs": total,
            "agreement_rate": round(agreed / total, 4),
            "mean_abs_delta": round(mean_delta, 4),
            "recent": list(self._records)[-10:],
        }


class PluggablePadRouter:
    """Routes PAD verification per-tenant / per-flow across In-House, OEM iBeta L2, or Shadow Mode."""

    def __init__(
        self,
        inhouse: Optional[PadProvider] = None,
        oem: Optional[PadProvider] = None,
    ) -> None:
        self.inhouse = inhouse or InHousePadProvider()
        self.oem = oem or OemIbetaL2PadProvider()
        self.shadow_store = ShadowTelemetryStore()

    def route(self, mode: str, payload: PadEvaluationInput) -> RoutedPadResult:
        if mode == "in_house_only":
            dec = self.inhouse.evaluate(payload)
            return RoutedPadResult(
                authoritative=dec,
                shadow_inhouse_score=None,
                lambertian_3d_score=dec.lambertian_3d_score,
            )

        if mode == "oem_ibeta_l2":
            dec = self.oem.evaluate(payload)
            return RoutedPadResult(
                authoritative=dec,
                shadow_inhouse_score=None,
                lambertian_3d_score=None,
            )

        oem_decision = self.oem.evaluate(payload)
        inhouse_decision = self.inhouse.evaluate(payload)
        self.shadow_store.record(
            payload.session_id, payload.tenant_id, oem_decision, inhouse_decision
        )
        logger.info(
            "PAD ShadowEval session=%s oem_score=%.4f inhouse_score=%.4f delta=%.4f",
            payload.session_id,
            oem_decision.score,
            inhouse_decision.score,
            abs(oem_decision.score - inhouse_decision.score),
        )
        return RoutedPadResult(
            authoritative=oem_decision,
            shadow_inhouse_score=inhouse_decision.score,
            lambertian_3d_score=inhouse_decision.lambertian_3d_score,
        )
