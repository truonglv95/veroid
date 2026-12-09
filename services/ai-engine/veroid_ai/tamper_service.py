from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from typing import List, Optional

from .onnx_runtime_zoo import OnnxModelZoo, decode_base64_image_bgr


@dataclass
class TamperCheckResult:
    passed: bool
    tamper_score: float
    flags: List[str]


def compute_byte_shannon_entropy(raw: bytes) -> float:
    """Measures byte distribution Shannon entropy (0..8 bits) to detect blank/flat synthetic buffers."""
    if not raw:
        return 0.0
    counts = [0] * 256
    step = max(1, len(raw) // 4096)
    sampled = 0
    for idx in range(0, len(raw), step):
        counts[raw[idx]] += 1
        sampled += 1
    entropy = 0.0
    for c in counts:
        if c > 0:
            p = c / sampled
            entropy -= p * math.log2(p)
    return entropy


def detect_periodic_moire_score(gray_row_samples: List[float]) -> float:
    """
    1D high-frequency periodic autocorrelation spike detector for LCD/OLED screen recapture Moiré patterns.
    Returns normalized periodic peak ratio in [0.0, 1.0].
    """
    n = len(gray_row_samples)
    if n < 32:
        return 0.0
    # High-pass first difference to isolate pixel-grid pitch
    hp = [gray_row_samples[i] - gray_row_samples[i - 1] for i in range(1, n)]
    energy = sum(v * v for v in hp)
    if energy <= 1e-6:
        return 0.0

    max_corr = 0.0
    # Screen pixel grid pitches typically repeat every 3..9 pixels in captured card ROI
    for lag in range(3, min(11, len(hp) // 2)):
        num = sum(hp[i] * hp[i - lag] for i in range(lag, len(hp)))
        corr = abs(num) / energy
        if corr > max_corr:
            max_corr = corr
    return min(1.0, max_corr)


class DocumentTamperService:
    """
    Multi-Signal Physical & Digital ID Card Tamper Forensics:
    1. Screen Recapture / Periodic Moiré detector + laminate glare hotspot inspection
    2. Black-and-white Photocopy / Low-chrominance check (when warped RGB sample is provided)
    3. Rescaling / Severe blur / Synthetic low-entropy buffer detection
    4. Hooks into encrypted ONNX TruFor / FFT model via `ModelVault` when mounted
    """

    def inspect(
        self,
        image_b64: str,
        laplacian_blur_score: float,
        specular_glare_ratio: float,
        mean_color_saturation: Optional[float] = None,
        scanline_luma_samples: Optional[List[float]] = None,
    ) -> TamperCheckResult:
        flags: List[str] = []
        risk = 0.04

        try:
            raw = base64.b64decode(image_b64, validate=False)
        except Exception:
            return TamperCheckResult(False, 1.0, ["invalid_base64_encoding"])

        if len(raw) < 48:
            return TamperCheckResult(False, 1.0, ["corrupted_image_stream"])

        # Run real OpenCV HSV chrominance & 2D FFT high-frequency Moiré forensics when image decodes
        bgr = decode_base64_image_bgr(image_b64)
        if bgr is not None:
            cv_metrics = OnnxModelZoo.instance().analyze_document_forensics(bgr)
            if mean_color_saturation is None:
                mean_color_saturation = cv_metrics["mean_saturation"]
            if cv_metrics["fft_moire_score"] > 0.72:
                flags.append("screen_recapture_2d_fft_moire_detected")
                risk += 0.60

        entropy = compute_byte_shannon_entropy(raw)
        if entropy < 1.8:
            flags.append("synthetic_flat_or_blank_image")
            risk += 0.55

        if laplacian_blur_score < 65.0:
            flags.append("blurry_or_rescaled_document")
            risk += 0.45

        if specular_glare_ratio > 0.08:
            flags.append("excessive_screen_or_laminate_glare")
            risk += 0.40

        if mean_color_saturation is not None and mean_color_saturation < 0.035:
            flags.append("grayscale_photocopy_detected")
            risk += 0.65

        if scanline_luma_samples:
            moire = detect_periodic_moire_score(scanline_luma_samples)
            if moire > 0.68:
                flags.append("screen_recapture_moire_detected")
                risk += 0.60

        tamper_score = round(min(1.0, risk), 4)
        passed = tamper_score < 0.45 and len(flags) == 0
        return TamperCheckResult(passed=passed, tamper_score=tamper_score, flags=flags)
