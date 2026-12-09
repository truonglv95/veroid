from __future__ import annotations

import base64
import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("veroid_ai.onnx_zoo")

try:
    import cv2
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    HAS_ONNX_STACK = True
except ImportError:
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]
    ort = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]
    HAS_ONNX_STACK = False


@dataclass
class DetectedFace:
    score: float
    bbox: List[float]  # [x1, y1, x2, y2]
    landmarks_5pt: List[List[float]]  # [[lx,ly], [rx,ry], [nx,ny], [mlx,mly], [mrx,mry]]


def decode_base64_image_bgr(image_b64: str) -> Optional[Any]:
    """Decodes base64 JPEG/PNG/WebP into an OpenCV BGR uint8 ndarray, or None if not a valid image."""
    if not HAS_ONNX_STACK or not image_b64:
        return None
    try:
        clean = image_b64.split(",")[-1] if "," in image_b64 else image_b64
        raw = base64.b64decode(clean, validate=False)
        if len(raw) < 64:
            return None
        buf = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return bgr
    except Exception:
        return None


def _nms_boxes(boxes: Any, scores: Any, iou_thresh: float = 0.40) -> List[int]:
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class OnnxModelZoo:
    """
    Thread-safe lazy-loaded ONNX Runtime session registry for VeroID:
    - `scrfd_2.5g_bnkps.onnx`: Multi-face detection + 5-point facial landmarks
    - `adaface_ir50_ms1mv2.onnx`: 512-D cross-domain Face Recognition (ID portrait vs Live Selfie)
    - `minifasnet_v2.onnx`: Single-frame Passive Presentation Attack Detection (`2.7_80x80`)
    - `ppocr_v4_det.onnx` + `vietocr/vgg_{encoder,decoder}.onnx`: Full Vietnamese Diacritic OCR
    """

    _instance: Optional["OnnxModelZoo"] = None
    _lock = threading.Lock()

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        default_root = Path(__file__).resolve().parents[3] / "models"
        self.models_dir = Path(os.environ.get("VEROID_MODELS_DIR", str(models_dir or default_root)))
        self._sess_lock = threading.Lock()
        self._scrfd: Optional[Any] = None
        self._adaface: Optional[Any] = None
        self._minifas: Optional[Any] = None
        self._ocr_det: Optional[Any] = None
        self._viet_enc: Optional[Any] = None
        self._viet_dec: Optional[Any] = None
        self._viet_vocab: Optional[str] = None

    @classmethod
    def instance(cls) -> "OnnxModelZoo":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _load_session(self, rel_path: str) -> Optional[Any]:
        if not HAS_ONNX_STACK:
            return None
        full = self.models_dir / rel_path
        if not full.exists():
            logger.warning("ONNX model file not found at %s", full)
            return None
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(full), sess_options=opts, providers=["CPUExecutionProvider"])
        logger.info("Loaded ONNX model: %s", rel_path)
        return sess

    @property
    def scrfd(self) -> Optional[Any]:
        if self._scrfd is None:
            with self._sess_lock:
                if self._scrfd is None:
                    self._scrfd = self._load_session("server/scrfd_2.5g_bnkps.onnx")
        return self._scrfd

    @property
    def adaface(self) -> Optional[Any]:
        if self._adaface is None:
            with self._sess_lock:
                if self._adaface is None:
                    self._adaface = self._load_session("server/adaface_ir50_ms1mv2.onnx")
        return self._adaface

    @property
    def minifas(self) -> Optional[Any]:
        if self._minifas is None:
            with self._sess_lock:
                if self._minifas is None:
                    self._minifas = self._load_session("server/minifasnet_v2.onnx")
        return self._minifas

    def _ensure_ocr(self) -> bool:
        if not HAS_ONNX_STACK:
            return False
        if self._ocr_det is None:
            with self._sess_lock:
                if self._ocr_det is None:
                    self._ocr_det = self._load_session("server/ppocr_v4_det.onnx")
                    self._viet_enc = self._load_session("server/vietocr/vgg_encoder.onnx")
                    self._viet_dec = self._load_session("server/vietocr/vgg_decoder.onnx")
                    vocab_path = self.models_dir / "server/vietocr/vocab.json"
                    if vocab_path.exists():
                        self._viet_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        return bool(self._ocr_det and self._viet_enc and self._viet_dec and self._viet_vocab)

    def status(self) -> Dict[str, Any]:
        return {
            "onnx_runtime_available": HAS_ONNX_STACK,
            "ort_version": getattr(ort, "__version__", None) if HAS_ONNX_STACK else None,
            "models_dir": str(self.models_dir),
            "weights_present": {
                "yunet_edge": (self.models_dir / "edge/face_detection_yunet_2023mar.onnx").exists(),
                "scrfd_2.5g_bnkps": (self.models_dir / "server/scrfd_2.5g_bnkps.onnx").exists(),
                "adaface_ir50_512d": (self.models_dir / "server/adaface_ir50_ms1mv2.onnx").exists(),
                "minifasnet_v2_pad": (self.models_dir / "server/minifasnet_v2.onnx").exists(),
                "ppocr_v4_det": (self.models_dir / "server/ppocr_v4_det.onnx").exists(),
                "vietocr_seq2seq": (self.models_dir / "server/vietocr/vgg_decoder.onnx").exists(),
            },
        }

    def detect_faces_scrfd(
        self,
        bgr: Any,
        conf_thresh: float = 0.45,
        nms_thresh: float = 0.40,
    ) -> List[DetectedFace]:
        sess = self.scrfd
        if sess is None or bgr is None:
            return []

        h, w = bgr.shape[:2]
        im_ratio = float(h) / float(w)
        if im_ratio > 1.0:
            new_h = 640
            new_w = max(1, int(new_h / im_ratio))
        else:
            new_w = 640
            new_h = max(1, int(new_w * im_ratio))
        det_scale = float(new_h) / float(h)

        resized = cv2.resize(bgr, (new_w, new_h))
        det_img = np.zeros((640, 640, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        rgb_blob = (cv2.cvtColor(det_img, cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 128.0
        rgb_blob = np.transpose(rgb_blob, (2, 0, 1))[None, ...]
        outs = sess.run(None, {"input.1": rgb_blob})

        all_boxes = []
        all_scores = []
        all_kps = []

        for idx, stride in enumerate((8, 16, 32)):
            scores = outs[idx][0, :, 0]
            mask = scores >= conf_thresh
            if not np.any(mask):
                continue

            bboxes = outs[idx + 3][0][mask] * stride
            kps = outs[idx + 6][0][mask] * stride
            scores_f = scores[mask]

            gh, gw = 640 // stride, 640 // stride
            yv, xv = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
            centers = np.stack([xv, yv], axis=-1).reshape(-1, 2)
            centers = (np.repeat(centers, 2, axis=0) * stride)[mask]

            x1 = (centers[:, 0] - bboxes[:, 0]) / det_scale
            y1 = (centers[:, 1] - bboxes[:, 1]) / det_scale
            x2 = (centers[:, 0] + bboxes[:, 2]) / det_scale
            y2 = (centers[:, 1] + bboxes[:, 3]) / det_scale
            boxes_s = np.stack([x1, y1, x2, y2], axis=-1)

            kps_r = kps.reshape(-1, 5, 2)
            kps_x = (centers[:, 0:1] + kps_r[:, :, 0]) / det_scale
            kps_y = (centers[:, 1:2] + kps_r[:, :, 1]) / det_scale
            kps_s = np.stack([kps_x, kps_y], axis=-1)

            all_boxes.append(boxes_s)
            all_scores.append(scores_f)
            all_kps.append(kps_s)

        if not all_boxes:
            return []

        cat_boxes = np.concatenate(all_boxes, axis=0)
        cat_scores = np.concatenate(all_scores, axis=0)
        cat_kps = np.concatenate(all_kps, axis=0)

        keep = _nms_boxes(cat_boxes, cat_scores, nms_thresh)
        results: List[DetectedFace] = []
        for i in keep:
            results.append(
                DetectedFace(
                    score=round(float(cat_scores[i]), 4),
                    bbox=[float(v) for v in cat_boxes[i]],
                    landmarks_5pt=[[float(pt[0]), float(pt[1])] for pt in cat_kps[i]],
                )
            )

        # Sort by face area * score descending so primary subject is index 0
        results.sort(
            key=lambda f: max(1.0, (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) * f.score,
            reverse=True,
        )
        return results

    def predict_minifasnet_pad(
        self,
        bgr: Any,
        face_bbox: Optional[List[float]] = None,
    ) -> Optional[Tuple[float, Dict[str, float]]]:
        """
        Runs `minifasnet_v2.onnx` (`2.7_80x80`) on raw [0..255] float32 BGR crop.
        Class probabilities: index 1 = Genuine Live Face; index 0 & 2 = Print / Replay Spoof.
        """
        sess = self.minifas
        if sess is None or bgr is None:
            return None

        h, w = bgr.shape[:2]
        if face_bbox is None:
            faces = self.detect_faces_scrfd(bgr)
            if not faces:
                return 0.0, {"no_face_detected": 1.0}
            face_bbox = faces[0].bbox

        x1, y1, x2, y2 = face_bbox
        bw = max(16.0, x2 - x1)
        bh = max(16.0, y2 - y1)
        cx = x1 + bw * 0.5
        cy = y1 + bh * 0.5
        side = max(bw, bh) * 2.7

        nx1 = int(round(cx - side * 0.5))
        ny1 = int(round(cy - side * 0.5))
        nx2 = int(round(cx + side * 0.5))
        ny2 = int(round(cy + side * 0.5))

        # Reflect-pad boundary when 2.7x context window extends outside frame
        pad_left = max(0, -nx1)
        pad_top = max(0, -ny1)
        pad_right = max(0, nx2 - w)
        pad_bot = max(0, ny2 - h)

        if pad_left or pad_top or pad_right or pad_bot:
            padded = cv2.copyMakeBorder(
                bgr, pad_top, pad_bot, pad_left, pad_right, cv2.BORDER_REFLECT_101
            )
            crop = padded[ny1 + pad_top : ny2 + pad_top, nx1 + pad_left : nx2 + pad_left]
        else:
            crop = bgr[ny1:ny2, nx1:nx2]

        if crop.size == 0:
            return None

        crop80 = cv2.resize(crop, (80, 80), interpolation=cv2.INTER_LINEAR)
        # Empirically verified: upstream MiniFASNetV2 expects raw [0..255] float32 BGR NCHW
        inp = np.transpose(crop80.astype(np.float32), (2, 0, 1))[None, ...]
        logits = sess.run(None, {"input": inp})[0][0]
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)

        live_prob = round(float(probs[1]), 4)
        return live_prob, {
            "live_prob": live_prob,
            "spoof_print_prob": round(float(probs[0]), 4),
            "spoof_replay_prob": round(float(probs[2]), 4),
        }

    def extract_adaface_embedding(
        self,
        bgr: Any,
        umeyama_2x3: List[List[float]],
    ) -> Optional[List[float]]:
        sess = self.adaface
        if sess is None or bgr is None:
            return None

        mat = np.array(umeyama_2x3, dtype=np.float32)
        aligned_bgr = cv2.warpAffine(bgr, mat, (112, 112), borderValue=(0, 0, 0))
        inp = (aligned_bgr.astype(np.float32) - 127.5) / 127.5
        inp = np.transpose(inp, (2, 0, 1))[None, ...]
        emb = sess.run(["embedding"], {"input": inp})[0][0]
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-12:
            return None
        return [float(v / norm) for v in emb]

    def run_vietnamese_ocr(self, bgr: Any) -> Optional[Dict[str, Any]]:
        """
        Executes PP-OCRv4 DBNet++ text detection + VietOCR VGG-Transformer recognition
        to extract structured Vietnamese ID fields from a real CCCD / Thẻ căn cước / CMND image.
        """
        if not self._ensure_ocr() or bgr is None:
            return None

        orig_h, orig_w = bgr.shape[:2]
        # Scale large images down to max side 1024 for fast ~45ms DBNet inference
        scale = 1.0
        if max(orig_h, orig_w) > 1024:
            scale = 1024.0 / float(max(orig_h, orig_w))
            work_bgr = cv2.resize(
                bgr, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA
            )
        else:
            work_bgr = bgr

        h, w = work_bgr.shape[:2]
        nh = ((h + 31) // 32) * 32
        nw = ((w + 31) // 32) * 32
        padded = np.full((nh, nw, 3), 255, dtype=np.uint8)
        padded[:h, :w] = work_bgr

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = ((padded.astype(np.float32) / 255.0) - mean) / std
        inp = np.transpose(inp, (2, 0, 1))[None, ...]

        assert self._ocr_det is not None
        prob_map = self._ocr_det.run(None, {"x": inp})[0][0, 0, :h, :w]
        mask = (prob_map > 0.30).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 6))
        mask = cv2.dilate(mask, kernel, iterations=1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes: List[Tuple[int, int, int, int]] = []
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw >= 22 and bh >= 10:
                boxes.append(
                    (
                        int(by / scale),
                        int(bx / scale),
                        int(bw / scale),
                        int(bh / scale),
                    )
                )

        # Sort reading order top-to-bottom (bucketed by 16px rows), then left-to-right
        boxes.sort(key=lambda b: (b[0] // 18, b[1]))

        rgb_pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        vocab = self._viet_vocab or ""
        vocab_len = len(vocab)
        lines: List[str] = []

        for by, bx, bw, bh in boxes[:22]:
            x0 = max(0, bx - 6)
            y0 = max(0, by - 4)
            x1 = min(orig_w, bx + bw + 8)
            y1 = min(orig_h, by + bh + 4)
            if x1 - x0 < 12 or y1 - y0 < 8:
                continue

            crop = rgb_pil.crop((x0, y0, x1, y1))
            tw = max(32, ((int(round(crop.width * 32.0 / max(1, crop.height))) + 3) // 4) * 4)
            tw = min(tw, 640)
            carr = (
                np.asarray(crop.resize((tw, 32), Image.Resampling.BICUBIC), dtype=np.float32)
                / 255.0
            )
            carr = np.transpose(carr, (2, 0, 1))[None, ...]

            assert self._viet_enc is not None and self._viet_dec is not None
            memory = self._viet_enc.run(None, {"img": carr})[0]
            tokens = [1]  # <sos>
            for _ in range(72):
                tgt = np.array(tokens, dtype=np.int64)[:, None]
                out = self._viet_dec.run(None, {"tgt": tgt, "memory": memory})[0]
                next_id = int(np.argmax(out[0, -1]))
                if next_id in (0, 2):
                    break
                tokens.append(next_id)

            txt = "".join(vocab[t - 4] for t in tokens[1:] if 4 <= t < vocab_len + 4).strip()
            if txt:
                lines.append(txt)

        return parse_vietnamese_id_lines(lines)

    def analyze_document_forensics(self, bgr: Any) -> Dict[str, float]:
        """Computes real HSV saturation & 2D FFT high-frequency Moiré periodicity on decoded image."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mean_sat = float(np.mean(hsv[:, :, 1]) / 255.0)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # Resize central 256x256 patch for fast 2D FFT Moiré spike ratio
        patch = cv2.resize(gray, (256, 256)).astype(np.float32)
        patch -= np.mean(patch)
        fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(patch)))
        yy, xx = np.ogrid[-128:128, -128:128]
        rad = np.sqrt(xx * xx + yy * yy)
        ring = fft_mag[(rad >= 36) & (rad <= 108)]
        median_e = float(np.median(ring)) + 1e-5
        p999 = float(np.percentile(ring, 99.9))
        # Natural images have smooth 1/f spectral decay; screen Moiré creates sharp narrowband spikes (> 18x median)
        moire_spike_ratio = min(1.0, max(0.0, (p999 / median_e - 8.0) / 22.0))

        return {
            "mean_saturation": round(mean_sat, 4),
            "laplacian_var": round(lap_var, 2),
            "fft_moire_score": round(moire_spike_ratio, 4),
        }


def parse_vietnamese_id_lines(lines: List[str]) -> Dict[str, Any]:
    """Parses structured fields (`id_number`, `full_name`, `date_of_birth`, `gender`) from VietOCR lines."""
    joined = "\n".join(lines)
    extracted: Dict[str, Any] = {"ocr_lines": lines}

    m_id12 = re.search(r"\b(\d{12})\b", joined)
    if m_id12:
        extracted["id_number"] = m_id12.group(1)
    else:
        m_id9 = re.search(r"\b(\d{9})\b", joined)
        if m_id9:
            extracted["id_number"] = m_id9.group(1)

    m_dob = re.search(r"\b(\d{2}[/-]\d{2}[/-](?:19|20)\d{2})\b", joined)
    if m_dob:
        dob_str = m_dob.group(1).replace("-", "/")
        extracted["date_of_birth"] = dob_str
        extracted["birth_year"] = int(dob_str[-4:])

    for idx, ln in enumerate(lines):
        low = ln.lower()
        if "họ và tên" in low or "full name" in low:
            after_colon = ln.split(":", 1)[1].strip() if ":" in ln else ""
            if len(after_colon) >= 4:
                extracted["full_name"] = after_colon.upper()
            elif idx + 1 < len(lines):
                extracted["full_name"] = lines[idx + 1].strip().upper()

        if "giới tính" in low or "sex" in low:
            if "nữ" in low or "nu" in low or "female" in low:
                extracted["gender"] = "Nữ"
            elif "nam" in low or "male" in low:
                extracted["gender"] = "Nam"

    upper_all = joined.upper()
    if "CĂN CƯỚC CÔNG DÂN" in upper_all:
        extracted["detected_card_title"] = "CĂN CƯỚC CÔNG DÂN"
    elif "CĂN CƯỚC" in upper_all:
        extracted["detected_card_title"] = "THẺ CĂN CƯỚC (2024)"
    elif "PASSPORT" in upper_all or "HỘ CHIẾU" in upper_all:
        extracted["detected_card_title"] = "HỘ CHIẾU / PASSPORT"

    return extracted
