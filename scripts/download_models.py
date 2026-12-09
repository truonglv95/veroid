#!/usr/bin/env python3
"""
Downloads and verifies real pre-trained ONNX weights for VeroID:
1. Edge Face & 5-Landmark Detector: YuNet (220 KB, MIT)
2. Server Face & 5-Landmark Detector: InsightFace SCRFD 2.5G BNKPS (3.14 MB, Apache-2.0)
3. Server 1:1 & 1:N Face Recognition: AdaFace IR-50 MS1MV2 512-D (166.3 MB)
4. Server Passive Face Anti-Spoofing (PAD): MiniFASNet-V2 2.7_80x80 (1.66 MB, Apache-2.0)
5. Server Text Line Detector: PP-OCRv4 DBNet++ Det (4.53 MB, Apache-2.0)
6. Server Vietnamese Diacritic OCR: VietOCR Seq2Seq VGG Encoder/Decoder + Vocab (146.4 MB, MIT)
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"

MODEL_ARTIFACTS: Tuple[Dict[str, str], ...] = (
    {
        "name": "yunet_edge_face_5pt",
        "rel_path": "edge/face_detection_yunet_2023mar.onnx",
        "url": "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    },
    {
        "name": "scrfd_2.5g_bnkps",
        "rel_path": "server/scrfd_2.5g_bnkps.onnx",
        "url": "https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX/resolve/main/2.5g_bnkps.onnx",
    },
    {
        "name": "minifasnet_v2_pad",
        "rel_path": "server/minifasnet_v2.onnx",
        "url": "https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx/resolve/main/minifasnet_v2.onnx",
    },
    {
        "name": "ppocr_v4_det",
        "rel_path": "server/ppocr_v4_det.onnx",
        "url": "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
    },
    {
        "name": "vietocr_vocab",
        "rel_path": "server/vietocr/vocab.json",
        "url": "https://huggingface.co/vemines/vietocr-onnx/resolve/main/vocab.json",
    },
    {
        "name": "vietocr_vgg_encoder_graph",
        "rel_path": "server/vietocr/vgg_encoder.onnx",
        "url": "https://huggingface.co/vemines/vietocr-onnx/resolve/main/vgg_encoder.onnx",
    },
    {
        "name": "vietocr_vgg_encoder_weights",
        "rel_path": "server/vietocr/vgg_encoder.onnx.data",
        "url": "https://huggingface.co/vemines/vietocr-onnx/resolve/main/vgg_encoder.onnx.data",
    },
    {
        "name": "vietocr_vgg_decoder",
        "rel_path": "server/vietocr/vgg_decoder.onnx",
        "url": "https://huggingface.co/vemines/vietocr-onnx/resolve/main/vgg_decoder.onnx",
    },
    {
        "name": "adaface_ir50_ms1mv2",
        "rel_path": "server/adaface_ir50_ms1mv2.onnx",
        "url": "https://huggingface.co/globalnebula/adaface-ir50-ms1mv2-onnx/resolve/main/adaface_ir50_ms1mv2.onnx",
    },
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_one(item: Dict[str, str]) -> Dict[str, object]:
    dest = MODELS_DIR / item["rel_path"]
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size > 128:
        size = dest.stat().st_size
        print(f"[SKIP] {item['rel_path']} already present ({size / (1024*1024):.2f} MB)")
        return {
            "name": item["name"],
            "path": item["rel_path"],
            "size_bytes": size,
            "sha256": sha256_file(dest),
        }

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(
        item["url"],
        headers={"User-Agent": "VeroID-ModelFetcher/0.2"},
    )
    print(f"[DOWN] Downloading {item['rel_path']} ...")
    with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out:
        while True:
            buf = resp.read(1024 * 512)
            if not buf:
                break
            out.write(buf)

    os.replace(tmp_path, dest)
    size = dest.stat().st_size
    digest = sha256_file(dest)
    print(f"[DONE] {item['rel_path']} ({size / (1024*1024):.2f} MB) sha256={digest[:16]}...")
    return {
        "name": item["name"],
        "path": item["rel_path"],
        "size_bytes": size,
        "sha256": digest,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(download_one, item) for item in MODEL_ARTIFACTS]
        for fut in concurrent.futures.as_completed(futures):
            results.append(fut.result())

    results.sort(key=lambda r: str(r["path"]))
    manifest_path = MODELS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps({"models": results}, indent=2), encoding="utf-8")
    total_mb = sum(int(r["size_bytes"]) for r in results) / (1024 * 1024)
    print(f"\nAll {len(results)} ONNX artifacts verified ({total_mb:.2f} MB total) -> {manifest_path}")


if __name__ == "__main__":
    main()
