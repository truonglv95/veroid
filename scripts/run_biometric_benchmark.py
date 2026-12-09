#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "ai-engine"))

from veroid_ai.benchmark_harness import render_html_audit_report, run_onnx_benchmark  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VeroID ISO/IEC 19795 & Thông tư 50/2024/TT-NHNN Biometric Benchmark Runner"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional directory with identities/<id>/*.jpg and spoofs/<type>/*.jpg",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "reports",
        help="Directory to write biometric_benchmark.json and biometric_benchmark.html",
    )
    parser.add_argument("--pad-threshold", type=float, default=0.50)
    args = parser.parse_args()

    report = run_onnx_benchmark(args.dataset, pad_threshold=args.pad_threshold)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    json_path = args.out_dir / "biometric_benchmark.json"
    html_path = args.out_dir / "biometric_benchmark.html"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    html_path.write_text(render_html_audit_report(report), encoding="utf-8")

    fr = report["face_recognition"]
    tt50 = fr["tt50_far_0_01_pct"]
    pad = report.get("presentation_attack_detection") or {}
    print(
        json.dumps(
            {
                "mode": report["mode"],
                "eer": fr["eer"],
                "d_prime": fr["d_prime"],
                "tt50_tar_at_far_0_01pct": tt50["tar"],
                "tt50_frr_at_far_0_01pct": tt50["frr"],
                "pad_acer": pad.get("acer"),
                "latency_p95_ms": report["latency_ms"]["p95"],
                "report_html": str(html_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
