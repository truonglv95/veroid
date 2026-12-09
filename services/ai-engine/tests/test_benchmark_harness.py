from __future__ import annotations

import unittest

from veroid_ai.benchmark_harness import (
    compute_pad_metrics,
    compute_roc_det_metrics,
    render_html_audit_report,
    run_onnx_benchmark,
)


class BiometricBenchmarkHarnessTests(unittest.TestCase):
    def test_roc_det_and_pad_metrics_math(self) -> None:
        genuine = [0.72, 0.81, 0.85, 0.90, 0.65]
        impostor = [0.02, -0.05, 0.11, 0.08, -0.10, 0.15]
        roc = compute_roc_det_metrics(genuine, impostor)
        self.assertEqual(roc["eer"], 0.0)
        self.assertGreater(roc["d_prime"], 5.0)
        self.assertEqual(roc["tt50_far_0_01_pct"]["tar"], 1.0)
        self.assertTrue(roc["tt50_far_0_01_pct"]["compliant_frr_under_5pct"])

        pad = compute_pad_metrics([0.99, 0.96, 0.91], [0.05, 0.12, 0.02], threshold=0.50)
        self.assertEqual(pad["apcer"], 0.0)
        self.assertEqual(pad["bpcer"], 0.0)
        self.assertEqual(pad["acer"], 0.0)
        self.assertTrue(pad["ibeta_l2_target_acer_under_2pct"])

    def test_real_onnx_fixture_benchmark_and_html_report(self) -> None:
        report = run_onnx_benchmark(None)
        fr = report["face_recognition"]
        self.assertEqual(report["mode"], "augmented_fixture_eval")
        self.assertGreater(fr["d_prime"], 4.0)
        self.assertEqual(fr["tt50_far_0_01_pct"]["far"], 0.0)
        self.assertGreater(fr["tt50_far_0_01_pct"]["tar"], 0.95)
        self.assertLess(report["latency_ms"]["p95"], 500.0)

        html = render_html_audit_report(report)
        self.assertIn("ROC Curve", html)
        self.assertIn("<polyline", html)


if __name__ == "__main__":
    unittest.main()
