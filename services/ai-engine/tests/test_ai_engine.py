import base64
import datetime as dt
import unittest

from veroid_ai.app import VeroIdAiEngineCore
from veroid_ai.face_service import ARCFACE_REF_5PT, compute_umeyama_similarity_2x3
from veroid_ai.model_vault import EncryptedModelVault
from veroid_ai.ocr_service import (
    compute_icao_mrz_check_digit,
    compute_vn_statutory_expiry,
    parse_and_verify_icao_mrz,
    validate_vn_12_digit_id,
)


class VeroIdAiEngineV2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = VeroIdAiEngineCore()
        self.sample_frame_b64 = base64.b64encode(
            bytes((i * 73 + 19) % 256 for i in range(512))
        ).decode("ascii")

    def test_shadow_eval_with_5region_3d_lambertian_geometry(self) -> None:
        expected_colors = [[255, 30, 60], [20, 230, 110], [30, 100, 255]]
        # Nose bridge receives ~1.25x irradiance delta relative to recessed symmetric cheeks
        samples = [
            {
                "face_roi_mean_rgb": [150.0, 110.0, 112.0],
                "ambient_bg_mean_rgb": [40.0, 40.0, 40.0],
                "regions": {
                    "forehead": [152.0, 111.0, 113.0],
                    "nose_bridge": [162.0, 108.0, 110.0],
                    "left_cheek": [146.0, 112.0, 113.0],
                    "right_cheek": [145.0, 112.0, 114.0],
                    "chin": [142.0, 111.0, 112.0],
                },
            },
            {
                "face_roi_mean_rgb": [118.0, 148.0, 122.0],
                "ambient_bg_mean_rgb": [40.0, 40.0, 40.0],
                "regions": {
                    "forehead": [117.0, 150.0, 121.0],
                    "nose_bridge": [112.0, 158.0, 122.0],
                    "left_cheek": [120.0, 145.0, 122.0],
                    "right_cheek": [121.0, 144.0, 123.0],
                    "chin": [122.0, 141.0, 121.0],
                },
            },
            {
                "face_roi_mean_rgb": [120.0, 124.0, 155.0],
                "ambient_bg_mean_rgb": [40.0, 40.0, 40.0],
                "regions": {
                    "forehead": [120.0, 124.0, 157.0],
                    "nose_bridge": [118.0, 122.0, 166.0],
                    "left_cheek": [121.0, 125.0, 151.0],
                    "right_cheek": [122.0, 125.0, 150.0],
                    "chin": [121.0, 125.0, 147.0],
                },
            },
        ]
        res = self.engine.evaluate_biometrics(
            {
                "session_id": "vrd_test_1",
                "tenant_id": "bank_vn",
                "pad_routing_mode": "shadow_eval",
                "customer_id": "cust_001",
                "primary_frame_b64": self.sample_frame_b64,
                "flash_colors_expected": expected_colors,
                "chromatic_samples": samples,
                "laplacian_blur_score": 165.0,
                "specular_glare_ratio": 0.01,
            }
        )
        self.assertTrue(res["pad_passed"])
        self.assertGreater(res["lambertian_3d_score"], 0.85)
        self.assertGreater(res["shadow_inhouse_score"], 0.80)
        stats = self.engine.get_shadow_stats()
        self.assertEqual(stats["total_shadow_runs"], 1)
        self.assertEqual(stats["agreement_rate"], 1.0)

    def test_inhouse_pad_rejects_static_replay(self) -> None:
        expected_colors = [[255, 0, 0], [0, 255, 0], [0, 0, 255]]
        static_samples = [
            {"face_roi_mean_rgb": [130.0, 120.0, 115.0], "ambient_bg_mean_rgb": [50.0, 50.0, 50.0]},
            {"face_roi_mean_rgb": [130.0, 120.0, 115.0], "ambient_bg_mean_rgb": [50.0, 50.0, 50.0]},
            {"face_roi_mean_rgb": [130.0, 120.0, 115.0], "ambient_bg_mean_rgb": [50.0, 50.0, 50.0]},
        ]
        res = self.engine.evaluate_biometrics(
            {
                "session_id": "vrd_test_spoof",
                "pad_routing_mode": "in_house_only",
                "primary_frame_b64": self.sample_frame_b64,
                "flash_colors_expected": expected_colors,
                "chromatic_samples": static_samples,
                "laplacian_blur_score": 150.0,
                "specular_glare_ratio": 0.01,
            }
        )
        self.assertFalse(res["pad_passed"])
        self.assertEqual(res["reason"], "chromatic_flash_reflection_mismatch")

    def test_icao_td1_mrz_and_3way_cross_validation_and_statutory_expiry(self) -> None:
        # Build authentic Vietnamese TD1 MRZ for ID 079095012345, DOB 950815, Exp 350815
        doc_serial = "095012345"
        doc_chk = compute_icao_mrz_check_digit(doc_serial)
        line1 = f"IDVNM{doc_serial}{doc_chk}079095012345<<<"
        self.assertEqual(len(line1), 30)

        dob = "950815"
        dob_chk = compute_icao_mrz_check_digit(dob)
        exp = "350815"
        exp_chk = compute_icao_mrz_check_digit(exp)
        opt2 = "<" * 11
        comp_input = line1[5:30] + f"{dob}{dob_chk}" + f"{exp}{exp_chk}" + opt2
        comp_chk = compute_icao_mrz_check_digit(comp_input)
        line2 = f"{dob}{dob_chk}M{exp}{exp_chk}VNM{opt2}{comp_chk}"
        line3 = "NGUYEN<<VAN<A<<<<<<<<<<<<<<<<<"
        mrz = f"{line1}\n{line2}\n{line3}"

        parsed_mrz = parse_and_verify_icao_mrz(mrz)
        self.assertTrue(parsed_mrz["valid"])
        self.assertEqual(parsed_mrz["id_number"], "079095012345")

        qr = "079095012345|025123456|Nguyễn Văn A|15081995|Nam|Quận 1, TP.HCM|10102022"
        doc_res = self.engine.analyze_document(
            {
                "session_id": "vrd_doc_3way",
                "document_type": "vn_tcc_2024",
                "card_side": "front",
                "image_b64": self.sample_frame_b64,
                "qr_raw_payload": qr,
                "mrz_raw_text": mrz,
                "ocr_hint_fields": {"id_number": "079095012345", "full_name": "NGUYỄN VĂN A"},
                "laplacian_blur_score": 180.0,
                "specular_glare_ratio": 0.02,
            }
        )
        self.assertTrue(doc_res["accepted"])
        self.assertTrue(doc_res["qr_ocr_cross_checked"])
        self.assertTrue(doc_res["mrz_cross_checked"])

        # Statutory 2-year grace rule: born 2000-06-01, issued 2024-01-01 (within 2 yrs of age 25) -> valid until age 40 (2040)!
        validity = compute_vn_statutory_expiry(
            dt.date(2000, 6, 1),
            issue_date=dt.date(2024, 1, 1),
            reference_date=dt.date(2026, 12, 8),
        )
        self.assertEqual(validity["expiry_date"], "2040-06-01")
        self.assertFalse(validity["is_expired"])

        errs = validate_vn_12_digit_id("079195012345", birth_year=1995, gender_vi="Nam")
        self.assertIn("gender_digit_mismatch", errs)

    def test_tamper_photocopy_and_moire_detection(self) -> None:
        # Periodic pixel pitch every 4 pixels -> Moiré screen recapture + grayscale photocopy
        periodic_scanline = [100.0 + (25.0 if (i % 4 == 0) else -8.0) for i in range(96)]
        res = self.engine.analyze_document(
            {
                "session_id": "vrd_tamper_1",
                "document_type": "vn_cccd_chip",
                "card_side": "front",
                "image_b64": self.sample_frame_b64,
                "laplacian_blur_score": 140.0,
                "specular_glare_ratio": 0.01,
                "mean_color_saturation": 0.012,
                "scanline_luma_samples": periodic_scanline,
            }
        )
        self.assertFalse(res["accepted"])
        self.assertIn("grayscale_photocopy_detected", res["tamper_flags"])
        self.assertIn("screen_recapture_moire_detected", res["tamper_flags"])

    def test_encrypted_model_vault_and_umeyama_alignment(self) -> None:
        vault = EncryptedModelVault(b"veroid-bank-root-secret", "aa55cc")
        dummy_onnx = b"ONNX_PROPRIETARY_ADAFACE_WEIGHTS_" * 32
        blob = vault.encrypt_model_bytes(dummy_onnx)
        self.assertNotIn(b"ONNX_PROPRIETARY", blob)
        recovered = vault.decrypt_model_bytes_in_ram(blob)
        self.assertEqual(recovered, dummy_onnx)

        wrong_vault = EncryptedModelVault(b"wrong-license-key", "aa55cc")
        with self.assertRaises(PermissionError):
            wrong_vault.decrypt_model_bytes_in_ram(blob)

        mat = compute_umeyama_similarity_2x3([list(p) for p in ARCFACE_REF_5PT])
        self.assertAlmostEqual(mat[0][0], 1.0, places=4)
        self.assertAlmostEqual(mat[1][1], 1.0, places=4)
        self.assertAlmostEqual(mat[0][2], 0.0, places=3)

    def test_real_onnx_vietocr_scrfd_minifasnet_and_adaface_1to1_card_match(self) -> None:
        from pathlib import Path

        fix_dir = Path(__file__).resolve().parents[3] / "models" / "fixtures"
        cccd_b64 = base64.b64encode((fix_dir / "sample_cccd_front.jpg").read_bytes()).decode("ascii")
        selfie_b64 = base64.b64encode((fix_dir / "sample_selfie.jpg").read_bytes()).decode("ascii")

        # 1. Analyze real JPEG CCCD with ZERO ocr_hint_fields -> PP-OCRv4 + VietOCR + SCRFD portrait extraction!
        doc_res = self.engine.analyze_document(
            {
                "session_id": "vrd_real_onnx_1",
                "document_type": "vn_cccd_chip",
                "card_side": "front",
                "image_b64": cccd_b64,
                "qr_raw_payload": "079095012345|025123456|Nguyễn Văn A|15081995|Nam|Quận 1, TP.HCM|10102022",
                "laplacian_blur_score": 185.0,
                "specular_glare_ratio": 0.01,
            }
        )
        self.assertTrue(doc_res["accepted"], f"Expected accepted doc, got {doc_res}")
        fields = doc_res["extracted_fields"]
        self.assertEqual(fields.get("ocr_engine"), "ppocr_v4_det+vietocr_vgg_transformer_onnx")
        self.assertEqual(fields.get("id_number"), "079095012345")
        self.assertTrue(fields.get("id_portrait_biometrics", {}).get("portrait_detected"))

        # 2. Match real Selfie JPEG against extracted CCCD portrait via SCRFD + MiniFASNet-V2 + AdaFace IR-50!
        bio_res = self.engine.evaluate_biometrics(
            {
                "session_id": "vrd_real_onnx_1",
                "tenant_id": "bank_onnx_test",
                "pad_routing_mode": "shadow_eval",
                "customer_id": "cust_real_01",
                "primary_frame_b64": selfie_b64,
                "flash_colors_expected": [],
                "chromatic_samples": [],
                "laplacian_blur_score": 175.0,
                "specular_glare_ratio": 0.01,
            }
        )
        self.assertTrue(bio_res["pad_passed"], f"Expected MiniFASNet PAD pass, got {bio_res}")
        self.assertTrue(bio_res["face_match_passed"], f"Expected AdaFace match pass, got {bio_res}")
        self.assertEqual(bio_res["inference_backend"], "scrfd+adaface_ir50_onnx")
        self.assertGreater(bio_res["id_portrait_match_score"], 0.80)

    def test_auto_aligns_skewed_and_upside_down_180_cccd_on_desk(self) -> None:
        from pathlib import Path
        import cv2
        import numpy as np

        fix_dir = Path(__file__).resolve().parents[3] / "models" / "fixtures"
        card_bgr = cv2.imread(str(fix_dir / "sample_cccd_front.jpg"))
        self.assertIsNotNone(card_bgr)

        # Rotate card upside-down (180 deg) AND perspective-skew it by ~14 deg onto a dark 1400x1000 desk!
        upside_down = cv2.rotate(card_bgr, cv2.ROTATE_180)
        desk = np.full((1000, 1400, 3), (32, 26, 22), dtype=np.uint8)

        src_pts = np.array([[0, 0], [855, 0], [855, 539], [0, 539]], dtype=np.float32)
        dst_pts = np.array(
            [[240, 260], [1085, 165], [1155, 695], [310, 790]], dtype=np.float32
        )
        m_skew = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped_onto_desk = cv2.warpPerspective(
            upside_down, m_skew, (1400, 1000), dst=desk, borderMode=cv2.BORDER_TRANSPARENT
        )
        _, enc = cv2.imencode(".jpg", warped_onto_desk, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        skewed_b64 = base64.b64encode(enc.tobytes()).decode("ascii")

        # Pass ONLY raw crooked upside-down desk photo (zero corners, zero hints)!
        doc_res = self.engine.analyze_document(
            {
                "session_id": "vrd_skewed_180_test",
                "document_type": "vn_cccd_chip",
                "card_side": "front",
                "image_b64": skewed_b64,
                "laplacian_blur_score": 160.0,
                "specular_glare_ratio": 0.01,
            }
        )
        self.assertTrue(doc_res["accepted"], f"Expected auto-aligned card accepted, got {doc_res}")
        fields = doc_res["extracted_fields"]
        align = fields.get("auto_alignment", {})
        self.assertTrue(align.get("was_cropped_and_warped"))
        self.assertEqual(align.get("rotation_applied_deg"), 180)
        self.assertEqual(fields.get("id_number"), "079095012345")
        self.assertTrue(fields.get("id_portrait_biometrics", {}).get("portrait_detected"))

    def test_nfc_icao_9303_sod_dg2_adaface_and_rar_c06(self) -> None:
        import hashlib
        import json
        from pathlib import Path
        from veroid_ai.ocr_service import compute_icao_mrz_check_digit

        fix_dir = Path(__file__).resolve().parents[3] / "models" / "fixtures"
        dg2_bytes = (fix_dir / "sample_selfie.jpg").read_bytes()
        dg2_b64 = base64.b64encode(dg2_bytes).decode("ascii")

        # Valid TD1 MRZ matching 079095012345 with dynamically verified ICAO check digits
        serial = "095012345"
        dob = "950815"
        exp = "350815"
        l1 = f"IDVNM{serial}{compute_icao_mrz_check_digit(serial)}079095012345<<<"
        comp_in = l1[5:30] + f"{dob}{compute_icao_mrz_check_digit(dob)}" + f"{exp}{compute_icao_mrz_check_digit(exp)}" + ("<" * 11)
        l2 = f"{dob}{compute_icao_mrz_check_digit(dob)}M{exp}{compute_icao_mrz_check_digit(exp)}VNM{'<' * 11}{compute_icao_mrz_check_digit(comp_in)}"
        l3 = "NGUYEN<<VAN<A<<<<<<<<<<<<<<<<<"
        dg1_text = f"{l1}\n{l2}\n{l3}"
        dg1_bytes = dg1_text.encode("utf-8")
        dg1_b64 = base64.b64encode(dg1_bytes).decode("ascii")

        sod_manifest = json.dumps(
            {
                "dg1_sha256": hashlib.sha256(dg1_bytes).hexdigest(),
                "dg2_sha256": hashlib.sha256(dg2_bytes).hexdigest(),
            }
        ).encode("utf-8")
        sod_b64 = base64.b64encode(sod_manifest).decode("ascii")

        nfc_res = self.engine.verify_nfc_chip(
            {
                "session_id": "vrd_nfc_test_1",
                "dg1_mrz_b64": dg1_b64,
                "dg2_face_jpeg_b64": dg2_b64,
                "dg13_vn_citizen_json": {
                    "id_number": "079095012345",
                    "full_name": "NGUYEN VAN A",
                },
                "sod_pkcs7_b64": sod_b64,
                "bac_or_pace_protocol": "BAC",
                "comparison_selfie_b64": dg2_b64,
            }
        )
        self.assertTrue(nfc_res["accepted"], f"Expected NFC verification pass, got {nfc_res}")
        self.assertTrue(nfc_res["dg1_mrz_valid"])
        self.assertTrue(nfc_res["ef_sod"]["passive_auth_passed"])
        self.assertGreater(nfc_res["dg2_vs_selfie_score"], 0.90)
        self.assertEqual(nfc_res["rar_c06"]["c06_mode"], "sandbox_simulated")


if __name__ == "__main__":
    unittest.main()
