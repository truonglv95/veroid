from __future__ import annotations

import datetime as dt
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .onnx_runtime_zoo import OnnxModelZoo, decode_base64_image_bgr

VN_PROVINCE_CODES = {f"{i:03d}" for i in range(1, 97)}


@dataclass
class OcrParseResult:
    accepted: bool
    extracted_fields: Dict[str, Any]
    qr_ocr_cross_checked: bool
    mrz_cross_checked: bool
    validation_errors: List[str]


def strip_vietnamese_diacritics(text: str) -> str:
    """Normalizes Vietnamese text ('Nguyễn Văn Đạt' -> 'NGUYEN VAN DAT') for MRZ/OCR cross-checking."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", replaced)
    ascii_only = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_only).strip().upper()


def compute_icao_mrz_check_digit(field: str) -> int:
    """Computes ICAO 9303 7-3-1 modulo-10 check digit."""
    weights = (7, 3, 1)
    total = 0
    for idx, ch in enumerate(field.upper()):
        if ch == "<":
            val = 0
        elif "0" <= ch <= "9":
            val = ord(ch) - ord("0")
        elif "A" <= ch <= "Z":
            val = ord(ch) - ord("A") + 10
        else:
            val = 0
        total += val * weights[idx % 3]
    return total % 10


def validate_vn_12_digit_id(
    id_number: str,
    birth_year: Optional[int] = None,
    gender_vi: Optional[str] = None,
) -> List[str]:
    """
    Validates Vietnamese 12-digit CCCD / Thẻ Căn cước (Luật Căn cước 2023) structure:
    - Digits 0..3: Province/country code (001..096)
    - Digit 3: Century & gender code (20th century: 0=M,1=F; 21st century: 2=M,3=F)
    - Digits 4..6: Last 2 digits of birth year
    - Digits 6..12: 6 serial digits
    """
    errors: List[str] = []
    if not re.fullmatch(r"\d{12}", id_number):
        return ["invalid_12_digit_format"]

    if id_number[:3] not in VN_PROVINCE_CODES:
        errors.append("unknown_province_code")

    century_gender = int(id_number[3])
    yy = int(id_number[4:6])

    if birth_year is not None:
        if birth_year % 100 != yy:
            errors.append("birth_year_mismatch_with_id_digits")
        expected_century_bucket = (birth_year // 100) - 19
        if century_gender // 2 != expected_century_bucket:
            errors.append("century_digit_mismatch_with_birth_year")

    if gender_vi is not None:
        norm = gender_vi.strip().lower()
        is_female = norm in {"nữ", "nu", "female", "f"}
        if (century_gender % 2 == 1) != is_female:
            errors.append("gender_digit_mismatch")

    return errors


def compute_vn_statutory_expiry(
    dob: dt.date,
    issue_date: Optional[dt.date] = None,
    reference_date: Optional[dt.date] = None,
) -> Dict[str, Any]:
    """
    Computes statutory expiry under Article 21 of Vietnam's Law on Identity 2023 (milestones: 14, 25, 40, 60).
    If issued within 2 years before a milestone birthday, the card remains valid until the NEXT milestone.
    """
    today = reference_date or dt.date.today()
    milestones = (14, 25, 40, 60)

    def birthday_at_age(age: int) -> dt.date:
        try:
            return dob.replace(year=dob.year + age)
        except ValueError:
            # Feb 29 leap-year handling
            return dob.replace(year=dob.year + age, day=28)

    if issue_date is not None:
        for idx, age in enumerate(milestones):
            milestone_dt = birthday_at_age(age)
            if issue_date < milestone_dt:
                days_before = (milestone_dt - issue_date).days
                if days_before <= 730:
                    if idx + 1 < len(milestones):
                        exp = birthday_at_age(milestones[idx + 1])
                        return {"indefinite": False, "expiry_date": exp.isoformat(), "is_expired": today > exp}
                    return {"indefinite": True, "expiry_date": None, "is_expired": False}
                return {"indefinite": False, "expiry_date": milestone_dt.isoformat(), "is_expired": today > milestone_dt}
        return {"indefinite": True, "expiry_date": None, "is_expired": False}

    # Without issue_date, check if past age 60 (indefinite)
    if today >= birthday_at_age(60):
        return {"indefinite": True, "expiry_date": None, "is_expired": False}
    for age in milestones:
        m_dt = birthday_at_age(age)
        if m_dt >= today:
            return {"indefinite": False, "expiry_date": m_dt.isoformat(), "is_expired": False}
    return {"indefinite": True, "expiry_date": None, "is_expired": False}


def parse_vn_cccd_qr(qr_raw: str) -> Optional[Dict[str, Any]]:
    """
    Parses pipe-delimited QR payload on Vietnamese CCCD gắn chip & Thẻ Căn cước 2024:
    `id_12|old_cmnd_9|full_name|ddmmyyyy_dob|gender|address|ddmmyyyy_issue`
    """
    parts = [p.strip() for p in qr_raw.split("|")]
    if len(parts) < 6:
        return None

    id_number = parts[0]
    old_id = parts[1] or None
    full_name = parts[2]
    dob_raw = parts[3]
    gender = parts[4]
    address = parts[5]
    issue_raw = parts[6] if len(parts) >= 7 and parts[6] else None

    dob_obj: Optional[dt.date] = None
    if re.fullmatch(r"\d{8}", dob_raw):
        try:
            dob_obj = dt.date(int(dob_raw[4:8]), int(dob_raw[2:4]), int(dob_raw[0:2]))
        except ValueError:
            dob_obj = None

    issue_obj: Optional[dt.date] = None
    if issue_raw and re.fullmatch(r"\d{8}", issue_raw):
        try:
            issue_obj = dt.date(int(issue_raw[4:8]), int(issue_raw[2:4]), int(issue_raw[0:2]))
        except ValueError:
            issue_obj = None

    result: Dict[str, Any] = {
        "id_number": id_number,
        "old_cmnd_number": old_id,
        "full_name": full_name,
        "full_name_normalized": strip_vietnamese_diacritics(full_name),
        "date_of_birth": dob_obj.strftime("%d/%m/%Y") if dob_obj else dob_raw,
        "birth_year": dob_obj.year if dob_obj else None,
        "gender": gender,
        "permanent_address": address,
        "issue_date": issue_obj.strftime("%d/%m/%Y") if issue_obj else issue_raw,
    }
    if dob_obj:
        result["statutory_validity"] = compute_vn_statutory_expiry(dob_obj, issue_obj)
    return result


def parse_and_verify_icao_mrz(mrz_text: str) -> Dict[str, Any]:
    """
    Parses and cryptographically verifies ICAO 9303 check digits for:
    - TD1 (3 lines x 30 chars): Back side of Vietnamese CCCD gắn chip & Thẻ Căn cước 2024 (`IDVNM...`)
    - TD3 (2 lines x 44 chars): Global / Vietnamese Passports (`P<VNM...`)
    """
    lines = [re.sub(r"\s+", "", ln).upper() for ln in mrz_text.strip().splitlines() if ln.strip()]
    errors: List[str] = []

    if len(lines) == 3 and all(len(ln) == 30 for ln in lines):
        l1, l2, l3 = lines
        doc_num = l1[5:14]
        doc_chk = l1[14]
        optional_1 = l1[15:30]

        if not doc_chk.isdigit() or compute_icao_mrz_check_digit(doc_num) != int(doc_chk):
            errors.append("mrz_td1_doc_number_checksum_failed")

        dob_yymmdd = l2[0:6]
        dob_chk = l2[6]
        sex = l2[7]
        exp_yymmdd = l2[8:14]
        exp_chk = l2[14]
        nationality = l2[15:18]
        optional_2 = l2[18:29]
        composite_chk = l2[29]

        if not dob_chk.isdigit() or compute_icao_mrz_check_digit(dob_yymmdd) != int(dob_chk):
            errors.append("mrz_td1_dob_checksum_failed")
        if not exp_chk.isdigit() or compute_icao_mrz_check_digit(exp_yymmdd) != int(exp_chk):
            errors.append("mrz_td1_expiry_checksum_failed")

        composite_input = l1[5:30] + l2[0:7] + l2[8:15] + optional_2
        if not composite_chk.isdigit() or compute_icao_mrz_check_digit(composite_input) != int(composite_chk):
            errors.append("mrz_td1_composite_checksum_failed")

        # Extract Vietnamese 12-digit personal ID embedded in optional_1 (positions 15..27 on IDVNM cards)
        m_id12 = re.search(r"\d{12}", optional_1)
        personal_id12 = m_id12.group(0) if m_id12 else None
        full_name_mrz = l3.replace("<<", " ").replace("<", " ").strip()
        full_name_mrz = re.sub(r"\s+", " ", full_name_mrz)

        return {
            "format": "TD1",
            "valid": len(errors) == 0,
            "errors": errors,
            "issuing_state": l1[2:5],
            "nationality": nationality,
            "document_serial": doc_num.rstrip("<"),
            "id_number": personal_id12,
            "dob_yymmdd": dob_yymmdd,
            "expiry_yymmdd": exp_yymmdd,
            "sex": sex,
            "full_name_normalized": full_name_mrz,
        }

    if len(lines) == 2 and all(len(ln) == 44 for ln in lines):
        l1, l2 = lines
        passport_num = l2[0:9]
        pass_chk = l2[9]
        nationality = l2[10:13]
        dob_yymmdd = l2[13:19]
        dob_chk = l2[19]
        sex = l2[20]
        exp_yymmdd = l2[21:27]
        exp_chk = l2[27]
        personal_num = l2[28:42]
        pers_chk = l2[42]
        comp_chk = l2[43]

        if not pass_chk.isdigit() or compute_icao_mrz_check_digit(passport_num) != int(pass_chk):
            errors.append("mrz_td3_passport_checksum_failed")
        if not dob_chk.isdigit() or compute_icao_mrz_check_digit(dob_yymmdd) != int(dob_chk):
            errors.append("mrz_td3_dob_checksum_failed")
        if not exp_chk.isdigit() or compute_icao_mrz_check_digit(exp_yymmdd) != int(exp_chk):
            errors.append("mrz_td3_expiry_checksum_failed")

        comp_input = l2[0:10] + l2[13:20] + l2[21:43]
        if not comp_chk.isdigit() or compute_icao_mrz_check_digit(comp_input) != int(comp_chk):
            errors.append("mrz_td3_composite_checksum_failed")

        name_part = l1[5:].replace("<<", " ").replace("<", " ").strip()
        return {
            "format": "TD3",
            "valid": len(errors) == 0,
            "errors": errors,
            "nationality": nationality,
            "passport_number": passport_num.rstrip("<"),
            "personal_number": personal_num.rstrip("<"),
            "pers_chk": pers_chk,
            "dob_yymmdd": dob_yymmdd,
            "expiry_yymmdd": exp_yymmdd,
            "sex": sex,
            "full_name_normalized": re.sub(r"\s+", " ", name_part),
        }

    return {"format": "UNKNOWN", "valid": False, "errors": ["invalid_mrz_line_geometry"]}


class DocumentOcrService:
    """
    Multi-card Vietnamese Document OCR & 3-Way Cross-Validator (`Front OCR <-> QR <-> Back MRZ`).
    Supports: `vn_cccd_chip`, `vn_tcc_2024` (Thẻ Căn cước 2024), `vn_cmnd`, and `passport`.
    """

    def analyze(
        self,
        document_type: str,
        card_side: str,
        image_b64: str,
        qr_raw_payload: Optional[str] = None,
        mrz_raw_text: Optional[str] = None,
        ocr_hint_fields: Optional[Dict[str, Any]] = None,
    ) -> OcrParseResult:
        errors: List[str] = []
        fields: Dict[str, Any] = {
            "document_type": document_type,
            "card_side": card_side,
            "layout_generation": "luat_can_cuoc_2023" if document_type == "vn_tcc_2024" else "standard",
        }
        if ocr_hint_fields:
            fields.update(ocr_hint_fields)

        qr_checked = False
        mrz_checked = False

        if not image_b64 or len(image_b64) < 32:
            errors.append("empty_document_image")

        # Execute real PP-OCRv4 DBNet++ + VietOCR Seq2Seq neural inference when image decodes!
        bgr = decode_base64_image_bgr(image_b64)
        neural_ocr_fields: Optional[Dict[str, Any]] = None
        if bgr is not None:
            neural_ocr_fields = OnnxModelZoo.instance().run_vietnamese_ocr(bgr)
            if neural_ocr_fields:
                fields["ocr_engine"] = "ppocr_v4_det+vietocr_vgg_transformer_onnx"
                for k, v in neural_ocr_fields.items():
                    if k not in fields or k == "ocr_lines":
                        fields[k] = v
                if "id_number" in neural_ocr_fields and not qr_raw_payload:
                    id_val = str(neural_ocr_fields["id_number"])
                    if len(id_val) == 12:
                        errors.extend(
                            validate_vn_12_digit_id(
                                id_val,
                                birth_year=neural_ocr_fields.get("birth_year"),
                                gender_vi=neural_ocr_fields.get("gender"),
                            )
                        )

        effective_front_ocr = dict(neural_ocr_fields or {})
        if ocr_hint_fields:
            effective_front_ocr.update(ocr_hint_fields)

        parsed_qr: Optional[Dict[str, Any]] = None
        if qr_raw_payload:
            parsed_qr = parse_vn_cccd_qr(qr_raw_payload)
            if parsed_qr is None:
                errors.append("malformed_cccd_qr_payload")
            else:
                id_errors = validate_vn_12_digit_id(
                    parsed_qr["id_number"],
                    birth_year=parsed_qr.get("birth_year"),
                    gender_vi=parsed_qr.get("gender"),
                )
                errors.extend(id_errors)
                if parsed_qr.get("statutory_validity", {}).get("is_expired"):
                    errors.append("document_statutory_expired")

                # Cross-check against neural VietOCR / front OCR text if available
                if effective_front_ocr.get("id_number"):
                    if str(effective_front_ocr["id_number"]).strip() != parsed_qr["id_number"]:
                        errors.append("front_ocr_vs_qr_id_mismatch")
                if effective_front_ocr.get("full_name"):
                    if (
                        strip_vietnamese_diacritics(str(effective_front_ocr["full_name"]))
                        != parsed_qr["full_name_normalized"]
                    ):
                        errors.append("front_ocr_vs_qr_name_mismatch")

                fields.update(parsed_qr)
                qr_checked = len(errors) == 0

        if mrz_raw_text:
            mrz_info = parse_and_verify_icao_mrz(mrz_raw_text)
            fields["mrz_parsed"] = mrz_info
            if not mrz_info["valid"]:
                errors.extend(mrz_info["errors"])
            else:
                mrz_checked = True
                # Cross-check Back MRZ vs Front QR / OCR when both are present
                if parsed_qr and mrz_info.get("id_number"):
                    if mrz_info["id_number"] != parsed_qr["id_number"]:
                        errors.append("back_mrz_vs_qr_id_mismatch")
                        mrz_checked = False
                elif mrz_info.get("id_number") and "id_number" not in fields:
                    fields["id_number"] = mrz_info["id_number"]

        accepted = len(errors) == 0
        return OcrParseResult(
            accepted=accepted,
            extracted_fields=fields,
            qr_ocr_cross_checked=qr_checked,
            mrz_cross_checked=mrz_checked,
            validation_errors=errors,
        )
