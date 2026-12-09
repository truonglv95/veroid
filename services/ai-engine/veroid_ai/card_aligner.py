from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from .onnx_runtime_zoo import HAS_ONNX_STACK, OnnxModelZoo

logger = logging.getLogger("veroid_ai.card_aligner")

if HAS_ONNX_STACK:
    import cv2
    import numpy as np
else:
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]

ID1_WIDTH = 856
ID1_HEIGHT = 540


@dataclass
class CardAlignmentReport:
    aligned_bgr: Any
    was_cropped_and_warped: bool
    rotation_applied_deg: int
    detected_corners: Optional[List[List[float]]]


def _order_points_clockwise(pts: Any) -> Any:
    """Orders 4 (x, y) vertices clockwise as [TL, TR, BR, BL]."""
    center = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    sums = ordered[:, 0] + ordered[:, 1]
    tl_idx = int(np.argmin(sums))
    return np.roll(ordered, -tl_idx, axis=0).astype(np.float32)


def detect_skewed_card_corners_cv2(bgr: Any) -> Optional[Any]:
    """
    Detects 4 corners of an ID card on an arbitrary desk/hand background using
    CIE Lab perimeter background distance + Otsu + Morphological Closing + Convex Hull.
    Returns `(4, 2)` float32 array `[TL, TR, BR, BL]` or `None` if image is already a full-bleed card.
    """
    if not HAS_ONNX_STACK or bgr is None:
        return None

    orig_h, orig_w = bgr.shape[:2]
    if orig_h < 80 or orig_w < 80:
        return None

    scale = 480.0 / float(max(orig_h, orig_w))
    if scale < 1.0:
        small = cv2.resize(
            bgr, (max(32, int(orig_w * scale)), max(32, int(orig_h * scale))), interpolation=cv2.INTER_AREA
        )
    else:
        scale = 1.0
        small = bgr

    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Sample outer 5% border perimeter to model background Lab color
    mx = max(2, sw // 20)
    my = max(2, sh // 20)
    border_mask = np.zeros((sh, sw), dtype=bool)
    border_mask[:my, :] = True
    border_mask[-my:, :] = True
    border_mask[:, :mx] = True
    border_mask[:, -mx:] = True

    bg_median = np.median(lab[border_mask], axis=0)
    diff = np.linalg.norm(lab - bg_median, axis=2)

    # Check if the entire frame is already a tight full-bleed crop (low contrast between border & center)
    center_patch = diff[sh // 4 : (sh * 3) // 4, sw // 4 : (sw * 3) // 4]
    if float(np.median(center_patch)) < 14.0:
        return None

    diff_u8 = np.clip(diff * (255.0 / max(25.0, float(np.percentile(diff, 98)))), 0, 255).astype(
        np.uint8
    )
    blurred = cv2.GaussianBlur(diff_u8, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Zero out outer 2px border so interior card disconnects cleanly from frame edges
    thresh[:2, :] = 0
    thresh[-2:, :] = 0
    thresh[:, :2] = 0
    thresh[:, -2:] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    frame_area = float(sw * sh)
    if area < 0.08 * frame_area or area > 0.94 * frame_area:
        return None

    hull = cv2.convexHull(largest)
    peri = cv2.arcLength(hull, True)

    quad = None
    for eps_factor in (0.02, 0.03, 0.045, 0.06):
        approx = cv2.approxPolyDP(hull, eps_factor * peri, True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2).astype(np.float32)
            break

    if quad is None:
        rect = cv2.minAreaRect(hull)
        quad = cv2.boxPoints(rect).astype(np.float32)

    ordered = _order_points_clockwise(quad) / float(scale)
    ordered[:, 0] = np.clip(ordered[:, 0], 0, orig_w - 1)
    ordered[:, 1] = np.clip(ordered[:, 1], 0, orig_h - 1)
    return ordered


def _warp_quad_to_landscape(bgr: Any, corners: Any) -> Tuple[Any, int]:
    """
    Perspective-warps 4 ordered corners `[TL, TR, BR, BL]`.
    If the detected card is standing vertically (`left_height > top_width * 1.12`),
    warps into `(540, 856)` and rotates 90° clockwise into landscape `(856, 540)`.
    """
    top_w = float(np.linalg.norm(corners[1] - corners[0]))
    bot_w = float(np.linalg.norm(corners[2] - corners[3]))
    left_h = float(np.linalg.norm(corners[3] - corners[0]))
    right_h = float(np.linalg.norm(corners[2] - corners[1]))

    avg_w = 0.5 * (top_w + bot_w)
    avg_h = 0.5 * (left_h + right_h)

    if avg_h > avg_w * 1.12:
        dst = np.array(
            [[0, 0], [ID1_HEIGHT - 1, 0], [ID1_HEIGHT - 1, ID1_WIDTH - 1], [0, ID1_WIDTH - 1]],
            dtype=np.float32,
        )
        m = cv2.getPerspectiveTransform(corners, dst)
        portrait_card = cv2.warpPerspective(bgr, m, (ID1_HEIGHT, ID1_WIDTH))
        landscape = cv2.rotate(portrait_card, cv2.ROTATE_90_CLOCKWISE)
        return landscape, 90

    dst = np.array(
        [[0, 0], [ID1_WIDTH - 1, 0], [ID1_WIDTH - 1, ID1_HEIGHT - 1], [0, ID1_HEIGHT - 1]],
        dtype=np.float32,
    )
    m = cv2.getPerspectiveTransform(corners, dst)
    landscape = cv2.warpPerspective(bgr, m, (ID1_WIDTH, ID1_HEIGHT))
    return landscape, 0


def _upright_portrait_score(landscape_bgr: Any, zoo: OnnxModelZoo) -> float:
    """
    Scores how strongly `landscape_bgr` contains an upright ID portrait on its left half
    (`eye_y < mouth_y` and `face_center_x < 0.52 * width`), using SCRFD 2.5G BNKPS.
    """
    faces = zoo.detect_faces_scrfd(landscape_bgr, conf_thresh=0.35)
    if not faces:
        return 0.0
    best = 0.0
    h, w = landscape_bgr.shape[:2]
    for f in faces:
        eye_y = 0.5 * (f.landmarks_5pt[0][1] + f.landmarks_5pt[1][1])
        mouth_y = 0.5 * (f.landmarks_5pt[3][1] + f.landmarks_5pt[4][1])
        if mouth_y <= eye_y:
            continue  # Upside-down face
        cx = 0.5 * (f.bbox[0] + f.bbox[2])
        left_bonus = 1.25 if cx < 0.52 * w else 0.75
        best = max(best, f.score * left_bonus)
    return best


def auto_align_document_bgr(
    bgr: Any,
    zoo: OnnxModelZoo,
    card_side: str = "front",
) -> CardAlignmentReport:
    """
    Full Backend Document Rectification Pipeline:
    1. Detects skewed 4-corner ID card on arbitrary background & perspective-warps to `856x540`.
    2. Normalizes vertical (`90° / 270°`) uploads to horizontal landscape (`856x540`).
    3. Resolves `0°` vs `180°` upside-down orientation via SCRFD upright portrait anchor!
    """
    if not HAS_ONNX_STACK or bgr is None:
        return CardAlignmentReport(bgr, False, 0, None)

    h, w = bgr.shape[:2]
    corners = detect_skewed_card_corners_cv2(bgr)
    total_rot = 0
    was_warped = False

    if corners is not None:
        work_bgr, rot = _warp_quad_to_landscape(bgr, corners)
        total_rot = (total_rot + rot) % 360
        was_warped = True
        corners_list: Optional[List[List[float]]] = [
            [round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in corners
        ]
    else:
        corners_list = None
        if h > int(w * 1.12):
            work_bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
            total_rot = 90
        else:
            work_bgr = bgr

    # Resolve 0° vs 180° upside-down orientation using SCRFD upright portrait detection
    if card_side == "front" and zoo.scrfd is not None:
        score_0 = _upright_portrait_score(work_bgr, zoo)
        if score_0 < 0.55:
            cand_180 = cv2.rotate(work_bgr, cv2.ROTATE_180)
            score_180 = _upright_portrait_score(cand_180, zoo)
            if score_180 > score_0 + 0.15:
                work_bgr = cand_180
                total_rot = (total_rot + 180) % 360

    return CardAlignmentReport(
        aligned_bgr=work_bgr,
        was_cropped_and_warped=was_warped,
        rotation_applied_deg=total_rot,
        detected_corners=corners_list,
    )
