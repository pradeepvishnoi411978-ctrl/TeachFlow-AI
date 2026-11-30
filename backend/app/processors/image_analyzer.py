import gc
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from app.models.schemas import BlankZone, ImageAnalysisResult, OCRBlock

_OCR_ENGINE = None


def _get_ocr_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


_SMARTBOARD_UI_CHROME = (
    "activate pro",
    "activatepro",
    "activate now",
    "less ads",
    "minimize",
    "maximize",
    "eraser",
    "background",
)


def _is_smartboard_chrome(text: str, bbox_norm: List[float]) -> bool:
    clean = re.sub(r"\s+", " ", text.strip().lower())
    x, y, w, h = bbox_norm
    if any(k in clean for k in _SMARTBOARD_UI_CHROME):
        return True
    if y > 0.90 and clean in ("menu", "select", "pen", "undo", "redo", "more", "clear"):
        return True
    if (x < 0.08 or x > 0.90) and re.match(r"^[<>]?\s*\d{1,3}\s*/\s*\d{1,3}$", clean):
        return True
    if y < 0.04 and w < 0.25 and "activate" in clean:
        return True
    return False


def _classify_ocr_role(text: str, bbox_norm: List[float]) -> str:
    clean = text.strip()
    x, y, w, h = bbox_norm
    if _is_smartboard_chrome(clean, bbox_norm):
        return "watermark"
    if re.match(r"^\([A-Da-d1-4]\)", clean) or re.match(r"^[A-Da-d][\.\)]\s*", clean):
        return "option"
    if y < 0.56 and (len(clean) > 14 or w > 0.25 or clean.lower().endswith((".", "?", ":"))):
        return "question"
    if re.search(r"[=+\-*/^√∫∑]", clean):
        return "formula"
    return "label"


def _extract_values_from_text(blocks: List[OCRBlock]) -> List[Dict]:
    values: List[Dict] = []
    seen_keys = set()

    def _add(text: str, kind: str, blk: OCRBlock, bbox: List[float]) -> None:
        key = (kind, text.strip().lower(), blk.id)
        if key not in seen_keys:
            seen_keys.add(key)
            values.append(
                {
                    "text": text.strip(),
                    "kind": kind,
                    "block_id": blk.id,
                    "bbox_norm": bbox,
                }
            )

    for blk in blocks:
        if blk.role == "watermark":
            continue
        if blk.role == "option":
            _add(blk.text, "option", blk, blk.bbox_norm)
            continue

        # Coordinate pairs like A (1, 2) or (4, 6)
        for m in re.finditer(r"((?:\b[A-Za-z]\s*)?\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\))", blk.text):
            _add(m.group(1), "point", blk, _estimate_sub_bbox(blk.text, m.start(), m.end(), blk.bbox_norm))

        # Full equations (avoid slicing 'dx = 0' into bogus 'x = 0')
        if "=" in blk.text and len(blk.text.strip()) >= 6 and re.search(r"[+\-*/^√()]", blk.text):
            _add(blk.text.strip(), "equation", blk, blk.bbox_norm)
        else:
            for m in re.finditer(r"(?<![A-Za-z])([A-Za-z]\s*=\s*[^,\.;]+)", blk.text):
                _add(m.group(1), "equation", blk, _estimate_sub_bbox(blk.text, m.start(), m.end(), blk.bbox_norm))

        # Angles like 60° or 30⁰ or 45 deg (allow stuck chars from OCR)
        for m in re.finditer(r"((?<!\d)\d{1,3}(?:\.\d+)?\s*(?:[°⁰]|deg(?:ree)?s?)\b|(?<!\d)(?:30|45|60|90)[°⁰])", blk.text, flags=re.IGNORECASE):
            _add(m.group(1), "angle", blk, _estimate_sub_bbox(blk.text, m.start(), m.end(), blk.bbox_norm))

        # Quantities with physics/math/chem units (including stuck OCR text like whichis10mabovewaterlevel)
        for m in re.finditer(
            r"((?<!\d)\d+(?:\.\d+)?\s*(?:m/s\^?2|m/s²|m/s2|m/s|km/h|cm|km|mm|mg|kg|seconds?|sec|minutes?|min|hr|units?|ohm|mol|Pa|Hz|°C|m|N|V|A|W|J|K|s)(?![a-z0-9])|(?<!\d)\d+(?:\.\d+)?m(?=above|high|tall|wide|long|from|away))",
            blk.text,
            flags=re.IGNORECASE,
        ):
            _add(m.group(1), "quantity", blk, _estimate_sub_bbox(blk.text, m.start(), m.end(), blk.bbox_norm))

        # Key question target phrase after Find / Calculate / Determine / Which / What
        m_find = re.search(
            r"\b(?:Find|Calculate|Determine|Compute|Evaluate|Which\s+law\s+\w+|What\s+is)\s+(?:the\s+)?([^\.\?\n]{4,40})",
            blk.text,
            flags=re.IGNORECASE,
        )
        if m_find:
            _add(m_find.group(1), "target", blk, _estimate_sub_bbox(blk.text, m_find.start(1), m_find.end(1), blk.bbox_norm))

    return values


def _split_inline_options(raw_text: str, bbox_norm: List[float]) -> List[Tuple[str, List[float]]]:
    """Split single-line multi-option strings like 'a) 10   b) 20' into separate option bboxes."""
    matches = list(re.finditer(r"(?:^|\s)(\([A-Da-d1-4]\)|[A-Da-d][\.\)])\s*", raw_text))
    if len(matches) <= 1:
        return [(raw_text.strip(), bbox_norm)]
    out: List[Tuple[str, List[float]]] = []
    for idx, m in enumerate(matches):
        s_i = m.start(1)
        e_i = matches[idx + 1].start(1) if idx + 1 < len(matches) else len(raw_text)
        seg = raw_text[s_i:e_i].strip()
        if seg:
            out.append((seg, _estimate_sub_bbox(raw_text, s_i, e_i, bbox_norm)))
    return out or [(raw_text.strip(), bbox_norm)]


def _estimate_sub_bbox(full_text: str, start_idx: int, end_idx: int, bbox_norm: List[float]) -> List[float]:
    n = max(1, len(full_text))
    x, y, w, h = bbox_norm
    sub_x = x + (start_idx / n) * w
    sub_w = max(0.02, ((end_idx - start_idx) / n) * w)
    return [round(sub_x, 4), round(y, 4), round(min(w, sub_w), 4), round(h, 4)]


def _merge_overlapping_boxes(boxes: List[List[float]], pad: float = 0.012) -> List[List[float]]:
    padded = [
        [
            max(0.0, b[0] - pad),
            max(0.0, b[1] - pad),
            min(1.0, b[0] + b[2] + pad),
            min(1.0, b[1] + b[3] + pad),
        ]
        for b in boxes
    ]
    return [[round(x1, 4), round(y1, 4), round(x2 - x1, 4), round(y2 - y1, 4)] for x1, y1, x2, y2 in padded]


def _find_blank_zones(
    occupied: List[List[float]],
    grid_cols: int = 24,
    grid_rows: int = 14,
) -> List[BlankZone]:
    """Compute maximal free rectangular workspace regions avoiding occupied text/diagram boxes."""
    grid = np.zeros((grid_rows, grid_cols), dtype=np.uint8)
    for ox, oy, ow, oh in occupied:
        c1 = max(0, int(np.floor(ox * grid_cols)))
        c2 = min(grid_cols, int(np.ceil((ox + ow) * grid_cols)))
        r1 = max(0, int(np.floor(oy * grid_rows)))
        r2 = min(grid_rows, int(np.ceil((oy + oh) * grid_rows)))
        grid[r1:r2, c1:c2] = 1

    # Also keep safe margin around slide edges (2% padding)
    free = 1 - grid

    def max_rect_in_mask(mask: np.ndarray) -> Optional[Tuple[int, int, int, int, int]]:
        rows, cols = mask.shape
        heights = np.zeros(cols, dtype=int)
        best = None
        for r in range(rows):
            for c in range(cols):
                heights[c] = heights[c] + 1 if mask[r, c] == 1 else 0
            stack: List[Tuple[int, int]] = []
            for c in range(cols + 1):
                h = heights[c] if c < cols else 0
                start_c = c
                while stack and stack[-1][1] > h:
                    prev_c, prev_h = stack.pop()
                    area = prev_h * (c - prev_c)
                    if area > 0 and (best is None or area > best[0]):
                        best = (area, prev_c, r - prev_h + 1, c, r + 1)
                    start_c = prev_c
                stack.append((start_c, h))
        return best

    zones: List[BlankZone] = []
    work_mask = free.copy()
    labels = ["primary_workspace", "secondary_workspace", "tertiary_workspace"]
    for idx in range(3):
        rect = max_rect_in_mask(work_mask)
        if rect is None:
            break
        area_cells, c1, r1, c2, r2 = rect
        x = round(c1 / grid_cols + 0.015, 4)
        y = round(r1 / grid_rows + 0.015, 4)
        w = round(max(0.05, (c2 - c1) / grid_cols - 0.03), 4)
        h = round(max(0.05, (r2 - r1) / grid_rows - 0.03), 4)
        if w * h < 0.04:
            break
        zones.append(
            BlankZone(
                id=f"zone_{idx + 1}",
                x=x,
                y=y,
                width=w,
                height=h,
                area=round(w * h, 4),
                label=labels[idx] if idx < len(labels) else f"workspace_{idx + 1}",
            )
        )
        work_mask[r1:r2, c1:c2] = 0

    if not zones:
        zones.append(
            BlankZone(
                id="zone_fallback",
                x=0.25,
                y=0.24,
                width=0.68,
                height=0.68,
                area=0.46,
                label="primary_workspace",
            )
        )
    return zones


def analyze_image(image_path: Path) -> ImageAnalysisResult:
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"OpenCV failed to load image: {image_path}")

    height, width = img.shape[:2]
    aspect_ratio = round(width / max(1, height), 4)

    # Estimate dominant background color via median on downsampled pixels
    bg_bgr = np.median(img[::4, ::4].reshape(-1, 3), axis=0).astype(int)
    bg_rgb = [int(bg_bgr[2]), int(bg_bgr[1]), int(bg_bgr[0])]
    bg_gray = float(np.mean(bg_bgr))

    # Run RapidOCR with automatic preprocessing fallbacks for low-contrast / small / dark slides
    ocr = _get_ocr_engine()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def _alnum_len(results) -> int:
        if not results:
            return 0
        return sum(len(re.sub(r"[^A-Za-z0-9]", "", str(r[1]))) for r in results)

    init_scale = 1.0
    ocr_input = img
    if max(width, height) > 1400:
        init_scale = 1400.0 / max(width, height)
        ocr_input = cv2.resize(
            img,
            (int(round(width * init_scale)), int(round(height * init_scale))),
            interpolation=cv2.INTER_AREA,
        )

    raw_results, _ = ocr(ocr_input)
    best_results = raw_results or []
    best_scale = init_scale

    if len(best_results) < 2 or _alnum_len(best_results) < 12:
        scale_up = 2.0 if max(width, height) < 1400 else 1.5
        up_gray = cv2.resize(
            gray,
            (int(round(width * scale_up)), int(round(height * scale_up))),
            interpolation=cv2.INTER_CUBIC,
        )
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enh = cv2.cvtColor(clahe.apply(up_gray), cv2.COLOR_GRAY2BGR)
        up_res, _ = ocr(enh)
        if _alnum_len(up_res) > _alnum_len(best_results):
            best_results = up_res or []
            best_scale = scale_up

        # Inverted contrast fallback for dark / blackboard slides
        if _alnum_len(best_results) < 12:
            inv = cv2.cvtColor(cv2.bitwise_not(clahe.apply(up_gray)), cv2.COLOR_GRAY2BGR)
            inv_res, _ = ocr(inv)
            if _alnum_len(inv_res) > _alnum_len(best_results):
                best_results = inv_res or []
                best_scale = scale_up

    ocr_blocks: List[OCRBlock] = []
    occupied_raw: List[List[float]] = []

    if best_results:
        block_seq = 1
        for item in best_results:
            poly, text, conf = item
            xs = [pt[0] / best_scale for pt in poly]
            ys = [pt[1] / best_scale for pt in poly]
            x1, y1, x2, y2 = float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))
            # Filter faint watermarks (if average intensity inside box is very close to background)
            crop = img[max(0, int(y1)) : min(height, int(y2)), max(0, int(x1)) : min(width, int(x2))]
            if crop.size > 0:
                crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                darkest_percentile = float(np.percentile(crop_gray, 5))
                if abs(bg_gray - darkest_percentile) < 28 and float(conf) < 0.72:
                    continue

            bbox_norm = [
                round(max(0.0, x1 / width), 4),
                round(max(0.0, y1 / height), 4),
                round(min(1.0, (x2 - x1) / width), 4),
                round(min(1.0, (y2 - y1) / height), 4),
            ]
            occupied_raw.append(bbox_norm)
            split_parts = _split_inline_options(str(text).strip(), bbox_norm)
            for part_txt, part_box in split_parts:
                role = _classify_ocr_role(part_txt, part_box)
                ocr_blocks.append(
                    OCRBlock(
                        id=f"ocr_{block_seq}",
                        text=part_txt,
                        confidence=round(float(conf), 4),
                        bbox_px=[
                            round(part_box[0] * width, 1),
                            round(part_box[1] * height, 1),
                            round((part_box[0] + part_box[2]) * width, 1),
                            round((part_box[1] + part_box[3]) * height, 1),
                        ],
                        bbox_norm=part_box,
                        role=role,
                    )
                )
                block_seq += 1

    # Detect non-text high-contrast graphics/logos/diagrams (ignoring faint gray watermarks!)
    diff_from_bg = np.abs(gray.astype(np.float32) - bg_gray)
    # Faint watermark has diff ~ 10-35; real ink/logo/diagram has diff > 65
    fg_mask = (diff_from_bg > 65).astype(np.uint8) * 255
    watermark_mask = ((diff_from_bg > 8) & (diff_from_bg <= 45)).astype(np.uint8)
    watermark_detected = bool(np.sum(watermark_mask) > 0.015 * width * height)

    # Dilate slightly to group diagram strokes into bounding components
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (18, 14))
    dilated = cv2.dilate(fg_mask, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        cx, cy, cw, ch = cv2.boundingRect(cnt)
        # Skip tiny speckles
        if cw < 24 or ch < 24:
            continue
        norm_box = [
            round(cx / width, 4),
            round(cy / height, 4),
            round(cw / width, 4),
            round(ch / height, 4),
        ]
        # Check if already covered by OCR boxes
        cx_center = norm_box[0] + norm_box[2] / 2
        cy_center = norm_box[1] + norm_box[3] / 2
        covered = any(
            ob[0] <= cx_center <= ob[0] + ob[2] and ob[1] <= cy_center <= ob[1] + ob[3]
            for ob in occupied_raw
        )
        if not covered:
            occupied_raw.append(norm_box)

    occupied_regions = _merge_overlapping_boxes(occupied_raw, pad=0.015)
    blank_zones = _find_blank_zones(occupied_regions)
    detected_values = _extract_values_from_text(ocr_blocks)

    total_chars = sum(len(re.sub(r"[^A-Za-z0-9]", "", b.text)) for b in ocr_blocks if b.role != "watermark")
    if total_chars == 0:
        ocr_status = "empty"
        ocr_message = "No readable question text was extracted from the uploaded image after multi-pass OCR."
    elif total_chars < 15:
        ocr_status = "low_text"
        ocr_message = f"Only sparse text ({total_chars} chars) detected in the question image."
    else:
        ocr_status = "ok"
        ocr_message = f"Extracted {len(ocr_blocks)} text blocks ({total_chars} chars)."

    if os.getenv("RENDER"):
        global _OCR_ENGINE
        _OCR_ENGINE = None
        gc.collect()
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    return ImageAnalysisResult(
        width=width,
        height=height,
        aspect_ratio=aspect_ratio,
        background_color=bg_rgb,
        ocr_blocks=ocr_blocks,
        occupied_regions=occupied_regions,
        blank_zones=blank_zones,
        detected_values=detected_values,
        watermark_detected=watermark_detected,
        ocr_status=ocr_status,
        ocr_message=ocr_message,
    )
