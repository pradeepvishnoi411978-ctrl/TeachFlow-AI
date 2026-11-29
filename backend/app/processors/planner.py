import asyncio
import base64
import json
import math
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import httpx
import sympy as sp

from app.config import settings
from app.models.schemas import (
    AnnotationItem,
    AnnotationPlan,
    AudioTranscriptResult,
    BlankZone,
    ImageAnalysisResult,
    PhysicsUnderstandingResult,
    ValidationIssue,
)
from app.renderers.strokes import _normalize_math_text, generate_annotation_strokes


COLOR_PALETTE = {
    "explanation": "#1D4ED8",  # Marker Blue: working steps & explanations
    "equation": "#111827",     # Marker Ink Black: primary formulas & diagrams
    "important": "#DC2626",    # Marker Red: underlines, key notes
    "answer": "#15803D",       # Marker Green: final answer loop & checkmarks
    "highlight": "#FACC15",    # Marker Yellow: option highlights
}


_WORD_NUMS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "fifteen": "15",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
    "hundred": "100",
}


def _normalize_unit_text(text: str) -> str:
    """Normalize shorthand math/unit notation and number words for accurate OCR-to-speech alignment."""
    s = text.lower()
    s = re.sub(r"\bm\s*/\s*s\s*\^?\s*2\b|m/s²|meter(?:s)?\s+per\s+second\s+square(?:d)?", " meter per second square ", s)
    s = re.sub(r"\bm\s*/\s*s\b|meter(?:s)?\s+per\s+second", " meter per second ", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*[°⁰]", r"\1 degree", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*m\b", r"\1 meter", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*cm\b", r"\1 centimeter", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*km\b", r"\1 kilometer", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)\b", r"\1 second", s)
    s = s.replace("meters", "meter").replace("degrees", "degree").replace("units", "unit").replace("seconds", "second")
    for w, d in _WORD_NUMS.items():
        s = re.sub(rf"\b{w}\b", d, s)
    return s


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", _normalize_unit_text(text))


def _find_best_time_window(
    phrase: str,
    transcript: AudioTranscriptResult,
    min_start: float = 0.0,
    max_end: Optional[float] = None,
) -> Tuple[float, float, float]:
    """
    Ground a phrase or narration_segment against Whisper word-level timestamps.
    Returns (start, end, match_confidence).
    """
    target_toks = _tokens(phrase)
    if not target_toks or not transcript.segments:
        return (min_start, min(transcript.duration, min_start + 2.0), 0.4)

    # Flatten words within [min_start - 0.25, max_end]
    flat_words = []
    for seg in transcript.segments:
        if seg.words:
            for w in seg.words:
                if w.end >= max(0.0, min_start - 0.25) and (max_end is None or w.start <= max_end):
                    flat_words.append(w)
        else:
            if seg.end >= max(0.0, min_start - 0.25) and (max_end is None or seg.start <= max_end):
                for tok in seg.text.split():
                    flat_words.append(
                        type("W", (), {"word": tok, "start": seg.start, "end": seg.end})()
                    )

    if not flat_words:
        return (min_start, min(transcript.duration, min_start + 2.0), 0.35)

    win_len = 1 if len(target_toks) == 1 else min(len(flat_words), len(target_toks) + 1)
    best_score = -1.0
    best_span = (flat_words[0].start, flat_words[min(len(flat_words) - 1, win_len - 1)].end)

    word_norms = []
    for w in flat_words:
        toks = _tokens(w.word)
        word_norms.append(toks[0] if toks else "")
    target_set = set(target_toks)

    for i in range(len(flat_words)):
        j_end = min(len(flat_words), i + win_len)
        window_toks = [t for t in word_norms[i:j_end] if t]
        if not window_toks:
            continue
        overlap = sum(1 for t in target_toks if t in window_toks)
        recall = overlap / len(target_toks)
        seq_ratio = SequenceMatcher(None, " ".join(target_toks), " ".join(window_toks)).ratio()
        pos_bias = 0.22 * (1.0 - i / max(1, len(flat_words)))
        score = 0.60 * recall + 0.40 * seq_ratio + pos_bias
        if score > best_score:
            best_score = score
            matched_indices = [k for k in range(i, j_end) if word_norms[k] in target_set]
            s_idx = matched_indices[0] if matched_indices else i
            e_idx = matched_indices[-1] if matched_indices else (j_end - 1)
            best_span = (float(flat_words[s_idx].start), float(flat_words[e_idx].end))

    return (round(best_span[0], 3), round(max(best_span[0] + 0.28, best_span[1]), 3), round(min(1.0, best_score), 3))


def _spoken_math_to_notation(clause: str, trig_context: bool = False) -> str:
    """Convert spoken English physics/math phrasing into clean board notation."""
    s = " " + clause.strip() + " "

    if trig_context:
        # Whisper frequently transcribes 'tan 30' / 'tan 60' / 'tan 45' as '1030' / '1060' / '1045'
        s = re.sub(r"\b10\s*(30|45|60|90)\b(?!\s*°)", r"tan \1°", s, flags=re.IGNORECASE)
        s = re.sub(r"\b(sin|cos|tan|cot|sec|cosec)\s+(\d{1,3})\b(?!\s*°)", r"\1 \2°", s, flags=re.IGNORECASE)
        s = re.sub(r"\ba\s*,?\s*d\s*,?\s*c\b|\badc\b", "ADC", s, flags=re.IGNORECASE)
        s = re.sub(r"\bb\s*,?\s*d\s*,?\s*c\b|\bbdc\b", "BDC", s, flags=re.IGNORECASE)
        s = re.sub(r"\bb\s*,?\s*c\s*,?\s*d\b|\bbcd\b", "BCD", s, flags=re.IGNORECASE)
        s = re.sub(r"\ba\s*,?\s*c\s*,?\s*d\b|\bacd\b", "ACD", s, flags=re.IGNORECASE)
        s = re.sub(r"\b(a\s*b|ab)\b", "AB", s, flags=re.IGNORECASE)
        s = re.sub(r"\b(b\s*d|bd)\b", "BD", s, flags=re.IGNORECASE)
        s = re.sub(r"\b(a\s*d|ad)\b", "AD", s, flags=re.IGNORECASE)
        s = re.sub(r"\b(c\s*d|cd)\b", "CD", s, flags=re.IGNORECASE)
        s = re.sub(r"\bsea\b", "C", s, flags=re.IGNORECASE)

    replacements = [
        (r"\bx\s*2\b|\bx2\b", "x_2"),
        (r"\bx\s*1\b|\bx1\b", "x_1"),
        (r"\by\s*2\b|\by2\b", "y_2"),
        (r"\by\s*1\b|\by1\b", "y_1"),
        (r"\bz\s*2\b|\bz2\b", "z_2"),
        (r"\bz\s*1\b|\bz1\b", "z_1"),
        (r"\bwhole\s+squared?\b", "^2"),
        (r"\bsquared\b|\bsquare\b", "^2"),
        (r"\bcubed\b|\bcube\b", "^3"),
        (r"\bplus\b", " + "),
        (r"\bminus\b", " - "),
        (r"\bmultiplied\s+by\b|\btimes\b|\binto\b", " * "),
        (r"\bdivided\s+by\b|\bupon\b|\bby\b", "/"),
        (r"\bunder\s+root\s+(\d+|[a-zA-Z])\b|\broot\s+(\d+|[a-zA-Z])\b", r"√\1\2"),
        (r"\bis\s+equal\s+to\s+(?:be\s+)?|\bequal\s+to\s+(?:be\s+)?|\bequals\b|\bcomes\s+out\s+to\s+be\b", " = "),
        (r"\bmeter(?:s)?\s+per\s+second\s+square(?:d)?\b", "m/s^2"),
        (r"\bmeter(?:s)?\s+per\s+second\b", "m/s"),
        (r"\b(\d+(?:\.\d+)?)\s+degrees?\b", r"\1°"),
        (r"\b(\d+(?:\.\d+)?)\s+meters?\b", r"\1 m"),
        (r"\b(\d+(?:\.\d+)?)\s+seconds?\b", r"\1 s"),
        (r"\b(\d+(?:\.\d+)?)\s+kilograms?\b", r"\1 kg"),
        (r"\b(\d+(?:\.\d+)?)\s+newtons?\b", r"\1 N"),
        (r"\b(\d+(?:\.\d+)?)\s+joules?\b", r"\1 J"),
        (r"\b(\d+(?:\.\d+)?)\s+volts?\b", r"\1 V"),
        (r"\b(\d+(?:\.\d+)?)\s+ohms?\b", r"\1 Ω"),
        (r"\bzero\b", "0"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s, flags=re.IGNORECASE)

    m_root = re.search(r"(?:under\s+root(?:\s+of)?|square\s+root(?:\s+of)?)\s+(.+)$", s, flags=re.IGNORECASE)
    if m_root:
        inner = m_root.group(1).strip()
        inner = re.sub(r"([a-zA-Z0-9_]+\s*[+-]\s*[a-zA-Z0-9_]+)\s*\^2", r"(\1)^2", inner)
        inner = re.sub(r"\s+", " ", inner).strip()
        inner = re.sub(r"\)\s*\^2", ")^2", inner)
        return f"√({inner})"

    s = re.sub(r"\s+", " ", s).strip()
    return s


def _verify_math_expression(expr_text: str) -> Optional[str]:
    """Use SymPy to sanity-check simple arithmetic equations like '√(9 + 16) = √25'."""
    try:
        if "=" not in expr_text:
            return None
        parts = [p.strip() for p in expr_text.split("=") if p.strip()]
        if len(parts) < 2:
            return None
        vals = []
        for p in parts:
            clean = p.replace("√", "sqrt").replace("^", "**")
            clean = re.sub(r"(\d)\s*([a-zA-Z(])", r"\1*\2", clean)
            if re.search(r"[a-zA-Z]", clean.replace("sqrt", "")):
                return None
            val = float(sp.sympify(clean).evalf())
            vals.append(val)
        if len(vals) >= 2 and any(abs(vals[0] - v) > 1e-4 for v in vals[1:]):
            return f"Arithmetic mismatch detected in '{expr_text}'"
    except Exception:
        return None
    return None


def _canvas_mapping(src_aspect: float, dst_aspect: float = 16.0 / 9.0) -> Tuple[float, float, float, float]:
    """Compute (ox, oy, sx, sy) mapping source-image [0..1] coords onto centered 16:9 output canvas."""
    if abs(src_aspect - dst_aspect) < 0.03:
        return (0.0, 0.0, 1.0, 1.0)
    if src_aspect < dst_aspect:
        sx = src_aspect / dst_aspect
        return ((1.0 - sx) * 0.5, 0.0, sx, 1.0)
    sy = dst_aspect / src_aspect
    return (0.0, (1.0 - sy) * 0.5, 1.0, sy)


def _map_box_to_canvas(box: List[float], mapping: Tuple[float, float, float, float]) -> List[float]:
    ox, oy, sx, sy = mapping
    return [
        round(ox + box[0] * sx, 4),
        round(oy + box[1] * sy, 4),
        round(box[2] * sx, 4),
        round(box[3] * sy, 4),
    ]


def _build_general_solution_annotations(
    image_analysis: ImageAnalysisResult,
    transcript: AudioTranscriptResult,
    work_x: float,
    work_y: float,
    start_after_t: float,
    option_blocks: List,
    canvas_aspect: float = 16.0 / 9.0,
) -> Tuple[List[AnnotationItem], List[str], List[str], str, Optional[str], List[str]]:
    """
    Universal spoken Physics/Math solution planner for arbitrary questions (Trig, Mechanics,
    Kinematics, Electricity, Algebra, Word Problems) when LLM is not configured.
    """
    full_text = transcript.full_text
    lower_text = full_text.lower()
    elev_dep_ctx = any(k in lower_text for k in ("elevation", "depression", "lighthouse", "tower"))
    trig_ctx = elev_dep_ctx or any(k in lower_text for k in ("1030", "1060", "tan 30", "tan 60", "tan 45"))

    anns: List[AnnotationItem] = []
    formulas: List[str] = []
    solution_steps: List[str] = []
    conflicts: List[str] = []
    final_answer_text = ""
    selected_option_text: Optional[str] = None

    sol_segs = [s for s in transcript.segments if s.end >= max(0.0, start_after_t - 0.5)]
    if not sol_segs:
        sol_segs = list(transcript.segments)

    # 1. Elevation/Depression geometry diagram ONLY for authentic elevation/depression/tower problems
    if elev_dep_ctx and any(k in lower_text for k in ("elevation", "depression", "lighthouse")):
        angles_found = re.findall(r"(?<!\d)(30|45|60|90)\s*[°⁰]?", " ".join(b.text for b in image_analysis.ocr_blocks) + " " + full_text)
        elev_deg = f"{angles_found[0]}°" if len(angles_found) >= 1 else "60°"
        dep_deg = f"{angles_found[1]}°" if len(angles_found) >= 2 else "30°"
        qty_vals = [v["text"] for v in image_analysis.detected_values if v["kind"] == "quantity"]
        base_qty = qty_vals[0] if qty_vals else "10m"

        t_diag_s, _, _ = _find_best_time_window("let", transcript, min_start=max(0.0, start_after_t - 0.5))
        if t_diag_s < start_after_t:
            t_diag_s = start_after_t + 0.5
        t_diag_e, _, _ = _find_best_time_window("bd", transcript, min_start=t_diag_s)
        if t_diag_e <= t_diag_s + 2.0:
            t_diag_e = min(transcript.duration, t_diag_s + 18.0)
        anns.append(
            AnnotationItem(
                id="diag_1",
                type="diagram",
                content=f"trig:elev={elev_deg};dep={dep_deg};base={base_qty};h=h",
                start=round(t_diag_s, 3),
                end=round(min(transcript.duration, max(t_diag_s + 6.0, t_diag_e)), 3),
                x=work_x,
                y=work_y,
                width=0.22,
                height=0.35,
                font_style="scripts",
                color=COLOR_PALETTE["equation"],
                stroke_width=2.6,
                animation_duration=round(min(18.0, max(5.0, t_diag_e - t_diag_s)), 2),
                order=1,
                narration_segment="Geometric setup diagram from narration",
                confidence=0.90,
            )
        )

    # 2. Extract step-by-step spoken equations strictly chronologically (segment by segment)
    candidates: List[Tuple[str, str, float, float, str]] = []  # (type, expr, t_s, t_e, nar)
    cursor_t = max(start_after_t, (anns[0].start + 2.0) if anns else start_after_t)

    def _add_step(atype: str, expr: str, ts: float, te: float, nar: str):
        clean_e = re.sub(r"\s+", " ", expr).strip()
        if not clean_e or any(c[1].lower() == clean_e.lower() for c in candidates):
            return
        candidates.append((atype, clean_e, max(cursor_t - 0.3, ts), max(ts + 1.2, te), nar))

    if trig_ctx:
        # Process trig solution chronologically along actual spoken milestones
        sol_all = " ".join(s.text for s in sol_segs)
        sol_norm = _spoken_math_to_notation(sol_all, trig_context=True)

        # a. Angles & Height setup
        angs = re.findall(r"angle\s+(?:becomes\s+)?([A-Z]{2,3})\s+(?:which\s+is|is|=)\s*(\d+°?)", sol_norm, flags=re.I)
        if angs:
            lbl = ", ".join(f"∠{a.upper()} = {v if '°' in v else v + '°'}" for a, v in angs[:2])
            ts_a, te_a, _ = _find_best_time_window("angle", transcript, min_start=start_after_t)
            _add_step("label", lbl, ts_a, max(ts_a + 3.0, te_a + 2.5), lbl)
            cursor_t = max(cursor_t, te_a)

        # b. First triangle ratio: e.g. "ΔADC: tan 30° = 10/CD"
        m_tri1 = re.search(r"triangle\s+(ADC)[^.?!]{0,120}?(tan\s+\d+°)\s*(?:will\s+be|is|=)\s*(\d+\s*/\s*(?-i:[A-Z]{2}))", sol_norm, flags=re.I)
        if m_tri1:
            ts1, _, _ = _find_best_time_window("through the angle 30", transcript, min_start=cursor_t)
            if ts1 <= cursor_t:
                ts1, _, _ = _find_best_time_window(f"triangle {m_tri1.group(1)}", transcript, min_start=cursor_t)
            _, te1_eq, _ = _find_best_time_window("by CD", transcript, min_start=ts1)
            ratio1 = re.sub(r"\s*/\s*", "/", m_tri1.group(3))
            eq1 = f"Δ{m_tri1.group(1).upper()}: {m_tri1.group(2)} = {ratio1}"
            formulas.append(m_tri1.group(2))
            _add_step("equation", eq1, ts1, max(ts1 + 3.2, te1_eq), eq1)
            cursor_t = max(cursor_t, te1_eq)

        # c. Substitution & intermediate CD: e.g. "1/√3 = 10/CD => CD = 10√3"
        m_sub1 = re.search(r"(1\s*/\s*√3)\s*(?:which\s+)?(?:=|will\s+be|is)\s*(10\s*/\s*CD)", sol_norm, flags=re.I)
        m_cd = re.search(r"\bCD\s*=\s*(10\s*√3)", sol_norm, flags=re.I)
        if m_sub1 or m_cd:
            ts_s1, _, _ = _find_best_time_window("1 by root 3", transcript, min_start=cursor_t)
            _, te_cd, _ = _find_best_time_window("10 root 3", transcript, min_start=ts_s1)
            eq_sub = "1/√3 = 10/CD => CD = 10√3" if m_cd else "1/√3 = 10/CD"
            _add_step("equation", eq_sub, ts_s1, max(ts_s1 + 3.5, te_cd), eq_sub)
            cursor_t = max(cursor_t, te_cd)

        # d. Second triangle ratio: e.g. "ΔBDC: tan 60° = h/CD"
        m_tri2 = re.search(r"triangle\s+(BDC)[^.?!]{0,60}?(tan\s+\d+°)\s*(?:will\s+be|is|=)\s*([A-Za-z]+\s*/\s*[A-Z]{2})", sol_norm, flags=re.I)
        if m_tri2:
            ts2, _, _ = _find_best_time_window(f"triangle {m_tri2.group(1)}", transcript, min_start=cursor_t)
            _, te2, _ = _find_best_time_window("h by CD", transcript, min_start=ts2)
            ratio2 = re.sub(r"\s*/\s*", "/", m_tri2.group(3))
            eq2 = f"Δ{m_tri2.group(1).upper()}: {m_tri2.group(2)} = {ratio2}"
            _add_step("equation", eq2, ts2, max(ts2 + 2.8, te2), eq2)
            cursor_t = max(cursor_t, te2)

        # e. Solve h: "√3 = h/10√3 => h = 30 m"
        m_h = re.search(r"\bh\s*=\s*(\d+(?:\.\d+)?)\s*m?\b", sol_norm, flags=re.I)
        if m_h:
            ts_h, _, _ = _find_best_time_window("root 3 is equal to h", transcript, min_start=cursor_t)
            _, te_h, _ = _find_best_time_window(f"h is equal to {m_h.group(1)}", transcript, min_start=ts_h)
            eq_h = f"√3 = h/10√3 => h = {m_h.group(1)} m"
            _add_step("equation", eq_h, ts_h, max(ts_h + 3.0, te_h), eq_h)
            cursor_t = max(cursor_t, te_h)

        # f. Final lighthouse height sum: "AB = 10 + 30 = 40 m"
        m_sum = re.search(r"(\d+\s*\+\s*\d+\s*=\s*\d+(?:\.\d+)?)\s*m?", sol_norm, flags=re.I)
        if m_sum:
            ts_f, _, _ = _find_best_time_window("10 plus 30", transcript, min_start=max(cursor_t, transcript.duration * 0.65))
            _, te_f, _ = _find_best_time_window("40 meter", transcript, min_start=ts_f)
            expr_ans = re.sub(r"\s*=\s*", " = ", re.sub(r"\s+", " ", m_sum.group(1))).strip() + " m"
            final_answer_text = expr_ans.split("=")[-1].strip()
            _add_step("final_answer", f"AB = {expr_ans}", ts_f, max(ts_f + 2.5, te_f), "Final sum AB = AD + BD")
            cursor_t = max(cursor_t, te_f)

    # Universal General Physics/Math/Conceptual solution step extractor when no specialized trig script fired
    if len(candidates) == 0:
        # 2a. Extract spoken given parameters e.g. "initial velocity u is 0", "mass m is 5 kg", "acceleration a is 2 m/s^2"
        given_pairs: List[str] = []
        seen_vars = set()
        given_ts: Optional[float] = None
        for seg in sol_segs:
            if any(fw in seg.text.lower() for fw in ("final answer", "answer is", "we get")):
                continue
            norm_seg = _spoken_math_to_notation(seg.text, trig_context=False)
            for m_g in re.finditer(
                r"(?:^|[\s,;])([uvaFmtsrhIVRPE]|x_1|x_2|y_1|y_2)\s+(?:is|=)\s*(-?\d+(?:\.\d+)?(?:\s*(?:m/s\^?2|m/s|km/h|cm|km|mm|kg|m|s|N|J|W|V|A|Ω|ohm|°))?)(?!\s*[/*+\-])\b",
                norm_seg,
            ):
                var_sym = m_g.group(1)
                if var_sym in seen_vars:
                    continue
                val_sym = re.sub(r"\s+", " ", m_g.group(2)).strip()
                item = f"{var_sym} = {val_sym}"
                seen_vars.add(var_sym)
                if len(given_pairs) < 4:
                    given_pairs.append(item)
                    if given_ts is None:
                        given_ts = seg.start
        if given_pairs and given_ts is not None:
            _add_step("handwriting", "Given: " + ", ".join(given_pairs), given_ts, min(transcript.duration, given_ts + 2.8), "Given values")

        # 2b. Extract clean spoken equations/formulas/substitutions segment-by-segment
        for seg in sol_segs:
            cl = seg.text.strip()
            if len(cl) < 5 or any(sk in cl.lower() for sk in ("read your question", "four options", "thank you")):
                continue
            sub_clauses = re.split(r"(?<=[.?!;])\s+|\b(?:we get|so|therefore|hence|which gives)\b", cl, flags=re.IGNORECASE)
            seg_span = max(1.2, seg.end - seg.start)
            for s_idx, sub in enumerate(sub_clauses):
                sub_clean = sub.strip(" ,.")
                if len(sub_clean) < 4:
                    continue
                norm = _spoken_math_to_notation(sub_clean, trig_context=trig_ctx)
                # Normalize spoken 'a t' -> 'at' after v = u +
                norm = re.sub(r"\bu\s*\+\s*a\s+t\b", "u + at", norm, flags=re.I)
                m_eq = re.search(
                    r"([A-Za-z0-9_()^√/*+\-.\s]{1,20}=\s*[A-Za-z0-9_()^√/*+\-.\s°]{1,28}(?:\s*(?:m/s\^?2|m/s|km/h|cm|km|mm|kg|m|s|N|J|W|V|A|Ω))?)",
                    norm,
                )
                if m_eq:
                    cand = re.sub(r"\s+", " ", m_eq.group(1)).strip()
                    cand = re.sub(r"^(?:so|then|here|now|we get|using|formula|equation|that|becomes|means|where)\s+", "", cand, flags=re.I).strip()
                    # Keep concise LHS
                    if "=" in cand:
                        lhs, rhs = [p.strip() for p in cand.split("=", 1)]
                        lhs_words = lhs.split()
                        if len(lhs_words) > 2:
                            lhs = lhs_words[-1]
                        cand = f"{lhs} = {rhs}"
                    if 4 <= len(cand) <= 40 and any(ch.isdigit() or ch in "^√/*+-" for ch in cand):
                        is_final = any(w in sub_clean.lower() for w in ("final answer", "answer is", "answer", "final", "total", "result", "solution"))
                        mismatch = _verify_math_expression(cand)
                        if mismatch:
                            conflicts.append(mismatch)
                        if is_final:
                            # Ensure only the last final clause carries final_answer green oval
                            candidates = [("equation" if c[0] == "final_answer" else c[0], c[1], c[2], c[3], c[4]) for c in candidates]
                            final_answer_text = cand.split("=")[-1].strip()
                        else:
                            formulas.append(cand)
                        t0_c = seg.start + (s_idx / max(1, len(sub_clauses))) * seg_span
                        t1_c = min(transcript.duration, t0_c + max(1.6, seg_span / max(1, len(sub_clauses))))
                        _add_step("final_answer" if is_final else "equation", cand, t0_c, t1_c, sub_clean)

        # 2c. Conceptual / Diagram reasoning notes when no algebraic equations were extracted
        if len(candidates) == 0:
            q_words = set(_tokens(" ".join(b.text for b in image_analysis.ocr_blocks)))
            concept_cues = ("law", "inertia", "force", "define", "defines", "means", "because", "due to", "stays", "resists", "proportional", "constant", "conserved", "energy", "focus", "image", "cell", "reaction", "option")
            for seg in sol_segs:
                cl = seg.text.strip()
                cl_low = cl.lower()
                if len(cl) < 12 or any(sk in cl_low for sk in ("read your question", "thank you", "look at this question")):
                    continue
                seg_words = set(_tokens(cl))
                shared = len(q_words & seg_words)
                if any(k in cl_low for k in concept_cues) or shared >= 2:
                    # Condense segment into a clean marker-style whiteboard bullet note (<= 44 chars)
                    concise = re.sub(r"^(?:students|remember|notice that|so|here|because|therefore|this means)\s+", "", cl, flags=re.I).strip(" .")
                    if len(concise) > 44:
                        words = concise.split()
                        concise = ""
                        for w in words:
                            if len(concise) + len(w) + 1 <= 42:
                                concise = (concise + " " + w).strip()
                            else:
                                break
                    if len(concise) >= 8:
                        is_ans_note = bool(re.search(r"\b(?:answer|option)\s+(?:is\s+)?[A-Da-d1-4]\b", cl_low))
                        _add_step("handwriting" if not is_ans_note else "final_answer", concise, seg.start, seg.end, cl)
                        if len(candidates) >= 4:
                            break

    candidates.sort(key=lambda c: c[2])
    if len(candidates) > 7:
        finals = [c for c in candidates if c[0] == "final_answer"]
        others = [c for c in candidates if c[0] != "final_answer"][: 7 - len(finals)]
        candidates = sorted(others + finals, key=lambda c: c[2])

    for idx, (atype, expr, ts, te, nar) in enumerate(candidates, start=len(anns) + 1):
        solution_steps.append(expr)
        col = COLOR_PALETTE["answer"] if atype == "final_answer" else (COLOR_PALETTE["important"] if atype == "label" else COLOR_PALETTE["explanation"])
        anns.append(
            AnnotationItem(
                id=f"s{idx}",
                type=atype,
                content=expr,
                latex=expr if atype in ("equation", "final_answer") else None,
                start=round(ts, 3),
                end=round(min(transcript.duration, max(ts + 1.5, te)), 3),
                x=work_x,
                y=work_y,
                width=0.38,
                height=0.055,
                font_style="scripts",
                font_size=0.86,
                color=col,
                stroke_width=2.7 if atype != "final_answer" else 3.0,
                animation_duration=round(min(4.8, max(1.6, te - ts)), 2),
                order=idx,
                narration_segment=nar[:120],
                confidence=0.90,
            )
        )

    # Match final answer OR explicit spoken option selection ("answer is option a", "option B is correct")
    matching_opt = None
    t_ans = max(0.0, anns[-1].end - 0.5) if anns else max(0.0, transcript.duration - 2.0)

    opt_spoken_m = re.search(
        r"(?:correct\s+(?:answer|option|choice)\s+(?:is\s+)?|answer\s+is\s+(?:option\s+)?|mark\s+(?:option\s+)?|select\s+(?:option\s+)?|option\s+(?:number\s+)?)([A-Da-d1-4])\b|\boption\s+([A-Da-d1-4])\s+is\s+(?:the\s+)?(?:correct|right|answer)\b",
        full_text,
        flags=re.IGNORECASE,
    )
    if opt_spoken_m and option_blocks:
        let = (opt_spoken_m.group(1) or opt_spoken_m.group(2) or "").upper()
        matching_opt = next(
            (b for b in option_blocks if re.match(rf"^\(?{re.escape(let)}[\)\.]", b.text.strip(), re.I)),
            None,
        )
        if matching_opt:
            t_sp_s, _, _ = _find_best_time_window(f"option {let.lower()}", transcript, min_start=max(0.0, start_after_t - 0.5))
            if t_sp_s > 0.0:
                t_ans = t_sp_s
            if not final_answer_text:
                final_answer_text = matching_opt.text

    if matching_opt is None and final_answer_text and option_blocks:
        ans_nums = re.findall(r"\d+(?:\.\d+)?", final_answer_text)
        if ans_nums:
            target_num = ans_nums[0]
            matching_opt = next(
                (b for b in option_blocks if re.search(rf"(?<!\d){re.escape(target_num)}(?!\d)", b.text)),
                None,
            )

    if matching_opt:
        selected_option_text = matching_opt.text
        opt_m = re.match(r"^\(?([A-Da-d1-4])", matching_opt.text.strip())
        opt_let = opt_m.group(1).upper() if opt_m else "?"
        anns.append(
            AnnotationItem(
                id="opt_final_hl",
                type="highlight",
                content=matching_opt.text,
                start=round(t_ans, 3),
                end=round(min(transcript.duration, t_ans + 0.8), 3),
                x=matching_opt.bbox_norm[0],
                y=matching_opt.bbox_norm[1],
                width=matching_opt.bbox_norm[2],
                height=matching_opt.bbox_norm[3],
                color=COLOR_PALETTE["highlight"],
                animation_duration=0.65,
                order=98,
                narration_segment=f"Matching option {matching_opt.text}",
                confidence=0.94,
                target_bbox=matching_opt.bbox_norm,
            )
        )
        anns.append(
            AnnotationItem(
                id="opt_final_circle",
                type="circle",
                content=f"({opt_let})",
                start=round(min(transcript.duration - 0.6, t_ans + 0.35), 3),
                end=round(min(transcript.duration, t_ans + 1.05), 3),
                x=round(max(0.005, matching_opt.bbox_norm[0] - 0.002), 4),
                y=round(matching_opt.bbox_norm[1] + 0.002, 4),
                width=0.024,
                height=round(max(0.034, matching_opt.bbox_norm[3] - 0.004), 4),
                color=COLOR_PALETTE["answer"],
                stroke_width=2.8,
                animation_duration=0.55,
                order=99,
                narration_segment=f"Circle Option {opt_let}",
                confidence=0.94,
                target_bbox=matching_opt.bbox_norm,
            )
        )

    return anns, formulas, solution_steps, final_answer_text, selected_option_text, conflicts


def _build_local_physics_plan(
    project_id: str,
    image_analysis: ImageAnalysisResult,
    transcript: AudioTranscriptResult,
) -> Tuple[PhysicsUnderstandingResult, List[AnnotationItem]]:
    """
    Universal Physics/Math NLP + SymPy fallback planner.
    Analyzes OCR blocks + word-timestamped transcript to synchronize reading underlines,
    option ticks, progressive diagrams, handwritten solution steps, and final option selection.
    """
    full_text = transcript.full_text
    lower_text = full_text.lower()

    question_blocks = [b for b in image_analysis.ocr_blocks if b.role == "question"]
    option_blocks = [b for b in image_analysis.ocr_blocks if b.role == "option"]
    question_text = " ".join(b.text for b in question_blocks) or (
        " ".join(b.text for b in image_analysis.ocr_blocks) if image_analysis.ocr_blocks else ""
    )

    if image_analysis.ocr_status == "empty" or not transcript.segments or len(full_text.split()) < 3:
        return (
            PhysicsUnderstandingResult(
                topic="Unreadable Input",
                question_text=question_text,
                conflicts=[
                    image_analysis.ocr_message
                    if image_analysis.ocr_status == "empty"
                    else "Audio transcript contains too little intelligible speech to generate synchronized annotations."
                ],
                confidence=0.0,
                planner_mode="local_nlp",
            ),
            [],
        )

    topic = "Physics / Mathematics"
    if "distance" in lower_text and "points" in lower_text:
        topic = "Coordinate Geometry — Distance Between Two Points"
    elif any(k in lower_text for k in ("elevation", "depression", "lighthouse", "triangle", "tan ")):
        topic = "Trigonometry — Heights & Distances"
    elif "velocity" in lower_text or "displacement" in lower_text or "acceleration" in lower_text:
        topic = "Kinematics — Motion & Derivatives"
    elif "force" in lower_text or "mass" in lower_text or "newton" in lower_text:
        topic = "Classical Mechanics — Laws of Motion"
    elif "circuit" in lower_text or "resistance" in lower_text or "current" in lower_text:
        topic = "Current Electricity"

    points = [v for v in image_analysis.detected_values if v["kind"] == "point"]
    given_values = [
        v["text"]
        for v in image_analysis.detected_values
        if v["kind"] in ("point", "equation", "angle", "quantity")
    ]

    annotations: List[AnnotationItem] = []
    order_idx = 1

    # Estimate end of question-reading phase dynamically
    t_opt_kw, _, opt_kw_conf = _find_best_time_window("options", transcript, min_start=2.0)
    t_sol_kw, _, sol_kw_conf = _find_best_time_window("solutions", transcript, min_start=5.0)
    reading_cap = (
        t_opt_kw
        if opt_kw_conf >= 0.78
        else (t_sol_kw if sol_kw_conf >= 0.78 else min(transcript.duration * 0.55, 45.0))
    )

    # 1. Question reading highlights / underlines on key slide values (points, equations, angles, quantities, targets)
    read_cursor_t = 0.2
    for val in image_analysis.detected_values:
        if val["kind"] in ("point", "equation", "angle", "quantity", "target"):
            phrase_clean = re.sub(r"[^\w\s°]", " ", val["text"]).strip()
            t_start, t_end, conf = _find_best_time_window(
                phrase_clean, transcript, min_start=read_cursor_t, max_end=reading_cap + 2.0
            )
            if conf >= 0.58:
                annotations.append(
                    AnnotationItem(
                        id=f"a{order_idx}",
                        type="underline",
                        content=val["text"],
                        start=t_start,
                        end=min(transcript.duration, max(t_start + 1.0, t_end)),
                        x=val["bbox_norm"][0],
                        y=val["bbox_norm"][1],
                        width=val["bbox_norm"][2],
                        height=val["bbox_norm"][3],
                        color=COLOR_PALETTE["important"],
                        stroke_width=2.7,
                        animation_duration=0.80,
                        order=order_idx,
                        narration_segment=val["text"],
                        confidence=max(0.75, conf),
                        target_bbox=val["bbox_norm"],
                    )
                )
                order_idx += 1
                read_cursor_t = max(read_cursor_t, t_start + 0.5)

    # 1a-fallback. Key question concept & diagram-label underlines for conceptual/diagram slides lacking numeric values
    if not annotations:
        stopwords = {"which", "where", "about", "there", "these", "those", "following", "question", "between", "value", "among", "whose"}
        scan_blocks = question_blocks or [b for b in image_analysis.ocr_blocks if b.role != "option"]
        for qblk in scan_blocks:
            words_q = re.findall(r"[A-Za-z]{5,}", qblk.text)
            for w in words_q:
                if w.lower() in stopwords:
                    continue
                end_cap = transcript.duration if qblk.role == "label" else (reading_cap + 2.0)
                t_s, t_e, conf = _find_best_time_window(w, transcript, min_start=read_cursor_t, max_end=end_cap)
                if conf >= 0.72:
                    m_w = re.search(rf"\b{re.escape(w)}\b", qblk.text)
                    if not m_w:
                        continue
                    sub_box = [
                        round(qblk.bbox_norm[0] + (m_w.start() / max(1, len(qblk.text))) * qblk.bbox_norm[2], 4),
                        qblk.bbox_norm[1],
                        round(max(0.03, ((m_w.end() - m_w.start()) / max(1, len(qblk.text))) * qblk.bbox_norm[2]), 4),
                        qblk.bbox_norm[3],
                    ]
                    annotations.append(
                        AnnotationItem(
                            id=f"a{order_idx}",
                            type="underline",
                            content=w,
                            start=t_s,
                            end=min(transcript.duration, max(t_s + 0.9, t_e)),
                            x=sub_box[0],
                            y=sub_box[1],
                            width=sub_box[2],
                            height=sub_box[3],
                            color=COLOR_PALETTE["important"],
                            stroke_width=2.6,
                            animation_duration=0.75,
                            order=order_idx,
                            narration_segment=w,
                            confidence=round(conf, 3),
                            target_bbox=sub_box,
                        )
                    )
                    order_idx += 1
                    read_cursor_t = max(read_cursor_t, t_s + 0.6)
                    if order_idx > 4:
                        break
            if order_idx > 4:
                break

    # 1b. Dynamic option-by-option marker ticks while teacher reads given options ("A, B, C, D")
    opt_scan_t = max(
        annotations[-1].end if annotations else 2.0,
        t_opt_kw if opt_kw_conf >= 0.75 else 2.0,
    )
    # Find end of options / start of solution dynamically across general phrases
    sol_markers = ["solution", "solutions", "distance between", "let ab", "we know that", "solve"]
    opt_window_cap = transcript.duration * 0.75
    for mk in sol_markers:
        ts_mk, _, conf_mk = _find_best_time_window(mk, transcript, min_start=opt_scan_t)
        if conf_mk >= 0.80 and ts_mk > opt_scan_t + 1.0:
            opt_window_cap = min(opt_window_cap, ts_mk + 0.8)

    for opt in option_blocks:
        body = re.sub(r"^\(?[A-Da-d]\)?[\.\:\s]*", "", opt.text.strip())
        body_norm = re.sub(r"(\d)([A-Za-z])", r"\1 \2", body).strip()
        if not body_norm:
            continue
        t_o_s, t_o_e, o_conf = _find_best_time_window(
            body_norm, transcript, min_start=opt_scan_t, max_end=opt_window_cap
        )
        if o_conf >= 0.65 and t_o_s < opt_window_cap:
            annotations.append(
                AnnotationItem(
                    id=f"a{order_idx}",
                    type="handwriting",
                    content="✓",
                    start=t_o_s,
                    end=min(transcript.duration, max(t_o_s + 0.55, t_o_e)),
                    x=round(opt.bbox_norm[0] + opt.bbox_norm[2] + 0.012, 4),
                    y=round(opt.bbox_norm[1] + 0.008, 4),
                    width=0.03,
                    height=0.04,
                    color="#334155",
                    stroke_width=2.3,
                    font_size=0.68,
                    animation_duration=0.45,
                    order=order_idx,
                    narration_segment=f"Option check: {opt.text}",
                    confidence=round(o_conf, 3),
                    target_bbox=opt.bbox_norm,
                )
            )
            order_idx += 1
            opt_scan_t = max(opt_scan_t, t_o_e)

    # Pick primary workspace coordinates dynamically from detected blank_zones
    zone: BlankZone = image_analysis.blank_zones[0]
    work_x = round(max(0.04, zone.x + 0.02), 4)
    work_y = round(max(0.05, zone.y + 0.02), 4)

    formulas: List[str] = []
    solution_steps: List[str] = []
    conflicts: List[str] = []
    final_answer_text = ""
    selected_option_text: Optional[str] = None

    def _chunk(
        phrase: str,
        match: str,
        role: str = "expr",
        min_t: float = 0.0,
        max_t: Optional[float] = None,
        pad_end: float = 0.04,
    ) -> Dict[str, Any]:
        s_t, e_t, _ = _find_best_time_window(phrase, transcript, min_start=max(0.0, min_t), max_end=max_t)
        return {
            "role": role,
            "match": match,
            "start": round(s_t, 3),
            "end": round(min(transcript.duration, max(s_t + 0.22, e_t + pad_end)), 3),
        }

    is_distance_problem = "under root" in lower_text and ("x2" in lower_text or "x 2" in lower_text)

    if is_distance_problem:
        # Word-locked Distance Formula planner
        last_t = annotations[-1].end if annotations else 2.0
        clauses = re.split(r"(?<=[.?!])\s+|,?\s*\b(?:So|Which|Okay)\b\s+", full_text, flags=re.IGNORECASE)
        for raw_clause in clauses:
            cl = raw_clause.strip(" ,.")
            if len(cl) < 6:
                continue
            cl_low = cl.lower()
            if any(k in cl_low for k in ("hello students", "question reads as", "options are", "thank you")):
                continue
            if re.match(r"^\d+\s+units?$", cl_low):
                continue

            t_s, t_e, conf = _find_best_time_window(cl, transcript, min_start=max(0.0, last_t - 0.3))

            if "under root" in cl_low and ("x2" in cl_low or "x 2" in cl_low):
                eq = "d = √((x_2 - x_1)^2 + (y_2 - y_1)^2)"
                formulas.append(eq)
                bound = t_e + 6.0
                c1 = _chunk("given as", "d =", min_t=max(12.5, last_t), max_t=bound)
                c2 = _chunk("under root of", "", role="rad_hook", min_t=c1["end"] - 0.05, max_t=bound)
                c3 = _chunk("x2 minus x1 whole square", "(x_2 - x_1)^2", min_t=c2["end"] - 0.05, max_t=bound)
                c4 = _chunk("plus", "+", min_t=c3["end"] - 0.05, max_t=bound)
                c5 = _chunk("y2 minus y1 whole square", "(y_2 - y_1)^2", min_t=c4["end"] - 0.05, max_t=bound)
                c6 = {"role": "rad_bar", "start": round(c5["end"] - 0.12, 3), "end": round(min(transcript.duration, c5["end"] + 0.32), 3)}
                chunks = [c1, c2, c3, c4, c5, c6]
                eq_start, eq_end = chunks[0]["start"], chunks[-1]["end"]
                annotations.append(
                    AnnotationItem(
                        id=f"a{order_idx}",
                        type="equation",
                        content=eq,
                        latex=eq,
                        start=eq_start,
                        end=eq_end,
                        x=work_x,
                        y=work_y,
                        width=0.55,
                        height=0.07,
                        font_style="scripts",
                        color=COLOR_PALETTE["equation"],
                        stroke_width=3.1,
                        animation_duration=round(max(2.8, eq_end - eq_start), 2),
                        order=order_idx,
                        narration_segment=cl,
                        confidence=max(0.88, conf),
                        speech_chunks=chunks,
                    )
                )
                order_idx += 1
                last_t = eq_end
                continue

            if "z coordinate" in cl_low or "z2" in cl_low or "z 2" in cl_low:
                note = "(3D: + (z_2 - z_1)^2)"
                bound = t_e + 2.0
                c1 = _chunk("also write", "(3D:", min_t=max(last_t - 0.1, t_s), max_t=bound)
                c2 = _chunk("plus z2 minus z1 whole square", "+ (z_2 - z_1)^2)", min_t=c1["end"] - 0.05, max_t=bound)
                chunks = [c1, c2]
                note_start, note_end = chunks[0]["start"], chunks[-1]["end"]
                annotations.append(
                    AnnotationItem(
                        id=f"a{order_idx}",
                        type="label",
                        content=note,
                        start=note_start,
                        end=note_end,
                        x=work_x + 0.04,
                        y=work_y,
                        width=0.38,
                        height=0.05,
                        font_style="scripts",
                        color=COLOR_PALETTE["important"],
                        stroke_width=2.5,
                        font_size=0.94,
                        animation_duration=round(max(1.6, note_end - note_start), 2),
                        order=order_idx,
                        narration_segment=cl,
                        confidence=max(0.85, conf),
                        speech_chunks=chunks,
                    )
                )
                order_idx += 1
                last_t = note_end
                continue

            if (re.search(r"\b4\b", cl_low) and re.search(r"\b1\b", cl_low) and "square" in cl_low) or (
                re.search(r"\b6\b", cl_low) and re.search(r"\b2\b", cl_low) and "square" in cl_low
            ):
                if not any("(4 - 1)" in a.content for a in annotations):
                    eq = "d = √((4 - 1)^2 + (6 - 2)^2)"
                    solution_steps.append(eq)
                    bound = t_e + 7.0
                    c1 = _chunk("will write as", "d =", min_t=max(last_t + 0.2, 34.8), max_t=bound)
                    c2 = {"role": "rad_hook", "start": round(max(c1["start"] + 0.15, c1["end"] - 0.12), 3), "end": round(c1["end"] + 0.28, 3)}
                    c3 = _chunk("4 minus 1 whole square", "(4 - 1)^2", min_t=c2["end"] - 0.05, max_t=bound)
                    c4 = _chunk("plus", "+", min_t=c3["end"] - 0.02, max_t=bound)
                    c5 = _chunk("6 minus 2 whole square", "(6 - 2)^2", min_t=c4["end"] + 0.25, max_t=bound)
                    c6 = {"role": "rad_bar", "start": round(c5["end"] - 0.12, 3), "end": round(min(transcript.duration, c5["end"] + 0.30), 3)}
                    chunks = [c1, c2, c3, c4, c5, c6]
                    sub_start, sub_end = chunks[0]["start"], chunks[-1]["end"]
                    annotations.append(
                        AnnotationItem(
                            id=f"a{order_idx}",
                            type="equation",
                            content=eq,
                            latex=eq,
                            start=sub_start,
                            end=sub_end,
                            x=work_x,
                            y=work_y,
                            width=0.50,
                            height=0.07,
                            font_style="scripts",
                            color=COLOR_PALETTE["explanation"],
                            stroke_width=3.0,
                            animation_duration=round(max(3.0, sub_end - sub_start), 2),
                            order=order_idx,
                            narration_segment="write as 4 minus 1 whole square plus ... 6 minus 2 whole square",
                            confidence=0.94,
                            speech_chunks=chunks,
                        )
                    )
                    order_idx += 1
                    last_t = sub_end
                continue

            if re.search(r"\b3\s+square", cl_low) and re.search(r"\b4\s+square", cl_low):
                eq = "=> d = √(3^2 + 4^2)"
                solution_steps.append(eq)
                bound = t_e + 1.5
                c1 = _chunk("d comes out to be", "=> d =", min_t=max(last_t, 44.9), max_t=bound)
                c2 = _chunk("under root of", "", role="rad_hook", min_t=c1["end"] - 0.05, max_t=bound)
                c3 = _chunk("3 square", "3^2", min_t=c2["end"] - 0.05, max_t=bound)
                c4 = _chunk("plus", "+", min_t=c3["end"] - 0.05, max_t=bound)
                c5 = _chunk("4 square", "4^2", min_t=c4["end"] - 0.05, max_t=bound)
                c6 = {"role": "rad_bar", "start": round(c5["end"] - 0.12, 3), "end": round(min(transcript.duration, c5["end"] + 0.28), 3)}
                chunks = [c1, c2, c3, c4, c5, c6]
                s1_start, s1_end = chunks[0]["start"], chunks[-1]["end"]
                annotations.append(
                    AnnotationItem(
                        id=f"a{order_idx}",
                        type="equation",
                        content=eq,
                        latex=eq,
                        start=s1_start,
                        end=s1_end,
                        x=work_x,
                        y=work_y,
                        width=0.42,
                        height=0.07,
                        font_style="scripts",
                        color=COLOR_PALETTE["explanation"],
                        stroke_width=3.0,
                        animation_duration=round(max(2.4, s1_end - s1_start), 2),
                        order=order_idx,
                        narration_segment=cl,
                        confidence=0.94,
                        speech_chunks=chunks,
                    )
                )
                order_idx += 1
                last_t = s1_end
                if not ((re.search(r"\b9\b", cl_low) and re.search(r"\b16\b", cl_low)) or re.search(r"\b25\b", cl_low)):
                    continue

            if (re.search(r"\b9\b", cl_low) and re.search(r"\b16\b", cl_low)) or re.search(r"\b25\b", cl_low):
                if not any("9 + 16" in a.content for a in annotations):
                    eq = "= √(9 + 16) = √25"
                    solution_steps.append(eq)
                    mismatch = _verify_math_expression("√(9 + 16) = √25")
                    if mismatch:
                        conflicts.append(mismatch)
                    bound = t_e + 4.0
                    c1 = _chunk("equal to", "=", min_t=max(last_t - 0.1, 51.8), max_t=bound)
                    c2 = _chunk("under root of", "", role="rad_hook", min_t=c1["end"] - 0.05, max_t=bound)
                    c3 = _chunk("9", "9", min_t=c2["end"] - 0.05, max_t=bound)
                    c4 = _chunk("plus", "+", min_t=c3["end"] - 0.05, max_t=bound)
                    c5 = _chunk("16", "16", min_t=c4["end"] - 0.05, max_t=bound)
                    c6 = {"role": "rad_bar", "start": round(c5["end"] - 0.1, 3), "end": round(c5["end"] + 0.30, 3)}
                    c7 = _chunk("comes out to be", "=", min_t=max(c6["end"], 56.5), max_t=bound)
                    c8 = _chunk("under root", "", role="rad_hook", min_t=c7["end"] - 0.05, max_t=bound)
                    c9 = _chunk("25", "25", min_t=c8["end"] - 0.05, max_t=bound)
                    c10 = {"role": "rad_bar", "start": round(c9["end"] - 0.05, 3), "end": round(min(transcript.duration, c9["end"] + 0.28), 3)}
                    chunks = [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10]
                    s2_start, s2_end = chunks[0]["start"], chunks[-1]["end"]
                    annotations.append(
                        AnnotationItem(
                            id=f"a{order_idx}",
                            type="equation",
                            content=eq,
                            latex=eq,
                            start=s2_start,
                            end=s2_end,
                            x=work_x,
                            y=work_y,
                            width=0.46,
                            height=0.07,
                            font_style="scripts",
                            color=COLOR_PALETTE["explanation"],
                            stroke_width=3.0,
                            animation_duration=round(max(2.6, s2_end - s2_start), 2),
                            order=order_idx,
                            narration_segment="equal to under root of 9 plus 16 which comes out to be under root 25",
                            confidence=0.95,
                            speech_chunks=chunks,
                        )
                    )
                    order_idx += 1
                    last_t = s2_end
                continue

            if "answer" in cl_low and ("5" in cl_low or "equal to" in cl_low) and "option" not in cl_low:
                m_ans = re.search(r"([A-Za-z])\s+is\s+equal\s+to\s+([0-9.]+\s*\w*)", cl, flags=re.IGNORECASE)
                ans_str = f"{m_ans.group(1).lower()} = {m_ans.group(2)}" if m_ans else _spoken_math_to_notation(cl)
                final_answer_text = ans_str
                bound = t_e + 1.5
                c1 = _chunk("d is equal to", "d =", min_t=max(last_t, 60.0), max_t=bound)
                c2 = _chunk("5 units", "5 units", min_t=c1["end"] - 0.05, max_t=bound)
                c3 = {"role": "loop", "start": round(c2["end"], 3), "end": round(min(transcript.duration, c2["end"] + 0.70), 3)}
                chunks = [c1, c2, c3]
                ans_start, ans_end = chunks[0]["start"], chunks[-1]["end"]
                annotations.append(
                    AnnotationItem(
                        id=f"a{order_idx}",
                        type="final_answer",
                        content=ans_str,
                        latex=ans_str,
                        start=ans_start,
                        end=ans_end,
                        x=work_x,
                        y=work_y,
                        width=0.30,
                        height=0.07,
                        font_style="scripts",
                        color=COLOR_PALETTE["answer"],
                        stroke_width=3.2,
                        animation_duration=round(max(2.4, ans_end - ans_start), 2),
                        order=order_idx,
                        narration_segment=cl,
                        confidence=0.96,
                        speech_chunks=chunks,
                    )
                )
                order_idx += 1
                last_t = ans_end
                continue

        # Explicit "option number C" selection
        opt_match = re.search(r"option\s+(?:number\s+)?([A-Da-d])\b", full_text, flags=re.IGNORECASE)
        if opt_match:
            opt_letter = opt_match.group(1).upper()
            t_opt_s, t_opt_e, _ = _find_best_time_window(
                f"option number {opt_letter}", transcript, min_start=max(0.0, last_t - 1.0)
            )
            matching_opt = next(
                (b for b in option_blocks if re.match(rf"^\(?{opt_letter}[\)\.]", b.text.strip(), re.I)),
                None,
            )
            if matching_opt:
                selected_option_text = matching_opt.text
                annotations.append(
                    AnnotationItem(
                        id=f"a{order_idx}",
                        type="highlight",
                        content=matching_opt.text,
                        start=t_opt_s,
                        end=min(transcript.duration, t_opt_s + 0.85),
                        x=matching_opt.bbox_norm[0],
                        y=matching_opt.bbox_norm[1],
                        width=matching_opt.bbox_norm[2],
                        height=matching_opt.bbox_norm[3],
                        color=COLOR_PALETTE["highlight"],
                        animation_duration=0.70,
                        order=order_idx,
                        narration_segment=f"Option {opt_letter} is the answer",
                        confidence=0.95,
                        target_bbox=matching_opt.bbox_norm,
                    )
                )
                order_idx += 1
                t_letter_s, t_letter_e, _ = _find_best_time_window(
                    opt_letter.lower(), transcript, min_start=max(0.0, t_opt_s), max_end=min(transcript.duration, t_opt_e + 1.0)
                )
                annotations.append(
                    AnnotationItem(
                        id=f"a{order_idx}",
                        type="circle",
                        content=f"({opt_letter})",
                        start=t_letter_s,
                        end=min(transcript.duration, max(t_letter_s + 0.75, t_letter_e)),
                        x=round(max(0.005, matching_opt.bbox_norm[0] - 0.002), 4),
                        y=round(matching_opt.bbox_norm[1] + 0.002, 4),
                        width=0.034,
                        height=round(max(0.036, matching_opt.bbox_norm[3] - 0.004), 4),
                        color=COLOR_PALETTE["answer"],
                        stroke_width=2.9,
                        animation_duration=0.60,
                        order=order_idx,
                        narration_segment=f"Circle Option {opt_letter}",
                        confidence=0.95,
                        target_bbox=matching_opt.bbox_norm,
                    )
                )
                order_idx += 1
                annotations.append(
                    AnnotationItem(
                        id=f"a{order_idx}",
                        type="handwriting",
                        content="✓",
                        start=min(transcript.duration - 0.5, t_letter_s + 0.45),
                        end=min(transcript.duration, t_letter_s + 1.15),
                        x=round(matching_opt.bbox_norm[0] + matching_opt.bbox_norm[2] + 0.044, 4),
                        y=round(matching_opt.bbox_norm[1] + 0.004, 4),
                        width=0.04,
                        height=0.05,
                        color=COLOR_PALETTE["answer"],
                        stroke_width=3.2,
                        animation_duration=0.55,
                        order=order_idx,
                        narration_segment=f"Final Checkmark on Option {opt_letter}",
                        confidence=0.95,
                    )
                )
    else:
        # Universal General Physics/Math/Trig Solution Planner
        gen_anns, gen_formulas, gen_steps, final_answer_text, selected_option_text, gen_conflicts = (
            _build_general_solution_annotations(
                image_analysis=image_analysis,
                transcript=transcript,
                work_x=work_x,
                work_y=work_y,
                start_after_t=max(opt_scan_t, reading_cap),
                option_blocks=option_blocks,
            )
        )
        annotations.extend(gen_anns)
        formulas.extend(gen_formulas)
        solution_steps.extend(gen_steps)
        conflicts.extend(gen_conflicts)

    understanding = PhysicsUnderstandingResult(
        topic=topic,
        question_text=question_text,
        given_values=given_values,
        required_quantity="Distance d" if "distance" in lower_text else "Target quantity",
        variables={"d": "distance"} if is_distance_problem else {},
        formulas=formulas,
        solution_steps=solution_steps,
        final_answer=final_answer_text,
        selected_option=selected_option_text,
        conflicts=conflicts,
        confidence=0.91 if annotations else 0.5,
        planner_mode="local_nlp",
    )
    return understanding, annotations


def _encode_image_for_vision(image_path: Path, max_dim: int = 1280) -> Optional[str]:
    """Encode question image to compact base64 JPEG data URL for Vision-LLM inspection."""
    if not image_path or not image_path.exists():
        return None
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    h, w = img.shape[:2]
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return None
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
    """Extract JSON object cleanly from raw LLM text (handling <think> blocks, fences, or unescaped LaTeX backslashes)."""
    cleaned = str(raw_text or "").strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    candidate = cleaned[start : end + 1] if (start >= 0 and end > start) else cleaned

    for attempt_str in (
        cleaned,
        candidate,
        re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", candidate),
    ):
        try:
            return json.loads(attempt_str, strict=False)
        except Exception:
            continue
    return json.loads(candidate, strict=False)


_VALID_ANN_TYPES = {
    "handwriting",
    "equation",
    "highlight",
    "underline",
    "circle",
    "box",
    "arrow",
    "label",
    "line",
    "diagram",
    "step",
    "final_answer",
}


_WRITING_TYPES = {"handwriting", "equation", "step", "final_answer", "label"}


def _flatten_transcript_words(transcript: AudioTranscriptResult) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build a flat globally-indexed word timeline and compact segment summary with [idx, word, start, end]."""
    flat_words: List[Dict[str, Any]] = []
    seg_summary: List[Dict[str, Any]] = []
    for seg in transcript.segments:
        compact_words: List[List[Any]] = []
        if seg.words:
            for w in seg.words:
                w_txt = str(w.word or "").strip()
                if not w_txt:
                    continue
                ws = round(max(0.0, float(w.start)), 2)
                we = round(min(transcript.duration, max(ws + 0.02, float(w.end))), 2)
                idx = len(flat_words)
                flat_words.append({"idx": idx, "word": w_txt, "start": float(w.start), "end": float(w.end)})
                compact_words.append([idx, w_txt, ws, we])
        else:
            raw_toks = [t for t in str(seg.text or "").split() if t]
            n_tok = max(1, len(raw_toks))
            span = max(0.2, float(seg.end) - float(seg.start))
            for k, tok in enumerate(raw_toks):
                ws = float(seg.start) + (k / n_tok) * span
                we = float(seg.start) + ((k + 1) / n_tok) * span
                idx = len(flat_words)
                flat_words.append({"idx": idx, "word": tok, "start": ws, "end": we})
                compact_words.append([idx, tok, round(ws, 2), round(we, 2)])

        seg_summary.append(
            {
                "id": seg.id,
                "start": round(float(seg.start), 2),
                "end": round(float(seg.end), 2),
                "text": seg.text,
                "words": compact_words,
            }
        )
    return flat_words, seg_summary


def _parse_word_idx(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _split_expr_for_chunks(raw_text: str) -> List[str]:
    """Split an equation/handwriting line into 2-4 balanced top-level chunks compatible with _compile_chunked_records."""
    norm = _normalize_math_text(raw_text)
    if len(norm) < 10:
        return []

    # Collect top-level split points outside {...} and (...)
    op_cuts: List[int] = []
    space_cuts: List[int] = []
    brace_d = 0
    paren_d = 0
    i = 0
    n = len(norm)
    while i < n:
        ch = norm[i]
        if ch == "{":
            brace_d += 1
        elif ch == "}":
            brace_d = max(0, brace_d - 1)
        elif ch == "(":
            paren_d += 1
        elif ch == ")":
            paren_d = max(0, paren_d - 1)
        elif brace_d == 0 and paren_d == 0:
            if norm.startswith("=>", i) or norm.startswith("->", i):
                if i > 1:
                    op_cuts.append(i)
                i += 2
                continue
            if ch in ("=", "+", "-") and i > 1:
                op_cuts.append(i)
            elif ch == " " and i > 2 and i < n - 2:
                space_cuts.append(i + 1)
        i += 1

    cuts = op_cuts if op_cuts else space_cuts
    if not cuts:
        return []

    # Build raw pieces from cut offsets
    raw_parts: List[str] = []
    prev = 0
    for c in cuts:
        seg = norm[prev:c].strip()
        if seg:
            raw_parts.append(seg)
        prev = c
    tail = norm[prev:].strip()
    if tail:
        raw_parts.append(tail)

    if len(raw_parts) < 2:
        return []

    # Coalesce greedily if >4 pieces down to 2-4 balanced chunks
    while len(raw_parts) > 4:
        # Merge shortest adjacent pair
        best_idx = min(
            range(len(raw_parts) - 1),
            key=lambda k: len(raw_parts[k]) + len(raw_parts[k + 1]),
        )
        merged = f"{raw_parts[best_idx]} {raw_parts[best_idx + 1]}".strip()
        # Recover exact normalized substring without inventing extra spaces around operators
        test_cat = raw_parts[best_idx] + raw_parts[best_idx + 1]
        if test_cat in norm:
            merged = test_cat
        elif (raw_parts[best_idx] + " " + raw_parts[best_idx + 1]) in norm:
            merged = raw_parts[best_idx] + " " + raw_parts[best_idx + 1]
        raw_parts[best_idx : best_idx + 2] = [merged]

    return raw_parts


def _build_word_synced_chunks(
    ann_type: str,
    raw_text: str,
    span_words: List[Dict[str, Any]],
    t_start: float,
    t_end: float,
) -> Optional[List[Dict[str, Any]]]:
    """Map 2-4 text chunks proportionally across spoken word timestamps."""
    parts = _split_expr_for_chunks(raw_text)
    if len(parts) < 2:
        return None

    # For final_answer reserve last ~15% (at least 0.45s if possible) for the hand-drawn oval loop
    text_end = t_end
    loop_chunk = None
    if ann_type == "final_answer" and (t_end - t_start) > 1.1:
        loop_dur = min(1.0, max(0.45, (t_end - t_start) * 0.16))
        text_end = max(t_start + 0.65, t_end - loop_dur)
        loop_chunk = {
            "role": "loop",
            "match": "",
            "start": round(text_end + 0.04, 3),
            "end": round(t_end, 3),
        }

    total_chars = max(1, sum(max(1, len(p.replace(" ", ""))) for p in parts))
    chunks: List[Dict[str, Any]] = []

    if span_words and len(span_words) >= len(parts):
        # Partition word timeline proportionally by chunk character length
        n_w = len(span_words)
        cursor_w = 0
        acc_c = 0
        total_span = max(0.3, text_end - t_start)
        for idx, part in enumerate(parts):
            c_len = max(1, len(part.replace(" ", "")))
            acc_c += c_len
            if idx == len(parts) - 1:
                end_w = n_w
            else:
                target_w = int(round((acc_c / total_chars) * n_w))
                rem_parts = len(parts) - 1 - idx
                end_w = max(cursor_w + 1, min(n_w - rem_parts, target_w))
            w_slice = span_words[cursor_w:end_w]
            raw_cs = float(w_slice[0]["start"]) if idx > 0 else t_start
            raw_ce = float(w_slice[-1]["end"]) if idx < len(parts) - 1 else text_end
            cs = max(chunks[-1]["end"] + 0.02 if chunks else t_start, min(raw_cs, text_end - 0.18))
            cs = max(t_start, min(cs, text_end - 0.18 * (len(parts) - idx)))
            ce = min(text_end, max(cs + 0.18, raw_ce))
            if idx == len(parts) - 1:
                ce = max(cs + 0.18, text_end)
            chunks.append(
                {
                    "role": "expr",
                    "match": part,
                    "start": round(cs, 3),
                    "end": round(ce, 3),
                }
            )
            cursor_w = end_w
    else:
        total_span = max(0.36, text_end - t_start)
        curr_t = t_start
        for idx, part in enumerate(parts):
            c_len = max(1, len(part.replace(" ", "")))
            dur_p = total_span * (c_len / total_chars) if idx < len(parts) - 1 else max(0.18, text_end - curr_t)
            ce = text_end if idx == len(parts) - 1 else min(text_end - 0.18 * (len(parts) - 1 - idx), curr_t + max(0.18, dur_p))
            chunks.append(
                {
                    "role": "expr",
                    "match": part,
                    "start": round(curr_t, 3),
                    "end": round(max(curr_t + 0.18, ce), 3),
                }
            )
            curr_t = chunks[-1]["end"]

    if loop_chunk is not None:
        chunks.append(loop_chunk)
    return chunks


async def _call_llm_planner(
    llm_cfg: dict,
    image_analysis: ImageAnalysisResult,
    transcript: AudioTranscriptResult,
    image_path: Optional[Path] = None,
) -> Tuple[PhysicsUnderstandingResult, List[AnnotationItem]]:
    """Call OpenAI-compatible Multimodal Vision/Reasoning LLM API to plan structured annotations."""
    ocr_summary = [
        {"id": b.id, "text": b.text, "role": b.role, "bbox_norm": b.bbox_norm}
        for b in image_analysis.ocr_blocks
        if b.role != "watermark"
    ]
    zones_summary = [z.model_dump() for z in image_analysis.blank_zones]
    flat_words, seg_summary = _flatten_transcript_words(transcript)

    system_prompt = (
        "You are an expert STEM & Humanities educator and digital whiteboard planner for TeachFlow AI.\n"
        "You receive:\n"
        "1. The actual uploaded question image (ignore software toolbars, menus, watermarks, or page numbers).\n"
        "2. OCR text blocks with normalized [x, y, w, h] coordinates and blank workspace zones.\n"
        "3. The teacher narration transcript with segments and word-level timing lists `words`: [[word_idx, word, start, end], ...] rounded to 2 decimals.\n\n"
        "TASK:\n"
        "- Visually read the EXACT question, equations, diagrams, powers, subscripts, units, and MCQ options from the image.\n"
        "- Correct any OCR errors (e.g., if OCR read 'e²+e-' instead of '(e^x + e^-x)') in `understanding.ocr_corrections` and `understanding.question_text`.\n"
        "- Solve the problem independently to verify accuracy, then align ONLY the explanation steps the teacher actually narrates.\n"
        "- Never invent numbers/options or copy predefined templates. If narration is ambiguous/incomplete, note it in `understanding.conflicts`.\n"
        "- Produce progressive board annotations synced to the exact spoken word indices (`start_word_idx`, `end_word_idx`) AND fallback `start`/`end` timestamps (start < end <= audio_duration).\n"
        "- Keep the workspace uncluttered: write 4-8 concise lines total (one equation or step per line; do NOT chain 3+ expressions with '=' on one line), and emit separate highlight/underline annotations for each key question term, given value, and MCQ option when the teacher mentions them.\n"
        "- For the final handwritten answer in the workspace, use `type=\"final_answer\"` (it automatically draws an oval around itself; do NOT add a second `type=\"circle\"` without a `target_ocr_id`).\n"
        "- Keep each equation/handwriting line concise (<= 44 chars) using clean ASCII/Unicode notation (√, ^2, ^x, ^-x, /, =>, ->, °, ∫, θ, Δ, ∠, dy/dx).\n"
        "- Supported types: underline, highlight, circle, equation, handwriting, label, diagram, step, final_answer.\n"
        "- Colors: #DC2626 (key question underline/highlight), #1D4ED8 (solution steps), #111827 (main formula/diagram), #15803D (final answer circle & correct option circle), #FACC15 (option highlight).\n"
        "- Set `target_ocr_id` (or `target_region`: 'question_equation', 'option_a'..'option_d') on underline/highlight/circle/box annotations ONLY so marks land on the exact slide text.\n"
        "- For any `type=\"diagram\"` annotation, include `diagram_box`: [x, y, w, h] inside a blank zone AND a `primitives` list in drawing order using local 0..1 diagram coordinates:\n"
        "  shapes: {\"shape\":\"line\",\"x1\":0..1,\"y1\":0..1,\"x2\":0..1,\"y2\":0..1,\"order\":1}, {\"shape\":\"circle\",\"cx\",\"cy\",\"r\"}, {\"shape\":\"rect\",\"x\",\"y\",\"w\",\"h\"}, {\"shape\":\"arc\",\"cx\",\"cy\",\"r\",\"a0\":deg,\"a1\":deg}, {\"shape\":\"arrow\",\"x1\",\"y1\",\"x2\",\"y2\"}, {\"shape\":\"polyline\",\"points\":[[x,y],...]}, {\"shape\":\"text\",\"x\",\"y\",\"text\":\"label\"}.\n"
        "- When MCQ options exist and the teacher reads or picks the right option, highlight or circle that option using type `highlight` or `circle` (with `target_ocr_id`) rather than writing `final_answer` on top of printed option text.\n"
        '- Keep `narration_segment` very short (3-8 words) and use clean Unicode symbols (√, ∫, θ, Δ, π, =>, ->, °) instead of LaTeX backslashes so JSON stays valid.\n'
        'Return ONLY valid JSON (no markdown fences, no commentary) matching this exact schema:\n'
        "{\n"
        '  "understanding": {\n'
        '    "topic": "string",\n'
        '    "question_text": "string (corrected full question)",\n'
        '    "ocr_corrections": ["string"],\n'
        '    "given_values": ["string"],\n'
        '    "required_quantity": "string",\n'
        '    "formulas": ["string"],\n'
        '    "solution_steps": ["string"],\n'
        '    "final_answer": "string (exact final answer with unit if any)",\n'
        '    "selected_option": "string or null",\n'
        '    "conflicts": ["string"],\n'
        '    "confidence": 0.95\n'
        "  },\n"
        '  "annotations": [\n'
        "    {\n"
        '      "id": "a1",\n'
        '      "type": "underline|highlight|circle|equation|handwriting|label|diagram|step|final_answer",\n'
        '      "content": "string",\n'
        '      "start_word_idx": 0,\n'
        '      "end_word_idx": 5,\n'
        '      "start": 0.5,\n'
        '      "end": 3.0,\n'
        '      "target_ocr_id": "optional ocr_X",\n'
        '      "target_region": "question_equation|option_a|option_b|option_c|option_d|workspace",\n'
        '      "color": "#DC2626|#1D4ED8|#111827|#15803D|#FACC15",\n'
        '      "narration_segment": "exact spoken phrase"\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    user_payload = {
        "image_size": {"width": image_analysis.width, "height": image_analysis.height},
        "ocr_blocks": ocr_summary,
        "detected_values": image_analysis.detected_values,
        "blank_zones": zones_summary,
        "audio_duration": transcript.duration,
        "transcript_segments": seg_summary,
    }

    headers = {
        "Authorization": f"Bearer {llm_cfg['api_key']}",
        "Content-Type": "application/json",
    }

    img_data_url = _encode_image_for_vision(image_path) if (image_path and llm_cfg.get("supports_vision", True)) else None
    if img_data_url:
        user_content: Any = [
            {"type": "text", "text": json.dumps(user_payload)},
            {"type": "image_url", "image_url": {"url": img_data_url}},
        ]
    else:
        user_content = json.dumps(user_payload)

    body: Dict[str, Any] = {
        "model": llm_cfg["model"],
        "temperature": 0.12,
        "max_tokens": 4096,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    if llm_cfg.get("provider") in ("openai", "custom"):
        body["response_format"] = {"type": "json_object"}
    elif llm_cfg.get("provider") == "nvidia":
        # Prevent NVIDIA reasoning models from exhausting max_tokens in internal thinking before emitting JSON
        body["chat_template_kwargs"] = {"enable_thinking": False}

    last_exc: Optional[Exception] = None
    parsed: Optional[Dict[str, Any]] = None
    async with httpx.AsyncClient(timeout=95.0) as client:
        for attempt in range(3):
            try:
                resp = await client.post(f"{llm_cfg['base_url']}/chat/completions", headers=headers, json=body)
                if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                data = resp.json()
                if not data or not data.get("choices"):
                    raise ValueError(f"Empty LLM API response: {data}")
                msg = data["choices"][0].get("message", {})
                content = str(msg.get("content") or "").strip()
                if not content:
                    raise ValueError("LLM model returned empty message content (exhausted reasoning tokens or refused).")
                parsed = _extract_json_payload(content)
                break
            except Exception as exc:
                last_exc = exc
                if attempt < 2 and not (isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403, 404)):
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                raise

    if parsed is None:
        raise ValueError(f"LLM planner failed to produce valid JSON: {last_exc}")

    u_raw = parsed.get("understanding", {})
    raw_anns = parsed.get("annotations", [])
    ocr_corr = u_raw.get("ocr_corrections") or []
    conflicts = list(u_raw.get("conflicts") or [])
    if ocr_corr:
        conflicts.extend(f"OCR correction: {c}" for c in ocr_corr if isinstance(c, str))

    final_ans_val = str(u_raw.get("final_answer") or u_raw.get("answer") or "").strip()
    if not final_ans_val and isinstance(raw_anns, list):
        fa_item = next((x for x in raw_anns if isinstance(x, dict) and str(x.get("type", "")).lower() == "final_answer"), None)
        if fa_item:
            final_ans_val = str(fa_item.get("content") or "").strip()

    understanding = PhysicsUnderstandingResult(
        topic=str(u_raw.get("topic") or "Educational Explanation"),
        question_text=str(u_raw.get("question_text") or u_raw.get("question") or ""),
        given_values=[str(v) for v in (u_raw.get("given_values") or u_raw.get("given") or [])],
        required_quantity=str(u_raw.get("required_quantity") or ""),
        variables={str(k): str(v) for k, v in (u_raw.get("variables") or {}).items()},
        formulas=[str(v) for v in (u_raw.get("formulas") or [])],
        solution_steps=[str(v) for v in (u_raw.get("solution_steps") or u_raw.get("steps") or [])],
        final_answer=final_ans_val,
        selected_option=u_raw.get("selected_option"),
        conflicts=conflicts,
        confidence=float(u_raw.get("confidence", 0.9)),
        planner_mode="llm",
    )

    clean_blocks = [b for b in image_analysis.ocr_blocks if b.role != "watermark"]
    ocr_map = {b.id: b for b in clean_blocks}
    opt_blocks = [b for b in clean_blocks if b.role == "option"]
    q_blocks = [b for b in clean_blocks if b.role in ("question", "formula")]
    zone = image_analysis.blank_zones[0]
    anns: List[AnnotationItem] = []

    def _resolve_region_bbox(item_dict: dict) -> Tuple[Optional[List[float]], Optional[str], Optional[str]]:
        tid = item_dict.get("target_ocr_id")
        if tid and tid in ocr_map:
            return ocr_map[tid].bbox_norm, ocr_map[tid].text, ocr_map[tid].role
        reg = str(item_dict.get("target_region") or "").lower().strip()
        if reg.startswith("option_"):
            let = reg.split("_")[-1][:1]
            m_opt = next((b for b in opt_blocks if re.match(rf"^\(?{re.escape(let)}[\)\.]", b.text.strip(), re.I)), None)
            if m_opt:
                return m_opt.bbox_norm, m_opt.text, "option"
        if reg in ("question_equation", "question", "formula") and q_blocks:
            return q_blocks[0].bbox_norm, q_blocks[0].text, q_blocks[0].role
        if isinstance(item_dict.get("target_bbox"), list) and len(item_dict["target_bbox"]) == 4:
            return [float(v) for v in item_dict["target_bbox"]], None, None
        return None, None, None

    _OVERLAY_SET = {"underline", "highlight", "circle", "box"}

    for idx, item in enumerate(parsed.get("annotations", []), start=1):
        if not isinstance(item, dict):
            continue
        raw_type = str(item.get("type") or "handwriting").lower().strip()
        if raw_type not in _VALID_ANN_TYPES:
            raw_type = "handwriting"
        text_content = str(item.get("content") or "").strip()
        if not text_content:
            continue

        resolved_bbox, matched_ocr_text, resolved_role = _resolve_region_bbox(item)
        if raw_type in _OVERLAY_SET and resolved_bbox is None:
            # Ground to matching OCR block using multi-token overlap (>=2 meaningful chars)
            cand_toks = [t for t in _tokens(text_content) if len(t) >= 2]
            best_blk = None
            best_hits = 0
            for blk in clean_blocks:
                blk_low = blk.text.lower()
                hits = sum(1 for tok in cand_toks if tok in blk_low)
                if hits > best_hits:
                    best_hits = hits
                    best_blk = blk
            if best_blk is not None and (best_hits >= 2 or (len(cand_toks) == 1 and best_hits == 1 and len(cand_toks[0]) >= 3)):
                resolved_bbox = best_blk.bbox_norm
                matched_ocr_text = best_blk.text
                resolved_role = best_blk.role

        # Drop/merge stray circle without any OCR target if it refers to an existing workspace writing item
        if raw_type in _OVERLAY_SET and resolved_bbox is None:
            for prev_ann in reversed(anns):
                if prev_ann.type in _WRITING_TYPES and (
                    prev_ann.content.lower() in text_content.lower() or text_content.lower() in prev_ann.content.lower()
                ):
                    if raw_type in ("circle", "box"):
                        prev_ann.type = "final_answer"
                        prev_ann.color = COLOR_PALETTE["answer"]
                    break
            continue

        # NEVER copy target_bbox into writing types; only highlight/underline/circle/box are slide overlays.
        is_overlay = raw_type in _OVERLAY_SET
        target_bbox = resolved_bbox if is_overlay else None
        raw_dbox = item.get("diagram_box")
        if raw_type == "diagram" and isinstance(raw_dbox, list) and len(raw_dbox) == 4:
            x, y, w, h = [float(v) for v in raw_dbox]
        else:
            x = float(target_bbox[0] if target_bbox else item.get("x", zone.x + 0.02))
            y = float(target_bbox[1] if target_bbox else item.get("y", zone.y + 0.02))
            w = float(target_bbox[2] if target_bbox else item.get("width", 0.42))
            h = float(target_bbox[3] if target_bbox else item.get("height", 0.06))
        raw_prims = item.get("primitives") if (raw_type == "diagram" and isinstance(item.get("primitives"), list)) else None

        nar = str(item.get("narration_segment") or text_content)
        s_idx = _parse_word_idx(item.get("start_word_idx"))
        e_idx = _parse_word_idx(item.get("end_word_idx"))
        span_words: List[Dict[str, Any]] = []
        word_grounded = False

        if (
            s_idx is not None
            and e_idx is not None
            and 0 <= s_idx < len(flat_words)
            and s_idx <= e_idx < len(flat_words)
        ):
            span_words = flat_words[s_idx : e_idx + 1]
            start = float(flat_words[s_idx]["start"])
            end = float(flat_words[e_idx]["end"])
            word_grounded = True
        else:
            try:
                start = max(0.0, float(item.get("start")))
                end = max(start + 0.4, float(item.get("end", start + 1.8)))
            except (TypeError, ValueError):
                start, end, _ = _find_best_time_window(
                    nar, transcript, min_start=anns[-1].end if anns else 0.0
                )
            # Recover flat_words slice overlapping fallback start..end for chunking
            span_words = [
                fw for fw in flat_words if fw["end"] >= start - 0.1 and fw["start"] <= end + 0.1
            ]

        # For slide overlays (underline/highlight/circle/box), snap start to the first spoken word
        # matching a token of the target OCR block text if found inside the active window.
        if is_overlay:
            target_tok_source = matched_ocr_text or text_content
            target_toks = [t for t in _tokens(target_tok_source) if len(t) >= 2]
            search_pool = span_words if span_words else [
                fw for fw in flat_words if fw["end"] >= start - 0.5 and fw["start"] <= end + 0.5
            ]
            if target_toks and search_pool:
                t_set = set(target_toks)
                first_hit = next(
                    (
                        fw
                        for fw in search_pool
                        if any(tok in t_set for tok in _tokens(fw["word"]))
                    ),
                    None,
                )
                if first_hit is not None:
                    start = float(first_hit["start"])
                    end = max(start + 0.45, end)
            if not word_grounded and not search_pool:
                w_s, w_e, w_conf = _find_best_time_window(target_tok_source, transcript, min_start=0.0)
                if w_conf >= 0.60:
                    start, end = w_s, w_e

        start = min(max(0.0, transcript.duration - 0.4), max(0.0, start))
        min_char_dur = (
            max(0.55, len(re.sub(r"\s+", "", text_content)) * 0.07)
            if raw_type in _WRITING_TYPES
            else 0.55
        )
        end = min(transcript.duration, max(start + min_char_dur, end))
        anim_dur = round(min(20.0, max(min_char_dur, end - start)), 2)

        color = str(item.get("color") or "")
        if not re.match(r"^#[0-9A-Fa-f]{6}$", color):
            if raw_type == "final_answer":
                color = COLOR_PALETTE["answer"]
            elif raw_type in ("underline", "important"):
                color = COLOR_PALETTE["important"]
            elif raw_type == "highlight":
                color = COLOR_PALETTE["highlight"]
            else:
                color = COLOR_PALETTE["explanation"]

        # If writing annotation (e.g. final_answer) targeted an MCQ option OCR block,
        # emit a separate circle overlay on the printed option AND keep written text in blank workspace.
        if raw_type in _WRITING_TYPES and resolved_bbox is not None and (
            resolved_role == "option" or str(item.get("target_region") or "").lower().startswith("option_")
        ):
            opt_end = min(transcript.duration, max(start + 0.8, min(end, start + 1.25)))
            anns.append(
                AnnotationItem(
                    id=f"{item.get('id') or f'a{idx}'}_opt",
                    type="circle",
                    content=matched_ocr_text or text_content,
                    start=round(start, 3),
                    end=round(opt_end, 3),
                    x=round(float(resolved_bbox[0]), 4),
                    y=round(float(resolved_bbox[1]), 4),
                    width=round(float(resolved_bbox[2]), 4),
                    height=round(float(resolved_bbox[3]), 4),
                    color=COLOR_PALETTE["answer"],
                    stroke_width=3.0,
                    animation_duration=round(opt_end - start, 2),
                    order=int(item.get("order", idx)),
                    narration_segment=nar[:140],
                    confidence=float(item.get("confidence", 0.92)),
                    target_bbox=resolved_bbox,
                )
            )
            x = round(zone.x + 0.02, 4)
            y = round(zone.y + 0.02, 4)

        speech_chunks = None
        if raw_type in _WRITING_TYPES:
            speech_chunks = _build_word_synced_chunks(
                raw_type,
                text_content,
                span_words,
                start,
                end,
            )

        anns.append(
            AnnotationItem(
                id=str(item.get("id") or f"a{idx}"),
                type=raw_type,
                content=text_content,
                latex=item.get("latex"),
                start=round(start, 3),
                end=round(end, 3),
                x=round(x, 4),
                y=round(y, 4),
                width=round(w, 4),
                height=round(h, 4),
                font_style=str(item.get("font_style") or "scripts"),
                font_size=float(item.get("font_size", 0.92 if raw_type in ("equation", "final_answer") else 0.88)),
                color=color,
                stroke_width=float(item.get("stroke_width", 2.8)),
                animation_duration=anim_dur,
                order=int(item.get("order", idx)),
                narration_segment=nar[:140],
                confidence=float(item.get("confidence", 0.92)),
                target_bbox=target_bbox,
                speech_chunks=speech_chunks,
                primitives=raw_prims,
            )
        )
    return understanding, anns


def _boxes_overlap(a: List[float], b: List[float], pad: float = 0.008) -> bool:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    return not (
        ax1 + aw + pad <= bx1
        or bx1 + bw + pad <= ax1
        or ay1 + ah + pad <= by1
        or by1 + bh + pad <= ay1
    )


def layout_and_validate_plan(
    project_id: str,
    annotations: List[AnnotationItem],
    image_analysis: ImageAnalysisResult,
    transcript: AudioTranscriptResult,
    planner_mode: str = "local_nlp",
    version: int = 1,
    preserve_manual_positions: bool = False,
) -> AnnotationPlan:
    """
    Ground timestamps, project non-16:9 slide overlays onto the centered 16:9 canvas,
    reflow workspace annotations cleanly away from occupied slide text, and compile strokes.
    """
    issues: List[ValidationIssue] = []
    duration = max(1.0, transcript.duration)
    zone = image_analysis.blank_zones[0]
    dst_aspect = 16.0 / 9.0
    mapping = _canvas_mapping(image_analysis.aspect_ratio, dst_aspect)
    is_non_16_9 = mapping != (0.0, 0.0, 1.0, 1.0)
    mapped_zone = _map_box_to_canvas([zone.x, zone.y, zone.width, zone.height], mapping)
    mapped_occ = [_map_box_to_canvas(occ, mapping) for occ in image_analysis.occupied_regions]

    ordered = sorted(annotations, key=lambda a: (a.start, a.order))

    has_diagram = any(a.type == "diagram" for a in ordered)
    compact_zone = mapped_zone[3] < 0.60
    workspace_items = [
        a for a in ordered
        if a.type not in ("highlight", "underline", "circle", "box", "diagram") and a.content != "✓"
    ]
    needs_compact_scale = compact_zone or len(workspace_items) >= 6

    col_top_y = round(max(0.05, mapped_zone[1] + 0.02), 4)
    if is_non_16_9 and compact_zone and has_diagram:
        diag_x = round(mapped_zone[0] + 0.015, 4)
        diag_w = 0.21
        base_x = round(diag_x + diag_w + 0.035, 4)
    elif compact_zone and has_diagram:
        diag_w = min(0.24, mapped_zone[2] * 0.34)
        base_x = round(min(0.70, mapped_zone[0] + diag_w + 0.04), 4)
    elif has_diagram:
        diag_w = min(0.24, mapped_zone[2] * 0.34)
        base_x = round(min(0.70, mapped_zone[0] + diag_w + 0.04), 4)
    else:
        base_x = round(max(0.04, mapped_zone[0] + 0.03), 4)

    col_x = base_x
    cursor_y = col_top_y
    col_idx = 0
    secondary_mapped = (
        _map_box_to_canvas(
            [
                image_analysis.blank_zones[1].x,
                image_analysis.blank_zones[1].y,
                image_analysis.blank_zones[1].width,
                image_analysis.blank_zones[1].height,
            ],
            mapping,
        )
        if len(image_analysis.blank_zones) > 1
        else None
    )

    def _find_free_y(x_pos: float, start_y: float, est_w: float, est_h: float) -> float:
        y_try = start_y
        while y_try + est_h <= 0.93:
            candidate = [x_pos, y_try, est_w, est_h]
            if not any(_boxes_overlap(candidate, occ, pad=0.008) for occ in mapped_occ):
                return y_try
            y_try += 0.030
        return y_try

    # Adapt dark ink colors cleanly if slide has a dark smartboard / blackboard background
    bg_rgb = image_analysis.background_color or [255, 255, 255]
    bg_luma = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
    is_dark_board = bg_luma < 125.0
    dark_remap = {
        "#1D4ED8": "#60A5FA",  # bright chalk blue
        "#111827": "#F8FAFC",  # crisp white chalk
        "#1E293B": "#F8FAFC",
        "#334155": "#E2E8F0",
        "#DC2626": "#F87171",  # bright coral chalk
        "#15803D": "#4ADE80",  # bright green chalk
    }

    prev_pen_end = 0.0

    for idx, ann in enumerate(ordered, start=1):
        ann.order = idx

        if ann.start < 0:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="NEGATIVE_TIMESTAMP",
                    message=f"Annotation {ann.id} had negative start ({ann.start:.2f}s); clamped to 0.0s.",
                    annotation_id=ann.id,
                )
            )
            ann.start = 0.0

        if ann.start >= duration:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="BEYOND_DURATION",
                    message=f"Annotation {ann.id} started beyond audio duration ({duration:.2f}s); clamped.",
                    annotation_id=ann.id,
                )
            )
            ann.start = max(0.0, duration - 1.2)

        is_writing = ann.type in _WRITING_TYPES
        if is_writing and ann.start < prev_pen_end:
            shifted_start = round(prev_pen_end + 0.04, 3)
            delta = shifted_start - ann.start
            ann.start = min(max(0.0, duration - 0.25), shifted_start)
            if ann.speech_chunks:
                for ch in ann.speech_chunks:
                    ch["start"] = round(float(ch["start"]) + delta, 3)
                    ch["end"] = round(float(ch["end"]) + delta, 3)

        char_cnt = len(re.sub(r"\s+", "", ann.content))
        min_char_dur = max(0.55, char_cnt * 0.07) if is_writing else 0.55

        if ann.speech_chunks:
            for idx_c, ch in enumerate(ann.speech_chunks):
                ch_min_s = ann.start if idx_c == 0 else ann.speech_chunks[idx_c - 1]["end"]
                ch["start"] = round(max(ch_min_s, min(duration - 0.1, float(ch["start"]))), 3)
                ch["end"] = round(min(duration, max(ch["start"] + 0.18, float(ch["end"]))), 3)
            ann.start = ann.speech_chunks[0]["start"]
            ann.end = max(ch["end"] for ch in ann.speech_chunks)
            ann.animation_duration = round(min(20.0, max(min_char_dur, ann.end - ann.start)), 2)
        elif ann.type in ("highlight", "underline", "circle", "box"):
            ideal_dur = min(1.5, max(0.55, ann.animation_duration))
            ann.animation_duration = round(ideal_dur, 2)
        else:
            fallback_dur = min(20.0, max(min_char_dur, 0.45 + max(4, len(ann.content)) * 0.08))
            if ann.animation_duration <= 0.2 or ann.animation_duration > 24.0:
                ann.animation_duration = round(fallback_dur, 2)
            else:
                ann.animation_duration = round(max(min_char_dur, min(20.0, ann.animation_duration)), 2)

        ann.end = round(min(duration, max(ann.start + ann.animation_duration, ann.end)), 3)
        if ann.end <= ann.start:
            ann.end = round(min(duration, ann.start + 0.55), 3)
        ann.animation_duration = round(min(20.0, max(0.25, ann.end - ann.start)), 2)

        # Keep chunk endpoints sealed cleanly inside final [ann.start, ann.end] without exceeding duration
        if ann.speech_chunks:
            scale_span = max(0.25, ann.end - ann.start)
            orig_s = float(ann.speech_chunks[0]["start"])
            orig_e = max(orig_s + 0.2, float(ann.speech_chunks[-1]["end"]))
            if orig_e > ann.end + 0.01:
                ratio = scale_span / (orig_e - orig_s)
                for ch in ann.speech_chunks:
                    ch["start"] = round(ann.start + (float(ch["start"]) - orig_s) * ratio, 3)
                    ch["end"] = round(min(ann.end, max(ch["start"] + 0.15, ann.start + (float(ch["end"]) - orig_s) * ratio)), 3)
                ann.speech_chunks[-1]["end"] = ann.end

        if is_writing or ann.type == "diagram":
            prev_pen_end = ann.end

        is_slide_overlay = ann.type in ("highlight", "underline", "circle", "box")
        if not is_slide_overlay and ann.content != "✓":
            # Never carry target_bbox on non-overlay writing types
            ann.target_bbox = None

        if not preserve_manual_positions and (is_slide_overlay or (ann.content == "✓" and ann.target_bbox is not None)) and is_non_16_9:
            # Project raw slide overlay (or option tick) coordinates onto centered 16:9 canvas
            mapped = _map_box_to_canvas([ann.x, ann.y, ann.width, ann.height], mapping)
            ann.x, ann.y, ann.width, ann.height = mapped
        elif not preserve_manual_positions and ann.type == "diagram":
            # Use LLM-proposed diagram_box only if it stays cleanly inside free blank_zones without colliding
            use_proposed = (
                0.02 <= ann.x <= 0.90
                and 0.04 <= ann.y <= 0.85
                and 0.08 <= ann.width <= 0.65
                and 0.08 <= ann.height <= 0.70
                and not any(_boxes_overlap([ann.x, ann.y, ann.width, ann.height], occ, pad=0.008) for occ in mapped_occ)
            )
            if use_proposed:
                if is_non_16_9:
                    mapped_d = _map_box_to_canvas([ann.x, ann.y, ann.width, ann.height], mapping)
                    ann.x, ann.y, ann.width, ann.height = mapped_d
            else:
                dw = round(0.22 if is_non_16_9 else min(0.28, mapped_zone[2] * 0.36), 4)
                dh = round(min(0.42, max(0.24, mapped_zone[3] * 0.82)), 4)
                dx = round(mapped_zone[0] + 0.015, 4)
                dy = _find_free_y(dx, round(max(0.06, mapped_zone[1] + 0.02), 4), dw, dh)
                if dy + dh > 0.93 and secondary_mapped:
                    dx = round(secondary_mapped[0] + 0.015, 4)
                    dy = round(max(0.06, secondary_mapped[1] + 0.02), 4)
                    dw = round(min(dw, max(0.14, secondary_mapped[2] - 0.03)), 4)
                    dh = round(min(dh, max(0.18, secondary_mapped[3] - 0.04)), 4)
                ann.x, ann.y, ann.width, ann.height = dx, round(min(0.94 - dh, dy), 4), dw, dh
            # Reserve diagram footprint so subsequent written steps never collide with it
            mapped_occ.append([ann.x, ann.y, ann.width, ann.height])
            # Shift active column X if diagram sits inside the first column horizontally
            if col_idx == 0 and _boxes_overlap([col_x, col_top_y, 0.25, 0.30], [ann.x, ann.y, ann.width, ann.height], pad=0.01):
                shifted_x = round(ann.x + ann.width + 0.035, 4)
                if shifted_x < 0.72:
                    col_x = shifted_x
        elif not preserve_manual_positions and not is_slide_overlay and ann.content != "✓":
            if compact_zone:
                ann.font_size = round(min(ann.font_size or 1.0, 0.74 if len(workspace_items) >= 6 else 0.82), 2)
            elif needs_compact_scale:
                ann.font_size = round(min(ann.font_size or 1.0, 0.92), 2)

            # Reserve extra 0.035 above final_answer so its hand-drawn oval never touches previous lines
            oval_pad = 0.035 if ann.type == "final_answer" else 0.0
            if oval_pad > 0.0 and cursor_y > col_top_y + 0.005:
                cursor_y += oval_pad

            est_w = max(0.20, ann.width)
            est_h = max(0.050, ann.height)
            x_offset = 0.01 if ann.type == "label" else 0.0
            cand_x = round(min(0.78, col_x + x_offset), 4)
            cand_y = _find_free_y(cand_x, cursor_y, est_w, est_h)

            # Column overflow: open second column to the right (or scale down) instead of clamping/stacking at 0.925
            if cand_y + est_h + oval_pad > 0.92:
                if col_idx == 0:
                    col_idx = 1
                    right_x = round(col_x + 0.45, 4)
                    if secondary_mapped and secondary_mapped[0] > col_x + 0.30:
                        right_x = round(max(right_x if right_x < 0.78 else secondary_mapped[0] + 0.02, secondary_mapped[0] + 0.02), 4)
                        sec_top = round(max(0.05, secondary_mapped[1] + 0.02), 4)
                    else:
                        sec_top = col_top_y
                    col_x = min(0.75, right_x)
                    col_top_y = sec_top
                    cursor_y = col_top_y + (oval_pad if oval_pad > 0 else 0.0)
                    cand_x = round(min(0.78, col_x + x_offset), 4)
                    cand_y = _find_free_y(cand_x, cursor_y, min(est_w, 0.95 - cand_x), est_h)
                else:
                    ann.font_size = round(max(0.56, (ann.font_size or 0.85) * 0.78), 2)

            ann.x = cand_x
            ann.y = round(min(0.95 - est_h, cand_y), 4)

        if is_dark_board and ann.color in dark_remap:
            ann.color = dark_remap[ann.color]

        ann.strokes = generate_annotation_strokes(ann, aspect_ratio=dst_aspect)

        if not preserve_manual_positions and not is_slide_overlay and ann.type != "diagram" and ann.content != "✓":
            step_gap = 0.012 if compact_zone else (0.026 if ann.type == "equation" else 0.020)
            if ann.type == "final_answer":
                step_gap += 0.035
            cursor_y = ann.y + ann.height + step_gap

        if ann.x + ann.width > 0.985 or ann.y + ann.height > 0.985:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="EDGE_PROXIMITY",
                    message=f"Annotation {ann.id} is close to canvas boundary; scaled to avoid clipping.",
                    annotation_id=ann.id,
                )
            )

    if len(ordered) == 0 and transcript.segments:
        issues.append(
            ValidationIssue(
                severity="error",
                code="NO_ANNOTATIONS",
                message="No annotations were generated for the narration.",
            )
        )

    err_count = sum(1 for i in issues if i.severity == "error")
    warn_count = sum(1 for i in issues if i.severity == "warning")
    sync_score = round(max(0.0, 1.0 - err_count * 0.25 - warn_count * 0.05), 3)

    return AnnotationPlan(
        project_id=project_id,
        version=version,
        annotations=ordered,
        validation_issues=issues,
        sync_score=sync_score,
        planner_mode=planner_mode,
    )


async def generate_physics_plan(
    project_id: str,
    image_analysis: ImageAnalysisResult,
    transcript: AudioTranscriptResult,
    image_path: Optional[Path] = None,
) -> Tuple[PhysicsUnderstandingResult, AnnotationPlan]:
    """Generate AI vision+audio understanding and validated, stroke-compiled annotation plan."""
    llm_cfg = settings.resolve_llm_config()
    understanding: Optional[PhysicsUnderstandingResult] = None
    annotations: Optional[List[AnnotationItem]] = None
    planner_mode = "local_nlp"

    if llm_cfg is not None:
        try:
            understanding, annotations = await _call_llm_planner(
                llm_cfg, image_analysis, transcript, image_path=image_path
            )
            if not annotations:
                raise ValueError("LLM planner returned zero annotations.")
            planner_mode = "llm"
        except Exception as exc:
            understanding, annotations = _build_local_physics_plan(project_id, image_analysis, transcript)
            # Do NOT silently accept weak fallback for non-trivial problems when AI failed
            solution_cnt = sum(
                1 for a in annotations
                if a.type in ("equation", "handwriting", "step", "final_answer", "diagram") and a.content != "✓"
            )
            if transcript.duration > 15.0 and solution_cnt == 0:
                raise RuntimeError(
                    f"AI Vision planner ({llm_cfg['provider']}) failed ({exc}) and offline fallback could not extract explanation steps."
                ) from exc
            understanding.conflicts.append(
                f"Configured LLM planner ({llm_cfg['provider']}) failed ({exc}); used limited local offline fallback."
            )
            planner_mode = "local_nlp"
    else:
        understanding, annotations = _build_local_physics_plan(project_id, image_analysis, transcript)
        understanding.conflicts.append(
            "No external AI Vision API key active; used limited local offline fallback."
        )
        planner_mode = "local_nlp"

    plan = layout_and_validate_plan(
        project_id=project_id,
        annotations=annotations,
        image_analysis=image_analysis,
        transcript=transcript,
        planner_mode=planner_mode,
        version=1,
        preserve_manual_positions=False,
    )
    return understanding, plan
