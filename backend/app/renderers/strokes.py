import math
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from HersheyFonts import HersheyFonts

from app.models.schemas import AnnotationItem, StrokePath

_FONT_CACHE: Dict[str, HersheyFonts] = {}


def _get_hershey_font(style: str = "scripts") -> HersheyFonts:
    font_map = {
        "scripts": "scripts",
        "script": "scripts",
        "cursive": "scripts",
        "futural": "scripts",  # upgrade legacy default to human script strokes
        "math": "scripts",
        "print": "futural",
    }
    name = font_map.get(style, "scripts")
    if name not in _FONT_CACHE:
        hf = HersheyFonts()
        hf.load_default_font(name)
        hf.normalize_rendering(1.0)
        _FONT_CACHE[name] = hf
    return _FONT_CACHE[name]


def _smooth_polyline(pts: List[Tuple[float, float]], subdivisions: int = 2) -> List[Tuple[float, float]]:
    """Apply Chaikin corner-cutting smoothing while keeping endpoints intact."""
    if len(pts) < 3:
        return pts
    curr = list(pts)
    for _ in range(subdivisions):
        nxt: List[Tuple[float, float]] = [curr[0]]
        for i in range(len(curr) - 1):
            p0 = curr[i]
            p1 = curr[i + 1]
            if i == 0:
                nxt.append((0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]))
            elif i == len(curr) - 2:
                nxt.append((0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]))
            else:
                nxt.append((0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]))
                nxt.append((0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]))
        nxt.append(curr[-1])
        curr = nxt
    return curr


def _polyline_length(pts: List[Tuple[float, float]]) -> float:
    if len(pts) < 2:
        return 0.0
    total = 0.0
    for i in range(len(pts) - 1):
        dx = pts[i + 1][0] - pts[i][0]
        dy = pts[i + 1][1] - pts[i][1]
        total += math.hypot(dx, dy)
    return total


def _humanize_segment(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    seed: int,
    n_pts: int = 8,
    bow_amp: float = 0.0022,
    wobble_amp: float = 0.0008,
) -> List[Tuple[float, float]]:
    """Turn a straight CAD line into an organic slightly curved hand-drawn marker stroke."""
    rng = np.random.default_rng(abs(seed) % 100000)
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    seg_len = math.hypot(dx, dy)
    if seg_len < 1e-6:
        return [p0, p1]
    nx = -dy / seg_len
    ny = dx / seg_len
    bow_dir = 1.0 if rng.random() >= 0.4 else -1.0
    bow = bow_dir * float(rng.uniform(0.45, 1.15)) * bow_amp
    out: List[Tuple[float, float]] = []
    for k in range(n_pts):
        u = k / (n_pts - 1)
        px = p0[0] + u * dx
        py = p0[1] + u * dy
        arc = math.sin(u * math.pi) * bow
        wob = float(rng.normal(0.0, wobble_amp)) if 0 < k < n_pts - 1 else 0.0
        out.append((px + nx * (arc + wob), py + ny * (arc + wob)))
    return _smooth_polyline(out, 1)


def _apply_hand_feel(
    pts: List[Tuple[float, float]],
    seed: int,
    cx: float,
    cy: float,
    angle_rad: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    slant: float = -0.10,
    jitter_amp: float = 0.00045,
) -> List[Tuple[float, float]]:
    """Apply natural per-character rotation, stretch, italic slant, and hand micro-variation."""
    rng = np.random.default_rng(abs(seed) % 100000)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    out: List[Tuple[float, float]] = []
    for idx, (x, y) in enumerate(pts):
        lx = (x - cx) * sx
        ly = (y - cy) * sy
        # Italic slant relative to glyph baseline center
        lx = lx + slant * ly * 0.40
        rx = lx * cos_a - ly * sin_a
        ry = lx * sin_a + ly * cos_a
        jx = float(rng.normal(0.0, jitter_amp)) if 0 < idx < len(pts) - 1 else 0.0
        jy = float(rng.normal(0.0, jitter_amp)) if 0 < idx < len(pts) - 1 else 0.0
        out.append((cx + rx + jx, cy + ry + jy))
    return out


_UNICODE_SUPERSCRIPTS = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9"}
_UNICODE_SUBSCRIPTS = {"₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9"}


def _replace_sqrt_calls(s: str) -> str:
    """Replace √(...) with \\sqrt{...} supporting arbitrarily nested parentheses."""
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "√" and i + 1 < n and s[i + 1] == "(":
            depth = 0
            j = i + 1
            while j < n:
                if s[j] == "(":
                    depth += 1
                elif s[j] == ")":
                    depth -= 1
                    if depth == 0:
                        inner = _replace_sqrt_calls(s[i + 2 : j])
                        out.append(f"\\sqrt{{{inner}}}")
                        i = j + 1
                        break
                j += 1
            else:
                out.append(s[i])
                i += 1
        elif s[i] == "√":
            m = re.match(r"\s*([A-Za-z0-9]+)", s[i + 1 :])
            if m:
                out.append(f"\\sqrt{{{m.group(1)}}}")
                i += 1 + len(m.group(0))
            else:
                out.append("√")
                i += 1
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _normalize_math_text(text: str) -> str:
    """Convert common unicode math/LaTeX markers and spoken tokens into internal math markup."""
    s = text.strip()
    s = s.replace("⇒", "=>").replace("→", "->").replace("−", "-").replace("×", "*").replace("·", "*")
    s = re.sub(r"\\Rightarrow\b|==>", "=>", s)
    s = re.sub(r"\\to\b|-->", "->", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\leq", "≤").replace("\\geq", "≥").replace("\\neq", "≠")
    s = s.replace("\\int", "∫").replace("\\theta", "θ").replace("\\Delta", "Δ").replace("\\delta", "Δ").replace("\\pi", "π")
    s = s.replace("\\left(", "(").replace("\\right)", ")").replace("\\left[", "[").replace("\\right]", "]")
    # Convert standalone spoken math words safely using strict boundaries
    s = re.sub(r"\bintegral\b", "∫", s, flags=re.IGNORECASE)
    s = re.sub(r"\bint(?=\s|\(|[0-9A-Za-z])", lambda m: "∫" if s[m.end():m.end()+1] in (" ", "(") else m.group(0), s, flags=re.IGNORECASE)
    s = re.sub(r"(?<!\\)\bsqrt(?=\s|\(|[A-Za-z0-9])", "√", s, flags=re.IGNORECASE)
    s = re.sub(r"\btheta\b", "θ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bdelta\b", "Δ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bpi\b", "π", s, flags=re.IGNORECASE)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*deg(?:rees?)?\b", r"\1°", s, flags=re.IGNORECASE)
    s = re.sub(r"\^([+-][A-Za-z0-9]+)", r"^{\1}", s)
    for k, v in _UNICODE_SUPERSCRIPTS.items():
        s = s.replace(k, f"^{v}")
    for k, v in _UNICODE_SUBSCRIPTS.items():
        s = s.replace(k, f"_{v}")
    s = _replace_sqrt_calls(s)
    return s


def _extract_braced(s: str, pos: int) -> Tuple[str, int]:
    """Extract content inside {...} starting at pos where s[pos] == '{'."""
    if pos >= len(s) or s[pos] != "{":
        return "", pos
    depth = 0
    start = pos + 1
    i = pos
    while i < len(s):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return s[start:], len(s)


def _layout_plain_token(
    text: str,
    x: float,
    y_baseline: float,
    char_h: float,
    font_style: str,
    seed_offset: int,
    line_origin_x: float = 0.0,
    line_slope: float = 0.0,
) -> Tuple[List[List[Tuple[float, float]]], float]:
    """Render a plain character run with human marker variation, rotation, and organic symbols."""
    if not text:
        return [], 0.0

    rng = np.random.default_rng(abs(seed_offset) % 100000)

    def local_y(cx: float) -> float:
        rel_x = cx - line_origin_x
        return y_baseline + rel_x * line_slope + math.sin(rel_x * 5.2 + seed_offset * 0.07) * (char_h * 0.032)

    # Custom hand-drawn multi-char arrows or symbols
    if text == "=>":
        w = char_h * 0.98
        y_mid = local_y(x) - char_h * 0.34
        gap = char_h * 0.14
        s1 = _humanize_segment((x + 0.05 * w, y_mid - gap), (x + 0.78 * w, y_mid - gap - char_h * 0.02), seed_offset + 1, 7, char_h * 0.03, char_h * 0.01)
        s2 = _humanize_segment((x + 0.05 * w, y_mid + gap), (x + 0.78 * w, y_mid + gap - char_h * 0.01), seed_offset + 2, 7, char_h * 0.03, char_h * 0.01)
        s3 = _smooth_polyline([(x + 0.60 * w, y_mid - gap * 2.2), (x + 0.94 * w, y_mid), (x + 0.60 * w, y_mid + gap * 2.2)], 1)
        return [s1, s2, s3], w + char_h * 0.20
    if text == "->":
        w = char_h * 0.92
        y_mid = local_y(x) - char_h * 0.34
        s1 = _humanize_segment((x + 0.04 * w, y_mid), (x + 0.88 * w, y_mid - char_h * 0.02), seed_offset + 3, 7, char_h * 0.03, char_h * 0.01)
        s2 = _smooth_polyline([(x + 0.66 * w, y_mid - char_h * 0.19), (x + 0.92 * w, y_mid), (x + 0.65 * w, y_mid + char_h * 0.19)], 1)
        return [s1, s2], w + char_h * 0.18
    if text == "✓":
        w = char_h * 0.80
        yb = local_y(x)
        s1 = [
            (x + 0.06 * w, yb - char_h * 0.34),
            (x + 0.35 * w, yb - char_h * 0.04),
            (x + 0.98 * w, yb - char_h * 0.78),
        ]
        return [_smooth_polyline(s1, 2)], w + char_h * 0.15
    if text in ("°", "⁰"):
        r = char_h * 0.14
        cx_d = x + r + char_h * 0.05
        cy_d = local_y(x) - char_h * 0.68
        pts = [(cx_d + r * math.cos(2 * math.pi * k / 12), cy_d + r * math.sin(2 * math.pi * k / 12)) for k in range(13)]
        return [_smooth_polyline(pts, 1)], r * 2.4 + char_h * 0.08
    if text == "Δ":
        w = char_h * 0.78
        yb = local_y(x)
        top = (x + w * 0.50, yb - char_h * 0.74)
        bl = (x + w * 0.06, yb - char_h * 0.02)
        br = (x + w * 0.94, yb - char_h * 0.02)
        return [_humanize_segment(bl, top, seed_offset + 1), _humanize_segment(top, br, seed_offset + 2), _humanize_segment(br, bl, seed_offset + 3)], w + char_h * 0.16
    if text == "∠":
        w = char_h * 0.74
        yb = local_y(x)
        top = (x + w * 0.82, yb - char_h * 0.68)
        apex = (x + w * 0.06, yb - char_h * 0.04)
        right = (x + w * 0.92, yb - char_h * 0.04)
        return [_humanize_segment(top, apex, seed_offset + 4), _humanize_segment(apex, right, seed_offset + 5)], w + char_h * 0.14
    if text == "∫":
        w = char_h * 0.56
        yb = local_y(x)
        pts = [
            (x + w * 0.88, yb - char_h * 0.96),
            (x + w * 0.66, yb - char_h * 1.02),
            (x + w * 0.52, yb - char_h * 0.72),
            (x + w * 0.44, yb - char_h * 0.06),
            (x + w * 0.30, yb + char_h * 0.22),
            (x + w * 0.08, yb + char_h * 0.16),
        ]
        return [_smooth_polyline(pts, 2)], w + char_h * 0.14
    if text == "θ":
        w = char_h * 0.56
        yb = local_y(x)
        cx_t, cy_t = x + w * 0.5, yb - char_h * 0.40
        rx, ry = w * 0.42, char_h * 0.42
        oval = [(cx_t + rx * math.cos(2 * math.pi * k / 14), cy_t + ry * math.sin(2 * math.pi * k / 14)) for k in range(15)]
        bar = _humanize_segment((cx_t - rx * 0.95, cy_t), (cx_t + rx * 0.95, cy_t - char_h * 0.02), seed_offset + 9, 6, char_h * 0.02, char_h * 0.008)
        return [_smooth_polyline(oval, 1), bar], w + char_h * 0.14
    if text == "π":
        w = char_h * 0.70
        yb = local_y(x)
        top_y = yb - char_h * 0.54
        top = _humanize_segment((x + w * 0.04, top_y), (x + w * 0.96, top_y - char_h * 0.02), seed_offset + 11, 7, char_h * 0.02, char_h * 0.008)
        l1 = _humanize_segment((x + w * 0.30, top_y), (x + w * 0.22, yb), seed_offset + 12, 6)
        l2 = _humanize_segment((x + w * 0.68, top_y), (x + w * 0.74, yb), seed_offset + 13, 6)
        return [top, l1, l2], w + char_h * 0.14
    if text in ("≤", "≥", "≠", "÷", "±", "Ω"):
        w = char_h * 0.68
        yb = local_y(x)
        ym = yb - char_h * 0.34
        if text == "≤":
            v = _smooth_polyline([(x + w * 0.85, ym - char_h * 0.28), (x + w * 0.12, ym - char_h * 0.06), (x + w * 0.85, ym + char_h * 0.16)], 1)
            b = _humanize_segment((x + w * 0.12, ym + char_h * 0.30), (x + w * 0.88, ym + char_h * 0.30), seed_offset + 21, 6)
            return [v, b], w + char_h * 0.14
        if text == "≥":
            v = _smooth_polyline([(x + w * 0.12, ym - char_h * 0.28), (x + w * 0.85, ym - char_h * 0.06), (x + w * 0.12, ym + char_h * 0.16)], 1)
            b = _humanize_segment((x + w * 0.12, ym + char_h * 0.30), (x + w * 0.88, ym + char_h * 0.30), seed_offset + 22, 6)
            return [v, b], w + char_h * 0.14
        if text == "≠":
            s1 = _humanize_segment((x + w * 0.10, ym - char_h * 0.12), (x + w * 0.90, ym - char_h * 0.12), seed_offset + 23, 6)
            s2 = _humanize_segment((x + w * 0.10, ym + char_h * 0.12), (x + w * 0.90, ym + char_h * 0.12), seed_offset + 24, 6)
            sl = _humanize_segment((x + w * 0.72, ym - char_h * 0.34), (x + w * 0.28, ym + char_h * 0.34), seed_offset + 25, 6)
            return [s1, s2, sl], w + char_h * 0.14
        if text == "÷":
            bar = _humanize_segment((x + w * 0.10, ym), (x + w * 0.90, ym), seed_offset + 26, 6)
            d1 = [(x + w * 0.48, ym - char_h * 0.22), (x + w * 0.52, ym - char_h * 0.20)]
            d2 = [(x + w * 0.48, ym + char_h * 0.22), (x + w * 0.52, ym + char_h * 0.24)]
            return [bar, d1, d2], w + char_h * 0.14
        if text == "±":
            sv = _humanize_segment((x + w * 0.50, ym - char_h * 0.34), (x + w * 0.50, ym + char_h * 0.04), seed_offset + 27, 6)
            sh = _humanize_segment((x + w * 0.15, ym - char_h * 0.15), (x + w * 0.85, ym - char_h * 0.15), seed_offset + 28, 6)
            sb = _humanize_segment((x + w * 0.15, ym + char_h * 0.22), (x + w * 0.85, ym + char_h * 0.22), seed_offset + 29, 6)
            return [sv, sh, sb], w + char_h * 0.14
        arc = [(x + w * 0.5 + w * 0.38 * math.cos(math.pi * (1.18 - 1.36 * k / 12)), ym - char_h * 0.06 - char_h * 0.36 * math.sin(math.pi * (1.18 - 1.36 * k / 12))) for k in range(13)]
        l1 = _humanize_segment((x + w * 0.12, yb), (x + w * 0.32, yb), seed_offset + 30, 4)
        l2 = _humanize_segment((x + w * 0.68, yb), (x + w * 0.88, yb), seed_offset + 31, 4)
        return [_smooth_polyline(arc, 1), l1, l2], w + char_h * 0.14

    hf = _get_hershey_font(font_style)
    strokes_out: List[List[Tuple[float, float]]] = []
    cursor_x = x
    base_scale = char_h / 0.74

    for idx, ch in enumerate(text):
        if ch == " ":
            cursor_x += char_h * float(rng.uniform(0.32, 0.42))
            continue

        yb = local_y(cursor_x) + float(rng.normal(0.0, char_h * 0.024))

        # Organic hand-drawn math operators (prevent robotic horizontal rulers!)
        if ch == "=":
            w = char_h * float(rng.uniform(0.56, 0.66))
            y_mid = yb - char_h * 0.32
            dy_gap = char_h * float(rng.uniform(0.11, 0.14))
            tilt = float(rng.uniform(-0.04, 0.04)) * char_h
            s_top = _humanize_segment((cursor_x + char_h * 0.04, y_mid - dy_gap), (cursor_x + w, y_mid - dy_gap + tilt), seed_offset + idx * 13 + 1, 7, char_h * 0.025, char_h * 0.01)
            s_bot = _humanize_segment((cursor_x + char_h * 0.02, y_mid + dy_gap), (cursor_x + w * 0.96, y_mid + dy_gap + tilt * 0.8), seed_offset + idx * 13 + 2, 7, char_h * 0.025, char_h * 0.01)
            strokes_out.extend([s_top, s_bot])
            cursor_x += w + char_h * 0.16
            continue
        if ch == "-":
            w = char_h * float(rng.uniform(0.46, 0.56))
            y_mid = yb - char_h * 0.32
            tilt = float(rng.uniform(-0.04, 0.04)) * char_h
            s_min = _humanize_segment((cursor_x + char_h * 0.04, y_mid), (cursor_x + w, y_mid + tilt), seed_offset + idx * 17, 7, char_h * 0.025, char_h * 0.01)
            strokes_out.append(s_min)
            cursor_x += w + char_h * 0.14
            continue
        if ch == "+":
            w = char_h * float(rng.uniform(0.52, 0.62))
            y_mid = yb - char_h * 0.32
            tilt = float(rng.uniform(-0.03, 0.03)) * char_h
            sh = _humanize_segment((cursor_x + char_h * 0.02, y_mid), (cursor_x + w, y_mid + tilt), seed_offset + idx * 19 + 1, 7, char_h * 0.022, char_h * 0.008)
            sv = _humanize_segment((cursor_x + w * 0.52, y_mid - w * 0.44), (cursor_x + w * 0.46, y_mid + w * 0.44), seed_offset + idx * 19 + 2, 7, char_h * 0.022, char_h * 0.008)
            strokes_out.extend([sv, sh])
            cursor_x += w + char_h * 0.14
            continue

        raw_strokes = list(hf.strokes_for_text(ch))
        if not raw_strokes:
            cursor_x += char_h * 0.36
            continue

        xs = [pt[0] for st in raw_strokes for pt in st]
        min_x, max_x = min(xs), max(xs)
        glyph_w = max(0.14, max_x - min_x)
        sx = base_scale * float(rng.uniform(0.92, 1.09))
        sy = base_scale * float(rng.uniform(0.94, 1.08))
        angle = float(rng.uniform(-0.055, 0.062))  # ~ +/-3.4 degrees natural variation per character

        placed_strokes: List[List[Tuple[float, float]]] = []
        for st in raw_strokes:
            pts = [
                (
                    cursor_x + (px - min_x) * base_scale,
                    yb - (py - 0.25) * base_scale,
                )
                for px, py in st
            ]
            placed_strokes.append(pts)

        # Compute centroid of glyph for rotation/stretch
        all_p = [p for st in placed_strokes for p in st]
        gx = sum(p[0] for p in all_p) / len(all_p)
        gy = sum(p[1] for p in all_p) / len(all_p)

        for st_idx, pts in enumerate(placed_strokes):
            pts = _smooth_polyline(pts, subdivisions=1)
            pts = _apply_hand_feel(
                pts,
                seed=seed_offset + idx * 31 + st_idx,
                cx=gx,
                cy=gy,
                angle_rad=angle,
                sx=sx / base_scale,
                sy=sy / base_scale,
                slant=-0.09,
                jitter_amp=char_h * 0.008,
            )
            strokes_out.append(pts)

        cursor_x += glyph_w * sx + char_h * float(rng.uniform(0.125, 0.175))

    return strokes_out, (cursor_x - x)


def _layout_math_expr_tracked(
    expr: str,
    x: float,
    y_baseline: float,
    char_h: float,
    font_style: str,
    seed: int = 100,
    src_offset: int = 0,
    line_origin_x: Optional[float] = None,
    line_slope: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], float, float]:
    """
    Layout a mathematical or text line into tracked stroke records:
    each record has {"pts": [...], "src_start": int, "src_end": int, "role": "glyph"|"rad_hook"|"rad_bar"}.
    """
    if line_origin_x is None:
        line_origin_x = x
    if line_slope is None:
        rng_l = np.random.default_rng(abs(seed) % 100000)
        line_slope = float(rng_l.uniform(-0.006, 0.005))

    records: List[Dict[str, Any]] = []
    cursor_x = x
    i = 0
    max_h = char_h * 1.25
    n = len(expr)

    while i < n:
        # Check \sqrt{...}
        if expr.startswith("\\sqrt{", i):
            inner, next_i = _extract_braced(expr, i + 5)
            inner_x = cursor_x + char_h * 0.76
            inner_recs, inner_w, _ = _layout_math_expr_tracked(
                inner,
                inner_x,
                y_baseline,
                char_h * 0.94,
                font_style,
                seed + i * 17,
                src_offset=src_offset + i + 6,
                line_origin_x=line_origin_x,
                line_slope=line_slope,
            )
            if inner_recs:
                min_inner_y = min(pt[1] for r in inner_recs for pt in r["pts"])
                max_inner_y = max(pt[1] for r in inner_recs for pt in r["pts"])
            else:
                min_inner_y = y_baseline - char_h * 0.95
                max_inner_y = y_baseline

            top_y = min_inner_y - char_h * 0.22
            bot_y = max(y_baseline + char_h * 0.08, max_inner_y)
            apex = (cursor_x + char_h * 0.52, top_y)
            rad_hook = _smooth_polyline([
                (cursor_x + char_h * 0.04, y_baseline - char_h * 0.34),
                (cursor_x + char_h * 0.16, y_baseline - char_h * 0.40),
                (cursor_x + char_h * 0.33, bot_y),
                apex,
            ], 2)
            end_x = inner_x + inner_w + char_h * 0.16
            end_y = top_y + (end_x - apex[0]) * line_slope * 0.7
            rad_bar = _humanize_segment(apex, (end_x, end_y), seed + i * 41, n_pts=10, bow_amp=char_h * 0.035, wobble_amp=char_h * 0.012)

            records.append({"pts": rad_hook, "src_start": src_offset + i, "src_end": src_offset + i + 6, "role": "rad_hook", "w_scale": 1.0})
            records.extend(inner_recs)
            records.append({"pts": rad_bar, "src_start": src_offset + i, "src_end": src_offset + next_i, "role": "rad_bar", "w_scale": 0.95})

            cursor_x = inner_x + inner_w + char_h * 0.26
            max_h = max(max_h, (bot_y - top_y) + char_h * 0.18)
            i = next_i
            continue

        # Check \frac{a}{b}
        if expr.startswith("\\frac{", i):
            num, pos1 = _extract_braced(expr, i + 5)
            den, pos2 = _extract_braced(expr, pos1)
            sub_h = char_h * 0.78
            num_recs, num_w, _ = _layout_math_expr_tracked(num, 0.0, 0.0, sub_h, font_style, seed + i * 19, src_offset=src_offset + i + 6, line_origin_x=0.0, line_slope=0.0)
            den_recs, den_w, _ = _layout_math_expr_tracked(den, 0.0, 0.0, sub_h, font_style, seed + i * 29, src_offset=src_offset + pos1 + 1, line_origin_x=0.0, line_slope=0.0)
            frac_w = max(num_w, den_w) + char_h * 0.25
            bar_y = y_baseline - char_h * 0.34 + (cursor_x - line_origin_x) * line_slope

            num_dx = cursor_x + (frac_w - num_w) / 2.0
            num_dy = bar_y - char_h * 0.28
            for r in num_recs:
                records.append({**r, "pts": [(px + num_dx, py + num_dy) for px, py in r["pts"]], "w_scale": 0.88})

            bar_pts = _humanize_segment((cursor_x, bar_y), (cursor_x + frac_w, bar_y), seed + i * 53, 9, char_h * 0.03, char_h * 0.01)
            records.append({"pts": bar_pts, "src_start": src_offset + i, "src_end": src_offset + pos2, "role": "glyph", "w_scale": 1.0})

            den_dx = cursor_x + (frac_w - den_w) / 2.0
            den_dy = bar_y + char_h * 0.85
            for r in den_recs:
                records.append({**r, "pts": [(px + den_dx, py + den_dy) for px, py in r["pts"]], "w_scale": 0.88})

            cursor_x += frac_w + char_h * 0.16
            max_h = max(max_h, char_h * 2.1)
            i = pos2
            continue

        # Check superscript ^x or ^{...}
        if expr[i] == "^" and i + 1 < n:
            if expr[i + 1] == "{":
                sup, next_i = _extract_braced(expr, i + 1)
                inner_off = src_offset + i + 2
            else:
                sup, next_i = expr[i + 1], i + 2
                inner_off = src_offset + i + 1
            sup_recs, sup_w, _ = _layout_math_expr_tracked(
                sup,
                cursor_x,
                y_baseline - char_h * 0.48,
                char_h * 0.64,
                font_style,
                seed + i * 23,
                src_offset=inner_off,
                line_origin_x=line_origin_x,
                line_slope=line_slope,
            )
            for r in sup_recs:
                r["w_scale"] = 0.78
            records.extend(sup_recs)
            cursor_x += sup_w + char_h * 0.06
            i = next_i
            continue

        # Check subscript _x or _{...}
        if expr[i] == "_" and i + 1 < n:
            if expr[i + 1] == "{":
                sub, next_i = _extract_braced(expr, i + 1)
                inner_off = src_offset + i + 2
            else:
                sub, next_i = expr[i + 1], i + 2
                inner_off = src_offset + i + 1
            sub_recs, sub_w, _ = _layout_math_expr_tracked(
                sub,
                cursor_x,
                y_baseline + char_h * 0.24,
                char_h * 0.62,
                font_style,
                seed + i * 37,
                src_offset=inner_off,
                line_origin_x=line_origin_x,
                line_slope=line_slope,
            )
            for r in sub_recs:
                r["w_scale"] = 0.78
            records.extend(sub_recs)
            cursor_x += sub_w + char_h * 0.06
            i = next_i
            continue

        # Check => or -> or ✓
        if expr.startswith("=>", i):
            tok_st, tok_w = _layout_plain_token("=>", cursor_x, y_baseline, char_h, font_style, seed + i, line_origin_x, line_slope)
            for st in tok_st:
                records.append({"pts": st, "src_start": src_offset + i, "src_end": src_offset + i + 2, "role": "glyph"})
            cursor_x += tok_w
            i += 2
            continue
        if expr.startswith("->", i):
            tok_st, tok_w = _layout_plain_token("->", cursor_x, y_baseline, char_h, font_style, seed + i, line_origin_x, line_slope)
            for st in tok_st:
                records.append({"pts": st, "src_start": src_offset + i, "src_end": src_offset + i + 2, "role": "glyph"})
            cursor_x += tok_w
            i += 2
            continue
        if expr[i] == "✓":
            tok_st, tok_w = _layout_plain_token("✓", cursor_x, y_baseline, char_h, font_style, seed + i, line_origin_x, line_slope)
            for st in tok_st:
                records.append({"pts": st, "src_start": src_offset + i, "src_end": src_offset + i + 1, "role": "glyph"})
            cursor_x += tok_w
            i += 1
            continue
        if expr[i] in ("°", "⁰", "Δ", "∠", "∫", "θ", "π", "≤", "≥", "≠", "÷", "±", "Ω"):
            tok_st, tok_w = _layout_plain_token(expr[i], cursor_x, y_baseline, char_h, font_style, seed + i, line_origin_x, line_slope)
            for st in tok_st:
                records.append({"pts": st, "src_start": src_offset + i, "src_end": src_offset + i + 1, "role": "glyph"})
            cursor_x += tok_w
            i += 1
            continue

        # Plain single-character emission (so each character keeps exact src index for chunk sync)
        tok_st, tok_w = _layout_plain_token(expr[i], cursor_x, y_baseline, char_h, font_style, seed + i * 11, line_origin_x, line_slope)
        for st in tok_st:
            records.append({"pts": st, "src_start": src_offset + i, "src_end": src_offset + i + 1, "role": "glyph"})
        cursor_x += tok_w
        i += 1

    return records, (cursor_x - x), max_h


def _layout_math_expr(
    expr: str,
    x: float,
    y_baseline: float,
    char_h: float,
    font_style: str,
    seed: int = 100,
) -> Tuple[List[List[Tuple[float, float]]], float, float]:
    recs, w, h = _layout_math_expr_tracked(expr, x, y_baseline, char_h, font_style, seed=seed)
    return [r["pts"] for r in recs if len(r["pts"]) >= 2], w, h


def _allocate_stroke_timings(
    raw_polylines: List[List[Tuple[float, float]]],
    t_start: float,
    t_end: float,
    color: str,
    stroke_width: float,
    kind: str,
    aspect_ratio: float,
    with_pauses: bool = False,
    width_scales: Optional[List[float]] = None,
) -> List[StrokePath]:
    """Convert isotropic strokes into normalized [0..1]x[0..1] StrokePath objects with proportional timing."""
    indexed = [(p, width_scales[idx] if (width_scales and idx < len(width_scales)) else 1.0) for idx, p in enumerate(raw_polylines) if len(p) >= 2]
    if not indexed:
        return []

    valid = [p for p, _ in indexed]
    scales = [sc for _, sc in indexed]
    lengths = [max(0.006, _polyline_length(p)) for p in valid]
    gaps: List[float] = []
    if with_pauses and len(valid) > 1:
        for i in range(len(valid) - 1):
            jump = math.hypot(valid[i + 1][0][0] - valid[i][-1][0], valid[i + 1][0][1] - valid[i][-1][1])
            gaps.append(0.055 if jump > 0.032 else 0.015)
    else:
        gaps = [0.0] * max(0, len(valid) - 1)

    duration = max(0.18, t_end - t_start)
    raw_gap_sum = sum(gaps)
    gap_scale = min(1.0, (duration * 0.20) / max(1e-6, raw_gap_sum)) if raw_gap_sum > 0 else 1.0
    scaled_gaps = [g * gap_scale for g in gaps]
    active_time = max(0.15, duration - sum(scaled_gaps))
    total_len = sum(lengths)

    out: List[StrokePath] = []
    curr_t = t_start
    for idx, (pts, slen, sc) in enumerate(zip(valid, lengths, scales)):
        frac = (slen / total_len) if total_len > 1e-6 else (1.0 / len(valid))
        seg_dur = max(0.025, active_time * frac)
        seg_end = min(t_end, curr_t + seg_dur)
        if idx == len(valid) - 1:
            seg_end = t_end

        norm_pts = [[round(px / aspect_ratio, 5), round(py, 5)] for px, py in pts]
        out.append(
            StrokePath(
                points=norm_pts,
                color=color,
                width=round(max(1.5, stroke_width * sc), 2),
                t_start=round(curr_t, 4),
                t_end=round(max(curr_t + 0.02, seg_end), 4),
                kind=kind,
            )
        )
        gap_after = scaled_gaps[idx] if idx < len(scaled_gaps) else 0.0
        curr_t = min(t_end, seg_end + gap_after)
    return out


def _compile_chunked_records(
    records: List[Dict[str, Any]],
    norm_text: str,
    speech_chunks: List[Dict[str, Any]],
    color: str,
    stroke_width: float,
    aspect_ratio: float,
    fallback_t0: float,
    fallback_t1: float,
) -> List[StrokePath]:
    """Assign each tracked stroke record directly to its matching spoken word-chunk timing window."""
    if not records:
        return []

    # Resolve character ranges for 'expr' chunks sequentially in norm_text
    resolved_chunks: List[Dict[str, Any]] = []
    search_pos = 0
    for ch in speech_chunks:
        role = ch.get("role", "expr")
        c_start = float(ch.get("start", fallback_t0))
        c_end = max(c_start + 0.18, float(ch.get("end", c_start + 0.5)))
        if role == "expr":
            part_norm = _normalize_math_text(str(ch.get("match", "")))
            idx = norm_text.find(part_norm, search_pos) if part_norm else -1
            if idx >= 0:
                span = (idx, idx + len(part_norm))
                search_pos = idx + len(part_norm)
            else:
                span = None
            resolved_chunks.append({"role": "expr", "span": span, "start": c_start, "end": c_end, "strokes": []})
        elif role in ("rad_hook", "rad_bar", "loop"):
            resolved_chunks.append({"role": role, "span": None, "start": c_start, "end": c_end, "strokes": []})

    hook_queue = [c for c in resolved_chunks if c["role"] == "rad_hook"]
    bar_queue = [c for c in resolved_chunks if c["role"] == "rad_bar"]
    expr_chunks = [c for c in resolved_chunks if c["role"] == "expr" and c["span"] is not None]
    hook_ptr = 0
    bar_ptr = 0

    for rec in records:
        if len(rec["pts"]) < 2:
            continue
        r_role = rec["role"]
        assigned = None
        if r_role == "rad_hook" and hook_ptr < len(hook_queue):
            assigned = hook_queue[hook_ptr]
            hook_ptr += 1
        elif r_role == "rad_bar" and bar_ptr < len(bar_queue):
            assigned = bar_queue[bar_ptr]
            bar_ptr += 1
        else:
            s_idx = rec["src_start"]
            for ec in expr_chunks:
                if ec["span"][0] <= s_idx < ec["span"][1]:
                    assigned = ec
                    break
            if assigned is None and expr_chunks:
                # Attach unmatched separator/punctuation to nearest preceding expr chunk
                prevs = [ec for ec in expr_chunks if ec["span"][0] <= s_idx]
                assigned = prevs[-1] if prevs else expr_chunks[0]

        if assigned is not None:
            assigned["strokes"].append(rec["pts"])
            assigned.setdefault("scales", []).append(float(rec.get("w_scale", 1.0)))

    out: List[StrokePath] = []
    for ch in resolved_chunks:
        if ch["strokes"]:
            out.extend(
                _allocate_stroke_timings(
                    ch["strokes"],
                    ch["start"],
                    ch["end"],
                    color,
                    stroke_width,
                    "pen",
                    aspect_ratio,
                    with_pauses=True,
                    width_scales=ch.get("scales"),
                )
            )

    if not out:
        return _allocate_stroke_timings(
            [r["pts"] for r in records],
            fallback_t0,
            fallback_t1,
            color,
            stroke_width,
            "pen",
            aspect_ratio,
            with_pauses=True,
            width_scales=[float(r.get("w_scale", 1.0)) for r in records],
        )
    return out


def generate_annotation_strokes(
    ann: AnnotationItem,
    aspect_ratio: float = 16.0 / 9.0,
) -> List[StrokePath]:
    """Generate progressive human-like marker stroke paths for any annotation type."""
    t0 = ann.start
    t1 = max(ann.start + 0.25, min(ann.end, ann.start + max(0.35, ann.animation_duration)))
    seed = abs(hash(ann.id)) % 100000
    rng = np.random.default_rng(seed)

    ix = ann.x * aspect_ratio
    iy = ann.y
    iw = max(0.04, ann.width * aspect_ratio)
    ih = max(0.03, ann.height)

    if ann.type == "highlight":
        y_mid = iy + ih * 0.52
        pts = [
            (ix - 0.006, y_mid + float(rng.normal(0, 0.0018))),
            (ix + iw * 0.33, y_mid + float(rng.normal(0, 0.0018))),
            (ix + iw * 0.67, y_mid + float(rng.normal(0, 0.0018))),
            (ix + iw + 0.008, y_mid + float(rng.normal(0, 0.0018))),
        ]
        return _allocate_stroke_timings(
            [_smooth_polyline(pts, 1)],
            t0,
            t1,
            ann.color or "#FACC15",
            max(14.0, ih * 560.0),
            "highlight",
            aspect_ratio,
        )

    if ann.type == "underline":
        y_line = iy + ih + 0.008
        n_pts = 14
        pts = []
        for k in range(n_pts):
            u = k / (n_pts - 1)
            px = ix + u * iw
            bow = math.sin(u * math.pi) * 0.0045 + (u - 0.5) * 0.002 + float(rng.normal(0, 0.0009))
            pts.append((px, y_line + bow))
        return _allocate_stroke_timings(
            [_smooth_polyline(pts, 1)],
            t0,
            t1,
            ann.color or "#DC2626",
            ann.stroke_width or 3.2,
            "shape",
            aspect_ratio,
        )

    if ann.type == "circle":
        cx = ix + iw * 0.5
        cy = iy + ih * 0.5
        rx = iw * 0.60
        ry = ih * 0.70
        n_pts = 32
        pts = []
        for k in range(n_pts):
            theta = -math.pi * 0.65 + (k / (n_pts - 1)) * (2.08 * math.pi)
            wobble_r = 1.0 + 0.035 * math.sin(theta * 3.0 + seed)
            pts.append((cx + rx * wobble_r * math.cos(theta), cy + ry * wobble_r * math.sin(theta)))
        return _allocate_stroke_timings(
            [_smooth_polyline(pts, 1)],
            t0,
            t1,
            ann.color or "#15803D",
            ann.stroke_width or 3.1,
            "shape",
            aspect_ratio,
        )

    if ann.type == "box":
        pad = 0.015
        x1, y1 = ix - pad, iy - pad * 0.7
        x2, y2 = ix + iw + pad, iy + ih + pad * 0.7
        s_top = _humanize_segment((x1, y1), (x2, y1), seed + 1, 8, 0.002, 0.001)
        s_right = _humanize_segment((x2, y1), (x2, y2), seed + 2, 7, 0.002, 0.001)
        s_bot = _humanize_segment((x2, y2), (x1, y2), seed + 3, 8, 0.002, 0.001)
        s_left = _humanize_segment((x1, y2), (x1, y1), seed + 4, 7, 0.002, 0.001)
        return _allocate_stroke_timings(
            [s_top, s_right, s_bot, s_left],
            t0,
            t1,
            ann.color or "#15803D",
            ann.stroke_width or 3.0,
            "shape",
            aspect_ratio,
        )

    if ann.type == "line":
        pts = _humanize_segment((ix, iy), (ix + iw, iy + ih), seed, 10, 0.003, 0.001)
        return _allocate_stroke_timings(
            [pts],
            t0,
            t1,
            ann.color or "#1D4ED8",
            ann.stroke_width or 3.0,
            "shape",
            aspect_ratio,
        )

    if ann.type == "arrow":
        x_start, y_start = ix, iy + ih * 0.5
        x_end, y_end = ix + iw, iy + ih * 0.5
        ctrl_y = (y_start + y_end) / 2 - min(0.032, iw * 0.09)
        shaft = [(x_start, y_start), ((x_start + x_end) * 0.5, ctrl_y), (x_end, y_end)]
        angle = math.atan2(y_end - ctrl_y, x_end - (x_start + x_end) * 0.5)
        head_len = min(0.035, max(0.018, iw * 0.16))
        h1 = [(x_end - head_len * math.cos(angle - 0.45), y_end - head_len * math.sin(angle - 0.45)), (x_end, y_end)]
        h2 = [(x_end - head_len * math.cos(angle + 0.45), y_end - head_len * math.sin(angle + 0.45)), (x_end, y_end)]
        return _allocate_stroke_timings(
            [_smooth_polyline(shaft, 2), h1, h2],
            t0,
            t1,
            ann.color or "#DC2626",
            ann.stroke_width or 2.9,
            "arrow",
            aspect_ratio,
        )

    if ann.type == "diagram":
        if ann.primitives:
            ordered_prims = [
                p for _, p in sorted(
                    enumerate(ann.primitives),
                    key=lambda pair: (int(pair[1].get("order", pair[0])), pair[0]) if isinstance(pair[1], dict) else (pair[0], pair[0]),
                )
                if isinstance(p, dict)
            ]

            def _px(nx: Any) -> float:
                v = max(-0.08, min(1.08, float(nx or 0.0)))
                return ix + v * iw

            def _py(ny: Any) -> float:
                v = max(-0.08, min(1.08, float(ny or 0.0)))
                return iy + v * ih

            def _pr(nr: Any) -> float:
                return max(0.008, min(0.55, float(nr or 0.1))) * min(iw, ih)

            all_strokes: List[List[Tuple[float, float]]] = []
            lbl_h = max(0.018, min(0.032, ih * 0.085)) * (ann.font_size or 1.0)

            for p_idx, prim in enumerate(ordered_prims):
                shape = str(prim.get("shape") or "").lower().strip()
                p_seed = seed + (p_idx + 1) * 19
                if shape == "line":
                    p0 = (_px(prim.get("x1", 0.1)), _py(prim.get("y1", 0.5)))
                    p1 = (_px(prim.get("x2", 0.9)), _py(prim.get("y2", 0.5)))
                    all_strokes.append(_humanize_segment(p0, p1, p_seed, 10, 0.0018, 0.0007))
                elif shape == "arrow":
                    p0 = (_px(prim.get("x1", 0.1)), _py(prim.get("y1", 0.5)))
                    p1 = (_px(prim.get("x2", 0.9)), _py(prim.get("y2", 0.5)))
                    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                    seg_len = math.hypot(dx, dy)
                    shaft = _humanize_segment(p0, p1, p_seed, 10, 0.0016, 0.0007)
                    all_strokes.append(shaft)
                    if seg_len > 1e-4:
                        ang = math.atan2(dy, dx)
                        hlen = min(0.028, max(0.014, seg_len * 0.20))
                        all_strokes.append([(p1[0] - hlen * math.cos(ang - 0.45), p1[1] - hlen * math.sin(ang - 0.45)), p1])
                        all_strokes.append([(p1[0] - hlen * math.cos(ang + 0.45), p1[1] - hlen * math.sin(ang + 0.45)), p1])
                elif shape == "rect":
                    rx0, ry0 = _px(prim.get("x", 0.1)), _py(prim.get("y", 0.1))
                    rw = max(0.015, float(prim.get("w", 0.3)) * iw)
                    rh = max(0.015, float(prim.get("h", 0.3)) * ih)
                    all_strokes.append(_humanize_segment((rx0, ry0), (rx0 + rw, ry0), p_seed + 1, 8, 0.0016, 0.0006))
                    all_strokes.append(_humanize_segment((rx0 + rw, ry0), (rx0 + rw, ry0 + rh), p_seed + 2, 8, 0.0016, 0.0006))
                    all_strokes.append(_humanize_segment((rx0 + rw, ry0 + rh), (rx0, ry0 + rh), p_seed + 3, 8, 0.0016, 0.0006))
                    all_strokes.append(_humanize_segment((rx0, ry0 + rh), (rx0, ry0), p_seed + 4, 8, 0.0016, 0.0006))
                elif shape == "circle":
                    ccx, ccy, cr = _px(prim.get("cx", 0.5)), _py(prim.get("cy", 0.5)), _pr(prim.get("r", 0.2))
                    n_c = 28
                    c_pts = []
                    for k in range(n_c):
                        th = -math.pi * 0.55 + (k / (n_c - 1)) * (2.06 * math.pi)
                        rmod = 1.0 + 0.025 * math.sin(th * 3.0 + p_seed)
                        c_pts.append((ccx + cr * rmod * math.cos(th), ccy + cr * rmod * math.sin(th)))
                    all_strokes.append(_smooth_polyline(c_pts, 1))
                elif shape == "arc":
                    acx, acy, ar = _px(prim.get("cx", 0.5)), _py(prim.get("cy", 0.5)), _pr(prim.get("r", 0.15))
                    a0_deg = float(prim.get("a0", 0.0))
                    a1_deg = float(prim.get("a1", 90.0))
                    if abs(a1_deg - a0_deg) < 1e-3:
                        a1_deg = a0_deg + 60.0
                    rad0, rad1 = math.radians(a0_deg), math.radians(a1_deg)
                    n_a = 16
                    a_pts = [
                        (acx + ar * math.cos(rad0 + (k / (n_a - 1)) * (rad1 - rad0)), acy + ar * math.sin(rad0 + (k / (n_a - 1)) * (rad1 - rad0)))
                        for k in range(n_a)
                    ]
                    all_strokes.append(_smooth_polyline(a_pts, 1))
                elif shape == "polyline":
                    raw_pts = prim.get("points") or []
                    mapped_pts = [(_px(pt[0]), _py(pt[1])) for pt in raw_pts if isinstance(pt, (list, tuple)) and len(pt) >= 2]
                    if len(mapped_pts) == 2:
                        all_strokes.append(_humanize_segment(mapped_pts[0], mapped_pts[1], p_seed, 9, 0.0018, 0.0007))
                    elif len(mapped_pts) >= 3:
                        all_strokes.append(_smooth_polyline(mapped_pts, 1))
                elif shape == "text":
                    txt = str(prim.get("text") or "").strip()
                    if txt:
                        lst, _, _ = _layout_math_expr(
                            _normalize_math_text(txt),
                            _px(prim.get("x", 0.5)),
                            _py(prim.get("y", 0.5)),
                            lbl_h,
                            ann.font_style or "scripts",
                            p_seed,
                        )
                        all_strokes.extend(lst)

            if all_strokes:
                return _allocate_stroke_timings(
                    all_strokes,
                    t0,
                    t1,
                    ann.color or "#1E293B",
                    ann.stroke_width or 2.6,
                    "shape",
                    aspect_ratio,
                    with_pauses=True,
                )

        c_low = (ann.content or "").lower()
        if any(k in c_low for k in ("trig:", "elevation", "depression", "lighthouse", "tower", "building")):
            # Parse optional metadata from content e.g. "trig:elev=60°;dep=30°;base=10m;h=h"
            kv = dict(re.findall(r"([a-z_]+)=([^;]+)", ann.content or "", flags=re.IGNORECASE))
            elev_lbl = kv.get("elev", "60°").strip()
            dep_lbl = kv.get("dep", "30°").strip()
            base_lbl = kv.get("base", "10m").strip()
            h_lbl = kv.get("h", "h").strip()
            # Heights & Distances progressive hand-drawn diagram (vertical tower AB, observer C, horizontal eye-line CD)
            tx = ix + iw * 0.72
            cx = ix + iw * 0.14
            by = iy + ih * 0.08
            dy = iy + ih * 0.56
            ay = iy + ih * 0.88
            ground = _humanize_segment((cx - 0.03, ay), (tx + 0.04, ay), seed + 1, 10, 0.002, 0.0008)
            tower = _humanize_segment((tx, ay), (tx, by), seed + 2, 10, 0.002, 0.0008)
            ship_post = _humanize_segment((cx, ay), (cx, dy), seed + 3, 7, 0.0015, 0.0007)
            eye_line = _humanize_segment((cx, dy), (tx, dy), seed + 4, 10, 0.002, 0.0008)
            ray_elev = _humanize_segment((cx, dy), (tx, by), seed + 5, 10, 0.002, 0.0008)
            ray_dep = _humanize_segment((cx, dy), (tx, ay), seed + 6, 10, 0.002, 0.0008)
            all_strokes = [ground, tower, ship_post, eye_line, ray_elev, ray_dep]
            lbl_h = 0.025 * (ann.font_size or 1.0)
            labels = [
                ("B", tx + 0.015, by + 0.015),
                ("D", tx + 0.015, dy + 0.01),
                ("A", tx + 0.015, ay + 0.01),
                ("C", cx - 0.04, dy + 0.01),
                (h_lbl, tx + 0.015, (by + dy) * 0.5 + 0.01),
                (base_lbl, cx - 0.06, (dy + ay) * 0.5 + 0.01),
                (elev_lbl, cx + (tx - cx) * 0.24, dy - 0.018),
                (dep_lbl, cx + (tx - cx) * 0.24, dy + 0.034),
            ]
            for ltxt, lx, ly in labels:
                if ltxt:
                    lst, _, _ = _layout_math_expr(ltxt, lx, ly, lbl_h, ann.font_style or "scripts", seed + len(all_strokes) * 7)
                    all_strokes.extend(lst)
            return _allocate_stroke_timings(
                all_strokes,
                t0,
                t1,
                ann.color or "#1E293B",
                ann.stroke_width or 2.6,
                "shape",
                aspect_ratio,
                with_pauses=True,
            )

        axes_x = _humanize_segment((ix + 0.02, iy + ih - 0.02), (ix + iw - 0.01, iy + ih - 0.02), seed + 1)
        axes_y = _humanize_segment((ix + 0.02, iy + ih - 0.02), (ix + 0.02, iy + 0.01), seed + 2)
        diag_line = _humanize_segment((ix + 0.06, iy + ih - 0.05), (ix + iw * 0.78, iy + 0.05), seed + 3)
        horiz_leg = _humanize_segment((ix + 0.06, iy + ih - 0.05), (ix + iw * 0.78, iy + ih - 0.05), seed + 4)
        vert_leg = _humanize_segment((ix + iw * 0.78, iy + ih - 0.05), (ix + iw * 0.78, iy + 0.05), seed + 5)
        all_strokes = [axes_x, axes_y, horiz_leg, vert_leg, diag_line]
        if ann.content:
            lbl_st, _, _ = _layout_math_expr(_normalize_math_text(ann.content), ix + 0.04, iy + ih + 0.035, 0.028 * ann.font_size, ann.font_style or "scripts", seed)
            all_strokes.extend(lbl_st)
        return _allocate_stroke_timings(
            all_strokes,
            t0,
            t1,
            ann.color or "#1D4ED8",
            ann.stroke_width or 2.8,
            "shape",
            aspect_ratio,
        )

    # Equations, Handwriting, Labels, Steps, Final Answer
    raw_text = ann.latex if (ann.latex and ann.type in ("equation", "final_answer")) else ann.content
    norm_text = _normalize_math_text(raw_text or ann.content)
    char_h = 0.042 * (ann.font_size or 1.0)
    if ann.type in ("equation", "final_answer"):
        char_h *= 1.08
    elif ann.type == "label":
        char_h *= 0.92

    y_baseline = iy + char_h * 1.15
    records, text_w, text_h = _layout_math_expr_tracked(
        norm_text,
        ix,
        y_baseline,
        char_h,
        ann.font_style or "scripts",
        seed=seed,
    )

    max_allowed_w = max(0.20, (aspect_ratio - ix) - 0.04)
    if text_w > max_allowed_w and text_w > 0:
        shrink = max(0.58, max_allowed_w / text_w)
        for rec in records:
            rec["pts"] = [(ix + (px - ix) * shrink, y_baseline + (py - y_baseline) * shrink) for px, py in rec["pts"]]
        text_w *= shrink
        text_h *= shrink

    ann.width = round(min(0.95 - ann.x, (text_w / aspect_ratio) + 0.015), 4)
    ann.height = round(max(0.04, text_h + 0.015), 4)

    stroke_w = ann.stroke_width or 2.9
    color = ann.color or "#1D4ED8"

    if ann.type == "final_answer" and records:
        all_pts = [pt for rec in records for pt in rec["pts"]]
        xs = [pt[0] for pt in all_pts]
        ys = [pt[1] for pt in all_pts]
        cx = (min(xs) + max(xs)) * 0.5
        cy = (min(ys) + max(ys)) * 0.5
        rx = (max(xs) - min(xs)) * 0.5 + 0.040
        ry = (max(ys) - min(ys)) * 0.5 + 0.028
        # Hand-drawn organic marker oval/loop circling final answer
        loop_pts: List[Tuple[float, float]] = []
        n_loop = 36
        for k in range(n_loop):
            theta = -math.pi * 0.58 + (k / (n_loop - 1)) * (2.08 * math.pi)
            r_mod = 1.0 + 0.032 * math.sin(theta * 2.0 + seed) + 0.015 * math.cos(theta * 3.0)
            loop_pts.append((cx + rx * r_mod * math.cos(theta), cy + ry * r_mod * math.sin(theta)))
        loop_stroke = _smooth_polyline(loop_pts, 1)

        loop_chunk = next((c for c in (ann.speech_chunks or []) if c.get("role") == "loop"), None)
        if ann.speech_chunks:
            text_chunks = [c for c in ann.speech_chunks if c.get("role") != "loop"]
            written = _compile_chunked_records(records, norm_text, text_chunks, color, stroke_w, aspect_ratio, t0, t1 * 0.85)
            l_start = float(loop_chunk["start"]) if loop_chunk else (written[-1].t_end + 0.08 if written else t0)
            l_end = float(loop_chunk["end"]) if loop_chunk else max(l_start + 0.6, t1)
        else:
            t_split = t0 + (t1 - t0) * 0.80
            written = _allocate_stroke_timings([r["pts"] for r in records], t0, t_split, color, stroke_w, "pen", aspect_ratio, with_pauses=True, width_scales=[float(r.get("w_scale", 1.0)) for r in records])
            l_start, l_end = t_split, t1

        circled = _allocate_stroke_timings([loop_stroke], l_start, l_end, color, stroke_w * 1.04, "shape", aspect_ratio)
        return written + circled

    if ann.speech_chunks:
        return _compile_chunked_records(records, norm_text, ann.speech_chunks, color, stroke_w, aspect_ratio, t0, t1)

    return _allocate_stroke_timings(
        [r["pts"] for r in records],
        t0,
        t1,
        color,
        stroke_w,
        "pen",
        aspect_ratio,
        with_pauses=True,
        width_scales=[float(r.get("w_scale", 1.0)) for r in records],
    )
