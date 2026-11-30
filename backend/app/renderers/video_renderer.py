import math
import os
import subprocess
from pathlib import Path
from typing import Callable, List, Optional, Tuple
import cv2
import numpy as np

from app.models.schemas import AnnotationItem, AnnotationPlan, ExportSettings, StrokePath
from app.utils.media import get_ffmpeg_bin


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (235, 99, 37)  # default blue BGR
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    return (b, g, r)


def _interpolate_stroke_points(pts: List[List[float]], progress: float) -> List[List[float]]:
    """Return partial polyline up to `progress` in [0, 1] by exact arc length."""
    if progress <= 0.0 or len(pts) < 2:
        return []
    if progress >= 1.0:
        return pts

    seg_lens = []
    total = 0.0
    for i in range(len(pts) - 1):
        d = math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        seg_lens.append(d)
        total += d
    if total <= 1e-8:
        return pts[:2]

    target = total * progress
    acc = 0.0
    out = [pts[0]]
    for i, slen in enumerate(seg_lens):
        if acc + slen <= target:
            out.append(pts[i + 1])
            acc += slen
        else:
            rem = (target - acc) / max(1e-8, slen)
            px = pts[i][0] + rem * (pts[i + 1][0] - pts[i][0])
            py = pts[i][1] + rem * (pts[i + 1][1] - pts[i][1])
            out.append([px, py])
            break
    return out


def _draw_stroke_on_canvas(
    canvas_bgr: np.ndarray,
    stroke: StrokePath,
    progress: float,
    out_w: int,
    out_h: int,
    ss: int = 2,
) -> Optional[Tuple[int, int]]:
    """Draw a stroke (or partial stroke) at supersampled resolution onto canvas_bgr. Returns active nib (x, y) if in progress."""
    bgr = _hex_to_bgr(stroke.color)

    if stroke.kind == "glyph_fill" and stroke.contours:
        if progress <= 0.05:
            return None
        cv_polys = [
            np.array(
                [[int(round(p[0] * out_w * ss)), int(round(p[1] * out_h * ss))] for p in poly],
                dtype=np.int32,
            )
            for poly in stroke.contours
            if len(poly) >= 3
        ]
        if cv_polys:
            if progress < 0.85:
                overlay = canvas_bgr.copy()
                cv2.fillPoly(overlay, cv_polys, bgr, lineType=cv2.LINE_AA)
                alpha = min(1.0, max(0.25, progress / 0.85))
                cv2.addWeighted(overlay, alpha, canvas_bgr, 1.0 - alpha, 0, dst=canvas_bgr)
            else:
                cv2.fillPoly(canvas_bgr, cv_polys, bgr, lineType=cv2.LINE_AA)
        if 0.0 < progress < 1.0 and stroke.points:
            p = stroke.points[-1]
            return (int(round(p[0] * out_w * ss)), int(round(p[1] * out_h * ss)))
        return None

    partial = _interpolate_stroke_points(stroke.points, progress)
    if len(partial) < 2:
        return None

    pts_px = np.array(
        [[int(round(p[0] * out_w * ss)), int(round(p[1] * out_h * ss))] for p in partial],
        dtype=np.int32,
    )
    scale_factor = out_h / 720.0
    thickness = max(2, int(round(stroke.width * scale_factor * ss)))

    if stroke.kind == "highlight":
        # Translucent marker overlay
        overlay = canvas_bgr.copy()
        cv2.polylines(
            overlay,
            [pts_px],
            isClosed=False,
            color=bgr,
            thickness=max(8, thickness),
            lineType=cv2.LINE_AA,
        )
        cv2.addWeighted(overlay, 0.32, canvas_bgr, 0.68, 0, dst=canvas_bgr)
    else:
        # Human-like felt-tip tablet marker pressure: lighter touchdown/lift + fuller downstrokes
        n_pts = len(pts_px)
        if n_pts >= 3 and stroke.kind in ("pen", "arrow", "shape"):
            for i in range(n_pts - 1):
                u = (i + 0.5) / max(1, n_pts - 1)
                dx = float(pts_px[i + 1][0] - pts_px[i][0])
                dy = float(pts_px[i + 1][1] - pts_px[i][1])
                seg_l = math.hypot(dx, dy)
                downstroke = (dy / seg_l) if seg_l > 0.5 else 0.0
                # Taper ends slightly and press heavier on downstrokes than upstrokes
                end_env = 0.80 + 0.24 * math.sin(u * math.pi)
                dir_weight = 1.0 + 0.16 * downstroke
                seg_thick = max(2, int(round(thickness * end_env * dir_weight)))
                cv2.line(
                    canvas_bgr,
                    tuple(pts_px[i]),
                    tuple(pts_px[i + 1]),
                    bgr,
                    thickness=seg_thick,
                    lineType=cv2.LINE_AA,
                )
        else:
            cv2.polylines(
                canvas_bgr,
                [pts_px],
                isClosed=False,
                color=bgr,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )

    if 0.0 < progress < 1.0:
        last = pts_px[-1]
        return (int(last[0]), int(last[1]))
    return None


def _draw_pen_cursor(canvas_bgr: np.ndarray, pos: Tuple[int, int], color_hex: str, ss: int = 2) -> None:
    bgr = _hex_to_bgr(color_hex)
    cx, cy = pos
    # Tiny crisp marker nib tip (no glowing software halo)
    cv2.circle(canvas_bgr, (cx, cy), max(2, 2 * ss), bgr, -1, lineType=cv2.LINE_AA)


def _prepare_background(image_path: Path, target_w: int, target_h: int) -> np.ndarray:
    """Load question image and letterbox/scale cleanly onto target canvas without distortion or black borders."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot load image for rendering: {image_path}")

    ih, iw = img.shape[:2]
    # Estimate dominant background color so any aspect-ratio padding matches slide seamlessly
    bg_bgr = np.median(img.reshape(-1, 3), axis=0).astype(np.uint8)
    canvas = np.full((target_h, target_w, 3), bg_bgr, dtype=np.uint8)

    scale = min(target_w / iw, target_h / ih)
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)

    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def compute_target_resolution(image_path: Path, resolution: str) -> Tuple[int, int]:
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    ih, iw = img.shape[:2]
    if resolution == "1080p":
        return (1920, 1080)
    if resolution == "720p":
        return (1280, 720)
    # Native (ensure even dimensions for libx264 yuv420p)
    w = iw if iw % 2 == 0 else iw + 1
    h = ih if ih % 2 == 0 else ih + 1
    return (w, h)


def render_preview_frame(
    image_path: Path,
    plan: AnnotationPlan,
    timestamp: float,
    output_path: Path,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Render a single frame at `timestamp` for visual verification or thumbnails."""
    ss = 2
    base = _prepare_background(image_path, width, height)
    canvas = cv2.resize(base, (width * ss, height * ss), interpolation=cv2.INTER_CUBIC)

    for ann in sorted(plan.annotations, key=lambda a: (a.start, a.order)):
        for st in ann.strokes:
            if timestamp < st.t_start:
                continue
            raw_p = 1.0 if timestamp >= st.t_end else (timestamp - st.t_start) / max(1e-5, st.t_end - st.t_start)
            prog = raw_p if raw_p >= 1.0 else (raw_p * raw_p * (3.0 - 2.0 * raw_p))
            nib = _draw_stroke_on_canvas(canvas, st, prog, width, height, ss=ss)
            if nib is not None:
                _draw_pen_cursor(canvas, nib, st.color, ss=ss)

    final_img = cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(output_path), final_img)
    return output_path


def render_video_mp4(
    image_path: Path,
    audio_path: Path,
    plan: AnnotationPlan,
    duration: float,
    output_mp4_path: Path,
    settings_obj: Optional[ExportSettings] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Path:
    """Render synchronized 30fps H.264/AAC MP4 video by piping frames into FFmpeg with incremental caching."""
    cfg = settings_obj or ExportSettings()
    is_render = bool(os.getenv("RENDER"))
    effective_res = "720p" if (is_render and cfg.resolution == "1080p") else cfg.resolution
    out_w, out_h = compute_target_resolution(image_path, effective_res)
    fps = min(20, max(15, cfg.fps)) if is_render else max(15, min(60, cfg.fps))
    ss = 1 if is_render else 2  # 2x supersampling locally; 1x on Render to fit 512MB RAM

    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    base_1x = _prepare_background(image_path, out_w, out_h)
    committed_canvas = (
        base_1x
        if ss == 1
        else cv2.resize(base_1x, (out_w * ss, out_h * ss), interpolation=cv2.INTER_CUBIC)
    )

    # Flatten all strokes sorted by t_start
    all_strokes: List[StrokePath] = []
    for ann in sorted(plan.annotations, key=lambda a: (a.start, a.order)):
        all_strokes.extend(ann.strokes)
    all_strokes.sort(key=lambda s: s.t_start)

    committed_idx = 0
    cached_static_bytes: Optional[bytes] = None
    total_frames = max(1, int(math.ceil(duration * fps)))
    ffmpeg = get_ffmpeg_bin()

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(audio_path),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast" if is_render else "medium",
        *(["-tune", "zerolatency", "-threads", "1"] if is_render else []),
        "-crf",
        "23" if is_render else "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(output_mp4_path),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    try:
        for frame_idx in range(total_frames):
            if cancel_check and frame_idx % 15 == 0 and cancel_check():
                raise RuntimeError("Rendering cancelled because a newer upload or job superseded this task.")
            t = frame_idx / fps

            # Permanently bake all strokes that finished before time `t` onto committed_canvas
            baked_new = False
            while committed_idx < len(all_strokes) and all_strokes[committed_idx].t_end <= t:
                _draw_stroke_on_canvas(
                    committed_canvas, all_strokes[committed_idx], 1.0, out_w, out_h, ss=ss
                )
                committed_idx += 1
                baked_new = True
            if baked_new or cached_static_bytes is None:
                cached_static_bytes = (
                    committed_canvas.tobytes()
                    if ss == 1
                    else cv2.resize(
                        committed_canvas, (out_w, out_h), interpolation=cv2.INTER_AREA
                    ).tobytes()
                )

            # Check if any strokes are currently animating at time `t`
            active_strokes = []
            scan = committed_idx
            while scan < len(all_strokes) and all_strokes[scan].t_start <= t:
                if all_strokes[scan].t_end > t:
                    active_strokes.append(all_strokes[scan])
                scan += 1

            if active_strokes:
                frame_ss = committed_canvas.copy()
                last_nib = None
                last_color = "#2563EB"
                for st in active_strokes:
                    raw_p = (t - st.t_start) / max(1e-5, st.t_end - st.t_start)
                    prog = raw_p * raw_p * (3.0 - 2.0 * raw_p)
                    nib = _draw_stroke_on_canvas(frame_ss, st, prog, out_w, out_h, ss=ss)
                    if nib is not None:
                        last_nib = nib
                        last_color = st.color
                if cfg.show_pen_cursor and last_nib is not None:
                    _draw_pen_cursor(frame_ss, last_nib, last_color, ss=ss)
                frame_bytes = (
                    frame_ss.tobytes()
                    if ss == 1
                    else cv2.resize(frame_ss, (out_w, out_h), interpolation=cv2.INTER_AREA).tobytes()
                )
            else:
                frame_bytes = cached_static_bytes

            proc.stdin.write(frame_bytes)

            if progress_callback and frame_idx % max(1, fps) == 0:
                pct = min(98.0, (frame_idx / total_frames) * 100.0)
                progress_callback(round(pct, 1), f"Rendering frame {frame_idx + 1}/{total_frames}")

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg video encoding failed (exit {ret}): {stderr_out[-600:]}")
    except Exception:
        if proc.poll() is None:
            proc.kill()
        raise

    if not output_mp4_path.exists() or output_mp4_path.stat().st_size < 1000:
        raise RuntimeError("Exported MP4 file is missing or unexpectedly empty.")

    if progress_callback:
        progress_callback(100.0, "MP4 export complete")

    return output_mp4_path
