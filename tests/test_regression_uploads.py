import json
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings  # noqa: E402
from app.main import app  # noqa: E402
from app.utils.media import get_ffmpeg_bin, get_ffprobe_bin  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
ORIG_SLIDE = ROOT_DIR / "assets" / "original" / "question_slide.png"
ORIG_AUDIO = ROOT_DIR / "assets" / "original" / "teacher_narration.mp3"

client = TestClient(app)


def _synth_speech_audio(text: str, out_path: Path, fmt: str = "mp3") -> Path:
    """Generate real spoken speech audio using macOS `say` + FFmpeg (supports mp3/wav/m4a)."""
    say_bin = shutil.which("say") or "/usr/bin/say"
    aiff_path = out_path.with_suffix(".aiff")
    subprocess.run([say_bin, "-o", str(aiff_path), text], check=True)
    ffmpeg = get_ffmpeg_bin()
    if fmt == "wav":
        cmd = [ffmpeg, "-y", "-i", str(aiff_path), "-ar", "16000", "-ac", "1", str(out_path)]
    elif fmt == "m4a":
        cmd = [ffmpeg, "-y", "-i", str(aiff_path), "-c:a", "aac", "-b:a", "128k", str(out_path)]
    else:
        cmd = [ffmpeg, "-y", "-i", str(aiff_path), "-c:a", "libmp3lame", "-q:a", "4", str(out_path)]
    subprocess.run(cmd, capture_output=True, check=True)
    aiff_path.unlink(missing_ok=True)
    return out_path


def _make_question_slide(lines: list[str], out_path: Path, size=(1280, 720), draw_optics_diag: bool = False) -> Path:
    w, h = size
    img = np.full((h, w, 3), 248, dtype=np.uint8)
    y = 80
    for idx, line in enumerate(lines):
        scale = 0.92 if idx == 0 else 0.80
        cv2.putText(img, line, (70, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (28, 28, 32), 2, cv2.LINE_AA)
        y += 58 if idx == 0 else 52
    if draw_optics_diag:
        # Principal axis + concave mirror + Focus & Pole labels on left-lower slide
        cv2.line(img, (80, 500), (540, 500), (60, 60, 60), 2)
        cv2.ellipse(img, (440, 500), (60, 120), 0, 120, 240, (20, 40, 120), 3)
        cv2.circle(img, (320, 500), 6, (200, 30, 30), -1)
        cv2.putText(img, "Focus", (295, 540), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (30, 30, 30), 2)
        cv2.putText(img, "Pole", (385, 540), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (30, 30, 30), 2)
    cv2.imwrite(str(out_path), img)
    return out_path


def _extract_last_frame_diff(mp4_path: Path, slide_path: Path, timestamp: float) -> float:
    """Extract frame from MP4 at `timestamp` and measure pixel diff vs resized base slide."""
    frame_png = mp4_path.with_suffix(".frame.png")
    subprocess.run(
        [
            get_ffmpeg_bin(),
            "-y",
            "-ss",
            f"{max(0.2, timestamp):.2f}",
            "-i",
            str(mp4_path),
            "-frames:v",
            "1",
            str(frame_png),
            "-loglevel",
            "error",
        ],
        check=True,
    )
    frame = cv2.imread(str(frame_png))
    frame_png.unlink(missing_ok=True)
    assert frame is not None
    fh, fw = frame.shape[:2]
    src = cv2.imread(str(slide_path))
    sh, sw = src.shape[:2]
    bg = np.median(src.reshape(-1, 3), axis=0).astype(np.uint8)
    base = np.full((fh, fw, 3), bg, dtype=np.uint8)
    scale = min(fw / sw, fh / sh)
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    ox, oy = (fw - nw) // 2, (fh - nh) // 2
    base[oy : oy + nh, ox : ox + nw] = cv2.resize(src, (nw, nh))
    diff = np.abs(frame.astype(np.int16) - base.astype(np.int16)).max(axis=2)
    changed_pixels = int(np.sum(diff > 24))
    return changed_pixels


def _run_full_upload_and_export(tmp_path: Path, name: str, slide: Path, audio: Path, audio_mime: str):
    proj = client.post("/api/projects", json={"name": name}).json()
    pid = proj["id"]
    with slide.open("rb") as fi:
        r_img = client.post(f"/api/projects/{pid}/upload-image", files={"file": (slide.name, fi, "image/png")})
        assert r_img.status_code == 200
    with audio.open("rb") as fa:
        r_aud = client.post(f"/api/projects/{pid}/upload-audio", files={"file": (audio.name, fa, audio_mime)})
        assert r_aud.status_code == 200

    r_proc = client.post(
        f"/api/projects/{pid}/process",
        json={"force_rerun": True, "background": False, "auto_export": True, "resolution": "720p", "fps": 30},
    )
    assert r_proc.status_code == 200, r_proc.text
    data = r_proc.json()
    return pid, data


def test_1_builtin_demo_pipeline(tmp_path: Path):
    """TEST 1: Built-in demo image and audio still work through the full 9-stage pipeline."""
    if not (ORIG_SLIDE.exists() and ORIG_AUDIO.exists()):
        pytest.skip("Built-in demo assets absent")
    pid = None
    try:
        pid, data = _run_full_upload_and_export(tmp_path, "RegTest 1 Demo", ORIG_SLIDE, ORIG_AUDIO, "audio/mpeg")
        assert data["status"] == "exported"
        assert len(data["pipeline_stages"]) == 9
        assert all(s["status"] == "completed" for s in data["pipeline_stages"])
        assert len(data["annotation_plan"]["annotations"]) >= 7
        mp4 = Path(data["exports"][0]["file_path"])
        assert mp4.exists()
        changed = _extract_last_frame_diff(mp4, ORIG_SLIDE, data["transcript"]["duration"] - 1.5)
        assert changed > 1500, f"Expected visible annotations in demo video frame, got {changed} changed pixels"
        mp4.unlink(missing_ok=True)
    finally:
        if pid:
            client.delete(f"/api/projects/{pid}")


def test_2_completely_different_upload_wav(tmp_path: Path):
    """TEST 2: Completely new kinematics slide + WAV narration generates real annotations & visible strokes."""
    slide = _make_question_slide(
        [
            "Q. A car starts from rest with acceleration 2 m/s^2 for 5 sec.",
            "Find its final velocity after 5 seconds.",
        ],
        tmp_path / "kinematics.png",
    )
    audio = _synth_speech_audio(
        "Students, read the question carefully. A car starts from rest, so initial velocity u is zero. "
        "Acceleration a is 2 meters per second squared, and time t is 5 seconds. Find final velocity v. "
        "Using formula v equals u plus a t, we get v equals 0 plus 2 times 5, which gives final answer v equals 10 meters per second.",
        tmp_path / "kinematics.wav",
        fmt="wav",
    )
    pid = None
    try:
        pid, data = _run_full_upload_and_export(tmp_path, "RegTest 2 Kinematics", slide, audio, "audio/wav")
        assert data["status"] == "exported"
        assert "car starts from rest" in " ".join(b["text"].lower() for b in data["image_analysis"]["ocr_blocks"])
        assert "velocity" in data["transcript"]["full_text"].lower()
        anns = data["annotation_plan"]["annotations"]
        assert len(anns) >= 2, f"Expected >=2 annotations, got {anns}"
        assert sum(len(a["strokes"]) for a in anns) > 0
        rep = client.get(f"/api/projects/{pid}/report").json()
        assert rep["annotation_count"] == len(anns)
        assert rep["rendering_status"] == "completed"
        mp4 = Path(data["exports"][0]["file_path"])
        changed = _extract_last_frame_diff(mp4, slide, data["transcript"]["duration"] - 1.0)
        assert changed > 800, f"Expected visible annotation pixels in MP4 frame, got {changed}"
        mp4.unlink(missing_ok=True)
    finally:
        if pid:
            client.delete(f"/api/projects/{pid}")


def test_3_numerical_physics_m4a(tmp_path: Path):
    """TEST 3: Numerical physics problem (Force = m * a) using M4A audio."""
    slide = _make_question_slide(
        [
            "Q. A block of mass 5 kg experiences a force of 20 N.",
            "Calculate the acceleration produced.",
        ],
        tmp_path / "force_num.png",
    )
    audio = _synth_speech_audio(
        "Here mass m is 5 kilograms and force F is 20 newtons. Calculate acceleration. "
        "From Newton second law, force F equals m times a, so a equals 20 divided by 5, which gives final answer a equals 4 meters per second squared.",
        tmp_path / "force_num.m4a",
        fmt="m4a",
    )
    pid = None
    try:
        pid, data = _run_full_upload_and_export(tmp_path, "RegTest 3 Numerical", slide, audio, "audio/mp4")
        assert data["status"] == "exported"
        anns = data["annotation_plan"]["annotations"]
        assert len(anns) >= 2
        assert any(a["type"] in ("equation", "final_answer", "handwriting", "underline") for a in anns)
        mp4 = Path(data["exports"][0]["file_path"])
        changed = _extract_last_frame_diff(mp4, slide, data["transcript"]["duration"] - 0.8)
        assert changed > 600
        mp4.unlink(missing_ok=True)
    finally:
        if pid:
            client.delete(f"/api/projects/{pid}")


def test_4_conceptual_mcq_question(tmp_path: Path):
    """TEST 4: Conceptual MCQ with zero algebraic formulas still underlines, notes concept, and marks option A."""
    slide = _make_question_slide(
        [
            "Q. Which Newton law defines Inertia?",
            "a) First Law of Motion",
            "b) Second Law of Motion",
            "c) Third Law of Motion",
            "d) Law of Gravitation",
        ],
        tmp_path / "inertia_mcq.png",
    )
    audio = _synth_speech_audio(
        "Students look at this question about inertia. Which law defines inertia? "
        "Options are a First Law of Motion, b Second Law of Motion, c Third Law of Motion, d Law of Gravitation. "
        "Remember Newton first law says an object stays at rest unless an external force acts. Therefore answer is option a.",
        tmp_path / "inertia_mcq.mp3",
        fmt="mp3",
    )
    pid = None
    try:
        pid, data = _run_full_upload_and_export(tmp_path, "RegTest 4 Conceptual MCQ", slide, audio, "audio/mpeg")
        assert data["status"] == "exported"
        anns = data["annotation_plan"]["annotations"]
        assert len(anns) >= 2
        assert any(a["type"] in ("highlight", "circle") and "a" in a["content"].lower() for a in anns)
        mp4 = Path(data["exports"][0]["file_path"])
        changed = _extract_last_frame_diff(mp4, slide, data["transcript"]["duration"] - 0.8)
        assert changed > 800
        mp4.unlink(missing_ok=True)
    finally:
        if pid:
            client.delete(f"/api/projects/{pid}")


def test_5_diagram_based_question(tmp_path: Path):
    """TEST 5: Diagram-based Optics slide avoids false Ship/Lighthouse diagram and writes relevant annotations."""
    slide = _make_question_slide(
        [
            "Q. Identify the Focus and Pole of a concave mirror.",
        ],
        tmp_path / "optics_diag.png",
        draw_optics_diag=True,
    )
    audio = _synth_speech_audio(
        "Look at the concave mirror diagram. Notice the principal Focus and the Pole marked on the mirror axis. "
        "Parallel light rays reflect through the Focus point because the mirror converges light toward Focus.",
        tmp_path / "optics_diag.mp3",
        fmt="mp3",
    )
    pid = None
    try:
        pid, data = _run_full_upload_and_export(tmp_path, "RegTest 5 Diagram", slide, audio, "audio/mpeg")
        assert data["status"] == "exported"
        anns = data["annotation_plan"]["annotations"]
        assert len(anns) >= 1
        # Must NEVER hallucinate ship/lighthouse diagram on an optics slide
        assert not any("trig:elev=" in (a.get("content") or "") for a in anns)
        mp4 = Path(data["exports"][0]["file_path"])
        changed = _extract_last_frame_diff(mp4, slide, data["transcript"]["duration"] - 0.8)
        assert changed > 300
        mp4.unlink(missing_ok=True)
    finally:
        if pid:
            client.delete(f"/api/projects/{pid}")


def test_6_longer_audio_recording(tmp_path: Path):
    """TEST 6: Longer ~38s multi-step recording transcribes completely without truncation."""
    slide = _make_question_slide(
        [
            "Q. A current of 2 A flows through a 10 ohm resistor for 3 sec.",
            "Find voltage V and electrical energy heat produced.",
        ],
        tmp_path / "ohm_long.png",
    )
    long_text = (
        "Let us solve this current electricity numerical step by step carefully. "
        "First read all given values from the slide. Current I is 2 amperes. "
        "Resistance R is 10 ohms. Time t is 3 seconds. "
        "We need to find voltage V and heat energy produced. "
        "First apply Ohm law. Formula is V equals I times R. "
        "Substitute values: V equals 2 times 10, so V equals 20 volts. "
        "Next compute electrical heat energy using formula H equals V times I times t. "
        "Substitute 20 times 2 times 3, which gives final answer H equals 120 joules."
    )
    audio = _synth_speech_audio(long_text, tmp_path / "ohm_long.mp3", fmt="mp3")
    pid = None
    try:
        pid, data = _run_full_upload_and_export(tmp_path, "RegTest 6 Longer Audio", slide, audio, "audio/mpeg")
        assert data["status"] == "exported"
        dur = data["transcript"]["duration"]
        assert dur > 22.0
        last_seg_end = data["transcript"]["segments"][-1]["end"]
        assert last_seg_end > dur * 0.72, f"Transcript truncated early: {last_seg_end} vs {dur}"
        anns = data["annotation_plan"]["annotations"]
        assert len(anns) >= 3
        mp4 = Path(data["exports"][0]["file_path"])
        mp4.unlink(missing_ok=True)
    finally:
        if pid:
            client.delete(f"/api/projects/{pid}")


def test_7_second_upload_isolation_no_stale_reuse(tmp_path: Path):
    """TEST 7: Replacing inputs inside the same project cleanly purges previous OCR, transcript, plan, and MP4."""
    slide1 = _make_question_slide(["Q. Velocity v = 12 m/s, time t = 4 sec. Find distance."], tmp_path / "first.png")
    aud1 = _synth_speech_audio("Velocity is 12 meters per second and time is 4 seconds. Distance d equals 12 times 4 equals 48 meters.", tmp_path / "first.mp3")

    slide2 = _make_question_slide(["Q. Mass m = 8 kg, gravity g = 10 m/s^2. Find weight W."], tmp_path / "second.png")
    aud2 = _synth_speech_audio("Mass m is 8 kilograms and gravity g is 10 meters per second squared. Weight W equals 8 times 10 equals 80 newtons.", tmp_path / "second.mp3")

    pid = None
    mp4_paths = []
    try:
        pid, res1 = _run_full_upload_and_export(tmp_path, "RegTest 7 Isolation", slide1, aud1, "audio/mpeg")
        job1 = res1["active_job_id"]
        mp4_1 = Path(res1["exports"][0]["file_path"])
        mp4_paths.append(mp4_1)

        # Now upload Lesson 2 directly over the same project
        with slide2.open("rb") as f2:
            up_i = client.post(f"/api/projects/{pid}/upload-image", files={"file": ("second.png", f2, "image/png")})
            assert up_i.status_code == 200
            mid = up_i.json()
            assert mid["image_analysis"] is None
            assert mid["annotation_plan"] is None
            assert mid["exports"] == []
            assert mid["status"] == "created"

        with aud2.open("rb") as fa2:
            up_a = client.post(f"/api/projects/{pid}/upload-audio", files={"file": ("second.mp3", fa2, "audio/mpeg")})
            assert up_a.status_code == 200
            assert up_a.json()["transcript"] is None

        r2 = client.post(
            f"/api/projects/{pid}/process",
            json={"force_rerun": True, "background": False, "auto_export": True, "resolution": "720p"},
        )
        assert r2.status_code == 200
        res2 = r2.json()
        mp4_2 = Path(res2["exports"][0]["file_path"])
        mp4_paths.append(mp4_2)

        assert res2["active_job_id"] != job1
        ocr2 = " ".join(b["text"].lower() for b in res2["image_analysis"]["ocr_blocks"])
        assert "weight" in ocr2 or "mass" in ocr2
        assert "velocity" not in ocr2
        assert "weight" in res2["transcript"]["full_text"].lower()
        assert "velocity" not in res2["transcript"]["full_text"].lower()
        assert len(res2["annotation_plan"]["annotations"]) >= 2
        changed = _extract_last_frame_diff(mp4_2, slide2, res2["transcript"]["duration"] - 0.8)
        assert changed > 500
    finally:
        for mp in mp4_paths:
            mp.unlink(missing_ok=True)
        if pid:
            client.delete(f"/api/projects/{pid}")


def test_8_ocr_failure_blocks_silent_export(tmp_path: Path):
    """TEST 8: Blank image where OCR extracts zero text fails cleanly at image_analysis and exports NO video."""
    blank = tmp_path / "blank_white.png"
    cv2.imwrite(str(blank), np.full((720, 1280, 3), 255, dtype=np.uint8))
    audio = _synth_speech_audio("Here is an explanation for a blank slide.", tmp_path / "blank.mp3")

    proj = client.post("/api/projects", json={"name": "RegTest 8 Blank OCR"}).json()
    pid = proj["id"]
    try:
        with blank.open("rb") as fb:
            assert client.post(f"/api/projects/{pid}/upload-image", files={"file": ("blank.png", fb, "image/png")}).status_code == 200
        with audio.open("rb") as fa:
            assert client.post(f"/api/projects/{pid}/upload-audio", files={"file": ("blank.mp3", fa, "audio/mpeg")}).status_code == 200

        r_proc = client.post(
            f"/api/projects/{pid}/process",
            json={"force_rerun": True, "background": False, "auto_export": True},
        )
        assert r_proc.status_code == 422
        state = client.get(f"/api/projects/{pid}").json()
        assert state["status"] == "error"
        assert state["exports"] == []
        assert any(s["stage"] == "image_analysis" and s["status"] == "failed" for s in state["pipeline_stages"])
        rep = client.get(f"/api/projects/{pid}/report").json()
        assert rep["failed_stage"] == "image_analysis"
        assert rep["rendering_status"] == "blocked"
    finally:
        client.delete(f"/api/projects/{pid}")


def test_9_llm_api_failure_falls_back_cleanly(tmp_path: Path):
    """TEST 9: Failing external LLM API triggers local NLP fallback without leaking keys or failing valid upload."""
    slide = _make_question_slide(["Q. Work W = F * d where F = 10 N, d = 3 m. Find W."], tmp_path / "work_llm.png")
    audio = _synth_speech_audio("Force F is 10 newtons and displacement d is 3 meters. Work W equals 10 times 3 equals 30 joules.", tmp_path / "work_llm.mp3")
    proj = client.post("/api/projects", json={"name": "RegTest 9 LLM Fallback"}).json()
    pid = proj["id"]
    try:
        with slide.open("rb") as fs:
            assert client.post(f"/api/projects/{pid}/upload-image", files={"file": ("work.png", fs, "image/png")}).status_code == 200
        with audio.open("rb") as fa:
            assert client.post(f"/api/projects/{pid}/upload-audio", files={"file": ("work.mp3", fa, "audio/mpeg")}).status_code == 200

        fake_secret = "sk-super-secret-do-not-leak-12345"
        with patch.object(settings, "LLM_API_KEY", fake_secret):
            with patch("app.processors.planner._call_llm_planner", side_effect=RuntimeError("Simulated HTTP 503 rate limit")):
                r_proc = client.post(
                    f"/api/projects/{pid}/process",
                    json={"force_rerun": True, "background": False, "auto_export": False},
                )
        assert r_proc.status_code == 200
        data = r_proc.json()
        assert data["status"] == "ready"
        assert data["annotation_plan"]["planner_mode"] == "local_nlp"
        assert len(data["annotation_plan"]["annotations"]) >= 2
        rep_text = json.dumps(client.get(f"/api/projects/{pid}/report").json())
        assert fake_secret not in rep_text
        assert fake_secret not in json.dumps(data)
    finally:
        client.delete(f"/api/projects/{pid}")


def test_10_empty_annotation_plan_blocks_export(tmp_path: Path):
    """TEST 10: Silent audio / zero valid annotations blocks export cleanly instead of silent static MP4."""
    slide = _make_question_slide(["Q. Define momentum of a body."], tmp_path / "silent_slide.png")
    silent_wav = tmp_path / "silence.wav"
    subprocess.run(
        [get_ffmpeg_bin(), "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "3", str(silent_wav)],
        capture_output=True,
        check=True,
    )
    proj = client.post("/api/projects", json={"name": "RegTest 10 Empty Plan"}).json()
    pid = proj["id"]
    try:
        with slide.open("rb") as fs:
            assert client.post(f"/api/projects/{pid}/upload-image", files={"file": ("s.png", fs, "image/png")}).status_code == 200
        with silent_wav.open("rb") as fa:
            assert client.post(f"/api/projects/{pid}/upload-audio", files={"file": ("silence.wav", fa, "audio/wav")}).status_code == 200

        r_proc = client.post(
            f"/api/projects/{pid}/process",
            json={"force_rerun": True, "background": False, "auto_export": True},
        )
        assert r_proc.status_code == 422
        state = client.get(f"/api/projects/{pid}").json()
        assert state["status"] == "error"
        assert state["exports"] == []

        # Even if user forces /export afterwards, backend must refuse silently exporting plain video
        r_exp = client.post(f"/api/projects/{pid}/export?sync=true", json={"resolution": "720p"})
        assert r_exp.status_code in (400, 422)
    finally:
        client.delete(f"/api/projects/{pid}")
