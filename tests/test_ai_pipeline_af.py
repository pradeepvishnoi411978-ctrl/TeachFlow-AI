import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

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
USER_HINGLISH_DIR = ROOT_DIR / "projects" / "a772e233c5" / "inputs"

client = TestClient(app)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _synth_mp3(text: str, out_mp3: Path) -> Path:
    aiff = out_mp3.with_suffix(".aiff")
    subprocess.run([shutil.which("say") or "/usr/bin/say", "-o", str(aiff), text], check=True)
    subprocess.run(
        [get_ffmpeg_bin(), "-y", "-i", str(aiff), "-c:a", "libmp3lame", "-q:a", "4", str(out_mp3), "-loglevel", "error"],
        check=True,
    )
    aiff.unlink(missing_ok=True)
    return out_mp3


def _make_slide(lines: list[str], out_png: Path) -> Path:
    img = np.full((720, 1280, 3), 248, dtype=np.uint8)
    y = 95
    for idx, line in enumerate(lines):
        cv2.putText(img, line, (75, y), cv2.FONT_HERSHEY_SIMPLEX, 0.90 if idx == 0 else 0.78, (25, 25, 30), 2, cv2.LINE_AA)
        y += 58
    cv2.imwrite(str(out_png), img)
    return out_png


def _measure_end_frame_diff(mp4_path: Path, slide_path: Path, t_sec: float) -> int:
    fr_out = mp4_path.with_suffix(".verify.png")
    subprocess.run(
        [get_ffmpeg_bin(), "-y", "-ss", f"{max(0.5, t_sec):.2f}", "-i", str(mp4_path), "-frames:v", "1", str(fr_out), "-loglevel", "error"],
        check=True,
    )
    fr = cv2.imread(str(fr_out))
    fr_out.unlink(missing_ok=True)
    assert fr is not None
    src = cv2.resize(cv2.imread(str(slide_path)), (fr.shape[1], fr.shape[0]))
    return int(np.sum(np.abs(fr.astype(np.int16) - src.astype(np.int16)).max(axis=2) > 25))


def _run_fresh_project(name: str, slide: Path, audio: Path, resolution: str = "720p"):
    proj = client.post("/api/projects", json={"name": name}).json()
    pid = proj["id"]
    with slide.open("rb") as fi:
        assert client.post(f"/api/projects/{pid}/upload-image", files={"file": (slide.name, fi, "image/png")}).status_code == 200
    with audio.open("rb") as fa:
        assert client.post(f"/api/projects/{pid}/upload-audio", files={"file": (audio.name, fa, "audio/mpeg")}).status_code == 200

    r = client.post(
        f"/api/projects/{pid}/process",
        json={"force_rerun": True, "background": False, "auto_export": True, "resolution": resolution, "fps": 30},
    )
    assert r.status_code == 200, r.text
    state = r.json()
    rep = client.get(f"/api/projects/{pid}/report").json()
    return pid, state, rep


@pytest.mark.skipif(settings.resolve_llm_config() is None, reason="Active LLM API key required for AI suite")
def test_a_to_f_real_ai_pipeline(tmp_path: Path):
    """Run TESTS A through F end-to-end against real NVIDIA Vision-LLM and Chunked Hinglish Whisper."""
    created_pids = []
    exported_files = []
    try:
        # TEST A: Differential Equation with real AI Vision-LLM reasoning
        slide_a = _make_slide(
            ["Solve: (e^x + e^-x) dy - (e^x - e^-x) dx = 0", "Find y in terms of x."],
            tmp_path / "test_a_diffeq.png",
        )
        aud_a = _synth_mp3(
            "Let us solve this differential equation. Move the second term to the right hand side so dy equals e power x minus e power minus x divided by e power x plus e power minus x into dx. "
            "Now integrate both sides. Putting denominator e power x plus e power minus x equal to u, numerator becomes du, so answer is y equals log of e power x plus e power minus x plus constant C.",
            tmp_path / "test_a_diffeq.mp3",
        )
        pid_a, st_a, rep_a = _run_fresh_project("Test_A_DiffEq", slide_a, aud_a)
        created_pids.append(pid_a)
        mp4_a = Path(st_a["exports"][0]["file_path"])
        exported_files.append(mp4_a)
        assert rep_a["ai_api_called"] is True
        assert rep_a["planner_mode"] == "llm"
        assert rep_a["explanation_step_count"] >= 2
        assert rep_a["stroke_count"] >= 20
        assert _measure_end_frame_diff(mp4_a, slide_a, st_a["transcript"]["duration"] - 1.0) > 1000

        # TEST B: Kinetic Energy MCQ
        slide_b = _make_slide(
            ["Q. A body of mass 4 kg moves with 5 m/s.", "Find kinetic energy K.", "a) 25 J", "b) 50 J", "c) 100 J", "d) 10 J"],
            tmp_path / "test_b_ke.png",
        )
        aud_b = _synth_mp3(
            "Mass m is 4 kilograms and velocity v is 5 meters per second. Find kinetic energy K. "
            "Options are 25 J, 50 J, 100 J, 10 J. Formula is K equals half m v squared, so K equals 0.5 times 4 times 25 equals 50 joules. Answer is option b.",
            tmp_path / "test_b_ke.mp3",
        )
        pid_b, st_b, rep_b = _run_fresh_project("Test_B_KE_MCQ", slide_b, aud_b)
        created_pids.append(pid_b)
        mp4_b = Path(st_b["exports"][0]["file_path"])
        exported_files.append(mp4_b)
        assert rep_b["ai_api_called"] is True
        assert rep_b["explanation_step_count"] >= 2
        assert "50" in (st_b["understanding"].get("final_answer") or "")
        assert _measure_end_frame_diff(mp4_b, slide_b, st_b["transcript"]["duration"] - 1.0) > 1000

        # TEST C: Previously failed Hinglish 93s smartboard recording (recovers 29.8s-90s & renders chalk notes)
        if (USER_HINGLISH_DIR / "question.png").exists() and (USER_HINGLISH_DIR / "narration.mp3").exists():
            pid_c, st_c, rep_c = _run_fresh_project(
                "Test_C_Hinglish_93s",
                USER_HINGLISH_DIR / "question.png",
                USER_HINGLISH_DIR / "narration.mp3",
            )
            created_pids.append(pid_c)
            mp4_c = Path(st_c["exports"][0]["file_path"])
            exported_files.append(mp4_c)
            assert rep_c["transcript_coverage_ratio"] >= 0.85, rep_c
            assert rep_c["ai_api_called"] is True
            assert rep_c["explanation_step_count"] >= 3
            assert rep_c["stroke_count"] >= 40
            assert "activatepro" not in (st_c["understanding"].get("question_text") or "").lower()

        # TEST D: Brand new Chemistry reaction enthalpy / Ideal Gas question (no manual developer prompt)
        slide_d = _make_slide(
            ["Q. Calculate moles n at P = 2 atm, V = 11.2 L, T = 273 K.", "Use R = 0.082 L atm / mol K."],
            tmp_path / "test_d_chem.png",
        )
        aud_d = _synth_mp3(
            "Let us solve this chemistry ideal gas problem. Pressure P is 2 atmospheres, volume V is 11.2 liters, temperature T is 273 Kelvin. "
            "Using P V equals n R T, number of moles n equals P V divided by R T, which equals 2 times 11.2 divided by 22.4, giving n equals 1 mole.",
            tmp_path / "test_d_chem.mp3",
        )
        pid_d, st_d, rep_d = _run_fresh_project("Test_D_Chemistry", slide_d, aud_d)
        created_pids.append(pid_d)
        mp4_d = Path(st_d["exports"][0]["file_path"])
        exported_files.append(mp4_d)
        assert rep_d["ai_api_called"] is True
        assert rep_d["explanation_step_count"] >= 2
        assert _measure_end_frame_diff(mp4_d, slide_d, st_d["transcript"]["duration"] - 0.8) > 800

        # TEST E & TEST F: Repeat upload D -> fresh job ID & fresh render; then immediate different upload B -> zero reuse!
        pid_e, st_e, rep_e = _run_fresh_project("Test_E_Repeat_Chem", slide_d, aud_d)
        created_pids.append(pid_e)
        mp4_e = Path(st_e["exports"][0]["file_path"])
        exported_files.append(mp4_e)
        assert rep_e["job_id"] != rep_d["job_id"]
        assert rep_e["image_sha256"] == rep_d["image_sha256"]

        pid_f, st_f, rep_f = _run_fresh_project("Test_F_Switch_Back", slide_b, aud_b)
        created_pids.append(pid_f)
        mp4_f = Path(st_f["exports"][0]["file_path"])
        exported_files.append(mp4_f)
        assert rep_f["job_id"] != rep_e["job_id"]
        assert rep_f["image_sha256"] != rep_e["image_sha256"]
        assert rep_f["output_sha256"] != rep_e["output_sha256"]
        assert "moles" not in json.dumps(st_f["annotation_plan"]["annotations"]).lower()

        print("\n=== TESTS A-F SUMMARY ===")
        for lbl, rep in [("A", rep_a), ("B", rep_b), ("D", rep_d), ("E", rep_e), ("F", rep_f)]:
            print(
                f"Test {lbl}: job={rep['job_id']} model={rep['ai_model_used']} api={rep['ai_api_called']} "
                f"cov={rep['transcript_coverage_ratio']} anns={rep['annotation_count']} steps={rep['explanation_step_count']} "
                f"strokes={rep['stroke_count']} out_sha={str(rep['output_sha256'])[:12]}"
            )
    finally:
        for mp in exported_files:
            mp.unlink(missing_ok=True)
        for pid in created_pids:
            client.delete(f"/api/projects/{pid}")
