import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402
from app.models.schemas import AnnotationItem  # noqa: E402
from app.renderers.strokes import generate_annotation_strokes  # noqa: E402
from app.utils.media import get_ffprobe_bin  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
ORIG_SLIDE = ROOT_DIR / "assets" / "original" / "question_slide.png"
ORIG_AUDIO = ROOT_DIR / "assets" / "original" / "teacher_narration.mp3"

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["ffmpeg_available"] is True
    assert data["status"] == "ok"


def test_upload_validation_errors():
    p = client.post("/api/projects", json={"name": "Validation Test"}).json()
    pid = p["id"]
    try:
        # Invalid image extension
        bad_img = client.post(
            f"/api/projects/{pid}/upload-image",
            files={"file": ("bad.txt", b"not an image", "text/plain")},
        )
        assert bad_img.status_code == 400

        # Invalid audio extension
        bad_aud = client.post(
            f"/api/projects/{pid}/upload-audio",
            files={"file": ("bad.pdf", b"not audio", "application/pdf")},
        )
        assert bad_aud.status_code == 400

        # Process without inputs
        proc = client.post(f"/api/projects/{pid}/process", json={"background": False})
        assert proc.status_code == 400
    finally:
        client.delete(f"/api/projects/{pid}")


def test_stroke_generation_all_types():
    types = [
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
    ]
    for idx, t in enumerate(types, start=1):
        ann = AnnotationItem(
            id=f"t{idx}",
            type=t,
            content="d = √(3^2 + 4^2)" if t in ("equation", "final_answer") else "Sample",
            start=1.0,
            end=3.0,
            x=0.3,
            y=0.3,
            width=0.3,
            height=0.06,
            order=idx,
        )
        strokes = generate_annotation_strokes(ann, aspect_ratio=16 / 9)
        assert len(strokes) > 0, f"No strokes generated for type {t}"
        for st in strokes:
            assert len(st.points) >= 2
            assert 0.0 <= st.t_start <= st.t_end <= 3.01


@pytest.mark.skipif(
    not (ORIG_SLIDE.exists() and ORIG_AUDIO.exists()),
    reason="Original assignment assets not present",
)
def test_end_to_end_original_assignment_pipeline_edit_and_export():
    # 1. Create project & upload original assignment files via HTTP API
    proj = client.post(
        "/api/projects",
        json={"name": "QA PW Assignment E2E", "description": "Automated QA test"},
    ).json()
    pid = proj["id"]

    try:
        with ORIG_SLIDE.open("rb") as f:
            r_img = client.post(
                f"/api/projects/{pid}/upload-image",
                files={"file": ("question_slide.png", f, "image/png")},
            )
            assert r_img.status_code == 200
            assert r_img.json()["image"]["width"] == 1280
            assert r_img.json()["image"]["height"] == 720

        with ORIG_AUDIO.open("rb") as f:
            r_aud = client.post(
                f"/api/projects/{pid}/upload-audio",
                files={"file": ("teacher_narration.mp3", f, "audio/mpeg")},
            )
            assert r_aud.status_code == 200
            assert r_aud.json()["audio"]["duration"] > 65.0

        # 2. Run full processing pipeline synchronously
        r_proc = client.post(
            f"/api/projects/{pid}/process",
            json={"force_rerun": True, "background": False},
        )
        assert r_proc.status_code == 200
        processed = r_proc.json()
        assert processed["status"] == "ready"

        # Verify OCR
        ocr_texts = [b["text"] for b in processed["image_analysis"]["ocr_blocks"]]
        assert any("distance" in t.lower() for t in ocr_texts)
        assert len(processed["image_analysis"]["blank_zones"]) >= 1

        # Verify Whisper transcript & word timestamps
        tr = processed["transcript"]
        assert tr["alignment_mode"] == "word"
        assert "under root" in tr["full_text"].lower()
        assert len(tr["waveform"]) == 360

        # Verify Physics understanding & AnnotationPlan validation
        plan = processed["annotation_plan"]
        assert plan["sync_score"] >= 0.85
        assert len(plan["annotations"]) >= 7
        dur = tr["duration"]
        for a in plan["annotations"]:
            assert 0.0 <= a["start"] < a["end"] <= dur + 0.01
            assert len(a["strokes"]) > 0

        # 3. Test manual annotation edit + save + single regenerate
        edited = list(plan["annotations"])
        edited[2]["content"] = "Given: A(1, 2) and B(4, 6)"
        edited[2]["x"] = 0.30
        r_upd = client.put(f"/api/projects/{pid}/annotations", json={"annotations": edited})
        assert r_upd.status_code == 200
        assert r_upd.json()["annotation_plan"]["version"] == 2

        r_reg = client.post(f"/api/projects/{pid}/annotations/{edited[2]['id']}/regenerate")
        assert r_reg.status_code == 200

        # 4. Export real MP4 video synchronously (720p for fast CI test, 1080p generated for submission)
        r_exp = client.post(
            f"/api/projects/{pid}/export?sync=true",
            json={"resolution": "720p", "fps": 30, "show_pen_cursor": True},
        )
        assert r_exp.status_code == 200
        rec = r_exp.json()["record"]
        mp4_path = Path(rec["file_path"])
        assert mp4_path.exists()
        assert mp4_path.stat().st_size > 100_000

        # Verify MP4 streams with ffprobe
        probe = subprocess.run(
            [
                get_ffprobe_bin(),
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(mp4_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        meta = json.loads(probe.stdout)
        codecs = {s["codec_type"]: s["codec_name"] for s in meta["streams"]}
        assert codecs.get("video") == "h264"
        assert codecs.get("audio") == "aac"

        # 5. Verify HTTP download endpoint
        r_dl = client.get(f"/api/projects/{pid}/exports/{rec['export_id']}/download?download=1")
        assert r_dl.status_code == 200
        assert "video/mp4" in r_dl.headers["content-type"]
        assert len(r_dl.content) == mp4_path.stat().st_size

        # Clean up test export file
        mp4_path.unlink(missing_ok=True)
    finally:
        client.delete(f"/api/projects/{pid}")
