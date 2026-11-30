import asyncio
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from app.config import settings
from app.models.schemas import (
    AnnotationItem,
    AudioTranscriptResult,
    ExportRecord,
    ExportSettings,
    ImageAnalysisResult,
    InputFileInfo,
    PipelineStageStatus,
    ProcessingReport,
    ProjectMetadata,
)
from app.processors.image_analyzer import analyze_image
from app.processors.planner import generate_physics_plan, layout_and_validate_plan
from app.processors.transcriber import transcribe_audio
from app.renderers.strokes import generate_annotation_strokes
from app.renderers.video_renderer import compute_target_resolution, render_video_mp4
from app.utils.media import (
    convert_pdf_to_png,
    download_from_url,
    get_ffprobe_bin,
    probe_audio_file,
    validate_image_file,
)

logger = logging.getLogger("teachflow.pipeline")

DEFAULT_STAGES = [
    ("upload", "Uploading files"),
    ("image_analysis", "Reading question image"),
    ("transcription", "Transcribing teacher audio"),
    ("understanding", "Understanding the explanation"),
    ("planning", "Planning handwritten annotations"),
    ("strokes", "Creating handwriting animations"),
    ("sync", "Synchronizing audio and writing"),
    ("render", "Rendering final video"),
    ("validate", "Validating final output"),
]


class _StaleJobError(RuntimeError):
    """Raised internally if a newer upload or processing job superseded the running job."""


class PipelineValidationError(ValueError):
    """Raised when a required pipeline stage fails validation (blocks empty MP4 export)."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(message)
        self.stage = stage


def _run_isolated_json(import_stmt: str, call_expr: str, arg: str, model_cls):
    """Run memory-heavy OCR/Whisper step in a short-lived subprocess so C++ memory is fully reclaimed on exit."""
    script = (
        "import sys; from pathlib import Path; "
        f"{import_stmt}; "
        f"res = {call_expr}; "
        "print('__JSON_START__'); "
        "print(res.model_dump_json())"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, arg],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or "__JSON_START__" not in proc.stdout:
        err = (proc.stderr or proc.stdout or "").strip()[-800:]
        raise RuntimeError(f"Isolated worker failed (exit {proc.returncode}): {err}")
    payload = proc.stdout.split("__JSON_START__", 1)[1].strip()
    return model_cls.model_validate_json(payload)


class ProjectService:
    def __init__(self) -> None:
        self._export_progress: Dict[str, dict] = {}
        self._active_jobs: Dict[str, str] = {}

    def _project_dir(self, project_id: str) -> Path:
        return settings.projects_dir / project_id

    def _project_json_path(self, project_id: str) -> Path:
        return self._project_dir(project_id) / "project.json"

    def _save_project(self, project: ProjectMetadata) -> ProjectMetadata:
        project.updated_at = datetime.utcnow().isoformat() + "Z"
        pdir = self._project_dir(project.id)
        pdir.mkdir(parents=True, exist_ok=True)
        self._project_json_path(project.id).write_text(
            project.model_dump_json(indent=2), encoding="utf-8"
        )
        return project

    def get_project(self, project_id: str) -> ProjectMetadata:
        jpath = self._project_json_path(project_id)
        if not jpath.exists():
            raise FileNotFoundError(f"Project '{project_id}' not found.")
        return ProjectMetadata.model_validate_json(jpath.read_text(encoding="utf-8"))

    def list_projects(self) -> List[ProjectMetadata]:
        items: List[ProjectMetadata] = []
        for pdir in settings.projects_dir.iterdir():
            jpath = pdir / "project.json"
            if pdir.is_dir() and jpath.exists():
                try:
                    items.append(ProjectMetadata.model_validate_json(jpath.read_text(encoding="utf-8")))
                except Exception:
                    continue
        items.sort(key=lambda p: p.updated_at, reverse=True)
        return items

    def delete_project(self, project_id: str) -> None:
        pdir = self._project_dir(project_id)
        if pdir.exists():
            shutil.rmtree(pdir)

    def create_project(
        self,
        name: str,
        description: str = "",
        is_original_assignment: bool = False,
    ) -> ProjectMetadata:
        pid = uuid.uuid4().hex[:10]
        stages = [
            PipelineStageStatus(stage=code, label=label, status="pending", progress=0.0)
            for code, label in DEFAULT_STAGES
        ]
        proj = ProjectMetadata(
            id=pid,
            name=name.strip() or f"Lesson {pid[:6]}",
            description=description.strip(),
            is_original_assignment=is_original_assignment,
            status="created",
            pipeline_stages=stages,
        )
        (self._project_dir(pid) / "inputs").mkdir(parents=True, exist_ok=True)
        return self._save_project(proj)

    def _fresh_stages(self, has_image: bool, has_audio: bool) -> List[PipelineStageStatus]:
        stages = [
            PipelineStageStatus(stage=code, label=label, status="pending", progress=0.0)
            for code, label in DEFAULT_STAGES
        ]
        if has_image and has_audio:
            stages[0].status = "completed"
            stages[0].progress = 100.0
            stages[0].message = "Question image & teacher audio validated."
        elif has_image or has_audio:
            stages[0].status = "running"
            stages[0].progress = 50.0
            stages[0].message = "Waiting for second input file..."
        return stages

    def _reset_derived_state(self, proj: ProjectMetadata, clear_image_analysis: bool, clear_transcript: bool) -> None:
        # Cancel any prior in-flight job id so stale async work cannot overwrite new uploads
        self._active_jobs[proj.id] = f"reset_{uuid.uuid4().hex[:8]}"
        self._export_progress.pop(proj.id, None)
        if clear_image_analysis:
            proj.image_analysis = None
        if clear_transcript:
            proj.transcript = None
        proj.active_job_id = None
        proj.understanding = None
        proj.annotation_plan = None
        proj.processing_report = None
        proj.exports = []
        proj.error_message = None
        proj.status = "created"
        proj.pipeline_stages = self._fresh_stages(proj.image is not None, proj.audio is not None)

    def _sha256_file(self, path_str: Optional[str]) -> Optional[str]:
        if not path_str:
            return None
        p = Path(path_str)
        if not p.exists() or not p.is_file():
            return None
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def _build_and_save_report(
        self,
        proj: ProjectMetadata,
        job_id: str,
        failed_stage: Optional[str] = None,
        rendering_status: str = "pending",
        output_path: Optional[str] = None,
        errors: Optional[List[str]] = None,
        warnings: Optional[List[str]] = None,
    ) -> ProcessingReport:
        plan = proj.annotation_plan
        anns = plan.annotations if plan else []
        stroke_count = sum(len(a.strokes) for a in anns)
        explanation_step_count = sum(
            1
            for a in anns
            if a.type in ("equation", "handwriting", "step", "final_answer", "diagram", "label")
            and a.content.strip() != "✓"
        )
        ocr_text = " ".join(b.text for b in proj.image_analysis.ocr_blocks if b.role != "watermark") if proj.image_analysis else ""
        tr = proj.transcript
        dur = tr.duration if tr else (proj.audio.duration or 0.0 if proj.audio else 0.0)
        cov_ratio = 0.0
        if tr and tr.segments and dur > 0:
            cov_end = tr.segments[-1].end
            cov_ratio = round(min(1.0, cov_end / dur), 3)

        llm_cfg = settings.resolve_llm_config()
        planner_mode = plan.planner_mode if plan else "local_nlp"
        ai_model_used = llm_cfg["model"] if (planner_mode == "llm" and llm_cfg) else "local_nlp_fallback"
        ai_api_called = planner_mode == "llm"

        err_list = list(errors or [])
        warn_list = list(warnings or [])
        if proj.understanding and proj.understanding.conflicts:
            for c in proj.understanding.conflicts:
                if c not in warn_list:
                    warn_list.append(c)
        if plan:
            for iss in plan.validation_issues:
                if iss.severity == "error" and iss.message not in err_list:
                    err_list.append(iss.message)
                elif iss.severity == "warning" and iss.message not in warn_list:
                    warn_list.append(iss.message)

        report = ProcessingReport(
            job_id=job_id,
            project_id=proj.id,
            image_sha256=self._sha256_file(proj.image.file_path if proj.image else None),
            audio_sha256=self._sha256_file(proj.audio.file_path if proj.audio else None),
            image_info=proj.image.model_dump() if proj.image else None,
            audio_info=proj.audio.model_dump() if proj.audio else None,
            ocr_status=proj.image_analysis.ocr_status if proj.image_analysis else "pending",
            ocr_block_count=len(proj.image_analysis.ocr_blocks) if proj.image_analysis else 0,
            ocr_text=ocr_text[:2000],
            transcript_segment_count=len(tr.segments) if tr else 0,
            audio_duration=dur,
            transcript_coverage_ratio=cov_ratio,
            annotation_count=len(anns),
            explanation_step_count=explanation_step_count,
            validation_issues=plan.validation_issues if plan else [],
            stroke_count=stroke_count,
            sync_score=plan.sync_score if plan else 0.0,
            planner_mode=planner_mode,
            ai_model_used=ai_model_used,
            ai_api_called=ai_api_called,
            rendering_status=rendering_status,
            output_path=output_path,
            output_sha256=self._sha256_file(output_path),
            failed_stage=failed_stage,
            errors=err_list,
            warnings=warn_list,
        )
        proj.processing_report = report
        rpath = self._project_dir(proj.id) / "processing_report.json"
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report

    def attach_image(
        self,
        project_id: str,
        src_path: Path,
        original_filename: str,
        mime_type: Optional[str] = None,
    ) -> ProjectMetadata:
        proj = self.get_project(project_id)
        inputs_dir = self._project_dir(project_id) / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        for old_img in inputs_dir.glob("question.*"):
            if old_img.is_file():
                old_img.unlink(missing_ok=True)
        ext = Path(original_filename).suffix.lower() or ".png"

        if ext == ".pdf":
            dest = inputs_dir / "question.png"
            convert_pdf_to_png(src_path, dest)
            mime_type = "image/png"
        else:
            dest = inputs_dir / f"question{ext}"
            if src_path != dest:
                shutil.copy2(src_path, dest)

        meta = validate_image_file(dest)
        proj.image = InputFileInfo(
            filename=original_filename,
            file_path=str(dest),
            size_bytes=meta["size_bytes"],
            mime_type=mime_type or "image/png",
            width=meta["width"],
            height=meta["height"],
        )
        self._reset_derived_state(proj, clear_image_analysis=True, clear_transcript=False)
        return self._save_project(proj)

    def attach_audio(
        self,
        project_id: str,
        src_path: Path,
        original_filename: str,
        mime_type: Optional[str] = None,
    ) -> ProjectMetadata:
        proj = self.get_project(project_id)
        inputs_dir = self._project_dir(project_id) / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        for old_aud in inputs_dir.glob("narration.*"):
            if old_aud.is_file():
                old_aud.unlink(missing_ok=True)
        ext = Path(original_filename).suffix.lower() or ".mp3"
        dest = inputs_dir / f"narration{ext}"
        if src_path != dest:
            shutil.copy2(src_path, dest)
        meta = probe_audio_file(dest)
        proj.audio = InputFileInfo(
            filename=original_filename,
            file_path=str(dest),
            size_bytes=meta["size_bytes"],
            mime_type=mime_type or "audio/mpeg",
            duration=meta["duration"],
            sample_rate=meta["sample_rate"],
            channels=meta["channels"],
        )
        self._reset_derived_state(proj, clear_image_analysis=False, clear_transcript=True)
        return self._save_project(proj)

    def remove_input(self, project_id: str, kind: str) -> ProjectMetadata:
        proj = self.get_project(project_id)
        if kind == "image":
            if proj.image and Path(proj.image.file_path).exists():
                Path(proj.image.file_path).unlink(missing_ok=True)
            proj.image = None
            self._reset_derived_state(proj, clear_image_analysis=True, clear_transcript=False)
        elif kind == "audio":
            if proj.audio and Path(proj.audio.file_path).exists():
                Path(proj.audio.file_path).unlink(missing_ok=True)
            proj.audio = None
            self._reset_derived_state(proj, clear_image_analysis=False, clear_transcript=True)
        return self._save_project(proj)

    async def import_from_gdrive(
        self,
        project_id: str,
        slide_url: Optional[str] = None,
        audio_url: Optional[str] = None,
    ) -> ProjectMetadata:
        inputs_dir = self._project_dir(project_id) / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        if slide_url:
            tmp_img = inputs_dir / "gdrive_slide.png"
            await download_from_url(slide_url, tmp_img)
            self.attach_image(project_id, tmp_img, "gdrive_question_slide.png", "image/png")
        if audio_url:
            tmp_aud = inputs_dir / "gdrive_audio.mp3"
            await download_from_url(audio_url, tmp_aud)
            self.attach_audio(project_id, tmp_aud, "gdrive_teacher_narration.mp3", "audio/mpeg")
        return self.get_project(project_id)

    def load_original_assignment_project(self) -> ProjectMetadata:
        slide_path = settings.assets_dir / "original" / "question_slide.png"
        audio_path = settings.assets_dir / "original" / "teacher_narration.mp3"
        if not slide_path.exists() or not audio_path.exists():
            raise FileNotFoundError(
                "Original assignment files were not found in assets/original/. Please upload them manually."
            )
        proj = self.create_project(
            name="PW Assignment — Distance Between Two Points",
            description="Official Physics Wallah question slide & original teacher narration audio.",
            is_original_assignment=True,
        )
        self.attach_image(proj.id, slide_path, "question_slide.png", "image/png")
        self.attach_audio(proj.id, audio_path, "teacher_narration.mp3", "audio/mpeg")
        return self.get_project(proj.id)

    def _assert_job_active(self, project_id: str, job_id: str) -> None:
        current = self._active_jobs.get(project_id)
        if current is not None and current != job_id:
            raise _StaleJobError(f"Job {job_id} superseded by {current}")

    def _ensure_stages(self, proj: ProjectMetadata) -> None:
        existing = {s.stage: s for s in proj.pipeline_stages}
        rebuilt: List[PipelineStageStatus] = []
        for code, label in DEFAULT_STAGES:
            if code in existing:
                st = existing[code]
                st.label = label
                rebuilt.append(st)
            else:
                rebuilt.append(PipelineStageStatus(stage=code, label=label, status="pending", progress=0.0))
        proj.pipeline_stages = rebuilt

    def _set_stage(
        self,
        proj: ProjectMetadata,
        stage_code: str,
        status: str,
        progress: float,
        message: str = "",
        error: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> None:
        if job_id:
            self._assert_job_active(proj.id, job_id)
        self._ensure_stages(proj)
        for st in proj.pipeline_stages:
            if st.stage == stage_code:
                st.status = status
                st.progress = progress
                st.message = message
                st.error = error
                break
        self._save_project(proj)

    def _verify_rendered_mp4(self, mp4_path: Path) -> Dict[str, str]:
        if not mp4_path.exists() or mp4_path.stat().st_size < 10_000:
            raise PipelineValidationError("validate", "Rendered MP4 file is missing or empty.")
        res = subprocess.run(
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
            check=False,
        )
        if res.returncode != 0:
            raise PipelineValidationError("validate", f"FFprobe validation failed: {res.stderr.strip()}")
        meta = json.loads(res.stdout or "{}")
        codecs = {s.get("codec_type"): s.get("codec_name") for s in meta.get("streams", [])}
        if "video" not in codecs or "audio" not in codecs:
            raise PipelineValidationError(
                "validate", f"Output MP4 missing required stream(s): {codecs}"
            )
        dur = float(meta.get("format", {}).get("duration") or 0.0)
        if dur < 0.2:
            raise PipelineValidationError("validate", f"Rendered MP4 duration is too short ({dur:.2f}s).")
        return {"video_codec": str(codecs["video"]), "audio_codec": str(codecs["audio"]), "duration": f"{dur:.2f}"}

    async def run_pipeline(
        self,
        project_id: str,
        force_rerun: bool = False,
        auto_export: bool = False,
        export_cfg: Optional[ExportSettings] = None,
    ) -> ProjectMetadata:
        """Execute mandatory 9-stage analysis, planning, stroke compilation, and optional MP4 export."""
        proj = self.get_project(project_id)
        if not proj.image or not proj.audio:
            raise ValueError("Both a question image and teacher narration audio are required before processing.")

        job_id = uuid.uuid4().hex[:12]
        self._active_jobs[project_id] = job_id
        proj.active_job_id = job_id
        proj.status = "processing"
        proj.error_message = None
        proj.exports = []
        self._ensure_stages(proj)
        for st in proj.pipeline_stages:
            if st.stage == "upload":
                st.status = "completed"
                st.progress = 100.0
                st.message = "Image and teacher audio validated."
                st.error = None
            elif force_rerun or st.status == "failed" or st.stage in ("understanding", "planning", "strokes", "sync", "render", "validate"):
                st.status = "pending"
                st.progress = 0.0
                st.message = ""
                st.error = None
        self._save_project(proj)

        active_stage = "image_analysis"
        try:
            # Stage 2: Reading question image (OCR & layout)
            if force_rerun or proj.image_analysis is None:
                self._set_stage(proj, "image_analysis", "running", 25.0, "Reading slide layout & OCR text...", job_id=job_id)
                if os.getenv("RENDER"):
                    img_res = await asyncio.to_thread(
                        _run_isolated_json,
                        "from app.processors.image_analyzer import analyze_image",
                        "analyze_image(Path(sys.argv[1]))",
                        proj.image.file_path,
                        ImageAnalysisResult,
                    )
                else:
                    img_res = await asyncio.to_thread(analyze_image, Path(proj.image.file_path))
                self._assert_job_active(project_id, job_id)
                proj = self.get_project(project_id)
                proj.image_analysis = img_res
                if img_res.ocr_status == "empty":
                    raise PipelineValidationError(
                        "image_analysis",
                        "Handwritten annotations could not be generated: no readable question text was extracted from the uploaded image. Please check image clarity and retry.",
                    )
                self._set_stage(
                    proj,
                    "image_analysis",
                    "completed",
                    100.0,
                    f"Extracted {len(img_res.ocr_blocks)} text blocks ({img_res.ocr_status}).",
                    job_id=job_id,
                )
            else:
                if proj.image_analysis.ocr_status == "empty":
                    raise PipelineValidationError(
                        "image_analysis",
                        "Handwritten annotations could not be generated: image OCR found no readable text. Please replace the image or retry.",
                    )
                self._set_stage(proj, "image_analysis", "completed", 100.0, "Verified slide OCR analysis.", job_id=job_id)

            # Stage 3: Transcribing teacher audio
            active_stage = "transcription"
            if force_rerun or proj.transcript is None:
                self._set_stage(proj, "transcription", "running", 20.0, "Decoding and transcribing teacher audio...", job_id=job_id)
                if os.getenv("RENDER"):
                    tr_res = await asyncio.to_thread(
                        _run_isolated_json,
                        "from app.processors.transcriber import transcribe_audio",
                        "transcribe_audio(Path(sys.argv[1]))",
                        proj.audio.file_path,
                        AudioTranscriptResult,
                    )
                else:
                    tr_res = await asyncio.to_thread(transcribe_audio, Path(proj.audio.file_path))
                self._assert_job_active(project_id, job_id)
                proj = self.get_project(project_id)
                proj.transcript = tr_res
                if not tr_res.segments or len(tr_res.full_text.split()) < 3:
                    raise PipelineValidationError(
                        "transcription",
                        "Handwritten annotations could not be generated: no intelligible teacher speech was detected in the uploaded audio. Please check your audio recording and retry.",
                    )
                self._set_stage(
                    proj,
                    "transcription",
                    "completed",
                    100.0,
                    f"Transcribed {len(tr_res.segments)} segments ({tr_res.alignment_mode}-aligned, {tr_res.duration:.1f}s).",
                    job_id=job_id,
                )
            else:
                if not proj.transcript.segments or len(proj.transcript.full_text.split()) < 3:
                    raise PipelineValidationError(
                        "transcription",
                        "Handwritten annotations could not be generated: audio transcript has no usable speech.",
                    )
                self._set_stage(proj, "transcription", "completed", 100.0, f"Verified {len(proj.transcript.segments)} transcript segments.", job_id=job_id)

            # Stages 4 & 5: Understanding explanation + Planning annotations
            active_stage = "understanding"
            self._set_stage(proj, "understanding", "running", 40.0, "Analyzing question image & teacher narration...", job_id=job_id)
            self._set_stage(proj, "planning", "running", 25.0, "Planning synchronized handwritten steps...", job_id=job_id)
            proj = self.get_project(project_id)
            understanding, plan = await generate_physics_plan(
                project_id=project_id,
                image_analysis=proj.image_analysis,
                transcript=proj.transcript,
                image_path=Path(proj.image.file_path),
            )
            self._assert_job_active(project_id, job_id)
            proj = self.get_project(project_id)
            proj.understanding = understanding

            if not understanding.question_text and not understanding.solution_steps and not plan.annotations:
                raise PipelineValidationError(
                    "understanding",
                    "Handwritten annotations could not be generated for this question. The explanation could not be structured from the slide and audio. Please retry processing.",
                )

            self._set_stage(
                proj,
                "understanding",
                "completed",
                100.0,
                f"Identified topic: {understanding.topic}.",
                job_id=job_id,
            )

            active_stage = "planning"
            explanation_steps = [
                a for a in plan.annotations
                if a.type in ("equation", "handwriting", "step", "final_answer", "diagram", "label")
                and a.content.strip() != "✓"
            ]
            total_strokes = sum(len(a.strokes) for a in plan.annotations)
            if (
                len(plan.annotations) == 0
                or any(i.severity == "error" and i.code == "NO_ANNOTATIONS" for i in plan.validation_issues)
                or (proj.transcript.duration > 15.0 and (len(explanation_steps) == 0 or len(plan.annotations) < 2))
            ):
                proj.annotation_plan = plan
                raise PipelineValidationError(
                    "planning",
                    "Handwritten annotations could not be generated for this question: insufficient explanation steps or equations were planned for the audio duration. Please retry processing.",
                )

            self._set_stage(
                proj,
                "planning",
                "completed",
                100.0,
                f"Planned {len(plan.annotations)} annotations ({len(explanation_steps)} explanation steps, {plan.planner_mode}).",
                job_id=job_id,
            )

            # Stage 6: Creating handwriting animations (verify stroke paths exist)
            active_stage = "strokes"
            self._set_stage(proj, "strokes", "running", 50.0, "Generating progressive digital-pen strokes...", job_id=job_id)
            if total_strokes == 0 or (proj.transcript.duration > 15.0 and total_strokes < 8):
                proj.annotation_plan = plan
                raise PipelineValidationError(
                    "strokes",
                    f"Annotation strokes were insufficient ({total_strokes} strokes) to animate a meaningful explanation. Please retry processing.",
                )
            self._set_stage(
                proj,
                "strokes",
                "completed",
                100.0,
                f"Created {total_strokes} animated marker strokes.",
                job_id=job_id,
            )

            # Stage 7: Synchronizing audio and writing
            active_stage = "sync"
            self._set_stage(proj, "sync", "running", 65.0, "Validating timestamp sync & layout boundaries...", job_id=job_id)
            proj.annotation_plan = plan
            self._set_stage(
                proj,
                "sync",
                "completed",
                100.0,
                f"Synced {len(plan.annotations)} steps ({int(plan.sync_score * 100)}% score).",
                job_id=job_id,
            )

            self._build_and_save_report(
                proj,
                job_id=job_id,
                rendering_status="pending" if not auto_export else "queued",
            )
            proj.status = "ready"
            self._save_project(proj)

            if auto_export:
                active_stage = "render"
                cfg = export_cfg or ExportSettings(resolution="1080p", fps=30, show_pen_cursor=False)
                await self.export_mp4(project_id, cfg, job_id=job_id)

            return self.get_project(project_id)

        except _StaleJobError:
            logger.info("Aborted superseded pipeline job %s for project %s", job_id, project_id)
            return self.get_project(project_id)
        except Exception as exc:
            fail_stage = exc.stage if isinstance(exc, PipelineValidationError) else active_stage
            logger.warning("Pipeline failed at stage=%s project=%s job=%s: %s", fail_stage, project_id, job_id, exc)
            try:
                self._assert_job_active(project_id, job_id)
                proj = self.get_project(project_id)
                proj.status = "error"
                proj.error_message = str(exc)
                self._ensure_stages(proj)
                for st in proj.pipeline_stages:
                    if st.stage == fail_stage or st.status == "running":
                        st.status = "failed"
                        st.error = str(exc)
                self._build_and_save_report(
                    proj,
                    job_id=job_id,
                    failed_stage=fail_stage,
                    rendering_status="blocked",
                    errors=[str(exc)],
                )
                self._save_project(proj)
            except _StaleJobError:
                pass
            raise

    def update_annotations(self, project_id: str, annotations: List[AnnotationItem]) -> ProjectMetadata:
        proj = self.get_project(project_id)
        if not proj.image_analysis or not proj.transcript:
            raise ValueError("Project must complete image analysis and transcription first.")
        for a in annotations:
            a.speech_chunks = None
        next_version = (proj.annotation_plan.version + 1) if proj.annotation_plan else 1
        plan = layout_and_validate_plan(
            project_id=project_id,
            annotations=annotations,
            image_analysis=proj.image_analysis,
            transcript=proj.transcript,
            planner_mode=proj.annotation_plan.planner_mode if proj.annotation_plan else "local_nlp",
            version=next_version,
            preserve_manual_positions=True,
        )
        proj.annotation_plan = plan
        return self._save_project(proj)

    def regenerate_single_annotation(self, project_id: str, ann_id: str) -> ProjectMetadata:
        proj = self.get_project(project_id)
        if not proj.annotation_plan or not proj.image_analysis or not proj.transcript:
            raise ValueError("Annotation plan not found.")
        anns = list(proj.annotation_plan.annotations)
        target = next((a for a in anns if a.id == ann_id), None)
        if not target:
            raise FileNotFoundError(f"Annotation '{ann_id}' not found.")
        target.strokes = generate_annotation_strokes(target, aspect_ratio=proj.image_analysis.aspect_ratio)
        return self.update_annotations(project_id, anns)

    def get_export_status(self, project_id: str) -> dict:
        return self._export_progress.get(
            project_id, {"status": "idle", "progress": 0.0, "message": "", "error": None}
        )

    async def export_mp4(
        self,
        project_id: str,
        export_cfg: ExportSettings,
        job_id: Optional[str] = None,
    ) -> ExportRecord:
        proj = self.get_project(project_id)
        if not proj.image or not proj.audio or not proj.annotation_plan or not proj.transcript:
            raise PipelineValidationError("render", "Project must be processed before exporting MP4.")

        anns = proj.annotation_plan.annotations
        total_strokes = sum(len(a.strokes) for a in anns)
        explanation_steps = [
            a for a in anns
            if a.type in ("equation", "handwriting", "step", "final_answer", "diagram", "label")
            and a.content.strip() != "✓"
        ]
        if len(anns) == 0 or total_strokes == 0 or (proj.transcript.duration > 15.0 and len(explanation_steps) == 0):
            raise PipelineValidationError(
                "planning",
                "Cannot export annotated video: insufficient handwritten explanation steps or strokes exist. Please retry processing.",
            )

        active_job = job_id or proj.active_job_id or uuid.uuid4().hex[:12]
        if job_id:
            self._assert_job_active(project_id, job_id)

        export_id = uuid.uuid4().hex[:8]
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in proj.name)[:40].strip("_")
        filename = f"{safe_name or project_id}_{export_id}.mp4"
        out_path = settings.exports_dir / filename

        self._export_progress[project_id] = {
            "status": "running",
            "progress": 1.0,
            "message": "Initializing FFmpeg video pipeline...",
            "error": None,
        }
        proj.status = "exporting"
        self._set_stage(proj, "render", "running", 10.0, "Rendering progressive strokes to MP4...", job_id=job_id)

        def on_progress(pct: float, msg: str) -> None:
            self._export_progress[project_id] = {
                "status": "running",
                "progress": pct,
                "message": msg,
                "error": None,
            }

        try:
            await asyncio.to_thread(
                render_video_mp4,
                Path(proj.image.file_path),
                Path(proj.audio.file_path),
                proj.annotation_plan,
                proj.transcript.duration,
                out_path,
                export_cfg,
                on_progress,
                lambda: bool(job_id and self._active_jobs.get(project_id) not in (None, job_id)),
            )
            if job_id:
                self._assert_job_active(project_id, job_id)

            proj = self.get_project(project_id)
            self._set_stage(proj, "render", "completed", 100.0, "MP4 frame encoding complete.", job_id=job_id)

            # Stage 9: Validating final output
            self._set_stage(proj, "validate", "running", 60.0, "Verifying video/audio streams with FFprobe...", job_id=job_id)
            probe_info = await asyncio.to_thread(self._verify_rendered_mp4, out_path)

            out_w, out_h = compute_target_resolution(Path(proj.image.file_path), export_cfg.resolution)
            record = ExportRecord(
                export_id=export_id,
                filename=filename,
                file_path=str(out_path),
                resolution=f"{out_w}x{out_h}",
                fps=export_cfg.fps,
                duration=proj.transcript.duration,
                file_size_bytes=out_path.stat().st_size,
                created_at=datetime.utcnow().isoformat() + "Z",
            )
            proj = self.get_project(project_id)
            proj.exports.insert(0, record)
            self._set_stage(
                proj,
                "validate",
                "completed",
                100.0,
                f"Verified {probe_info['video_codec']}/{probe_info['audio_codec']} ({out_w}x{out_h}).",
                job_id=job_id,
            )
            self._build_and_save_report(
                proj,
                job_id=active_job,
                rendering_status="completed",
                output_path=str(out_path),
            )
            proj.status = "exported"
            self._save_project(proj)
            self._export_progress[project_id] = {
                "status": "completed",
                "progress": 100.0,
                "message": "Export complete",
                "error": None,
                "export_id": export_id,
            }
            return record
        except Exception as exc:
            out_path.unlink(missing_ok=True)
            self._export_progress[project_id] = {
                "status": "failed",
                "progress": 0.0,
                "message": "Export validation failed",
                "error": str(exc),
            }
            try:
                proj = self.get_project(project_id)
                fail_stage = exc.stage if isinstance(exc, PipelineValidationError) else "render"
                proj.status = "error"
                proj.error_message = str(exc)
                self._set_stage(proj, fail_stage, "failed", 0.0, error=str(exc))
                self._build_and_save_report(
                    proj,
                    job_id=active_job,
                    failed_stage=fail_stage,
                    rendering_status="failed",
                    errors=[str(exc)],
                )
                self._save_project(proj)
            except Exception:
                pass
            raise


project_service = ProjectService()
