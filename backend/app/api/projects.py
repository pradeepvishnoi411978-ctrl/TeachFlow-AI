import shutil
import tempfile
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.config import ROOT_DIR, settings
from app.models.schemas import AnnotationItem, ExportSettings
from app.services.project_service import PipelineValidationError, project_service
from app.utils.media import get_ffmpeg_bin

router = APIRouter(prefix="/api", tags=["TeachFlow AI"])


class CreateProjectRequest(BaseModel):
    name: str
    description: str = ""


class GDriveImportRequest(BaseModel):
    slide_url: Optional[str] = None
    audio_url: Optional[str] = None


class ProcessRequest(BaseModel):
    force_rerun: bool = False
    background: bool = True
    auto_export: bool = False
    resolution: str = "1080p"
    fps: int = 30
    show_pen_cursor: bool = False


class UpdateAnnotationsRequest(BaseModel):
    annotations: List[AnnotationItem]


@router.get("/health")
def health_check():
    ffmpeg_ok = True
    ffmpeg_err = None
    try:
        get_ffmpeg_bin()
    except Exception as exc:
        ffmpeg_ok = False
        ffmpeg_err = str(exc)

    llm_cfg = settings.resolve_llm_config()
    disk = shutil.disk_usage(ROOT_DIR)
    orig_dir = settings.assets_dir / "original"
    has_original_assets = (orig_dir / "question_slide.png").exists() and (
        orig_dir / "teacher_narration.mp3"
    ).exists()

    return {
        "status": "ok" if ffmpeg_ok else "degraded",
        "ffmpeg_available": ffmpeg_ok,
        "ffmpeg_error": ffmpeg_err,
        "whisper_model": settings.WHISPER_MODEL,
        "llm_configured": llm_cfg is not None,
        "llm_provider": llm_cfg["provider"] if llm_cfg else "local_nlp_fallback",
        "free_disk_gb": round(disk.free / (1024**3), 2),
        "has_original_assets": has_original_assets,
    }


@router.get("/projects")
def list_projects():
    return project_service.list_projects()


@router.post("/projects")
def create_project(req: CreateProjectRequest):
    return project_service.create_project(req.name, req.description)


@router.post("/projects/load-assignment")
def load_assignment_project():
    try:
        return project_service.load_original_assignment_project()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/projects/{project_id}")
def get_project(project_id: str):
    try:
        return project_service.get_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/projects/{project_id}")
def delete_project(project_id: str):
    project_service.delete_project(project_id)
    return {"deleted": True, "project_id": project_id}


@router.post("/projects/{project_id}/upload-image")
async def upload_image(project_id: str, file: UploadFile = File(...)):
    try:
        project_service.get_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    suffix = Path(file.filename or "upload.png").suffix or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(await file.read())

    try:
        return project_service.attach_image(
            project_id, tmp_path, file.filename or "question.png", file.content_type
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@router.post("/projects/{project_id}/upload-audio")
async def upload_audio(project_id: str, file: UploadFile = File(...)):
    try:
        project_service.get_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    suffix = Path(file.filename or "narration.mp3").suffix or ".mp3"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(await file.read())

    try:
        return project_service.attach_audio(
            project_id, tmp_path, file.filename or "narration.mp3", file.content_type
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@router.delete("/projects/{project_id}/inputs/{kind}")
def remove_input(project_id: str, kind: str):
    if kind not in ("image", "audio"):
        raise HTTPException(status_code=400, detail="Input kind must be 'image' or 'audio'.")
    try:
        return project_service.remove_input(project_id, kind)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/projects/{project_id}/import-gdrive")
async def import_gdrive(project_id: str, req: GDriveImportRequest):
    if not req.slide_url and not req.audio_url:
        raise HTTPException(status_code=400, detail="Provide slide_url or audio_url.")
    try:
        return await project_service.import_from_gdrive(project_id, req.slide_url, req.audio_url)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/projects/{project_id}/media/{kind}")
def serve_media(project_id: str, kind: str):
    try:
        proj = project_service.get_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if kind == "image":
        if not proj.image or not Path(proj.image.file_path).exists():
            raise HTTPException(status_code=404, detail="Project image not found.")
        return FileResponse(
            proj.image.file_path,
            media_type=proj.image.mime_type or "image/png",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )
    if kind == "audio":
        if not proj.audio or not Path(proj.audio.file_path).exists():
            raise HTTPException(status_code=404, detail="Project audio not found.")
        return FileResponse(
            proj.audio.file_path,
            media_type=proj.audio.mime_type or "audio/mpeg",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )
    raise HTTPException(status_code=400, detail="Kind must be 'image' or 'audio'.")


async def _run_pipeline_background(
    project_id: str,
    force_rerun: bool,
    auto_export: bool,
    cfg: ExportSettings,
) -> None:
    try:
        await project_service.run_pipeline(
            project_id,
            force_rerun=force_rerun,
            auto_export=auto_export,
            export_cfg=cfg,
        )
    except Exception:
        # Failure state, stage error, and processing_report.json are persisted inside run_pipeline
        pass


@router.post("/projects/{project_id}/process")
async def process_project(project_id: str, req: ProcessRequest, background_tasks: BackgroundTasks):
    try:
        proj = project_service.get_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not proj.image or not proj.audio:
        raise HTTPException(
            status_code=400, detail="Upload both question image and narration audio before processing."
        )

    cfg = ExportSettings(
        resolution=req.resolution if req.resolution in ("1080p", "720p", "native") else "1080p",
        fps=req.fps,
        show_pen_cursor=req.show_pen_cursor,
    )

    if req.background:
        proj.status = "processing"
        project_service._save_project(proj)
        background_tasks.add_task(
            _run_pipeline_background,
            project_id,
            req.force_rerun,
            req.auto_export,
            cfg,
        )
        return {"started": True, "project_id": project_id, "status": "processing"}
    try:
        return await project_service.run_pipeline(
            project_id,
            force_rerun=req.force_rerun,
            auto_export=req.auto_export,
            export_cfg=cfg,
        )
    except PipelineValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={"stage": exc.stage, "message": str(exc)},
        ) from exc


@router.put("/projects/{project_id}/annotations")
def update_annotations(project_id: str, req: UpdateAnnotationsRequest):
    try:
        return project_service.update_annotations(project_id, req.annotations)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/projects/{project_id}/annotations/{ann_id}/regenerate")
def regenerate_annotation(project_id: str, ann_id: str):
    try:
        return project_service.regenerate_single_annotation(project_id, ann_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/projects/{project_id}/export")
async def export_project_video(
    project_id: str,
    cfg: ExportSettings,
    background_tasks: BackgroundTasks,
    sync: bool = Query(default=False),
):
    try:
        proj = project_service.get_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not proj.annotation_plan or not proj.image or not proj.audio:
        raise HTTPException(status_code=400, detail="Project must finish processing before exporting.")
    anns = proj.annotation_plan.annotations
    if len(anns) == 0 or sum(len(a.strokes) for a in anns) == 0:
        raise HTTPException(
            status_code=422,
            detail="Cannot export annotated video with zero handwritten annotations or strokes. Please retry processing.",
        )

    if sync:
        try:
            record = await project_service.export_mp4(project_id, cfg)
            return {"started": False, "record": record}
        except (PipelineValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    project_service._export_progress[project_id] = {
        "status": "running",
        "progress": 1.0,
        "message": "Queued MP4 export...",
        "error": None,
    }
    background_tasks.add_task(project_service.export_mp4, project_id, cfg)
    return {"started": True, "project_id": project_id}


@router.get("/projects/{project_id}/report")
def get_processing_report(project_id: str):
    try:
        proj = project_service.get_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not proj.processing_report:
        raise HTTPException(status_code=404, detail="Processing report not generated yet for this project.")
    return proj.processing_report


@router.get("/projects/{project_id}/export-status")
def get_export_status(project_id: str):
    return project_service.get_export_status(project_id)


@router.get("/projects/{project_id}/exports/{export_id}/download")
def download_export(project_id: str, export_id: str, download: int = Query(default=0)):
    try:
        proj = project_service.get_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    rec = next((e for e in proj.exports if e.export_id == export_id), None)
    if not rec or not Path(rec.file_path).exists():
        raise HTTPException(status_code=404, detail="Exported video file not found.")

    no_store = {"Cache-Control": "no-store, no-cache, must-revalidate"}
    if download:
        return FileResponse(
            rec.file_path,
            media_type="video/mp4",
            filename=rec.filename,
            headers=no_store,
        )
    return FileResponse(rec.file_path, media_type="video/mp4", headers=no_store)
