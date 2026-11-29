from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


AnnotationType = Literal[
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


class PipelineStageStatus(BaseModel):
    stage: str
    label: str
    status: Literal["pending", "running", "completed", "failed"] = "pending"
    progress: float = 0.0
    message: str = ""
    error: Optional[str] = None


class OCRBlock(BaseModel):
    id: str
    text: str
    confidence: float
    bbox_px: List[float]
    bbox_norm: List[float]
    role: Literal["question", "option", "formula", "label", "diagram", "watermark", "other"] = "other"


class BlankZone(BaseModel):
    id: str
    x: float
    y: float
    width: float
    height: float
    area: float
    label: str = "workspace"


class ImageAnalysisResult(BaseModel):
    width: int
    height: int
    aspect_ratio: float
    background_color: List[int] = Field(default_factory=lambda: [255, 255, 255])
    ocr_blocks: List[OCRBlock] = Field(default_factory=list)
    occupied_regions: List[List[float]] = Field(default_factory=list)
    blank_zones: List[BlankZone] = Field(default_factory=list)
    detected_values: List[Dict[str, Any]] = Field(default_factory=list)
    watermark_detected: bool = False
    ocr_status: Literal["ok", "low_text", "empty"] = "ok"
    ocr_message: str = ""


class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float
    probability: float = 1.0


class TranscriptSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    words: List[WordTimestamp] = Field(default_factory=list)


class PauseInterval(BaseModel):
    start: float
    end: float
    duration: float


class AudioTranscriptResult(BaseModel):
    language: str = "en"
    language_probability: float = 1.0
    duration: float
    sample_rate: int = 48000
    channels: int = 2
    alignment_mode: Literal["word", "segment"] = "word"
    full_text: str = ""
    segments: List[TranscriptSegment] = Field(default_factory=list)
    pauses: List[PauseInterval] = Field(default_factory=list)
    waveform: List[float] = Field(default_factory=list)


class PhysicsUnderstandingResult(BaseModel):
    topic: str = "Physics / Mathematics"
    question_text: str = ""
    given_values: List[str] = Field(default_factory=list)
    required_quantity: str = ""
    variables: Dict[str, str] = Field(default_factory=dict)
    formulas: List[str] = Field(default_factory=list)
    solution_steps: List[str] = Field(default_factory=list)
    final_answer: str = ""
    selected_option: Optional[str] = None
    conflicts: List[str] = Field(default_factory=list)
    confidence: float = 0.9
    planner_mode: Literal["llm", "local_nlp"] = "local_nlp"


class StrokePath(BaseModel):
    points: List[List[float]]  # normalized [[x, y], ...]
    color: str
    width: float
    t_start: float
    t_end: float
    kind: Literal["pen", "highlight", "shape", "arrow", "glyph_fill"] = "pen"
    contours: Optional[List[List[List[float]]]] = None


class AnnotationItem(BaseModel):
    id: str
    type: AnnotationType
    content: str
    latex: Optional[str] = None
    start: float
    end: float
    x: float
    y: float
    width: float = 0.3
    height: float = 0.06
    font_style: str = "scripts"
    font_size: float = 1.0
    color: str = "#1D4ED8"
    stroke_width: float = 3.0
    animation_duration: float = 1.5
    order: int = 1
    narration_segment: str = ""
    confidence: float = 0.92
    target_bbox: Optional[List[float]] = None
    speech_chunks: Optional[List[Dict[str, Any]]] = None
    primitives: Optional[List[Dict[str, Any]]] = None
    strokes: List[StrokePath] = Field(default_factory=list)


class ValidationIssue(BaseModel):
    severity: Literal["error", "warning", "info"]
    code: str
    message: str
    annotation_id: Optional[str] = None


class AnnotationPlan(BaseModel):
    project_id: str
    version: int = 1
    annotations: List[AnnotationItem] = Field(default_factory=list)
    validation_issues: List[ValidationIssue] = Field(default_factory=list)
    sync_score: float = 1.0
    planner_mode: Literal["llm", "local_nlp"] = "local_nlp"


class ExportSettings(BaseModel):
    resolution: Literal["1080p", "720p", "native"] = "1080p"
    fps: int = 30
    show_pen_cursor: bool = False
    keep_previous_annotations: bool = True


class ExportRecord(BaseModel):
    export_id: str
    filename: str
    file_path: str
    resolution: str
    fps: int
    duration: float
    file_size_bytes: int
    created_at: str


class InputFileInfo(BaseModel):
    filename: str
    file_path: str
    size_bytes: int
    mime_type: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    duration: Optional[float] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None


class ProcessingReport(BaseModel):
    job_id: str
    project_id: str
    generated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    image_sha256: Optional[str] = None
    audio_sha256: Optional[str] = None
    image_info: Optional[Dict[str, Any]] = None
    audio_info: Optional[Dict[str, Any]] = None
    ocr_status: str = "pending"
    ocr_block_count: int = 0
    ocr_text: str = ""
    transcript_segment_count: int = 0
    audio_duration: float = 0.0
    transcript_coverage_ratio: float = 0.0
    annotation_count: int = 0
    explanation_step_count: int = 0
    validation_issues: List[ValidationIssue] = Field(default_factory=list)
    stroke_count: int = 0
    sync_score: float = 0.0
    planner_mode: str = "local_nlp"
    ai_model_used: Optional[str] = None
    ai_api_called: bool = False
    rendering_status: str = "pending"
    output_path: Optional[str] = None
    output_sha256: Optional[str] = None
    failed_stage: Optional[str] = None
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class ProjectMetadata(BaseModel):
    id: str
    name: str
    description: str = ""
    is_original_assignment: bool = False
    active_job_id: Optional[str] = None
    status: Literal["created", "processing", "ready", "exporting", "exported", "error"] = "created"
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    updated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    image: Optional[InputFileInfo] = None
    audio: Optional[InputFileInfo] = None
    pipeline_stages: List[PipelineStageStatus] = Field(default_factory=list)
    image_analysis: Optional[ImageAnalysisResult] = None
    transcript: Optional[AudioTranscriptResult] = None
    understanding: Optional[PhysicsUnderstandingResult] = None
    annotation_plan: Optional[AnnotationPlan] = None
    processing_report: Optional[ProcessingReport] = None
    exports: List[ExportRecord] = Field(default_factory=list)
    error_message: Optional[str] = None
