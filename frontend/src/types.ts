export type AnnotationType =
  | "handwriting"
  | "equation"
  | "highlight"
  | "underline"
  | "circle"
  | "box"
  | "arrow"
  | "label"
  | "line"
  | "diagram"
  | "step"
  | "final_answer";

export interface PipelineStageStatus {
  stage: string;
  label: string;
  status: "pending" | "running" | "completed" | "failed";
  progress: number;
  message: string;
  error?: string | null;
}

export interface OCRBlock {
  id: string;
  text: string;
  confidence: number;
  bbox_px: number[];
  bbox_norm: number[];
  role: string;
}

export interface BlankZone {
  id: string;
  x: number;
  y: number;
  width: number;
  height: number;
  area: number;
  label: string;
}

export interface ImageAnalysisResult {
  width: number;
  height: number;
  aspect_ratio: number;
  background_color: number[];
  ocr_blocks: OCRBlock[];
  occupied_regions: number[][];
  blank_zones: BlankZone[];
  detected_values: Array<{
    text: string;
    kind: string;
    block_id: string;
    bbox_norm: number[];
  }>;
  watermark_detected: boolean;
  ocr_status?: "ok" | "low_text" | "empty";
  ocr_message?: string;
}

export interface ProcessingReport {
  job_id: string;
  project_id: string;
  generated_at: string;
  image_sha256?: string | null;
  audio_sha256?: string | null;
  ocr_status: string;
  ocr_block_count: number;
  ocr_text: string;
  transcript_segment_count: number;
  audio_duration: number;
  transcript_coverage_ratio?: number;
  annotation_count: number;
  explanation_step_count?: number;
  stroke_count: number;
  sync_score: number;
  planner_mode: string;
  ai_model_used?: string | null;
  ai_api_called?: boolean;
  rendering_status: string;
  output_path?: string | null;
  output_sha256?: string | null;
  failed_stage?: string | null;
  errors: string[];
  warnings: string[];
}

export interface TranscriptSegment {
  id: number;
  start: number;
  end: number;
  text: string;
}

export interface AudioTranscriptResult {
  language: string;
  duration: number;
  alignment_mode: "word" | "segment";
  full_text: string;
  segments: TranscriptSegment[];
}

export interface PhysicsUnderstandingResult {
  topic: string;
  question_text: string;
  given_values: string[];
  required_quantity: string;
  formulas: string[];
  solution_steps: string[];
  final_answer: string;
  selected_option?: string | null;
  conflicts: string[];
  confidence: number;
  planner_mode: "llm" | "local_nlp";
}

export interface AnnotationItem {
  id: string;
  type: AnnotationType;
  content: string;
  latex?: string | null;
  start: number;
  end: number;
  x: number;
  y: number;
  width: number;
  height: number;
  color: string;
  animation_duration: number;
  order: number;
  narration_segment: string;
}

export interface AnnotationPlan {
  project_id: string;
  version: number;
  annotations: AnnotationItem[];
  sync_score: number;
  planner_mode: "llm" | "local_nlp";
}

export interface ExportRecord {
  export_id: string;
  filename: string;
  file_path: string;
  resolution: string;
  fps: number;
  duration: number;
  file_size_bytes: number;
  created_at: string;
}

export interface ExportProgressStatus {
  status: "idle" | "running" | "completed" | "failed";
  progress: number;
  message: string;
  error?: string | null;
  export_id?: string;
}

export interface InputFileInfo {
  filename: string;
  file_path: string;
  size_bytes: number;
  mime_type?: string | null;
  width?: number | null;
  height?: number | null;
  duration?: number | null;
}

export interface ProjectMetadata {
  id: string;
  name: string;
  description: string;
  is_original_assignment: boolean;
  active_job_id?: string | null;
  status: "created" | "processing" | "ready" | "exporting" | "exported" | "error";
  created_at: string;
  updated_at: string;
  image?: InputFileInfo | null;
  audio?: InputFileInfo | null;
  pipeline_stages: PipelineStageStatus[];
  image_analysis?: ImageAnalysisResult | null;
  transcript?: AudioTranscriptResult | null;
  understanding?: PhysicsUnderstandingResult | null;
  annotation_plan?: AnnotationPlan | null;
  processing_report?: ProcessingReport | null;
  exports: ExportRecord[];
  error_message?: string | null;
}
