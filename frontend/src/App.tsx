import React, { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Clock,
  Download,
  FileAudio,
  Image as ImageIcon,
  Loader2,
  Play,
  Plus,
  Sparkles,
  Trash2,
} from "lucide-react";
import { ExportProgressStatus, ProjectMetadata } from "./types";
import { api } from "./api/client";

function formatSize(bytes?: number): string {
  if (!bytes) return "";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function App() {
  const [projects, setProjects] = useState<ProjectMetadata[]>([]);
  const [activeProject, setActiveProject] = useState<ProjectMetadata | null>(null);
  const [exportStatus, setExportStatus] = useState<ExportProgressStatus | null>(null);
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [uploadingImage, setUploadingImage] = useState(false);
  const [uploadingAudio, setUploadingAudio] = useState(false);
  const [busyAction, setBusyAction] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshProjects = useCallback(async () => {
    try {
      const list = await api.listProjects();
      setProjects(list);
      setActiveProject((curr) => {
        if (curr) {
          const updated = list.find((p) => p.id === curr.id);
          if (updated) return updated;
        }
        return list[0] || null;
      });
      setError(null);
    } catch (err: any) {
      setError(err.message || "Unable to connect to TeachFlow AI backend.");
    }
  }, []);

  useEffect(() => {
    refreshProjects();
  }, [refreshProjects]);

  useEffect(() => {
    let active = true;
    const probeHealth = async () => {
      try {
        const res = await api.checkHealth();
        if (!active) return;
        const ok = res?.status === "ok";
        setBackendOnline((prev) => {
          if (ok && prev === false) {
            refreshProjects();
          }
          return ok;
        });
      } catch {
        if (active) setBackendOnline(false);
      }
    };
    probeHealth();
    const timer = setInterval(probeHealth, 15000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [refreshProjects]);

  const handleProjectUpdated = useCallback((updated: ProjectMetadata) => {
    setActiveProject(updated);
    setProjects((prev) => {
      const exists = prev.some((p) => p.id === updated.id);
      if (!exists) return [updated, ...prev];
      return prev.map((p) => (p.id === updated.id ? updated : p));
    });
  }, []);

  // Poll backend while processing or exporting MP4
  const isBusy =
    activeProject?.status === "processing" || activeProject?.status === "exporting";

  useEffect(() => {
    if (!activeProject || !isBusy) {
      return;
    }
    const timer = setInterval(async () => {
      try {
        const [fresh, exp] = await Promise.all([
          api.getProject(activeProject.id),
          api.getExportStatus(activeProject.id),
        ]);
        handleProjectUpdated(fresh);
        setExportStatus(exp);
      } catch {
        // Ignore transient poll errors
      }
    }, 2000);
    return () => clearInterval(timer);
  }, [activeProject?.id, isBusy, handleProjectUpdated]);

  const ensureProject = async (): Promise<ProjectMetadata> => {
    if (activeProject) return activeProject;
    const created = await api.createProject(`Question ${projects.length + 1}`);
    handleProjectUpdated(created);
    return created;
  };

  const handleLoadAssignment = async () => {
    setError(null);
    setBusyAction(true);
    try {
      const proj = await api.loadAssignmentProject();
      handleProjectUpdated(proj);
      setExportStatus(null);
    } catch (err: any) {
      setError(err.message || "Could not load original assignment files.");
    } finally {
      setBusyAction(false);
    }
  };

  const handleNewLesson = async () => {
    setError(null);
    setBusyAction(true);
    try {
      const proj = await api.createProject(`Lesson ${projects.length + 1}`);
      handleProjectUpdated(proj);
      setExportStatus(null);
    } catch (err: any) {
      setError(err.message || "Failed to create lesson.");
    } finally {
      setBusyAction(false);
    }
  };

  const handleDeleteProject = async (pid: string) => {
    await api.deleteProject(pid);
    setProjects((prev) => {
      const next = prev.filter((p) => p.id !== pid);
      if (activeProject?.id === pid) {
        setActiveProject(next[0] || null);
      }
      return next;
    });
  };

  const handleImageUpload = async (file?: File) => {
    if (!file) return;
    setError(null);
    setExportStatus(null);
    setUploadingImage(true);
    try {
      const proj = await ensureProject();
      const updated = await api.uploadImage(proj.id, file);
      handleProjectUpdated(updated);
    } catch (err: any) {
      setError(err.message || "Failed to upload question image.");
    } finally {
      setUploadingImage(false);
    }
  };

  const handleAudioUpload = async (file?: File) => {
    if (!file) return;
    setError(null);
    setExportStatus(null);
    setUploadingAudio(true);
    try {
      const proj = await ensureProject();
      const updated = await api.uploadAudio(proj.id, file);
      handleProjectUpdated(updated);
    } catch (err: any) {
      setError(err.message || "Failed to upload teacher audio.");
    } finally {
      setUploadingAudio(false);
    }
  };

  const handleRemoveInput = async (kind: "image" | "audio") => {
    if (!activeProject) return;
    setError(null);
    setExportStatus(null);
    try {
      const updated = await api.removeInput(activeProject.id, kind);
      handleProjectUpdated(updated);
    } catch (err: any) {
      setError(err.message || "Failed to remove input.");
    }
  };

  const handleGenerate = async () => {
    if (!activeProject?.image || !activeProject?.audio) {
      setError("Please upload both a question image and the teacher narration audio first.");
      return;
    }
    setError(null);
    setExportStatus({ status: "running", progress: 2, message: "Starting pipeline..." });
    try {
      await api.generateVideo(activeProject.id);
      const fresh = await api.getProject(activeProject.id);
      handleProjectUpdated(fresh);
    } catch (err: any) {
      setError(err.message || "Failed to start video generation.");
    }
  };

  const latestExport =
    activeProject?.status === "error" || (activeProject?.annotation_plan?.annotations?.length || 0) === 0
      ? null
      : activeProject?.exports?.[0] || null;
  const annotations = activeProject?.annotation_plan?.annotations || [];
  const failedStage = activeProject?.pipeline_stages?.find((s) => s.status === "failed") || null;
  const diagReport = activeProject?.processing_report || null;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Header */}
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-5xl items-center justify-between px-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-rose-600 text-xs font-extrabold text-white shadow-sm">
              TF
            </div>
            <div>
              <div className="text-sm font-bold leading-none text-slate-900">TeachFlow AI</div>
              <div className="mt-0.5 text-[11px] text-slate-500">
                From Teacher&apos;s Voice to Visual Learning
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={handleLoadAssignment}
              disabled={busyAction || isBusy}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-700 transition hover:bg-rose-100 disabled:opacity-50"
            >
              <Sparkles className="h-3.5 w-3.5" />
              Load PW Assignment
            </button>
            <button
              onClick={handleNewLesson}
              disabled={busyAction || isBusy}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
            >
              <Plus className="h-3.5 w-3.5" />
              New Lesson
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-5xl space-y-5 px-4 py-6">
        {/* Saved lessons switcher (if more than one or active) */}
        {projects.length > 0 && (
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-semibold text-slate-500">Lesson:</span>
            {projects.map((p) => {
              const active = p.id === activeProject?.id;
              return (
                <div
                  key={p.id}
                  className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${
                    active
                      ? "border-rose-300 bg-rose-50 text-rose-800"
                      : "border-slate-200 bg-white text-slate-600"
                  }`}
                >
                  <button
                    onClick={() => {
                      setActiveProject(p);
                      setExportStatus(null);
                    }}
                    className="max-w-[260px] truncate"
                  >
                    {p.name}
                  </button>
                  <button
                    onClick={() => handleDeleteProject(p.id)}
                    title="Delete lesson"
                    className="rounded-full p-0.5 text-slate-400 hover:text-rose-600"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>
              );
            })}
          </div>
        )}

        {backendOnline === false && (
          <div className="flex items-center gap-2.5 rounded-xl border border-amber-300 bg-amber-50 p-3.5 text-sm font-medium text-amber-900">
            <AlertCircle className="h-4 w-4 shrink-0 text-amber-600" />
            <span>Backend is offline</span>
          </div>
        )}

        {(error || activeProject?.error_message) && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
            <div className="flex items-start gap-2.5">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
              <div>
                {failedStage && (
                  <div className="text-xs font-bold uppercase tracking-wide text-rose-700">
                    Failed Stage: {failedStage.label}
                  </div>
                )}
                <span>{error || activeProject?.error_message}</span>
              </div>
            </div>
            {activeProject?.image && activeProject?.audio && !isBusy && (
              <button
                onClick={handleGenerate}
                className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-rose-700"
              >
                Retry Processing
              </button>
            )}
          </div>
        )}

        {/* Steps 1 & 2: Upload Question Image + Upload Teacher Audio */}
        <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
          {/* Step 1: Upload Question Image */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className="flex h-6 w-6 items-center justify-center rounded-full bg-rose-600 text-xs font-bold text-white">
                  1
                </span>
                <h2 className="text-sm font-bold text-slate-900">Upload Question Image</h2>
              </div>
              {activeProject?.image && (
                <button
                  onClick={() => handleRemoveInput("image")}
                  className="text-xs font-medium text-slate-400 hover:text-rose-600"
                >
                  Remove
                </button>
              )}
            </div>

            {activeProject?.image ? (
              <div className="space-y-3">
                <div className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50">
                  <img
                    src={api.mediaUrl(activeProject.id, "image", activeProject.updated_at)}
                    alt="Question slide"
                    className="max-h-56 w-full object-contain"
                  />
                </div>
                <div className="flex items-center justify-between text-xs">
                  <span className="flex items-center gap-1.5 font-medium text-emerald-700">
                    <CheckCircle2 className="h-4 w-4" />
                    {activeProject.image.filename} ({activeProject.image.width}×
                    {activeProject.image.height})
                  </span>
                  <label className="cursor-pointer font-semibold text-rose-600 hover:underline">
                    Replace
                    <input
                      type="file"
                      accept="image/*,.pdf"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        e.target.value = "";
                        handleImageUpload(f);
                      }}
                    />
                  </label>
                </div>
              </div>
            ) : (
              <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-200 bg-slate-50/70 px-4 py-10 text-center transition hover:border-rose-300 hover:bg-rose-50/30">
                {uploadingImage ? (
                  <Loader2 className="h-7 w-7 animate-spin text-rose-600" />
                ) : (
                  <ImageIcon className="h-7 w-7 text-slate-400" />
                )}
                <span className="mt-2 text-xs font-semibold text-slate-700">
                  Click to upload question image (PNG, JPG, PDF)
                </span>
                <input
                  type="file"
                  accept="image/*,.pdf"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    e.target.value = "";
                    handleImageUpload(f);
                  }}
                />
              </label>
            )}
          </section>

          {/* Step 2: Upload Teacher Audio */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className="flex h-6 w-6 items-center justify-center rounded-full bg-rose-600 text-xs font-bold text-white">
                  2
                </span>
                <h2 className="text-sm font-bold text-slate-900">Upload Teacher Audio</h2>
              </div>
              {activeProject?.audio && (
                <button
                  onClick={() => handleRemoveInput("audio")}
                  className="text-xs font-medium text-slate-400 hover:text-rose-600"
                >
                  Remove
                </button>
              )}
            </div>

            {activeProject?.audio ? (
              <div className="space-y-3 rounded-xl border border-slate-200 bg-slate-50 p-4">
                <audio
                  controls
                  preload="metadata"
                  src={api.mediaUrl(activeProject.id, "audio", activeProject.updated_at)}
                  className="w-full"
                />
                <div className="flex items-center justify-between text-xs">
                  <span className="flex items-center gap-1.5 font-medium text-emerald-700">
                    <CheckCircle2 className="h-4 w-4" />
                    {activeProject.audio.filename} ({activeProject.audio.duration?.toFixed(1)}s)
                  </span>
                  <label className="cursor-pointer font-semibold text-rose-600 hover:underline">
                    Replace
                    <input
                      type="file"
                      accept="audio/*,.mp3,.wav,.m4a,.ogg,.flac,.aac"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        e.target.value = "";
                        handleAudioUpload(f);
                      }}
                    />
                  </label>
                </div>
                <p className="rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-[11px] text-emerald-800">
                  Original teacher audio will be preserved unchanged and synchronized stroke-by-stroke.
                </p>
              </div>
            ) : (
              <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-200 bg-slate-50/70 px-4 py-10 text-center transition hover:border-rose-300 hover:bg-rose-50/30">
                {uploadingAudio ? (
                  <Loader2 className="h-7 w-7 animate-spin text-rose-600" />
                ) : (
                  <FileAudio className="h-7 w-7 text-slate-400" />
                )}
                <span className="mt-2 text-xs font-semibold text-slate-700">
                  Click to upload teacher narration audio (MP3, WAV, M4A, AAC)
                </span>
                <input
                  type="file"
                  accept="audio/*,.mp3,.wav,.m4a,.ogg,.flac,.aac"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    e.target.value = "";
                    handleAudioUpload(f);
                  }}
                />
              </label>
            )}
          </section>
        </div>

        {/* Step 3: Generate Annotations & Video */}
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-2.5">
              <span className="flex h-6 w-6 items-center justify-center rounded-full bg-rose-600 text-xs font-bold text-white">
                3
              </span>
              <div>
                <h2 className="text-sm font-bold text-slate-900">Generate Annotations & Video</h2>
                <p className="text-xs text-slate-500">
                  Analyzes slide text, aligns word timestamps, and renders progressive digital-pen handwriting in 1080p MP4.
                </p>
              </div>
            </div>

            <button
              onClick={handleGenerate}
              disabled={!activeProject?.image || !activeProject?.audio || isBusy || backendOnline === false}
              className="inline-flex items-center gap-2 rounded-xl bg-rose-600 px-5 py-2.5 text-sm font-bold text-white shadow-sm transition hover:bg-rose-700 disabled:cursor-not-allowed disabled:opacity-45"
            >
              {isBusy ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Play className="h-4 w-4" />
              )}
              {isBusy ? "Generating Video..." : "Generate Annotations & Video"}
            </button>
          </div>

          {activeProject && activeProject.pipeline_stages.length > 0 && (
            <div className="mt-4 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
              {activeProject.pipeline_stages.map((st, idx) => (
                <div
                  key={st.stage}
                  className={`rounded-xl border px-3 py-2.5 text-xs ${
                    st.status === "completed"
                      ? "border-emerald-200 bg-emerald-50/70 text-emerald-900"
                      : st.status === "running"
                      ? "border-rose-200 bg-rose-50/70 text-rose-900"
                      : st.status === "failed"
                      ? "border-red-300 bg-red-50 text-red-900"
                      : "border-slate-200 bg-slate-50 text-slate-500"
                  }`}
                >
                  <div className="flex items-center justify-between font-semibold">
                    <span>
                      {idx + 1}. {st.label}
                    </span>
                    {st.status === "running" && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                    {st.status === "completed" && <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />}
                    {st.status === "failed" && <AlertCircle className="h-3.5 w-3.5 text-red-600" />}
                  </div>
                  {(st.error || st.message) && (
                    <p className="mt-1 truncate text-[11px] opacity-80">{st.error || st.message}</p>
                  )}
                </div>
              ))}
            </div>
          )}

          {diagReport && (
            <details className="mt-3 rounded-xl border border-slate-200 bg-slate-50/70 px-3.5 py-2 text-xs text-slate-600">
              <summary className="cursor-pointer font-semibold text-slate-700">
                Pipeline Diagnostics (Job {diagReport.job_id})
              </summary>
              <div className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 text-[11px] sm:grid-cols-4">
                <div>OCR: {diagReport.ocr_status} ({diagReport.ocr_block_count} blocks)</div>
                <div>Transcript: {diagReport.transcript_segment_count} segs ({Math.round((diagReport.transcript_coverage_ratio || 0) * 100)}% cov)</div>
                <div>Plan: {diagReport.annotation_count} items / {diagReport.explanation_step_count ?? 0} steps ({diagReport.stroke_count} strokes)</div>
                <div>Engine: {diagReport.ai_model_used || diagReport.planner_mode}</div>
              </div>
              {diagReport.warnings.length > 0 && (
                <div className="mt-1.5 text-[11px] text-amber-700">Notes: {diagReport.warnings.join(" | ")}</div>
              )}
              {diagReport.errors.length > 0 && (
                <div className="mt-1.5 text-[11px] text-rose-700">Errors: {diagReport.errors.join(" | ")}</div>
              )}
            </details>
          )}

          {isBusy && exportStatus && exportStatus.status === "running" && (
            <div className="mt-3 rounded-xl border border-slate-200 bg-slate-50 p-3">
              <div className="flex items-center justify-between text-xs font-medium text-slate-700">
                <span>{exportStatus.message || "Rendering 1080p MP4..."}</span>
                <span>{Math.round(exportStatus.progress)}%</span>
              </div>
              <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-slate-200">
                <div
                  className="h-full bg-rose-600 transition-all duration-300"
                  style={{ width: `${Math.max(4, exportStatus.progress)}%` }}
                />
              </div>
            </div>
          )}
        </section>

        {/* Steps 4 & 5: Preview Final Result + Download Final MP4 */}
        {latestExport && activeProject && (
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
            {/* Step 4: Preview Final Result */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="flex h-6 w-6 items-center justify-center rounded-full bg-emerald-600 text-xs font-bold text-white">
                    4
                  </span>
                  <h2 className="text-sm font-bold text-slate-900">Preview Final Result</h2>
                </div>
                <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700">
                  {latestExport.resolution} • {latestExport.fps} FPS • {latestExport.duration.toFixed(1)}s
                </span>
              </div>

              <div className="overflow-hidden rounded-xl border border-slate-200 bg-black">
                <video
                  key={latestExport.export_id}
                  controls
                  preload="metadata"
                  src={api.exportDownloadUrl(
                    activeProject.id,
                    latestExport.export_id,
                    false,
                    latestExport.created_at
                  )}
                  className="aspect-video w-full"
                />
              </div>
            </section>

            {/* Step 5: Download Final MP4 & Annotation Sync Summary */}
            <section className="flex flex-col justify-between space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="space-y-4">
                <div className="flex items-center gap-2">
                  <span className="flex h-6 w-6 items-center justify-center rounded-full bg-emerald-600 text-xs font-bold text-white">
                    5
                  </span>
                  <h2 className="text-sm font-bold text-slate-900">Download Final MP4</h2>
                </div>

                <div className="space-y-1.5 rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs text-slate-600">
                  <div className="flex items-center justify-between gap-3">
                    <span className="shrink-0">File</span>
                    <span
                      title={latestExport.filename}
                      className="max-w-[185px] truncate text-right font-semibold text-slate-900"
                    >
                      {latestExport.filename}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>Size</span>
                    <span className="font-semibold text-slate-900">
                      {formatSize(latestExport.file_size_bytes)}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>Audio Track</span>
                    <span className="font-semibold text-emerald-700">Original Teacher Voice</span>
                  </div>
                  {activeProject.annotation_plan && (
                    <div className="flex justify-between">
                      <span>Sync Score</span>
                      <span className="font-semibold text-slate-900">
                        {Math.round(activeProject.annotation_plan.sync_score * 100)}% (
                        {annotations.length} steps)
                      </span>
                    </div>
                  )}
                </div>

                <a
                  href={api.exportDownloadUrl(
                    activeProject.id,
                    latestExport.export_id,
                    true,
                    latestExport.created_at
                  )}
                  download={latestExport.filename}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-rose-600 px-4 py-3 text-sm font-bold text-white shadow-sm transition hover:bg-rose-700"
                >
                  <Download className="h-4 w-4" />
                  Download Final MP4
                </a>
              </div>

              {annotations.length > 0 && (
                <div className="border-t border-slate-200 pt-3">
                  <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-slate-700">
                    <Clock className="h-3.5 w-3.5 text-rose-600" />
                    Synchronized Handwriting Sequence
                  </div>
                  <div className="max-h-56 space-y-1.5 overflow-y-auto pr-1 text-[11px]">
                    {annotations.map((ann) => (
                      <div
                        key={ann.id}
                        className="flex items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5"
                      >
                        <span className="truncate font-medium text-slate-800">{ann.content}</span>
                        <span className="shrink-0 font-mono text-[10px] text-slate-500">
                          {ann.start.toFixed(1)}s–{ann.end.toFixed(1)}s
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </section>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
