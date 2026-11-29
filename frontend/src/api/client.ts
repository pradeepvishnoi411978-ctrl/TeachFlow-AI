import { ExportProgressStatus, ProjectMetadata } from "../types";

const RAW_BASE =
  ((import.meta as unknown as { env?: Record<string, string | undefined> }).env?.VITE_API_BASE || "")
    .trim()
    .replace(/\/+$/, "");
const API_BASE = `${RAW_BASE}/api`;

async function handleJson<T>(res: Response): Promise<T> {
  const rawText = await res.text();
  const isHtml = /^\s*</.test(rawText) || (res.headers.get("content-type") || "").includes("text/html");
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    if (isHtml) {
      msg =
        "TeachFlow AI backend is not connected to this static frontend. Run locally with the FastAPI backend (http://localhost:5173) or configure VITE_API_BASE / an /api/* proxy in netlify.toml.";
    } else if (rawText) {
      try {
        const err = JSON.parse(rawText);
        msg = err.detail || err.message || msg;
      } catch {
        msg = rawText;
      }
    }
    throw new Error(msg);
  }
  if (isHtml) {
    throw new Error(
      "TeachFlow AI backend is not connected to this static frontend. Run locally with the FastAPI backend (http://localhost:5173) or configure VITE_API_BASE / an /api/* proxy in netlify.toml."
    );
  }
  return (rawText ? JSON.parse(rawText) : {}) as T;
}

export const api = {
  async listProjects(): Promise<ProjectMetadata[]> {
    const res = await fetch(`${API_BASE}/projects`);
    return handleJson<ProjectMetadata[]>(res);
  },

  async createProject(name: string, description = ""): Promise<ProjectMetadata> {
    const res = await fetch(`${API_BASE}/projects`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, description }),
    });
    return handleJson<ProjectMetadata>(res);
  },

  async loadAssignmentProject(): Promise<ProjectMetadata> {
    const res = await fetch(`${API_BASE}/projects/load-assignment`, {
      method: "POST",
    });
    return handleJson<ProjectMetadata>(res);
  },

  async getProject(projectId: string): Promise<ProjectMetadata> {
    const res = await fetch(`${API_BASE}/projects/${projectId}`);
    return handleJson<ProjectMetadata>(res);
  },

  async deleteProject(projectId: string): Promise<void> {
    const res = await fetch(`${API_BASE}/projects/${projectId}`, { method: "DELETE" });
    await handleJson(res);
  },

  async uploadImage(projectId: string, file: File): Promise<ProjectMetadata> {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${API_BASE}/projects/${projectId}/upload-image`, {
      method: "POST",
      body: form,
    });
    return handleJson<ProjectMetadata>(res);
  },

  async uploadAudio(projectId: string, file: File): Promise<ProjectMetadata> {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${API_BASE}/projects/${projectId}/upload-audio`, {
      method: "POST",
      body: form,
    });
    return handleJson<ProjectMetadata>(res);
  },

  async removeInput(projectId: string, kind: "image" | "audio"): Promise<ProjectMetadata> {
    const res = await fetch(`${API_BASE}/projects/${projectId}/inputs/${kind}`, {
      method: "DELETE",
    });
    return handleJson<ProjectMetadata>(res);
  },

  async generateVideo(projectId: string): Promise<void> {
    const res = await fetch(`${API_BASE}/projects/${projectId}/process`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        force_rerun: true,
        background: true,
        auto_export: true,
        resolution: "1080p",
        fps: 30,
        show_pen_cursor: false,
      }),
    });
    await handleJson(res);
  },

  async getExportStatus(projectId: string): Promise<ExportProgressStatus> {
    const res = await fetch(`${API_BASE}/projects/${projectId}/export-status`);
    return handleJson<ExportProgressStatus>(res);
  },

  mediaUrl(projectId: string, kind: "image" | "audio", cacheKey?: string): string {
    const base = `${API_BASE}/projects/${projectId}/media/${kind}`;
    return cacheKey ? `${base}?v=${encodeURIComponent(cacheKey)}` : base;
  },

  exportDownloadUrl(projectId: string, exportId: string, asAttachment = false, cacheKey?: string): string {
    const dl = asAttachment ? "1" : "0";
    const base = `${API_BASE}/projects/${projectId}/exports/${exportId}/download?download=${dl}`;
    return cacheKey ? `${base}&v=${encodeURIComponent(cacheKey)}` : base;
  },
};
