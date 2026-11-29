import { ExportProgressStatus, ProjectMetadata } from "../types";

const API_BASE = ((import.meta.env.VITE_API_BASE || "") as string).trim().replace(/\/+$/, "");
const OFFLINE_MESSAGE = "Cannot reach the TeachFlow server. The backend may be offline.";

async function apiFetch(path: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(`${API_BASE}${path}`, init);
  } catch (err) {
    console.error("TeachFlow network error:", path, err);
    throw new Error(OFFLINE_MESSAGE);
  }
}

async function handleJson<T>(res: Response): Promise<T> {
  const rawText = await res.text();
  const contentType = (res.headers.get("content-type") || "").toLowerCase();
  const isJsonType = contentType.includes("application/json") || contentType.includes("+json");
  const looksHtml = /^\s*</.test(rawText) || contentType.includes("text/html");

  if (!res.ok) {
    if (looksHtml || !isJsonType) {
      console.error("TeachFlow non-JSON HTTP error:", res.status, contentType, rawText.slice(0, 300));
      throw new Error(OFFLINE_MESSAGE);
    }
    let msg = `Request failed (${res.status})`;
    if (rawText) {
      try {
        const err = JSON.parse(rawText);
        const detail = err.detail ?? err.message;
        if (typeof detail === "string" && detail.trim()) {
          msg = detail;
        } else if (detail && typeof detail === "object") {
          msg = detail.message || JSON.stringify(detail);
        }
      } catch (parseErr) {
        console.error("TeachFlow failed to parse error JSON:", parseErr);
        msg = rawText;
      }
    }
    throw new Error(msg.slice(0, 300));
  }

  if (looksHtml || (rawText.trim() !== "" && !isJsonType)) {
    console.error("TeachFlow unexpected non-JSON payload:", contentType, rawText.slice(0, 300));
    throw new Error(OFFLINE_MESSAGE);
  }

  if (!rawText.trim()) {
    return {} as T;
  }
  try {
    return JSON.parse(rawText) as T;
  } catch (parseErr) {
    console.error("TeachFlow JSON parse error:", parseErr);
    throw new Error(OFFLINE_MESSAGE);
  }
}

export const api = {
  async checkHealth(): Promise<{ status: string }> {
    const res = await apiFetch("/api/health", { cache: "no-store" });
    return handleJson<{ status: string }>(res);
  },

  async listProjects(): Promise<ProjectMetadata[]> {
    const res = await apiFetch("/api/projects");
    return handleJson<ProjectMetadata[]>(res);
  },

  async createProject(name: string, description = ""): Promise<ProjectMetadata> {
    const res = await apiFetch("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, description }),
    });
    return handleJson<ProjectMetadata>(res);
  },

  async loadAssignmentProject(): Promise<ProjectMetadata> {
    const res = await apiFetch("/api/projects/load-assignment", {
      method: "POST",
    });
    return handleJson<ProjectMetadata>(res);
  },

  async getProject(projectId: string): Promise<ProjectMetadata> {
    const res = await apiFetch(`/api/projects/${projectId}`);
    return handleJson<ProjectMetadata>(res);
  },

  async deleteProject(projectId: string): Promise<void> {
    const res = await apiFetch(`/api/projects/${projectId}`, { method: "DELETE" });
    await handleJson(res);
  },

  async uploadImage(projectId: string, file: File): Promise<ProjectMetadata> {
    const form = new FormData();
    form.append("file", file);
    const res = await apiFetch(`/api/projects/${projectId}/upload-image`, {
      method: "POST",
      body: form,
    });
    return handleJson<ProjectMetadata>(res);
  },

  async uploadAudio(projectId: string, file: File): Promise<ProjectMetadata> {
    const form = new FormData();
    form.append("file", file);
    const res = await apiFetch(`/api/projects/${projectId}/upload-audio`, {
      method: "POST",
      body: form,
    });
    return handleJson<ProjectMetadata>(res);
  },

  async removeInput(projectId: string, kind: "image" | "audio"): Promise<ProjectMetadata> {
    const res = await apiFetch(`/api/projects/${projectId}/inputs/${kind}`, {
      method: "DELETE",
    });
    return handleJson<ProjectMetadata>(res);
  },

  async generateVideo(projectId: string): Promise<void> {
    const res = await apiFetch(`/api/projects/${projectId}/process`, {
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
    const res = await apiFetch(`/api/projects/${projectId}/export-status`);
    return handleJson<ExportProgressStatus>(res);
  },

  mediaUrl(projectId: string, kind: "image" | "audio", cacheKey?: string): string {
    const base = `${API_BASE}/api/projects/${projectId}/media/${kind}`;
    return cacheKey ? `${base}?v=${encodeURIComponent(cacheKey)}` : base;
  },

  exportDownloadUrl(projectId: string, exportId: string, asAttachment = false, cacheKey?: string): string {
    const dl = asAttachment ? "1" : "0";
    const base = `${API_BASE}/api/projects/${projectId}/exports/${exportId}/download?download=${dl}`;
    return cacheKey ? `${base}&v=${encodeURIComponent(cacheKey)}` : base;
  },
};
