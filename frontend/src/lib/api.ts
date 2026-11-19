/**
 * Typed API client.
 * All URLs are relative — Next.js rewrites /api/* → localhost:8000/api/* (Fix 1).
 */
import type {
  SampleDataset, LoadedDataset, DatasetProfile,
  ExperimentConfig, RunResult, TrainingHistory,
  PredictResponse, CostSurfaceData,
} from "@/types";

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail ?? `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  // ── Datasets ──────────────────────────────────────────────────────────
  listSamples: () =>
    request<SampleDataset[]>("/api/datasets/samples"),

  loadSample: (key: string) =>
    request<LoadedDataset>(`/api/datasets/samples/${key}/load`, { method: "POST" }),

  uploadDataset: async (file: File) => {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch("/api/datasets/upload", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail ?? `Upload failed: HTTP ${res.status}`);
    }
    return res.json() as Promise<LoadedDataset>;
  },

  previewDataset: (versionId: string, n = 50) =>
    request<{ columns: string[]; rows: unknown[][]; total_rows: number }>(
      `/api/datasets/${versionId}/preview?n=${n}`
    ),

  profileDataset: (versionId: string) =>
    request<DatasetProfile>(`/api/datasets/${versionId}/profile`),

  // ── Experiments ───────────────────────────────────────────────────────
  createExperiment: (body: ExperimentConfig) =>
    request<{ id: string; created_at: string }>("/api/experiments", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  listExperiments: () =>
    request<Array<{ id: string; algorithm: string; method: string; created_at: string }>>(
      "/api/experiments"
    ),

  getExperiment: (id: string) =>
    request<{ id: string; configuration: Record<string, unknown>; algorithm: string; method: string }>(
      `/api/experiments/${id}`
    ),

  // ── Training ──────────────────────────────────────────────────────────
  startTraining: (experimentId: string, seed = 42) =>
    request<{ run_id: string; status: string }>("/api/training/start", {
      method: "POST",
      body: JSON.stringify({ experiment_id: experimentId, seed }),
    }),

  // ── Runs ──────────────────────────────────────────────────────────────
  listRuns: () =>
    request<RunResult[]>("/api/runs"),

  getRun: (id: string) =>
    request<RunResult>(`/api/runs/${id}`),

  getRunHistory: (id: string) =>
    request<TrainingHistory>(`/api/runs/${id}/history`),

  predict: (runId: string, x: number[]) =>
    request<PredictResponse>(`/api/runs/${runId}/predict`, {
      method: "POST",
      body: JSON.stringify({ x }),
    }),

  getCostSurface: (runId: string) =>
    request<CostSurfaceData>(`/api/runs/${runId}/cost_surface`, { method: "POST" }),
};
