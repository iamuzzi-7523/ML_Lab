"use client";
import { useState, useEffect, useRef } from "react";
import type { TrainingEvent } from "@/types";

type StreamStatus = "idle" | "streaming" | "complete" | "error";

interface UseTrainingStreamReturn {
  steps: unknown[];
  status: StreamStatus;
  errorMessage: string | null;
  reset: () => void;
}

/**
 * Opens an SSE connection to /api/training/{runId}/stream and
 * accumulates step events. Uses relative URL — Next.js rewrite
 * proxies to localhost:8000 (Fix 1).
 *
 * Steps are stored as `unknown[]` so callers can cast to the
 * appropriate step type (TrainingStep, DTStep, KNNStep, etc.).
 */
export function useTrainingStream(runId: string | null): UseTrainingStreamReturn {
  const [steps, setSteps]        = useState<unknown[]>([]);
  const [status, setStatus]      = useState<StreamStatus>("idle");
  const [errorMessage, setError] = useState<string | null>(null);
  const esRef                    = useRef<EventSource | null>(null);

  useEffect(() => {
    if (!runId) return;

    setSteps([]);
    setStatus("streaming");
    setError(null);

    const es = new EventSource(`/api/training/${runId}/stream`);
    esRef.current = es;

    es.onmessage = (e: MessageEvent<string>) => {
      const data = JSON.parse(e.data) as { type: string } & Record<string, unknown>;
      if (data.type === "step") {
        setSteps((prev) => [...prev, data]);
      } else if (data.type === "complete") {
        setStatus("complete");
        es.close();
      } else if (data.type === "error") {
        setStatus("error");
        setError((data as unknown as TrainingEvent).detail ?? "Unknown training error");
        es.close();
      }
    };

    es.onerror = () => {
      setStatus("error");
      setError("Connection lost");
      es.close();
    };

    return () => {
      es.close();
      esRef.current = null;
    };
  }, [runId]);

  const reset = () => {
    esRef.current?.close();
    setSteps([]);
    setStatus("idle");
    setError(null);
  };

  return { steps, status, errorMessage, reset };
}
