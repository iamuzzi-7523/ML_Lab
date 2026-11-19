/**
 * KNNCanvas — with click-to-probe and confidence shading (improvement #2 & #6)
 *
 * Click anywhere on the boundary canvas to instantly probe the model at that
 * point and see the predicted class + probability breakdown in a floating popup.
 *
 * Confidence shading: the DecisionBoundaryCanvas receives a probability grid
 * so that high-certainty regions are drawn opaque and near-boundary regions
 * fade to 20% opacity.
 */
"use client";
import { useState, useEffect, useCallback, useRef } from "react";
import DecisionBoundaryCanvas, {
  BoundaryGrid, BoundaryPoint, buildColorMap,
} from "./DecisionBoundaryCanvas";
import ProbeOverlay, { CanvasBounds } from "./ProbeOverlay";
import { api } from "@/lib/api";
import type { ClassificationRunMetrics, PredictResponse } from "@/types";

interface Props {
  runId: string | null;
  versionId: string;
  features: [string, string];
  target: string;
  isComplete: boolean;
}

const GRID_RES = 40;

export default function KNNCanvas({ runId, versionId, features, target, isComplete }: Props) {
  const [points,      setPoints]      = useState<BoundaryPoint[]>([]);
  const [colorMap,    setColorMap]    = useState<Record<string, string>>({});
  const [boundary,    setBoundary]    = useState<BoundaryGrid | null>(null);
  const [confidences, setConfidences] = useState<number[] | null>(null); // per-cell max-prob
  const [computing,   setComputing]   = useState(false);
  const [metrics,     setMetrics]     = useState<ClassificationRunMetrics | null>(null);
  const cancelRef = useRef(false);

  // Click-to-probe state
  const [probeResult,  setProbeResult]  = useState<PredictResponse | null>(null);
  const [probeLoading, setProbeLoading] = useState(false);
  const [clickPos,     setClickPos]     = useState<{ px: number; py: number } | null>(null);
  const [bounds,       setBounds]       = useState<CanvasBounds | null>(null);

  // Load training scatter
  useEffect(() => {
    if (!versionId) return;
    api.previewDataset(versionId, 300).then((prev) => {
      const i0 = prev.columns.indexOf(features[0]);
      const i1 = prev.columns.indexOf(features[1]);
      const it = prev.columns.indexOf(target);
      if (i0 < 0 || i1 < 0 || it < 0) return;
      const pts: BoundaryPoint[] = prev.rows.map((r) => ({
        x0: Number((r as (string|number)[])[i0]),
        x1: Number((r as (string|number)[])[i1]),
        label: String((r as (string|number)[])[it]),
      })).filter((p) => isFinite(p.x0) && isFinite(p.x1));
      setPoints(pts);
      setColorMap(buildColorMap(pts.map((p) => p.label)));
    }).catch((e) => console.warn("Failed to preview KNN points:", e));
  }, [versionId, features, target]);

  // Load metrics
  useEffect(() => {
    if (!runId || !isComplete) return;
    api.getRun(runId).then((run) => {
      const m = run.final_metrics as ClassificationRunMetrics | null;
      if (m?.task_type === "classification") setMetrics(m);
    }).catch((e) => console.warn("Failed to load KNN run:", e));
  }, [runId, isComplete]);

  // Compute boundary grid + confidence scores (#6 — confidence shading)
  const computeBoundary = useCallback(async () => {
    if (!runId || !isComplete || points.length < 2) return;
    cancelRef.current = false;
    setComputing(true);

    const x0Vals = points.map((p) => p.x0);
    const x1Vals = points.map((p) => p.x1);
    const x0Min = Math.min(...x0Vals), x0Max = Math.max(...x0Vals);
    const x1Min = Math.min(...x1Vals), x1Max = Math.max(...x1Vals);
    const mx = (x0Max - x0Min) * 0.15, my = (x1Max - x1Min) * 0.15;

    const gx0Min = x0Min - mx, gx0Max = x0Max + mx;
    const gx1Min = x1Min - my, gx1Max = x1Max + my;

    // Store bounds for probe overlay
    setBounds({ x0Min: gx0Min, x0Max: gx0Max, x1Min: gx1Min, x1Max: gx1Max });

    const labels: string[] = new Array(GRID_RES * GRID_RES).fill("?");
    const confs:  number[] = new Array(GRID_RES * GRID_RES).fill(1);

    for (let j = 0; j < GRID_RES; j++) {
      if (cancelRef.current) break;
      for (let i = 0; i < GRID_RES; i++) {
        if (cancelRef.current) break;
        const x0 = gx0Min + (i / (GRID_RES - 1)) * (gx0Max - gx0Min);
        const x1 = gx1Min + (j / (GRID_RES - 1)) * (gx1Max - gx1Min);
        try {
          const res = await api.predict(runId, [x0, x1]);
          labels[j * GRID_RES + i] = String(res.prediction);
          // Max probability = confidence
          const maxProb = res.probabilities
            ? Math.max(...Object.values(res.probabilities))
            : 1;
          confs[j * GRID_RES + i] = maxProb;
        } catch {
          labels[j * GRID_RES + i] = "?";
        }
      }
    }

    if (!cancelRef.current) {
      setBoundary({ x0Min: gx0Min, x0Max: gx0Max, x1Min: gx1Min, x1Max: gx1Max,
        gridW: GRID_RES, gridH: GRID_RES, labels });
      setConfidences(confs);
    }
    setComputing(false);
  }, [runId, isComplete, points]);

  useEffect(() => {
    if (isComplete && runId) computeBoundary();
    return () => { cancelRef.current = true; };
  }, [isComplete, runId, computeBoundary]);

  // Handle canvas click → probe
  const handleProbe = useCallback(async (x0: number, x1: number) => {
    if (!runId) return;
    setProbeLoading(true);
    setProbeResult(null);
    try {
      const res = await api.predict(runId, [x0, x1]);
      setProbeResult(res);
    } catch { /* ignore */ }
    finally { setProbeLoading(false); }
  }, [runId]);

  const acc = metrics?.test?.accuracy;

  return (
    <div style={{ width: "100%", height: "100%", display: "flex", flexDirection: "column", gap: 12 }}>
      {/* Metrics strip */}
      {metrics && (
        <div style={{ display: "flex", gap: 16, fontSize: "0.78rem", color: "var(--color-text-muted)", flexShrink: 0 }}>
          <span>Test acc: <strong style={{ color: "var(--color-brand-300)" }}>
            {((acc ?? 0) * 100).toFixed(1)}%
          </strong></span>
          <span>Val acc: <strong style={{ color: "var(--color-text-secondary)" }}>
            {(metrics.validation.accuracy * 100).toFixed(1)}%
          </strong></span>
          {isComplete && (
            <span style={{ color: "var(--color-text-muted)", fontStyle: "italic" }}>
              Click canvas to probe ✦
            </span>
          )}
        </div>
      )}

      <div style={{ flex: 1, minHeight: 0, position: "relative" }}>
        <DecisionBoundaryCanvas
          points={points}
          boundary={boundary}
          colorMap={colorMap}
          confidences={confidences ?? undefined}
          xLabel={features[0]}
          yLabel={features[1]}
          status={
            computing
              ? `Computing boundary… (${GRID_RES}×${GRID_RES})`
              : boundary
                ? `KNN boundary • ${GRID_RES}×${GRID_RES} grid`
                : isComplete ? "Boundary computing…" : "Waiting for training to complete"
          }
        />
        {/* Click-to-probe overlay */}
        {isComplete && (
          <ProbeOverlay
            bounds={bounds}
            onProbe={(x0, x1) => {
              handleProbe(x0, x1);
            }}
            result={probeResult}
            colorMap={colorMap}
            loading={probeLoading}
            clickPos={clickPos}
          />
        )}
        {/* Invisible hit target to track click position in % */}
        {isComplete && (
          <div
            style={{ position: "absolute", inset: 0, zIndex: 9 }}
            onClick={(e) => {
              const rect = (e.currentTarget as HTMLElement).getBoundingClientRect();
              setClickPos({
                px: (e.clientX - rect.left) / rect.width,
                py: (e.clientY - rect.top)  / rect.height,
              });
            }}
          />
        )}
      </div>

      {/* Legend */}
      {Object.keys(colorMap).length > 0 && (
        <div style={{ display: "flex", gap: 12, flexWrap: "wrap", flexShrink: 0 }}>
          {Object.entries(colorMap).map(([label, colour]) => (
            <div key={label} style={{ display: "flex", alignItems: "center", gap: 5,
              fontSize: "0.75rem", color: "var(--color-text-muted)" }}>
              <span style={{ width: 10, height: 10, borderRadius: "50%",
                background: colour, display: "inline-block" }} />
              {label}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
