/**
 * LogisticCanvas
 *
 * Visualises logistic regression gradient descent step-by-step.
 * - Canvas renders the decision boundary (linear for 2D) live as theta updates.
 * - The decision boundary for a 2-feature LR model:
 *   θ₀ + θ₁·x1 + θ₂·x2 = 0  →  x2 = -(θ₀ + θ₁·x1) / θ₂
 * - After training, a 40×40 grid boundary is computed for the final theta.
 */
"use client";
import { useEffect, useRef, useState, useMemo, useCallback } from "react";
import type { TrainingStep, ClassificationRunMetrics } from "@/types";
import { buildColorMap, BoundaryPoint } from "./DecisionBoundaryCanvas";
import { api } from "@/lib/api";

interface Props {
  steps: TrainingStep[];
  currentStep: number;
  runId: string | null;
  versionId: string;
  features: [string, string];
  target: string;
  isComplete: boolean;
}

function lerp(a: number, b: number, t: number) { return a + (b - a) * t; }

export default function LogisticCanvas({
  steps, currentStep, runId, versionId, features, target, isComplete,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [points,   setPoints]   = useState<BoundaryPoint[]>([]);
  const [metrics,  setMetrics]  = useState<ClassificationRunMetrics | null>(null);
  const colorMap = useMemo(() => buildColorMap(points.map((p) => p.label)), [points]);

  // Load training scatter
  useEffect(() => {
    if (!versionId) return;
    api.previewDataset(versionId, 300).then((prev) => {
      const i0 = prev.columns.indexOf(features[0]);
      const i1 = prev.columns.indexOf(features[1]);
      const it = prev.columns.indexOf(target);
      if (i0 < 0 || i1 < 0 || it < 0) return;
      setPoints(
        prev.rows.map((r) => ({
          x0: Number((r as (string|number)[])[i0]),
          x1: Number((r as (string|number)[])[i1]),
          label: String((r as (string|number)[])[it]),
        })).filter((p) => isFinite(p.x0) && isFinite(p.x1))
      );
    }).catch((e) => console.warn("Failed to preview logistic data:", e));
  }, [versionId, features, target]);

  // Load metrics once complete
  useEffect(() => {
    if (!runId || !isComplete) return;
    api.getRun(runId).then((run) => {
      const m = run.final_metrics as ClassificationRunMetrics | null;
      if (m?.task_type === "classification") setMetrics(m);
    }).catch((e) => console.warn("Failed to load logistic run metrics:", e));
  }, [runId, isComplete]);

  // Draw canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const W = canvas.width, H = canvas.height;
    const PAD = { top: 24, right: 24, bottom: 44, left: 56 };
    const plotW = W - PAD.left - PAD.right;
    const plotH = H - PAD.top - PAD.bottom;

    const x0s = points.map((p) => p.x0);
    const x1s = points.map((p) => p.x1);
    let x0Min = x0s.length ? Math.min(...x0s) : -2;
    let x0Max = x0s.length ? Math.max(...x0s) : 2;
    let x1Min = x1s.length ? Math.min(...x1s) : -2;
    let x1Max = x1s.length ? Math.max(...x1s) : 2;

    const mx = (x0Max - x0Min) * 0.1 || 0.5;
    const my = (x1Max - x1Min) * 0.1 || 0.5;
    x0Min -= mx; x0Max += mx;
    x1Min -= my; x1Max += my;

    const toCanvasX = (v: number) => PAD.left + ((v - x0Min) / (x0Max - x0Min)) * plotW;
    const toCanvasY = (v: number) => PAD.top + plotH - ((v - x1Min) / (x1Max - x1Min)) * plotH;

    ctx.clearRect(0, 0, W, H);

    // Grid
    ctx.strokeStyle = "rgba(42,48,80,0.5)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 6; i++) {
      const cx = PAD.left + (i / 6) * plotW;
      ctx.beginPath(); ctx.moveTo(cx, PAD.top); ctx.lineTo(cx, PAD.top + plotH); ctx.stroke();
    }
    for (let i = 0; i <= 5; i++) {
      const cy = PAD.top + (i / 5) * plotH;
      ctx.beginPath(); ctx.moveTo(PAD.left, cy); ctx.lineTo(PAD.left + plotW, cy); ctx.stroke();
    }

    // Axes
    ctx.strokeStyle = "rgba(72,82,128,0.9)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(PAD.left, PAD.top);
    ctx.lineTo(PAD.left, PAD.top + plotH);
    ctx.lineTo(PAD.left + plotW, PAD.top + plotH);
    ctx.stroke();

    // Tick labels
    ctx.fillStyle = "rgba(136,145,180,0.8)";
    ctx.font = "10px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    for (let i = 0; i <= 5; i++) {
      ctx.fillText(lerp(x0Min, x0Max, i / 5).toFixed(1),
        PAD.left + (i / 5) * plotW, H - 10);
    }
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      ctx.fillText(lerp(x1Max, x1Min, i / 4).toFixed(1),
        PAD.left - 6, PAD.top + (i / 4) * plotH + 4);
    }

    // Axis names
    ctx.fillStyle = "rgba(136,145,180,0.6)";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(features[0], PAD.left + plotW / 2, H - 2);
    ctx.save();
    ctx.translate(14, PAD.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(features[1], 0, 0);
    ctx.restore();

    // Decision boundary line: θ₀ + θ₁·x0 + θ₂·x1 = 0 → x1 = -(θ₀ + θ₁·x0) / θ₂
    const state = steps[currentStep];
    const theta = state?.theta_after ?? state?.theta_before ?? null;
    if (theta && theta.length >= 3 && Math.abs(theta[2]) > 1e-9) {
      const x1AtX0Min = -(theta[0] + theta[1] * x0Min) / theta[2];
      const x1AtX0Max = -(theta[0] + theta[1] * x0Max) / theta[2];

      ctx.save();
      ctx.shadowColor = "rgba(251,191,36,0.7)";
      ctx.shadowBlur = 14;
      ctx.strokeStyle = "rgba(251,191,36,0.95)";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(toCanvasX(x0Min), toCanvasY(x1AtX0Min));
      ctx.lineTo(toCanvasX(x0Max), toCanvasY(x1AtX0Max));
      ctx.stroke();
      ctx.restore();
    }

    // Training points
    points.forEach(({ x0, x1, label }) => {
      const cx = toCanvasX(x0);
      const cy = toCanvasY(x1);
      const colour = colorMap[label] ?? "rgba(150,150,200,0.8)";
      ctx.beginPath();
      ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = colour;
      ctx.fill();
      ctx.strokeStyle = "rgba(255,255,255,0.4)";
      ctx.lineWidth = 1;
      ctx.stroke();
    });

    // Step overlay
    if (state) {
      const converging = (state as { converging?: boolean }).converging;
      ctx.fillStyle = "rgba(136,145,180,0.65)";
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.textAlign = "left";
      ctx.fillText(
        `step ${state.step}  BCE=${state.loss_after.toFixed(4)}${converging === false ? "  ⚠ diverging" : ""}`,
        PAD.left + 8, PAD.top + 14
      );
    }
  }, [steps, currentStep, points, colorMap, features]);

  const acc = metrics?.test?.accuracy;

  return (
    <div style={{ width: "100%", height: "100%", display: "flex", flexDirection: "column", gap: 10 }}>
      {metrics && (
        <div style={{ display: "flex", gap: 16, fontSize: "0.78rem", color: "var(--color-text-muted)" }}>
          <span>Test acc: <strong style={{ color: "var(--color-brand-300)" }}>
            {((acc ?? 0) * 100).toFixed(1)}%
          </strong></span>
          <span>Val acc: <strong style={{ color: "var(--color-text-secondary)" }}>
            {(metrics.validation.accuracy * 100).toFixed(1)}%
          </strong></span>
        </div>
      )}

      <div style={{ flex: 1, minHeight: 0 }}>
        <div style={{ position: "relative", width: "100%", aspectRatio: "16/9" }}>
          <canvas
            ref={canvasRef}
            width={640} height={360}
            style={{ width: "100%", height: "100%", borderRadius: "var(--radius-md)" }}
          />
          {steps.length === 0 && (
            <div style={{
              position: "absolute", inset: 0, display: "flex", alignItems: "center",
              justifyContent: "center", color: "var(--color-text-muted)",
              fontSize: "0.85rem", flexDirection: "column", gap: 8,
            }}>
              <span style={{ fontSize: "2rem", opacity: 0.3 }}>⟳</span>
              Start training to watch the decision boundary update
            </div>
          )}
        </div>
      </div>

      {/* Legend */}
      {Object.keys(colorMap).length > 0 && (
        <div style={{ display: "flex", gap: 12, flexWrap: "wrap", alignItems: "center" }}>
          <span style={{ fontSize: "0.72rem", color: "var(--color-text-muted)" }}>Classes:</span>
          {Object.entries(colorMap).map(([label, colour]) => (
            <div key={label} style={{ display: "flex", alignItems: "center", gap: 5,
              fontSize: "0.75rem", color: "var(--color-text-muted)" }}>
              <span style={{ width: 10, height: 10, borderRadius: "50%",
                background: colour, display: "inline-block" }} />
              {label}
            </div>
          ))}
          <span style={{
            marginLeft: "auto", fontSize: "0.72rem", color: "rgba(251,191,36,0.7)",
            display: "flex", alignItems: "center", gap: 4,
          }}>
            <span style={{ display: "inline-block", width: 24, height: 2,
              background: "rgba(251,191,36,0.8)", verticalAlign: "middle" }} />
            Decision boundary
          </span>
        </div>
      )}
    </div>
  );
}
