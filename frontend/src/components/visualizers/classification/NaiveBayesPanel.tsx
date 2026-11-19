/**
 * NaiveBayesPanel
 *
 * Shows Gaussian likelihood curves for each class after training.
 * For each feature, renders a canvas with the Gaussian PDF
 * P(xⱼ | class) = N(μⱼ, σⱼ²) per class, overlaid on training data histograms.
 *
 * Since GNB is non-stepwise (atomic fit), there are no SSE steps to animate.
 * Instead we load the class_stats from the persisted visualization state.
 */
"use client";
import { useEffect, useRef, useState } from "react";
import type { ClassificationRunMetrics } from "@/types";
import { buildColorMap } from "./DecisionBoundaryCanvas";
import { api } from "@/lib/api";

interface ClassStat {
  mean: number[];
  var: number[];
  log_prior: number;
}

interface Props {
  runId: string | null;
  versionId: string;
  features: string[];
  target: string;
  isComplete: boolean;
}

function gaussianPDF(x: number, mean: number, variance: number): number {
  const sigma = Math.sqrt(Math.max(variance, 1e-12));
  return (1 / (sigma * Math.sqrt(2 * Math.PI))) *
    Math.exp(-0.5 * ((x - mean) / sigma) ** 2);
}

function GaussianCurveCanvas({
  featureIdx,
  featureLabel,
  classStats,
  colorMap,
  trainingValues,
}: {
  featureIdx: number;
  featureLabel: string;
  classStats: Record<string, ClassStat>;
  colorMap: Record<string, string>;
  trainingValues: Record<string, number[]>;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const W = canvas.width, H = canvas.height;
    const PAD = { top: 16, right: 20, bottom: 36, left: 48 };
    const plotW = W - PAD.left - PAD.right;
    const plotH = H - PAD.top - PAD.bottom;

    ctx.clearRect(0, 0, W, H);

    const classes = Object.keys(classStats);

    // Determine x range from ±3σ of all classes
    let xMin = Infinity, xMax = -Infinity;
    classes.forEach((cls) => {
      const mu  = classStats[cls].mean[featureIdx] ?? 0;
      const sig = Math.sqrt(classStats[cls].var[featureIdx] ?? 1);
      xMin = Math.min(xMin, mu - 3.5 * sig);
      xMax = Math.max(xMax, mu + 3.5 * sig);
    });
    if (!isFinite(xMin)) { xMin = -3; xMax = 3; }

    // Determine y range (max PDF value)
    let yMax = 0;
    const N_POINTS = plotW;
    classes.forEach((cls) => {
      for (let i = 0; i <= N_POINTS; i++) {
        const x = xMin + (i / N_POINTS) * (xMax - xMin);
        const y = gaussianPDF(x, classStats[cls].mean[featureIdx] ?? 0,
          classStats[cls].var[featureIdx] ?? 1);
        if (y > yMax) yMax = y;
      }
    });
    yMax *= 1.15;

    const toCanvasX = (v: number) => PAD.left + ((v - xMin) / (xMax - xMin)) * plotW;
    const toCanvasY = (v: number) => PAD.top + plotH - (v / yMax) * plotH;

    // Grid
    ctx.strokeStyle = "rgba(42,48,80,0.45)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
      const cx = PAD.left + (i / 5) * plotW;
      ctx.beginPath(); ctx.moveTo(cx, PAD.top); ctx.lineTo(cx, PAD.top + plotH); ctx.stroke();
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
    ctx.fillStyle = "rgba(136,145,180,0.7)";
    ctx.font = "9px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      const val = xMin + (i / 4) * (xMax - xMin);
      ctx.fillText(val.toFixed(1), PAD.left + (i / 4) * plotW, H - 8);
    }

    // Feature label
    ctx.fillStyle = "rgba(136,145,180,0.6)";
    ctx.font = "10px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(featureLabel, PAD.left + plotW / 2, H - 1);

    // Gaussian curves per class
    classes.forEach((cls) => {
      const mu  = classStats[cls].mean[featureIdx] ?? 0;
      const vr  = classStats[cls].var[featureIdx] ?? 1;
      const colour = colorMap[cls] ?? "rgba(150,150,200,0.8)";

      // Filled area under curve
      ctx.beginPath();
      ctx.moveTo(toCanvasX(xMin), toCanvasY(0));
      for (let i = 0; i <= N_POINTS; i++) {
        const x = xMin + (i / N_POINTS) * (xMax - xMin);
        const y = gaussianPDF(x, mu, vr);
        i === 0 ? ctx.moveTo(toCanvasX(x), toCanvasY(y)) : ctx.lineTo(toCanvasX(x), toCanvasY(y));
      }
      ctx.lineTo(toCanvasX(xMax), toCanvasY(0));
      ctx.closePath();

      const baseColour = colour.replace(/[\d.]+\)$/, "0.12)");
      ctx.fillStyle = baseColour;
      ctx.fill();

      // Curve stroke
      ctx.beginPath();
      for (let i = 0; i <= N_POINTS; i++) {
        const x = xMin + (i / N_POINTS) * (xMax - xMin);
        const y = gaussianPDF(x, mu, vr);
        i === 0 ? ctx.moveTo(toCanvasX(x), toCanvasY(y)) : ctx.lineTo(toCanvasX(x), toCanvasY(y));
      }
      ctx.strokeStyle = colour;
      ctx.lineWidth = 2;
      ctx.stroke();

      // Mean marker
      const muPDF = gaussianPDF(mu, mu, vr);
      ctx.beginPath();
      ctx.arc(toCanvasX(mu), toCanvasY(muPDF), 4, 0, Math.PI * 2);
      ctx.fillStyle = colour;
      ctx.fill();

      // μ label
      ctx.fillStyle = colour;
      ctx.font = "9px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(`μ=${mu.toFixed(2)}`, toCanvasX(mu), toCanvasY(muPDF) - 8);
    });
  }, [featureIdx, featureLabel, classStats, colorMap]);

  return (
    <canvas
      ref={canvasRef}
      width={320} height={160}
      style={{ width: "100%", borderRadius: "var(--radius-sm)" }}
    />
  );
}

export default function NaiveBayesPanel({ runId, versionId, features, target, isComplete }: Props) {
  const [classStats, setClassStats] = useState<Record<string, ClassStat> | null>(null);
  const [metrics,    setMetrics]    = useState<ClassificationRunMetrics | null>(null);
  const [colorMap,   setColorMap]   = useState<Record<string, string>>({});
  const [trainingValues, setTrainingValues] = useState<Record<string, number[]>>({});

  // Load class stats from persisted visualization state
  useEffect(() => {
    if (!runId || !isComplete) return;
    api.getRun(runId).then((run) => {
      const m  = run.final_metrics as ClassificationRunMetrics | null;
      if (m?.task_type === "classification") setMetrics(m);

      const state = run.final_model_state as Record<string, unknown> | null;
      const vis = state?.visualization as Record<string, unknown> | undefined;
      const stats = vis?.class_stats as Record<string, ClassStat> | undefined;
      if (stats) {
        setClassStats(stats);
        setColorMap(buildColorMap(Object.keys(stats)));
      }
    }).catch((e) => console.warn("Failed to load Naive Bayes run:", e));
  }, [runId, isComplete]);

  // Load preview data for histogram reference
  useEffect(() => {
    if (!versionId) return;
    api.previewDataset(versionId, 300).then((prev) => {
      const vals: Record<string, number[]> = {};
      features.forEach((f) => {
        const idx = prev.columns.indexOf(f);
        if (idx >= 0) {
          vals[f] = prev.rows.map((r) => Number((r as (string|number)[])[idx])).filter(isFinite);
        }
      });
      setTrainingValues(vals);
    }).catch((e) => console.warn("Failed to load dataset preview:", e));
  }, [versionId, features]);

  const acc = metrics?.test?.accuracy;

  return (
    <div style={{ width: "100%", height: "100%", display: "flex", flexDirection: "column", gap: 12, overflow: "hidden" }}>
      {/* Metrics */}
      {metrics && (
        <div style={{ display: "flex", gap: 16, fontSize: "0.78rem", color: "var(--color-text-muted)", flexShrink: 0 }}>
          <span>Test acc: <strong style={{ color: "var(--color-brand-300)" }}>
            {((acc ?? 0) * 100).toFixed(1)}%
          </strong></span>
          <span>Val acc: <strong style={{ color: "var(--color-text-secondary)" }}>
            {metrics.validation?.accuracy != null ? (metrics.validation.accuracy * 100).toFixed(1) + "%" : "—"}
          </strong></span>
        </div>
      )}

      {!classStats && !isComplete && (
        <div style={{
          flex: 1, display: "flex", alignItems: "center", justifyContent: "center",
          color: "var(--color-text-muted)", fontSize: "0.85rem",
          flexDirection: "column", gap: 8,
        }}>
          <span style={{ fontSize: "2rem", opacity: 0.3 }}>𝒩</span>
          Start training to see class Gaussians
        </div>
      )}

      {classStats && (
        <div style={{ flex: 1, overflowY: "auto", display: "flex", flexDirection: "column", gap: 12 }}>
          {/* Legend */}
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", flexShrink: 0 }}>
            {Object.keys(classStats).map((cls) => (
              <div key={cls} style={{ display: "flex", alignItems: "center", gap: 6,
                fontSize: "0.75rem", color: "var(--color-text-muted)" }}>
                <span style={{
                  width: 28, height: 3, borderRadius: 2,
                  background: colorMap[cls] ?? "#888", display: "inline-block",
                }} />
                {cls}
                <span style={{ opacity: 0.6 }}>
                  (prior: {Math.exp(classStats[cls].log_prior).toFixed(2)})
                </span>
              </div>
            ))}
          </div>

          {/* One canvas per feature */}
          {features.map((feat, fi) => (
            <div key={feat} className="glass" style={{ padding: "10px 12px" }}>
              <div style={{ fontSize: "0.72rem", color: "var(--color-text-muted)",
                marginBottom: 6, fontFamily: "var(--font-mono)" }}>
                Feature: {feat}
              </div>
              <GaussianCurveCanvas
                featureIdx={fi}
                featureLabel={feat}
                classStats={classStats}
                colorMap={colorMap}
                trainingValues={trainingValues}
              />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
