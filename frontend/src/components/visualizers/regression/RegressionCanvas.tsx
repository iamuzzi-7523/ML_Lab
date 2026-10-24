"use client";
import { useEffect, useRef } from "react";
import type { TrainingStep } from "@/types";

interface Props {
  steps: TrainingStep[];
  currentStep: number;
  /** Raw training data points for scatter plot */
  dataPoints?: { x: number; y: number }[];
  featureLabel?: string;
  targetLabel?: string;
}

function lerp(a: number, b: number, t: number) { return a + (b - a) * t; }

export default function RegressionCanvas({
  steps,
  currentStep,
  dataPoints = [],
  featureLabel = "x",
  targetLabel = "y",
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    const PAD = { top: 24, right: 24, bottom: 44, left: 56 };
    const plotW = W - PAD.left - PAD.right;
    const plotH = H - PAD.top - PAD.bottom;

    ctx.clearRect(0, 0, W, H);

    // Get current theta
    const state = steps[currentStep];
    const theta = state?.theta_after ?? state?.theta_before ?? null;

    // Compute data bounds
    const xs = dataPoints.map((p) => p.x);
    const ys = dataPoints.map((p) => p.y);
    let xMin = xs.length ? Math.min(...xs) : 0;
    let xMax = xs.length ? Math.max(...xs) : 10;
    let yMin = ys.length ? Math.min(...ys) : 0;
    let yMax = ys.length ? Math.max(...ys) : 10;

    // Include regression line endpoints in y range
    if (theta) {
      const yAtXmin = theta[0] + theta[1] * xMin;
      const yAtXmax = theta[0] + theta[1] * xMax;
      yMin = Math.min(yMin, yAtXmin, yAtXmax);
      yMax = Math.max(yMax, yAtXmin, yAtXmax);
    }

    const xMargin = (xMax - xMin) * 0.1 || 1;
    const yMargin = (yMax - yMin) * 0.12 || 1;
    xMin -= xMargin; xMax += xMargin;
    yMin -= yMargin; yMax += yMargin;

    const toCanvasX = (x: number) => PAD.left + ((x - xMin) / (xMax - xMin)) * plotW;
    const toCanvasY = (y: number) => PAD.top + plotH - ((y - yMin) / (yMax - yMin)) * plotH;

    // ── Background grid ──────────────────────────────────────────────────
    ctx.strokeStyle = "rgba(42, 48, 80, 0.6)";
    ctx.lineWidth = 1;
    const xTicks = 6, yTicks = 5;
    for (let i = 0; i <= xTicks; i++) {
      const cx = PAD.left + (i / xTicks) * plotW;
      ctx.beginPath(); ctx.moveTo(cx, PAD.top); ctx.lineTo(cx, PAD.top + plotH); ctx.stroke();
    }
    for (let i = 0; i <= yTicks; i++) {
      const cy = PAD.top + (i / yTicks) * plotH;
      ctx.beginPath(); ctx.moveTo(PAD.left, cy); ctx.lineTo(PAD.left + plotW, cy); ctx.stroke();
    }

    // ── Axes ─────────────────────────────────────────────────────────────
    ctx.strokeStyle = "rgba(72, 82, 128, 0.9)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(PAD.left, PAD.top);
    ctx.lineTo(PAD.left, PAD.top + plotH);
    ctx.lineTo(PAD.left + plotW, PAD.top + plotH);
    ctx.stroke();

    // Axis labels
    ctx.fillStyle = "rgba(136, 145, 180, 0.8)";
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    for (let i = 0; i <= xTicks; i++) {
      const val = lerp(xMin, xMax, i / xTicks);
      ctx.fillText(val.toFixed(1), PAD.left + (i / xTicks) * plotW, H - 10);
    }
    ctx.textAlign = "right";
    for (let i = 0; i <= yTicks; i++) {
      const val = lerp(yMax, yMin, i / yTicks);
      ctx.fillText(val.toFixed(1), PAD.left - 8, PAD.top + (i / yTicks) * plotH + 4);
    }

    // Axis names
    ctx.fillStyle = "rgba(136, 145, 180, 0.6)";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(featureLabel, PAD.left + plotW / 2, H - 2);
    ctx.save();
    ctx.translate(14, PAD.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(targetLabel, 0, 0);
    ctx.restore();

    // ── Regression line ───────────────────────────────────────────────────
    if (theta) {
      const x0 = xMin, x1 = xMax;
      const y0 = theta[0] + theta[1] * x0;
      const y1 = theta[0] + theta[1] * x1;
      ctx.save();
      ctx.shadowColor = "rgba(96, 145, 252, 0.6)";
      ctx.shadowBlur = 12;
      ctx.strokeStyle = "rgba(96, 145, 252, 0.95)";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(toCanvasX(x0), toCanvasY(y0));
      ctx.lineTo(toCanvasX(x1), toCanvasY(y1));
      ctx.stroke();
      ctx.restore();
    }

    // ── Data points ───────────────────────────────────────────────────────
    dataPoints.forEach(({ x, y }) => {
      const cx = toCanvasX(x);
      const cy = toCanvasY(y);

      // Residual line
      if (theta) {
        const yHat = theta[0] + theta[1] * x;
        ctx.strokeStyle = "rgba(239,68,68,0.3)";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx, toCanvasY(yHat)); ctx.stroke();
        ctx.setLineDash([]);
      }

      // Point
      ctx.beginPath();
      ctx.arc(cx, cy, 4, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(52, 211, 153, 0.85)";
      ctx.fill();
      ctx.strokeStyle = "rgba(52, 211, 153, 0.4)";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });

    // ── Step info overlay ────────────────────────────────────────────────
    if (state) {
      ctx.fillStyle = "rgba(136,145,180,0.7)";
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.textAlign = "left";
      ctx.fillText(
        `step ${state.step}  J=${state.loss_after.toFixed(4)}`,
        PAD.left + 8, PAD.top + 14
      );
    }
  }, [steps, currentStep, dataPoints, featureLabel, targetLabel]);

  return (
    <div style={{ position: "relative", width: "100%", aspectRatio: "16/9" }}>
      <canvas
        ref={canvasRef}
        width={640}
        height={360}
        style={{ width: "100%", height: "100%", borderRadius: "var(--radius-md)" }}
      />
      {steps.length === 0 && (
        <div style={{
          position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center",
          color: "var(--color-text-muted)", fontSize: "0.85rem",
          flexDirection: "column", gap: 8,
        }}>
          <span style={{ fontSize: "2rem", opacity: 0.3 }}>⬡</span>
          Start training to see the regression line
        </div>
      )}
    </div>
  );
}
