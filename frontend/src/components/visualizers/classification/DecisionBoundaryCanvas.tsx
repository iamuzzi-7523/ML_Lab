/**
 * DecisionBoundaryCanvas
 *
 * A reusable canvas that renders:
 *  - Training points coloured by class
 *  - A pixel-level decision boundary (passed in as a grid of class labels)
 *  - Optional highlighted probe point + prediction
 *
 * The boundary grid is computed by the parent (one API call to /predict
 * across a meshgrid) and passed in as a flat array of labels with shape
 * [gridH][gridW]. This keeps the canvas itself cheap and declarative.
 */
"use client";
import { useEffect, useRef, memo } from "react";

export interface BoundaryPoint {
  x0: number;
  x1: number;
  label: string;
}

export interface BoundaryGrid {
  x0Min: number; x0Max: number;
  x1Min: number; x1Max: number;
  gridW: number; gridH: number;
  /** Flat array length gridW*gridH, row-major. */
  labels: string[];
}

interface Props {
  /** Training data points */
  points: BoundaryPoint[];
  /** Pre-computed decision boundary grid (optional — shown while computing) */
  boundary?: BoundaryGrid | null;
  /** Class → CSS colour string */
  colorMap: Record<string, string>;
  /** Feature axis labels */
  xLabel?: string;
  yLabel?: string;
  /** Optional probe point for prediction overlay */
  probe?: { x0: number; x1: number; label: string } | null;
  /** Status message overlay */
  status?: string;
  /**
   * Per-cell max class probability (same flat index as boundary.labels).
   * When provided, alpha of each region pixel is scaled by confidence:
   * confident (p→1) → 45% alpha; uncertain (p→0.5) → 8% alpha.
   */
  confidences?: number[];
}

const CLASS_PALETTE = [
  "rgba(96,145,252,0.9)",   // brand blue
  "rgba(52,211,153,0.9)",   // emerald
  "rgba(251,191,36,0.9)",   // amber
  "rgba(239,68,68,0.9)",    // red
  "rgba(168,85,247,0.9)",   // violet
  "rgba(236,72,153,0.9)",   // pink
];

export function buildColorMap(labels: string[]): Record<string, string> {
  const unique = [...new Set(labels)].sort();
  const map: Record<string, string> = {};
  unique.forEach((l, i) => { map[l] = CLASS_PALETTE[i % CLASS_PALETTE.length]; });
  return map;
}

function lerp(a: number, b: number, t: number) { return a + (b - a) * t; }

function DecisionBoundaryCanvas({
  points,
  boundary,
  colorMap,
  xLabel = "x₁",
  yLabel = "x₂",
  probe,
  status,
  confidences,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);

  // Re-render whenever anything changes
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const W = canvas.width;   // 640
    const H = canvas.height;  // 360
    const PAD = { top: 24, right: 24, bottom: 44, left: 56 };
    const plotW = W - PAD.left - PAD.right;
    const plotH = H - PAD.top - PAD.bottom;

    // ── Compute data bounds from training points + boundary ───────────────
    const allX0 = points.map((p) => p.x0);
    const allX1 = points.map((p) => p.x1);
    let x0Min = allX0.length ? Math.min(...allX0) : -2;
    let x0Max = allX0.length ? Math.max(...allX0) : 2;
    let x1Min = allX1.length ? Math.min(...allX1) : -2;
    let x1Max = allX1.length ? Math.max(...allX1) : 2;

    if (boundary) {
      x0Min = Math.min(x0Min, boundary.x0Min);
      x0Max = Math.max(x0Max, boundary.x0Max);
      x1Min = Math.min(x1Min, boundary.x1Min);
      x1Max = Math.max(x1Max, boundary.x1Max);
    }

    const mx = (x0Max - x0Min) * 0.08 || 0.5;
    const my = (x1Max - x1Min) * 0.08 || 0.5;
    x0Min -= mx; x0Max += mx;
    x1Min -= my; x1Max += my;

    const toCanvasX = (v: number) => PAD.left + ((v - x0Min) / (x0Max - x0Min)) * plotW;
    const toCanvasY = (v: number) => PAD.top + plotH - ((v - x1Min) / (x1Max - x1Min)) * plotH;

    ctx.clearRect(0, 0, W, H);

    // ── Decision boundary (confidence-shaded regions) ─────────────────────
    if (boundary) {
      const { gridW, gridH, labels } = boundary;
      const imgData = ctx.createImageData(plotW, plotH);

      for (let py = 0; py < plotH; py++) {
        for (let px = 0; px < plotW; px++) {
          const dataX0 = lerp(x0Min, x0Max, px / plotW);
          const dataX1 = lerp(x1Max, x1Min, py / plotH);
          const gi = Math.floor(((dataX0 - boundary.x0Min) / (boundary.x0Max - boundary.x0Min)) * (gridW - 1));
          const gj = Math.floor(((dataX1 - boundary.x1Min) / (boundary.x1Max - boundary.x1Min)) * (gridH - 1));
          const clampI = Math.max(0, Math.min(gridW - 1, gi));
          const clampJ = Math.max(0, Math.min(gridH - 1, gj));
          const cellIdx = clampJ * gridW + clampI;
          const label = labels[cellIdx];
          const colour = colorMap[label] ?? "rgba(80,80,120,0.3)";

          // Confidence-based alpha: scale between 8% (uncertain) and 45% (certain)
          const conf = confidences ? confidences[cellIdx] ?? 1 : 1;
          // conf ∈ [0.5, 1] for binary; remap to [0, 1]
          const nClasses = Object.keys(colorMap).length || 2;
          const chanceLevel = 1 / nClasses;           // e.g. 0.5 for binary
          const alpha = confidences
            ? 0.08 + ((conf - chanceLevel) / (1 - chanceLevel)) * 0.37
            : 0.30;

          const m = colour.match(/[\d.]+/g);
          if (m && m.length >= 3) {
            const idx = (py * plotW + px) * 4;
            imgData.data[idx]   = parseInt(m[0]);
            imgData.data[idx+1] = parseInt(m[1]);
            imgData.data[idx+2] = parseInt(m[2]);
            imgData.data[idx+3] = Math.round(Math.max(0, Math.min(1, alpha)) * 255);
          }
        }
      }
      ctx.putImageData(imgData, PAD.left, PAD.top);
    }

    // ── Grid lines ────────────────────────────────────────────────────────
    ctx.strokeStyle = "rgba(42, 48, 80, 0.5)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 6; i++) {
      const cx = PAD.left + (i / 6) * plotW;
      ctx.beginPath(); ctx.moveTo(cx, PAD.top); ctx.lineTo(cx, PAD.top + plotH); ctx.stroke();
    }
    for (let i = 0; i <= 5; i++) {
      const cy = PAD.top + (i / 5) * plotH;
      ctx.beginPath(); ctx.moveTo(PAD.left, cy); ctx.lineTo(PAD.left + plotW, cy); ctx.stroke();
    }

    // ── Axes ──────────────────────────────────────────────────────────────
    ctx.strokeStyle = "rgba(72, 82, 128, 0.9)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(PAD.left, PAD.top);
    ctx.lineTo(PAD.left, PAD.top + plotH);
    ctx.lineTo(PAD.left + plotW, PAD.top + plotH);
    ctx.stroke();

    // Tick labels
    ctx.fillStyle = "rgba(136, 145, 180, 0.8)";
    ctx.font = "10px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    for (let i = 0; i <= 5; i++) {
      const v = lerp(x0Min, x0Max, i / 5);
      ctx.fillText(v.toFixed(1), PAD.left + (i / 5) * plotW, H - 10);
    }
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const v = lerp(x1Max, x1Min, i / 4);
      ctx.fillText(v.toFixed(1), PAD.left - 6, PAD.top + (i / 4) * plotH + 4);
    }

    // Axis names
    ctx.fillStyle = "rgba(136, 145, 180, 0.6)";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(xLabel, PAD.left + plotW / 2, H - 2);
    ctx.save();
    ctx.translate(14, PAD.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();

    // ── Training points ───────────────────────────────────────────────────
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

    // ── Probe point ───────────────────────────────────────────────────────
    if (probe) {
      const cx = toCanvasX(probe.x0);
      const cy = toCanvasY(probe.x1);
      const colour = colorMap[probe.label] ?? "rgba(255,255,255,0.9)";

      // Outer ring
      ctx.save();
      ctx.shadowColor = colour;
      ctx.shadowBlur = 16;
      ctx.beginPath();
      ctx.arc(cx, cy, 9, 0, Math.PI * 2);
      ctx.strokeStyle = colour;
      ctx.lineWidth = 2.5;
      ctx.stroke();
      // Inner dot
      ctx.beginPath();
      ctx.arc(cx, cy, 5, 0, Math.PI * 2);
      ctx.fillStyle = colour;
      ctx.fill();
      ctx.restore();

      // Label
      ctx.fillStyle = "rgba(255,255,255,0.9)";
      ctx.font = "bold 10px Inter, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`→ ${probe.label}`, cx + 12, cy - 4);
    }

    // ── Status overlay ────────────────────────────────────────────────────
    if (status) {
      ctx.fillStyle = "rgba(136,145,180,0.65)";
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.textAlign = "left";
      ctx.fillText(status, PAD.left + 8, PAD.top + 14);
    }
  }, [points, boundary, colorMap, xLabel, yLabel, probe, status, confidences]);

  return (
    <div style={{ position: "relative", width: "100%", aspectRatio: "16/9" }}>
      <canvas
        ref={canvasRef}
        width={640}
        height={360}
        style={{ width: "100%", height: "100%", borderRadius: "var(--radius-md)" }}
      />
      {!offscreenRef.current && points.length === 0 && !boundary && (
        <div style={{
          position: "absolute", inset: 0, display: "flex",
          alignItems: "center", justifyContent: "center",
          color: "var(--color-text-muted)", fontSize: "0.85rem",
          flexDirection: "column", gap: 8,
        }}>
          <span style={{ fontSize: "2rem", opacity: 0.3 }}>◈</span>
          Start training to see the decision boundary
        </div>
      )}
    </div>
  );
}

export default memo(DecisionBoundaryCanvas);
