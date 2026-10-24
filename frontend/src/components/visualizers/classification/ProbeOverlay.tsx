/**
 * ProbeOverlay
 *
 * Invisible SVG overlay placed on top of classification canvases.
 * On click, emits the (x0, x1) canvas-coordinate as a data-space point.
 * The parent calls the backend predict and renders a floating popup.
 *
 * Props:
 *   bounds   – data-space extent of the canvas (x0Min/Max, x1Min/Max)
 *   onProbe  – receives { x0, x1 } in data space
 *   result   – PredictResponse | null to render as popup
 *   colorMap – class → colour for the popup dot
 */
"use client";
import { useRef, useCallback } from "react";
import type { PredictResponse } from "@/types";

export interface CanvasBounds {
  x0Min: number; x0Max: number;
  x1Min: number; x1Max: number;
}

interface Props {
  bounds: CanvasBounds | null;
  onProbe: (x0: number, x1: number) => void;
  result: PredictResponse | null;
  colorMap: Record<string, string>;
  loading: boolean;
  /** Pixel position of last click relative to the overlay element */
  clickPos: { px: number; py: number } | null;
}

export default function ProbeOverlay({
  bounds, onProbe, result, colorMap, loading, clickPos,
}: Props) {
  const ref = useRef<SVGSVGElement>(null);

  const handleClick = useCallback((e: React.MouseEvent<SVGSVGElement>) => {
    if (!bounds || !ref.current) return;
    const rect = ref.current.getBoundingClientRect();
    const px = (e.clientX - rect.left) / rect.width;   // 0..1
    const py = (e.clientY - rect.top)  / rect.height;  // 0..1
    const x0 = bounds.x0Min + px * (bounds.x0Max - bounds.x0Min);
    const x1 = bounds.x1Max - py * (bounds.x1Max - bounds.x1Min); // y-axis flipped
    onProbe(x0, x1);
  }, [bounds, onProbe]);

  const predicted = result ? String(result.prediction) : null;
  const colour = predicted ? (colorMap[predicted] ?? "rgba(150,150,200,0.9)") : null;

  return (
    <svg
      ref={ref}
      onClick={handleClick}
      style={{
        position: "absolute", inset: 0, width: "100%", height: "100%",
        cursor: bounds ? "crosshair" : "default",
        zIndex: 10,
      }}
    >
      {/* Probe dot */}
      {clickPos && (
        <circle
          cx={`${clickPos.px * 100}%`}
          cy={`${clickPos.py * 100}%`}
          r={7}
          fill={colour ?? "rgba(255,255,255,0.6)"}
          stroke="white"
          strokeWidth={2}
          opacity={0.9}
        />
      )}

      {/* Popup tooltip */}
      {clickPos && (
        <foreignObject
          x={`${Math.min(clickPos.px * 100, 72)}%`}
          y={`${Math.max(clickPos.py * 100 - 18, 2)}%`}
          width={160} height={90}
          style={{ overflow: "visible" }}
        >
          <div style={{
            background: "rgba(14,16,24,0.92)",
            border: `1px solid ${colour ?? "rgba(96,145,252,0.5)"}`,
            borderRadius: 8,
            padding: "8px 10px",
            fontSize: "0.72rem",
            fontFamily: "var(--font-mono)",
            boxShadow: "0 4px 20px rgba(0,0,0,0.5)",
            pointerEvents: "none",
            lineHeight: 1.6,
            minWidth: 140,
          }}>
            {loading ? (
              <span style={{ color: "rgba(136,145,180,0.7)" }}>Probing…</span>
            ) : result ? (
              <>
                <div style={{ color: colour ?? "var(--color-brand-300)", fontWeight: 700, marginBottom: 3 }}>
                  ▣ {predicted}
                </div>
                {result.probabilities && Object.entries(result.probabilities)
                  .sort(([,a],[,b]) => b - a)
                  .map(([cls, prob]) => (
                    <div key={cls} style={{ display: "flex", justifyContent: "space-between", gap: 8 }}>
                      <span style={{ color: colorMap[cls] ?? "rgba(136,145,180,0.7)" }}>{cls}</span>
                      <span style={{ color: "rgba(200,210,240,0.8)" }}>{(prob * 100).toFixed(1)}%</span>
                    </div>
                  ))
                }
              </>
            ) : null}
          </div>
        </foreignObject>
      )}
    </svg>
  );
}
