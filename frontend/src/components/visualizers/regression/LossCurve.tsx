"use client";
import {
  LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend
} from "recharts";
import type { TrainingStep } from "@/types";

interface Props {
  steps: TrainingStep[];
  currentStep: number;
}

export default function LossCurve({ steps, currentStep }: Props) {
  // Downsample to max 500 points for performance
  const maxPoints = 500;
  const stride = steps.length > maxPoints ? Math.ceil(steps.length / maxPoints) : 1;
  const data = steps
    .filter((_, i) => i % stride === 0 || i === steps.length - 1)
    .map((s) => ({
      step:         s.step,
      "Train Loss": parseFloat(s.loss_after.toFixed(5)),
    }));

  const currentData = data.slice(0, Math.ceil((currentStep + 1) / stride));
  const currentLoss = steps[currentStep]?.loss_after;

  if (steps.length === 0) {
    return (
      <div style={{
        height: 180, display: "flex", alignItems: "center", justifyContent: "center",
        color: "var(--color-text-muted)", fontSize: "0.82rem", flexDirection: "column", gap: 6,
      }}>
        <span style={{ fontSize: "1.6rem", opacity: 0.3 }}>~</span>
        Loss curve will appear here
      </div>
    );
  }

  return (
    <div style={{ paddingTop: 8 }}>
      {currentLoss != null && (
        <div style={{ display: "flex", gap: 16, marginBottom: 12, flexWrap: "wrap" }}>
          <div className="metric-card" style={{ flex: 1, minWidth: 100 }}>
            <div className="metric-value">{currentLoss.toFixed(4)}</div>
            <div className="metric-label">Train Loss</div>
          </div>
          <div className="metric-card" style={{ flex: 1, minWidth: 100 }}>
            <div className="metric-value">{currentStep + 1}</div>
            <div className="metric-label">Step</div>
          </div>
        </div>
      )}
      <ResponsiveContainer width="100%" height={160}>
        <LineChart data={currentData} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(42,48,80,0.7)" />
          <XAxis
            dataKey="step"
            stroke="rgba(77,86,128,0.6)"
            tick={{ fill: "rgba(136,145,180,0.7)", fontSize: 10 }}
          />
          <YAxis
            stroke="rgba(77,86,128,0.6)"
            tick={{ fill: "rgba(136,145,180,0.7)", fontSize: 10 }}
            width={50}
          />
          <Tooltip
            contentStyle={{
              background: "var(--color-surface-2)", border: "1px solid var(--color-border)",
              borderRadius: 8, fontSize: "0.8rem",
            }}
            labelStyle={{ color: "var(--color-text-muted)" }}
          />
          <Legend wrapperStyle={{ fontSize: "0.75rem", paddingTop: 8 }} />
          <Line
            type="monotone"
            dataKey="Train Loss"
            stroke="rgba(96,145,252,0.9)"
            strokeWidth={1.8}
            dot={false}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
