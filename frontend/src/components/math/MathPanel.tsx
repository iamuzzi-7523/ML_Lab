"use client";
import type { TrainingStep } from "@/types";

interface Props {
  step: TrainingStep | null;
  features: string[];
  target: string;
  learningRate: number;
}

function Row({ label, value, highlight = false }: { label: string; value: string; highlight?: boolean }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 12 }}>
      <span style={{ color: "var(--color-text-muted)", fontSize: "0.78rem" }}>{label}</span>
      <span style={{
        fontFamily: "var(--font-mono)", fontSize: "0.82rem",
        color: highlight ? "var(--color-brand-300)" : "var(--color-text-primary)",
      }}>{value}</span>
    </div>
  );
}

export default function MathPanel({ step, features, target, learningRate }: Props) {
  if (!step) {
    return (
      <div style={{
        display: "flex", alignItems: "center", justifyContent: "center", height: "100%",
        color: "var(--color-text-muted)", fontSize: "0.82rem", flexDirection: "column", gap: 6,
      }}>
        <span style={{ fontSize: "1.6rem", opacity: 0.3 }}>∑</span>
        Math panel appears during training
      </div>
    );
  }

  const theta = step.theta_after;
  const thetaBefore = step.theta_before;
  const grad = step.gradient;
  const featureLine = features.map((f, i) => `θ${i + 1}·${f}`).join(" + ");

  return (
    <div style={{ fontSize: "0.83rem", display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Model formula */}
      <div className="math-block" style={{ fontSize: "0.88rem" }}>
        ŷ = θ₀ + {featureLine}
      </div>

      {/* Parameters */}
      <div>
        <div className="label">Parameters (θ_after)</div>
        <div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 6 }}>
          <Row label="θ₀ (bias)" value={theta[0]?.toFixed(6) ?? "—"} highlight />
          {features.map((f, i) => (
            <Row key={f} label={`θ${i + 1} (${f})`} value={theta[i + 1]?.toFixed(6) ?? "—"} highlight />
          ))}
        </div>
      </div>

      <div className="divider" />

      {/* Gradient + update */}
      <div>
        <div className="label">Gradient ∇J(θ)</div>
        <div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 6 }}>
          {grad.map((g, i) => (
            <Row key={i} label={`∂J/∂θ${i}`} value={g.toFixed(6)} />
          ))}
        </div>
      </div>

      <div className="math-block" style={{ fontSize: "0.78rem", lineHeight: 1.9 }}>
        <div style={{ color: "var(--color-text-muted)" }}>θ ← θ − α · ∇J(θ)  &nbsp; α = {learningRate}</div>
        <div>θ_before: [{thetaBefore.map((v) => v.toFixed(4)).join(", ")}]</div>
        <div>gradient: [{grad.map((v) => v.toFixed(4)).join(", ")}]</div>
        <div style={{ color: "var(--color-brand-300)" }}>θ_after:  [{theta.map((v) => v.toFixed(4)).join(", ")}]</div>
      </div>

      <div className="divider" />

      {/* Cost */}
      <div>
        <div className="label">Cost J(θ) = 1/2m Σ(ŷᵢ − yᵢ)²</div>
        <div style={{ display: "flex", gap: 12, marginTop: 8 }}>
          <div className="metric-card" style={{ flex: 1 }}>
            <div className="metric-value" style={{ fontSize: "1.05rem" }}>{step.loss_before.toFixed(4)}</div>
            <div className="metric-label">Before</div>
          </div>
          <div style={{ display: "flex", alignItems: "center", color: "var(--color-text-muted)", fontSize: "1rem" }}>→</div>
          <div className="metric-card" style={{ flex: 1, borderColor: "rgba(59,110,248,0.35)" }}>
            <div className="metric-value" style={{ fontSize: "1.05rem" }}>{step.loss_after.toFixed(4)}</div>
            <div className="metric-label">After</div>
          </div>
        </div>
        <div style={{ fontSize: "0.72rem", color: "var(--color-text-muted)", marginTop: 6 }}>
          Δ = {(step.loss_after - step.loss_before).toFixed(6)}
        </div>
      </div>
    </div>
  );
}
