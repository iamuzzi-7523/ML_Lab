import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = {
  title: "MLLab — See How Machine Learning Learns",
  description: "An interactive playground for understanding machine learning algorithms through mathematics, visualization, and prediction.",
};

const FEATURES = [
  {
    icon: "∑",
    title: "Interactive Mathematics",
    desc: "Watch every update to θ₀, θ₁ and the gradient ∇J(θ) rendered live, step by step.",
    color: "var(--color-brand-400)",
  },
  {
    icon: "⬡",
    title: "Visual Training",
    desc: "Animated regression line, live loss curve, and a 3D cost-surface contour plot.",
    color: "#a78bfa",
  },
  {
    icon: "◈",
    title: "Prediction Explainer",
    desc: "Enter any input and see the full path: raw input → preprocessing → model → prediction.",
    color: "#34d399",
  },
  {
    icon: "⊟",
    title: "Experiment History",
    desc: "Every run is saved. Replay any training session and compare metrics across experiments.",
    color: "#fb923c",
  },
];

export default function HomePage() {
  return (
    <div style={{ padding: "48px 48px 80px", maxWidth: 900 }}>
      {/* Hero */}
      <div className="animate-fadeUp" style={{ marginBottom: 64 }}>
        <div style={{
          display: "inline-flex", alignItems: "center", gap: 8,
          background: "rgba(59,110,248,0.1)",
          border: "1px solid rgba(59,110,248,0.3)",
          borderRadius: 99, padding: "4px 14px",
          fontSize: "0.78rem", color: "var(--color-brand-300)",
          marginBottom: 24,
        }}>
          <span className="status-dot complete" />
          Regression &amp; Classification Suite Live — Linear Reg, Logistic Reg, KNN, Decision Tree, Naive Bayes
        </div>

        <h1 style={{
          fontSize: "clamp(2rem, 5vw, 3.2rem)",
          fontWeight: 800,
          lineHeight: 1.15,
          letterSpacing: "-0.02em",
          marginBottom: 20,
          background: "linear-gradient(135deg, var(--color-text-primary) 40%, var(--color-brand-300))",
          WebkitBackgroundClip: "text",
          WebkitTextFillColor: "transparent",
        }}>
          See how machine<br />learning <em style={{ fontStyle: "normal", WebkitTextFillColor: "var(--color-brand-400)" }}>learns</em>.
        </h1>

        <p style={{
          fontSize: "1.05rem",
          color: "var(--color-text-secondary)",
          lineHeight: 1.7,
          maxWidth: 540,
          marginBottom: 36,
        }}>
          MLLab exposes the process behind the prediction. Load a dataset,
          configure gradient descent, watch every parameter update in real time,
          and understand the mathematics at each step.
        </p>

        <div style={{ display: "flex", gap: 14, flexWrap: "wrap" }}>
          <Link href="/playground" className="btn btn-primary" style={{ fontSize: "0.95rem", padding: "11px 28px" }}>
            Open Playground ⚗ →
          </Link>
          <Link href="/algorithms" className="btn btn-ghost" style={{ fontSize: "0.95rem", padding: "11px 22px" }}>
            Explore &amp; Compare Algorithms ◈
          </Link>
          <Link href="/experiments" className="btn btn-ghost" style={{ fontSize: "0.95rem", padding: "11px 22px" }}>
            View Saved Runs
          </Link>
        </div>
      </div>

      {/* Feature grid */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 18 }}>
        {FEATURES.map((f, i) => (
          <div
            key={f.title}
            className="glass animate-fadeUp"
            style={{ padding: "24px 26px", animationDelay: `${i * 80}ms` }}
          >
            <div style={{
              fontSize: "1.8rem",
              color: f.color,
              marginBottom: 14,
              lineHeight: 1,
            }}>{f.icon}</div>
            <h2 style={{ fontSize: "1rem", fontWeight: 700, marginBottom: 8, color: "var(--color-text-primary)" }}>
              {f.title}
            </h2>
            <p style={{ fontSize: "0.865rem", color: "var(--color-text-secondary)", lineHeight: 1.65, margin: 0 }}>
              {f.desc}
            </p>
          </div>
        ))}
      </div>

      {/* Quick math teaser */}
      <div className="glass animate-fadeUp" style={{ marginTop: 32, padding: "24px 28px", animationDelay: "320ms" }}>
        <div className="label" style={{ marginBottom: 14 }}>What you'll see at every step</div>
        <div className="math-block">
          <div>θ ← θ − α · ∇J(θ)</div>
          <div style={{ marginTop: 6, color: "var(--color-text-secondary)", fontSize: "0.75rem" }}>
            θ_before: [0.000, 0.000] &nbsp;|&nbsp; gradient: [−4.250, −3.610]
          </div>
          <div style={{ color: "var(--color-text-secondary)", fontSize: "0.75rem" }}>
            θ_after:  [0.043, 0.036] &nbsp;|&nbsp; loss_before: 24.50 → loss_after: 22.18
          </div>
        </div>
      </div>
    </div>
  );
}
