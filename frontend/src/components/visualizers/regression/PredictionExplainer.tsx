"use client";
import { useState } from "react";
import { api } from "@/lib/api";
import type { PredictResponse, PreprocessStep } from "@/types";

interface Props {
  runId: string | null;
  features: string[];
}

function PreprocessRow({ s }: { s: PreprocessStep }) {
  return (
    <div style={{
      background: "var(--color-surface-1)", border: "1px solid var(--color-border-soft)",
      borderRadius: "var(--radius-sm)", padding: "10px 14px", marginBottom: 8,
    }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
        <span style={{ fontSize: "0.8rem", fontWeight: 600 }}>{s.feature}</span>
        <span className="badge badge-amber">Standard Scaling</span>
      </div>
      <div className="math-block" style={{ fontSize: "0.76rem" }}>
        <div style={{ color: "var(--color-text-muted)" }}>
          x_scaled = (x − μ_train) / σ_train
        </div>
        <div style={{ marginTop: 4 }}>
          = ({s.raw_value.toFixed(4)} − {s.mean_train.toFixed(4)}) / {s.std_train.toFixed(4)}
        </div>
        <div style={{ color: "var(--color-brand-300)", marginTop: 2 }}>
          = {s.scaled_value.toFixed(4)}
        </div>
      </div>
    </div>
  );
}

export default function PredictionExplainer({ runId, features }: Props) {
  const [inputs, setInputs]   = useState<Record<string, string>>({});
  const [result, setResult]   = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState<string | null>(null);

  const handlePredict = async () => {
    if (!runId) return;
    const x = features.map((f) => parseFloat(inputs[f] ?? "0"));
    if (x.some(isNaN)) { setError("Please enter valid numbers for all features."); return; }
    setLoading(true); setError(null);
    try {
      const res = await api.predict(runId, x);
      setResult(res);
    } catch (e: unknown) { setError(String(e)); }
    finally { setLoading(false); }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="label">Prediction Explainer</div>

      {/* Input fields */}
      <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
        {features.map((f) => (
          <div key={f}>
            <label className="label" style={{ marginBottom: 4 }}>{f}</label>
            <input
              className="input"
              type="number"
              step="any"
              placeholder={`Enter ${f}…`}
              value={inputs[f] ?? ""}
              onChange={(e) => setInputs((prev) => ({ ...prev, [f]: e.target.value }))}
            />
          </div>
        ))}
      </div>

      <button
        className="btn btn-primary"
        style={{ width: "100%" }}
        onClick={handlePredict}
        disabled={!runId || loading}
      >
        {loading ? "Computing…" : "Predict & Explain →"}
      </button>

      {error && (
        <div style={{ fontSize: "0.8rem", color: "var(--color-error)", padding: "8px 12px",
          background: "rgba(239,68,68,0.08)", borderRadius: "var(--radius-sm)" }}>
          {error}
        </div>
      )}

      {result && (
        <div className="animate-fadeUp" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {/* ① Preprocessing (Fix D) */}
          {result.preprocessing.steps.length > 0 && (
            <div>
              <div style={{ fontSize: "0.78rem", fontWeight: 600, marginBottom: 8,
                color: "var(--color-text-secondary)" }}>
                ① Preprocessing
              </div>
              {result.preprocessing.steps.map((s) => (
                <PreprocessRow key={s.feature} s={s} />
              ))}
            </div>
          )}

          {/* ② Model calculation */}
          <div>
            <div style={{ fontSize: "0.78rem", fontWeight: 600, marginBottom: 8,
              color: "var(--color-text-secondary)" }}>
              {result.preprocessing.steps.length > 0 ? "② " : ""}Model Calculation
            </div>
            <div className="math-block" style={{ fontSize: "0.78rem", lineHeight: 2 }}>
              <div style={{ color: "var(--color-text-muted)" }}>{String(result.explanation.formula ?? "")}</div>
              {(result.explanation.terms as {label:string;coef:number;feature_value:number;value:number}[] ?? []).map((t, i) => (
                <div key={i}>
                  {t.label} = {t.coef.toFixed(4)} × {t.feature_value.toFixed(4)}{" "}
                  <span style={{ color: "var(--color-text-muted)" }}>= {t.value.toFixed(4)}</span>
                </div>
              ))}
              <div style={{ borderTop: "1px solid var(--color-border-soft)", marginTop: 6, paddingTop: 6,
                color: "var(--color-brand-300)", fontWeight: 600 }}>
                ŷ = {typeof result.prediction === "number" ? result.prediction.toFixed(4) : result.prediction}
              </div>
            </div>
          </div>

          {/* Final answer */}
          <div style={{ textAlign: "center", padding: "16px",
            background: "rgba(59,110,248,0.08)", borderRadius: "var(--radius-md)",
            border: "1px solid rgba(59,110,248,0.25)" }}>
            <div style={{ fontSize: "0.75rem", color: "var(--color-text-muted)", marginBottom: 4 }}>Prediction</div>
            <div style={{ fontSize: "2rem", fontWeight: 800, fontFamily: "var(--font-mono)",
              color: "var(--color-brand-300)" }}>
              {typeof result.prediction === "number" ? result.prediction.toFixed(4) : result.prediction}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
