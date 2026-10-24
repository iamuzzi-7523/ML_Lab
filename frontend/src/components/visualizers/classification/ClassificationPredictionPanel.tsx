/**
 * ClassificationPredictionPanel
 *
 * Prediction UI for classification models:
 *  - Input one value per feature
 *  - Shows predicted class + probability bars (if available)
 *  - Shows preprocessing steps applied
 */
"use client";
import { useState } from "react";
import type { PredictResponse } from "@/types";
import { api } from "@/lib/api";

interface Props {
  runId: string | null;
  features: string[];
}

export default function ClassificationPredictionPanel({ runId, features }: Props) {
  const [inputs,  setInputs]  = useState<Record<string, string>>({});
  const [result,  setResult]  = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error,   setError]   = useState<string | null>(null);

  const handlePredict = async () => {
    if (!runId) return;
    const x = features.map((f) => parseFloat(inputs[f] ?? "0"));
    if (x.some((v) => !isFinite(v))) { setError("All inputs must be valid numbers"); return; }

    setLoading(true);
    setError(null);
    try {
      const res = await api.predict(runId, x);
      setResult(res);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Prediction failed");
    } finally {
      setLoading(false);
    }
  };

  if (!runId) {
    return (
      <div style={{ color: "var(--color-text-muted)", fontSize: "0.82rem", textAlign: "center",
        padding: "24px 12px" }}>
        Complete training to use prediction
      </div>
    );
  }

  const probabilities = result?.probabilities;
  const maxProb = probabilities
    ? Math.max(...Object.values(probabilities))
    : 0;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Inputs */}
      {features.map((f) => (
        <div key={f}>
          <div className="label">{f}</div>
          <input
            className="input"
            type="number"
            placeholder="0.0"
            value={inputs[f] ?? ""}
            onChange={(e) => setInputs((prev) => ({ ...prev, [f]: e.target.value }))}
          />
        </div>
      ))}

      <button
        className={`btn btn-primary${loading ? " pulse-glow" : ""}`}
        onClick={handlePredict}
        disabled={loading}
        style={{ width: "100%" }}
      >
        {loading ? "Predicting…" : "▶ Predict"}
      </button>

      {error && (
        <div style={{ color: "rgba(239,68,68,0.9)", fontSize: "0.78rem",
          background: "rgba(239,68,68,0.08)", borderRadius: 6, padding: "8px 10px" }}>
          {error}
        </div>
      )}

      {result && (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {/* Prediction result */}
          <div style={{ background: "rgba(96,145,252,0.08)", borderRadius: 8,
            padding: "12px 14px", border: "1px solid rgba(96,145,252,0.2)" }}>
            <div style={{ fontSize: "0.7rem", color: "var(--color-text-muted)", marginBottom: 4 }}>
              Predicted class
            </div>
            <div style={{ fontSize: "1.4rem", fontWeight: 700,
              color: "var(--color-brand-300)", fontFamily: "var(--font-mono)" }}>
              {String(result.prediction)}
            </div>
          </div>

          {/* Probability bars */}
          {probabilities && Object.keys(probabilities).length > 0 && (
            <div>
              <div style={{ fontSize: "0.7rem", color: "var(--color-text-muted)", marginBottom: 8 }}>
                Class probabilities
              </div>
              {Object.entries(probabilities)
                .sort(([, a], [, b]) => b - a)
                .map(([cls, prob]) => (
                  <div key={cls} style={{ marginBottom: 8 }}>
                    <div style={{ display: "flex", justifyContent: "space-between",
                      fontSize: "0.75rem", marginBottom: 3 }}>
                      <span style={{ color: "var(--color-text-secondary)",
                        fontFamily: "var(--font-mono)" }}>{cls}</span>
                      <span style={{ color: "var(--color-brand-300)",
                        fontFamily: "var(--font-mono)", fontWeight: 600 }}>
                        {(prob * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div style={{ height: 6, borderRadius: 3,
                      background: "rgba(42,48,80,0.6)", overflow: "hidden" }}>
                      <div style={{
                        height: "100%",
                        width: `${(prob / maxProb) * 100}%`,
                        borderRadius: 3,
                        background: prob === maxProb
                          ? "var(--color-brand-500)"
                          : "rgba(96,145,252,0.4)",
                        transition: "width 0.4s ease",
                      }} />
                    </div>
                  </div>
                ))}
            </div>
          )}

          {/* Preprocessing steps */}
          {result.preprocessing.steps.length > 0 && (
            <div>
              <div style={{ fontSize: "0.7rem", color: "var(--color-text-muted)", marginBottom: 6 }}>
                Preprocessing applied
              </div>
              {result.preprocessing.steps.map((step, i) => (
                <div key={i} style={{ fontSize: "0.72rem", fontFamily: "var(--font-mono)",
                  color: "var(--color-text-muted)", marginBottom: 3 }}>
                  <span style={{ color: "var(--color-text-secondary)" }}>{step.feature}</span>
                  {" "}{step.formula}
                  {" → "}<span style={{ color: "var(--color-brand-300)" }}>
                    {step.scaled_value.toFixed(4)}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
