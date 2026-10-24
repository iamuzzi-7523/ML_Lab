"use client";
import { useState, useEffect } from "react";
import Link from "next/link";
import { api } from "@/lib/api";
import type { RunResult } from "@/types";

function statusBadge(status: string) {
  const cls = status === "complete" ? "badge-green" : status === "error" ? "badge-red" : "badge-amber";
  return <span className={`badge ${cls}`}>{status}</span>;
}

function fmtMs(ms: number | null) {
  if (!ms) return "—";
  if (ms < 1000) return `${ms}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

function fmtDate(iso: string) {
  return new Date(iso).toLocaleString(undefined, { dateStyle: "short", timeStyle: "short" });
}

export default function ExperimentsPage() {
  const [runs, setRuns]           = useState<RunResult[]>([]);
  const [loading, setLoading]     = useState(true);
  const [selected, setSelected]   = useState<RunResult | null>(null);

  useEffect(() => {
    api.listRuns().then(setRuns).catch(console.error).finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div style={{ padding: "48px", color: "var(--color-text-muted)", display: "flex",
        alignItems: "center", gap: 10 }}>
        <span className="status-dot streaming" /> Loading experiments…
      </div>
    );
  }

  return (
    <div style={{ padding: "40px 48px 80px" }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between",
        marginBottom: 32, flexWrap: "wrap", gap: 12 }}>
        <div>
          <h1 style={{ fontSize: "1.8rem", fontWeight: 800, marginBottom: 6 }}>Experiments</h1>
          <p style={{ color: "var(--color-text-secondary)", fontSize: "0.88rem" }}>
            {runs.length} saved run{runs.length !== 1 ? "s" : ""}
          </p>
        </div>
        <Link href="/datasets" className="btn btn-primary">+ New Experiment</Link>
      </div>

      {runs.length === 0 ? (
        <div className="glass" style={{ padding: "56px", textAlign: "center",
          color: "var(--color-text-muted)" }}>
          <div style={{ fontSize: "3rem", marginBottom: 16, opacity: 0.3 }}>⊟</div>
          <div style={{ fontSize: "1rem", fontWeight: 600, marginBottom: 8 }}>No experiments yet</div>
          <p style={{ fontSize: "0.87rem" }}>Go to Dataset Lab to start your first experiment.</p>
          <Link href="/datasets" className="btn btn-primary" style={{ marginTop: 20, display: "inline-flex" }}>
            Open Dataset Lab →
          </Link>
        </div>
      ) : (
        <div style={{ display: "grid", gridTemplateColumns: selected ? "1fr 360px" : "1fr", gap: 20 }}>
          {/* Run list */}
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {runs.map((run) => {
              const m = run.final_metrics;
              const isSelected = selected?.id === run.id;
              return (
                <div
                  key={run.id}
                  className="glass"
                  onClick={() => setSelected(isSelected ? null : run)}
                  style={{
                    padding: "18px 22px", cursor: "pointer",
                    borderColor: isSelected ? "var(--color-brand-500)" : undefined,
                    transition: "border-color 0.15s",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between",
                    flexWrap: "wrap", gap: 10 }}>
                    <div>
                      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
                        {statusBadge(run.status)}
                        <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.72rem",
                          color: "var(--color-text-muted)" }}>
                          {run.id.slice(0, 8)}
                        </span>
                        <span style={{ fontSize: "0.75rem", color: "var(--color-text-muted)" }}>
                          {fmtDate(run.started_at)}
                        </span>
                      </div>
                      <div style={{ fontSize: "0.8rem", color: "var(--color-text-secondary)" }}>
                        Runtime: {fmtMs(run.runtime_ms)}
                        {run.seed != null && (
                          <span style={{ marginLeft: 12 }}>seed: {run.seed}</span>
                        )}
                      </div>
                    </div>

                    {m && 'train_mse' in m && (
                      <div style={{ display: "flex", gap: 10 }}>
                        <div className="metric-card">
                          <div className="metric-value" style={{ fontSize: "1rem" }}>
                            {m.train_mse.toFixed(3)}
                          </div>
                          <div className="metric-label">Train MSE</div>
                        </div>
                        <div className="metric-card">
                          <div className="metric-value" style={{ fontSize: "1rem" }}>
                            {m.validation_mse.toFixed(3)}
                          </div>
                          <div className="metric-label">Val MSE</div>
                        </div>
                        <div className="metric-card">
                          <div className="metric-value" style={{ fontSize: "1rem" }}>
                            {m.train_r2.toFixed(3)}
                          </div>
                          <div className="metric-label">R²</div>
                        </div>
                      </div>
                    )}
                    {m && 'task_type' in m && m.task_type === 'classification' && (
                      <div style={{ display: "flex", gap: 10 }}>
                        <div className="metric-card">
                          <div className="metric-value" style={{ fontSize: "1rem" }}>
                            {(m.train.accuracy * 100).toFixed(1)}%
                          </div>
                          <div className="metric-label">Train Acc</div>
                        </div>
                        <div className="metric-card">
                          <div className="metric-value" style={{ fontSize: "1rem" }}>
                            {(m.test.accuracy * 100).toFixed(1)}%
                          </div>
                          <div className="metric-label">Test Acc</div>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Detail panel */}
          {selected && (
            <div className="glass animate-fadeUp" style={{ padding: "22px 24px",
              height: "fit-content", position: "sticky", top: 20 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center",
                marginBottom: 16 }}>
                <div style={{ fontWeight: 700 }}>Run Detail</div>
                <button className="btn-icon" onClick={() => setSelected(null)}>✕</button>
              </div>

              <div style={{ fontFamily: "var(--font-mono)", fontSize: "0.72rem",
                color: "var(--color-text-muted)", marginBottom: 16 }}>
                {selected.id}
              </div>

              {selected.final_metrics && 'train_mse' in selected.final_metrics && (() => {
                const m = selected.final_metrics as import('@/types').RunMetrics;
                const rows: [string, string][] = [
                  ["Train MSE",  m.train_mse.toFixed(5)],
                  ["Train RMSE", m.train_rmse.toFixed(5)],
                  ["Train MAE",  m.train_mae.toFixed(5)],
                  ["Train R²",   m.train_r2.toFixed(5)],
                  ["Val MSE",    m.validation_mse.toFixed(5)],
                  ["Val RMSE",   m.validation_rmse.toFixed(5)],
                  ["Val R²",     m.validation_r2.toFixed(5)],
                  ["Test MSE",   m.test_mse.toFixed(5)],
                  ["Test R²",    m.test_r2.toFixed(5)],
                ];
                return (
                  <div>
                    <div className="label" style={{ marginBottom: 10 }}>Metrics</div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                      {rows.map(([label, val]) => (
                        <div key={label} style={{ display: "flex", justifyContent: "space-between",
                          fontSize: "0.8rem", padding: "4px 0",
                          borderBottom: "1px solid var(--color-border-soft)" }}>
                          <span style={{ color: "var(--color-text-muted)" }}>{label}</span>
                          <span style={{ fontFamily: "var(--font-mono)", color: "var(--color-brand-300)" }}>{val}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })()}

              {selected.final_model_state && 'theta' in selected.final_model_state &&
               Array.isArray(selected.final_model_state.theta) && (
                <div style={{ marginTop: 18 }}>
                  <div className="label" style={{ marginBottom: 10 }}>Final θ</div>
                  <div className="math-block" style={{ fontSize: "0.76rem" }}>
                    {(selected.final_model_state.theta as number[]).map((v, i) => (
                      <div key={i}>θ{i} = {v.toFixed(6)}</div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
