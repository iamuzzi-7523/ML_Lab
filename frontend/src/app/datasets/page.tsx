"use client";
import { useState, useEffect } from "react";
import { useRouter } from "next/navigation";
import { api } from "@/lib/api";
import type { SampleDataset, LoadedDataset, DatasetProfile } from "@/types";

export default function DatasetsPage() {
  const router = useRouter();
  const [samples, setSamples]       = useState<SampleDataset[]>([]);
  const [loaded, setLoaded]         = useState<LoadedDataset | null>(null);
  const [profile, setProfile]       = useState<DatasetProfile | null>(null);
  const [preview, setPreview]       = useState<{ columns: string[]; rows: unknown[][] } | null>(null);
  const [loading, setLoading]       = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [error, setError]           = useState<string | null>(null);

  useEffect(() => { api.listSamples().then(setSamples).catch(console.error); }, []);

  const loadDataset = async (key: string) => {
    setLoading(true); setError(null);
    try {
      const ds = await api.loadSample(key);
      setLoaded(ds);
      const [prof, prev] = await Promise.all([
        api.profileDataset(ds.version_id),
        api.previewDataset(ds.version_id),
      ]);
      setProfile(prof);
      setPreview(prev);
    } catch (e: unknown) { setError(String(e)); }
    finally { setLoading(false); }
  };

  const handleFile = async (file: File) => {
    if (!file.name.endsWith(".csv")) { setError("Only CSV files are supported."); return; }
    setLoading(true); setError(null);
    try {
      const ds = await api.uploadDataset(file);
      setLoaded(ds);
      const [prof, prev] = await Promise.all([
        api.profileDataset(ds.version_id),
        api.previewDataset(ds.version_id),
      ]);
      setProfile(prof);
      setPreview(prev);
    } catch (e: unknown) { setError(String(e)); }
    finally { setLoading(false); }
  };

  return (
    <div style={{ padding: "40px 48px 80px" }}>
      <div style={{ marginBottom: 36 }}>
        <h1 style={{ fontSize: "1.8rem", fontWeight: 800, marginBottom: 8 }}>Dataset Lab</h1>
        <p style={{ color: "var(--color-text-secondary)", fontSize: "0.9rem" }}>
          Load a sample dataset or upload your own CSV to begin.
        </p>
      </div>

      {error && (
        <div style={{
          background: "rgba(239,68,68,0.1)", border: "1px solid rgba(239,68,68,0.4)",
          borderRadius: "var(--radius-md)", padding: "12px 16px",
          color: "#fca5a5", marginBottom: 20, fontSize: "0.875rem",
        }}>{error}</div>
      )}

      <div style={{ display: "grid", gridTemplateColumns: loaded ? "1fr 1.6fr" : "1fr", gap: 24 }}>
        {/* Left — selection panel */}
        <div>
          {/* Sample datasets */}
          <div className="glass" style={{ padding: "22px 24px", marginBottom: 18 }}>
            <div className="label">Sample Datasets</div>
            <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 10 }}>
              {samples.map((s) => (
                <button
                  key={s.key}
                  className="btn btn-ghost"
                  style={{
                    justifyContent: "flex-start", textAlign: "left",
                    borderColor: loaded?.name === s.name ? "var(--color-brand-500)" : undefined,
                    color: loaded?.name === s.name ? "var(--color-brand-300)" : undefined,
                  }}
                  onClick={() => loadDataset(s.key)}
                  disabled={loading}
                >
                  <span>⊞</span>
                  <div>
                    <div style={{ fontWeight: 600, fontSize: "0.85rem" }}>{s.name}</div>
                    <div style={{ fontSize: "0.73rem", color: "var(--color-text-muted)", marginTop: 1 }}>
                      {s.description}
                    </div>
                  </div>
                </button>
              ))}
            </div>
          </div>

          {/* ── Upload zone ── */}
          <div
            className="glass"
            onDragEnter={() => setDragActive(true)}
            onDragLeave={() => setDragActive(false)}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault(); setDragActive(false);
              const f = e.dataTransfer.files[0]; if (f) handleFile(f);
            }}
            style={{
              padding: "28px 24px", textAlign: "center", cursor: "pointer",
              borderColor: dragActive ? "var(--color-brand-500)"
                : loading ? "rgba(59,110,248,0.4)" : undefined,
              background: dragActive ? "rgba(59,110,248,0.08)"
                : loading ? "rgba(59,110,248,0.04)" : undefined,
              transition: "all 0.2s",
              position: "relative", overflow: "hidden",
            }}
            onClick={() => {
              if (loading) return;
              (document.getElementById("csv-upload") as HTMLInputElement)?.click();
            }}
          >
            <input id="csv-upload" type="file" accept=".csv" style={{ display: "none" }}
              onChange={(e) => { const f = e.target.files?.[0]; if (f) handleFile(f); }} />

            {/* Animated shimmer while uploading */}
            {loading && (
              <div style={{
                position: "absolute", inset: 0, overflow: "hidden", zIndex: 0,
              }}>
                <div style={{
                  position: "absolute", top: 0, left: "-100%",
                  width: "60%", height: "100%",
                  background: "linear-gradient(90deg, transparent, rgba(59,110,248,0.12), transparent)",
                  animation: "shimmer 1.4s ease infinite",
                }} />
              </div>
            )}

            <div style={{ position: "relative", zIndex: 1 }}>
              <div style={{ fontSize: "2.2rem", marginBottom: 10, opacity: loading ? 0.4 : 1 }}>
                {loading ? "⏳" : dragActive ? "📂" : "📁"}
              </div>
              <div style={{ fontWeight: 700, fontSize: "0.9rem", marginBottom: 6 }}>
                {loading ? "Processing…" : dragActive ? "Release to upload" : "Drop a CSV or click to browse"}
              </div>
              <div style={{ fontSize: "0.75rem", color: "var(--color-text-muted)", lineHeight: 1.6 }}>
                {loading
                  ? "Profiling columns and computing statistics…"
                  : "Supports standard CSV with a header row · max 50 000 rows · 10 MB"
                }
              </div>
              {!loading && (
                <div style={{
                  marginTop: 14, display: "inline-flex", alignItems: "center", gap: 8,
                  fontSize: "0.72rem", padding: "5px 12px",
                  background: "rgba(59,110,248,0.1)",
                  border: "1px solid rgba(59,110,248,0.25)",
                  borderRadius: 99, color: "var(--color-brand-300)",
                }}>
                  <span>⬆</span> Browse file
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Right — profile + preview */}
        {loaded && profile && (
          <div style={{ display: "flex", flexDirection: "column", gap: 18 }} className="animate-fadeUp">
            {/* Header */}
            <div className="glass" style={{ padding: "18px 22px" }}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 12 }}>
                <div>
                  <div style={{ fontWeight: 700, fontSize: "1rem" }}>{loaded.name}</div>
                  <div style={{ fontSize: "0.78rem", color: "var(--color-text-muted)", marginTop: 2 }}>
                    {profile.row_count.toLocaleString()} rows · {profile.column_count} columns
                    <span style={{ marginLeft: 8 }} className="badge badge-blue">v1</span>
                  </div>
                </div>
                <button
                  className="btn btn-primary"
                  onClick={() => router.push(`/playground?version_id=${loaded.version_id}&name=${encodeURIComponent(loaded.name)}`)}
                >
                  Use in Playground →
                </button>
              </div>
            </div>

            {/* Stats grid */}
            <div className="glass" style={{ padding: "18px 22px" }}>
              <div className="label" style={{ marginBottom: 12 }}>Column Statistics</div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(160px, 1fr))", gap: 10 }}>
                {profile.columns.map((col) => {
                  const s = profile.stats[col.name];
                  return (
                    <div key={col.name} className="metric-card">
                      <div style={{ fontSize: "0.78rem", fontWeight: 600, marginBottom: 6, color: "var(--color-text-primary)" }}>
                        {col.name}
                      </div>
                      <div style={{ fontSize: "0.7rem", color: "var(--color-text-secondary)", display: "flex", flexDirection: "column", gap: 2 }}>
                        <span className="badge badge-blue" style={{ alignSelf: "flex-start", marginBottom: 4 }}>{col.dtype}</span>
                        {s?.mean != null && <span>mean: <b style={{ color: "var(--color-brand-300)" }}>{s.mean}</b></span>}
                        {s?.std  != null && <span>std:  <b style={{ color: "var(--color-brand-300)" }}>{s.std}</b></span>}
                        {s?.min  != null && <span>min–max: {s.min} – {s.max}</span>}
                        {s?.null_count != null && s.null_count > 0 && (
                          <span style={{ color: "var(--color-warning)" }}>nulls: {s.null_count as number}</span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Data preview */}
            {preview && (
              <div className="glass" style={{ padding: "18px 22px", overflow: "hidden" }}>
                <div className="label" style={{ marginBottom: 12 }}>Preview (first 50 rows)</div>
                <div style={{ overflowX: "auto" }}>
                  <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.8rem" }}>
                    <thead>
                      <tr style={{ borderBottom: "1px solid var(--color-border)" }}>
                        {preview.columns.map((c) => (
                          <th key={c} style={{ padding: "6px 12px", textAlign: "left", color: "var(--color-text-muted)", fontWeight: 500, whiteSpace: "nowrap" }}>
                            {c}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {preview.rows.map((row, i) => (
                        <tr key={i} style={{ borderBottom: "1px solid var(--color-border-soft)" }}>
                          {(row as (string | number)[]).map((cell, j) => (
                            <td key={j} style={{ padding: "5px 12px", color: "var(--color-text-secondary)", fontFamily: "var(--font-mono)" }}>
                              {String(cell)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {loading && (
        <div style={{ position: "fixed", bottom: 24, right: 24 }}
          className="glass-sm">
          <div style={{ padding: "10px 18px", display: "flex", alignItems: "center", gap: 10, fontSize: "0.875rem" }}>
            <span className="status-dot streaming" />
            Loading dataset…
          </div>
        </div>
      )}
    </div>
  );
}
