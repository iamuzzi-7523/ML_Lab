/**
 * ClassificationMetricsPanel
 *
 * Displays classification run metrics in a clean panel:
 *  - Per-split accuracy / macro-F1 / weighted-F1
 *  - Confusion matrix (test split) as a coloured grid
 *  - Per-class precision / recall / F1 table
 */
"use client";
import type { ClassificationRunMetrics, ClassificationSplitMetrics } from "@/types";

interface Props {
  metrics: ClassificationRunMetrics;
}

function SplitRow({ label, m }: { label: string; m?: ClassificationSplitMetrics }) {
  if (!m) return null;
  const acc = m.accuracy != null ? (m.accuracy * 100).toFixed(1) + "%" : "—";
  const macroF1 = m.macro_f1 ?? (m as unknown as Record<string, number>)?.f1_macro;
  const weightedF1 = m.weighted_f1 ?? (m as unknown as Record<string, number>)?.f1_weighted;

  return (
    <tr>
      <td style={{ padding: "6px 10px", color: "var(--color-text-muted)", fontSize: "0.75rem" }}>{label}</td>
      <td style={{ padding: "6px 10px", textAlign: "right", fontFamily: "var(--font-mono)", fontSize: "0.8rem",
        color: "var(--color-brand-300)", fontWeight: 600 }}>
        {acc}
      </td>
      <td style={{ padding: "6px 10px", textAlign: "right", fontFamily: "var(--font-mono)", fontSize: "0.8rem",
        color: "var(--color-text-secondary)" }}>
        {macroF1 != null ? Number(macroF1).toFixed(3) : "—"}
      </td>
      <td style={{ padding: "6px 10px", textAlign: "right", fontFamily: "var(--font-mono)", fontSize: "0.8rem",
        color: "var(--color-text-muted)" }}>
        {weightedF1 != null ? Number(weightedF1).toFixed(3) : "—"}
      </td>
    </tr>
  );
}

function ConfusionMatrix({ m }: { m: ClassificationSplitMetrics }) {
  const matrix = m.confusion_matrix;
  if (!matrix || matrix.length === 0) return null;

  const maxVal = Math.max(...matrix.flat());
  const labels = m.per_class.map((p) => p.label);

  return (
    <div>
      <div style={{ fontSize: "0.72rem", color: "var(--color-text-muted)", marginBottom: 8 }}>
        Confusion Matrix (test)
      </div>
      <div style={{ overflowX: "auto" }}>
        <table style={{ borderCollapse: "collapse", fontSize: "0.75rem" }}>
          <thead>
            <tr>
              <th style={{ padding: "4px 8px", color: "var(--color-text-muted)",
                fontSize: "0.65rem", textAlign: "right" }}>↓ Actual / Predicted →</th>
              {labels.map((l) => (
                <th key={l} style={{ padding: "4px 8px", color: "var(--color-text-secondary)",
                  fontFamily: "var(--font-mono)", fontWeight: 500, textAlign: "center" }}>{l}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, ri) => (
              <tr key={ri}>
                <td style={{ padding: "4px 8px", color: "var(--color-text-secondary)",
                  fontFamily: "var(--font-mono)", textAlign: "right", fontWeight: 500 }}>
                  {labels[ri] ?? ri}
                </td>
                {row.map((val, ci) => {
                  const intensity = maxVal > 0 ? val / maxVal : 0;
                  const isDiag = ri === ci;
                  return (
                    <td key={ci} style={{
                      padding: "6px 12px",
                      textAlign: "center",
                      fontFamily: "var(--font-mono)",
                      fontWeight: isDiag ? 700 : 400,
                      background: isDiag
                        ? `rgba(96,145,252,${0.1 + intensity * 0.5})`
                        : intensity > 0
                          ? `rgba(239,68,68,${intensity * 0.4})`
                          : "transparent",
                      color: isDiag
                        ? `rgba(200,220,255,${0.6 + intensity * 0.4})`
                        : intensity > 0
                          ? `rgba(255,180,180,${0.6 + intensity * 0.4})`
                          : "var(--color-text-muted)",
                      borderRadius: 4,
                    }}>
                      {val}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function PerClassTable({ m }: { m: ClassificationSplitMetrics }) {
  if (!m.per_class || m.per_class.length === 0) return null;
  return (
    <div>
      <div style={{ fontSize: "0.72rem", color: "var(--color-text-muted)", marginBottom: 8 }}>
        Per-class metrics (test)
      </div>
      <table style={{ borderCollapse: "collapse", width: "100%", fontSize: "0.75rem" }}>
        <thead>
          <tr style={{ borderBottom: "1px solid var(--color-border)" }}>
            {["Class","Precision","Recall","F1","Support"].map((h) => (
              <th key={h} style={{ padding: "4px 8px", color: "var(--color-text-muted)",
                fontSize: "0.65rem", textAlign: h === "Class" ? "left" : "right" }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {m.per_class.map((pc) => (
            <tr key={pc.label} style={{ borderBottom: "1px solid rgba(42,48,80,0.4)" }}>
              <td style={{ padding: "5px 8px", fontFamily: "var(--font-mono)",
                color: "var(--color-text-secondary)" }}>{pc.label}</td>
              <td style={{ padding: "5px 8px", textAlign: "right", fontFamily: "var(--font-mono)",
                color: "var(--color-text-secondary)" }}>{pc.precision != null ? pc.precision.toFixed(3) : "—"}</td>
              <td style={{ padding: "5px 8px", textAlign: "right", fontFamily: "var(--font-mono)",
                color: "var(--color-text-secondary)" }}>{pc.recall != null ? pc.recall.toFixed(3) : "—"}</td>
              <td style={{ padding: "5px 8px", textAlign: "right", fontFamily: "var(--font-mono)",
                color: "var(--color-brand-300)", fontWeight: 600 }}>{pc.f1 != null ? pc.f1.toFixed(3) : "—"}</td>
              <td style={{ padding: "5px 8px", textAlign: "right", fontFamily: "var(--font-mono)",
                color: "var(--color-text-muted)" }}>{pc.support}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function ClassificationMetricsPanel({ metrics }: Props) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* Split summary table */}
      <div>
        <div style={{ fontSize: "0.72rem", color: "var(--color-text-muted)", marginBottom: 8 }}>
          Summary
        </div>
        <table style={{ borderCollapse: "collapse", width: "100%" }}>
          <thead>
            <tr style={{ borderBottom: "1px solid var(--color-border)" }}>
              <th style={{ padding: "4px 10px", textAlign: "left", fontSize: "0.65rem",
                color: "var(--color-text-muted)" }}>Split</th>
              <th style={{ padding: "4px 10px", textAlign: "right", fontSize: "0.65rem",
                color: "var(--color-text-muted)" }}>Accuracy</th>
              <th style={{ padding: "4px 10px", textAlign: "right", fontSize: "0.65rem",
                color: "var(--color-text-muted)" }}>Macro F1</th>
              <th style={{ padding: "4px 10px", textAlign: "right", fontSize: "0.65rem",
                color: "var(--color-text-muted)" }}>Weighted F1</th>
            </tr>
          </thead>
          <tbody>
            <SplitRow label="Train"      m={metrics.train} />
            <SplitRow label="Validation" m={metrics.validation} />
            <SplitRow label="Test"       m={metrics.test} />
          </tbody>
        </table>
      </div>

      <ConfusionMatrix m={metrics.test} />
      <PerClassTable   m={metrics.test} />
    </div>
  );
}
