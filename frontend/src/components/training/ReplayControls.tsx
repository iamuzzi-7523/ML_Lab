"use client";
import type { UseReplayReturn } from "@/hooks/useReplay";

interface Props {
  replay: UseReplayReturn;
  total: number;
}

const SPEEDS = [0.25, 0.5, 1, 2, 4];

export default function ReplayControls({ replay, total }: Props) {
  const { currentStep, playing, speed, setCurrentStep, setPlaying, setSpeed,
          goFirst, goPrev, goNext, goLast } = replay;
  const pct = total > 1 ? (currentStep / (total - 1)) * 100 : 0;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      {/* Progress bar */}
      <div
        className="progress-track"
        style={{ cursor: "pointer" }}
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const ratio = (e.clientX - rect.left) / rect.width;
          setCurrentStep(Math.round(ratio * (total - 1)));
        }}
      >
        <div className="progress-fill" style={{ width: `${pct}%` }} />
      </div>

      {/* Controls row */}
      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        {/* Nav buttons */}
        <button className="btn-icon" onClick={goFirst}  disabled={total === 0} title="First step">⏮</button>
        <button className="btn-icon" onClick={goPrev}   disabled={total === 0 || currentStep === 0} title="Previous">◀</button>
        <button
          className={`btn-icon${playing ? " active" : ""}`}
          onClick={() => setPlaying(!playing)}
          disabled={total === 0}
          title={playing ? "Pause" : "Play"}
        >
          {playing ? "⏸" : "▶"}
        </button>
        <button className="btn-icon" onClick={goNext}  disabled={total === 0 || currentStep >= total - 1} title="Next">▶</button>
        <button className="btn-icon" onClick={goLast}  disabled={total === 0} title="Last step">⏭</button>

        {/* Step counter */}
        <span style={{
          fontFamily: "var(--font-mono)", fontSize: "0.78rem",
          color: "var(--color-text-secondary)", marginLeft: 4,
        }}>
          Step {total > 0 ? currentStep + 1 : 0} / {total}
        </span>

        {/* Speed selector */}
        <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 6 }}>
          <span style={{ fontSize: "0.72rem", color: "var(--color-text-muted)" }}>Speed</span>
          {SPEEDS.map((s) => (
            <button
              key={s}
              className={`btn-icon${speed === s ? " active" : ""}`}
              style={{ fontSize: "0.72rem", padding: "4px 8px" }}
              onClick={() => setSpeed(s)}
            >
              {s}×
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
