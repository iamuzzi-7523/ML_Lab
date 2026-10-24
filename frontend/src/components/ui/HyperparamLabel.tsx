/**
 * HyperparamLabel
 *
 * Renders a sidebar label row with an optional "?" tooltip icon.
 * Tooltip appears to the right of the icon on hover.
 *
 * Usage:
 *   <HyperparamLabel
 *     label="Learning Rate α"
 *     tooltip={{
 *       title: "Learning Rate α",
 *       desc: "Controls step size toward the minimum each iteration. Too large → diverges. Too small → slow.",
 *       range: "Typical: 0.0001 – 0.1",
 *     }}
 *   />
 */
"use client";
import { useState } from "react";

export interface TooltipDef {
  title: string;
  desc: string;
  range?: string;
}

interface Props {
  label: string;
  tooltip?: TooltipDef;
}

export default function HyperparamLabel({ label, tooltip }: Props) {
  const [open, setOpen] = useState(false);

  return (
    <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 5 }}>
      <span className="label" style={{ margin: 0 }}>{label}</span>
      {tooltip && (
        <span
          className="tooltip-wrap"
          onMouseEnter={() => setOpen(true)}
          onMouseLeave={() => setOpen(false)}
        >
          <span className="tooltip-icon" role="img" aria-label="help">?</span>
          {open && (
            <span className="tooltip-body" role="tooltip">
              <div className="tooltip-title">{tooltip.title}</div>
              <div className="tooltip-desc">{tooltip.desc}</div>
              {tooltip.range && (
                <div className="tooltip-range">{tooltip.range}</div>
              )}
            </span>
          )}
        </span>
      )}
    </div>
  );
}
