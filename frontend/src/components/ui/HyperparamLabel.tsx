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
import { useState, useRef, useEffect, useSyncExternalStore } from "react";
import { createPortal } from "react-dom";

export interface TooltipDef {
  title: string;
  desc: string;
  range?: string;
}

interface Props {
  label: string;
  tooltip?: TooltipDef;
}

const emptySubscribe = () => () => {};

export default function HyperparamLabel({ label, tooltip }: Props) {
  const [open, setOpen] = useState(false);
  const mounted = useSyncExternalStore(
    emptySubscribe,
    () => true,
    () => false
  );
  const [coords, setCoords] = useState<{ top: number; left: number } | null>(null);
  const iconRef = useRef<HTMLSpanElement>(null);

  const updateCoords = () => {
    if (!iconRef.current) return;
    const rect = iconRef.current.getBoundingClientRect();
    const top = Math.max(65, Math.min(window.innerHeight - 65, rect.top + rect.height / 2));
    const left = rect.right + 8;
    setCoords({ top, left });
  };

  const handleMouseEnter = () => {
    updateCoords();
    setOpen(true);
  };

  const handleMouseLeave = () => {
    setOpen(false);
  };

  useEffect(() => {
    if (!open) return;
    const handleClose = () => setOpen(false);
    window.addEventListener("scroll", handleClose, true);
    window.addEventListener("resize", handleClose);
    return () => {
      window.removeEventListener("scroll", handleClose, true);
      window.removeEventListener("resize", handleClose);
    };
  }, [open]);

  return (
    <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 5 }}>
      <span className="label" style={{ margin: 0 }}>{label}</span>
      {tooltip && (
        <span
          className="tooltip-wrap"
          onMouseEnter={handleMouseEnter}
          onMouseLeave={handleMouseLeave}
        >
          <span ref={iconRef} className="tooltip-icon" role="img" aria-label="help">?</span>
          {open && mounted && coords && createPortal(
            <span
              className="tooltip-body"
              role="tooltip"
              style={{
                position: "fixed",
                top: `${coords.top}px`,
                left: `${coords.left}px`,
                transform: "translateY(-50%)",
                zIndex: 99999,
              }}
            >
              <div className="tooltip-title">{tooltip.title}</div>
              <div className="tooltip-desc">{tooltip.desc}</div>
              {tooltip.range && (
                <div className="tooltip-range">{tooltip.range}</div>
              )}
            </span>,
            document.body
          )}
        </span>
      )}
    </div>
  );
}
