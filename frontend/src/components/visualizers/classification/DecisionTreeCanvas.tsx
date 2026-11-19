/**
 * DecisionTreeCanvas
 *
 * Renders the decision tree incrementally as BFS steps stream in.
 * Each step adds one internal node with its left/right child descriptors.
 * Leaf nodes are rendered immediately when the parent step indicates is_leaf=true.
 *
 * Layout strategy:
 *   - Nodes are positioned using a simple balanced binary-tree layout
 *     (x = midpoint of horizontal slot, y = depth * rowHeight)
 *   - Uses an HTML+CSS approach (not canvas) for cleaner text rendering.
 */
"use client";
import { useMemo, useState, useEffect } from "react";
import type { DTStep, ChildDescriptor, ClassificationRunMetrics } from "@/types";
import { api } from "@/lib/api";

interface Props {
  steps: DTStep[];
  currentStep: number;
  runId: string | null;
  isComplete: boolean;
}

interface NodeData {
  id: number;
  parentId: number | null;
  isLeftChild: boolean | null;
  depth: number;
  isLeaf: boolean;
  label: string;       // split condition or class label
  sublabel: string;    // n_samples or class distribution
  highlight: boolean;  // is this the currently-added node?
}

// Build a flat node list from streamed steps up to currentStep
function buildNodes(steps: DTStep[], currentStep: number): NodeData[] {
  const nodes: NodeData[] = [];
  const seen = new Set<number>();

  for (let i = 0; i <= currentStep && i < steps.length; i++) {
    const s = steps[i];
    if (!s || s.type !== "step") continue;

    const nSamples = s.n_samples;
    const counts = Object.entries(s.class_counts)
      .map(([c, n]) => `${c}:${n}`).join(" ");

    // Internal node
    if (!seen.has(s.node_id)) {
      nodes.push({
        id: s.node_id,
        parentId: s.parent_id,
        isLeftChild: s.is_left_child,
        depth: s.depth,
        isLeaf: false,
        label: `${s.feature_name} ≤ ${s.threshold.toFixed(3)}`,
        sublabel: `n=${nSamples}  [${counts}]`,
        highlight: i === currentStep,
      });
      seen.add(s.node_id);
    }

    // Add child descriptors
    for (const [side, child] of [["left", s.left_child], ["right", s.right_child]] as [string, ChildDescriptor][]) {
      if (child.is_leaf && !seen.has(child.node_id)) {
        const dist = child.class_distribution
          ? Object.entries(child.class_distribution).map(([c, n]) => `${c}:${n}`).join(" ")
          : "";
        nodes.push({
          id: child.node_id,
          parentId: s.node_id,
          isLeftChild: side === "left",
          depth: s.depth + 1,
          isLeaf: true,
          label: `▣ ${child.predicted_class ?? "?"}`,
          sublabel: dist,
          highlight: false,
        });
        seen.add(child.node_id);
      }
    }
  }
  return nodes;
}

// Compute horizontal positions using level-order slot allocation
function layoutNodes(nodes: NodeData[]): Map<number, { x: number; y: number }> {
  const positions = new Map<number, { x: number; y: number }>();
  const maxDepth = Math.max(...nodes.map((n) => n.depth), 0);
  const totalWidth = Math.pow(2, maxDepth); // grid columns

  // BFS slot allocation
  const slots = new Map<number, number>(); // nodeId → slot
  const root = nodes.find((n) => n.parentId === null);
  if (!root) return positions;

  slots.set(root.id, 0);
  const queue: NodeData[] = [root];

  while (queue.length) {
    const node = queue.shift()!;
    const parentSlot = slots.get(node.id) ?? 0;
    const children = nodes.filter((n) => n.parentId === node.id);
    const leftChild  = children.find((n) => n.isLeftChild === true);
    const rightChild = children.find((n) => n.isLeftChild === false);

    if (leftChild) {
      const childSlot = parentSlot * 2;
      slots.set(leftChild.id, childSlot);
      queue.push(leftChild);
    }
    if (rightChild) {
      const childSlot = parentSlot * 2 + 1;
      slots.set(rightChild.id, childSlot);
      queue.push(rightChild);
    }
  }

  // Convert slots to x/y coordinates (normalised 0..1)
  const ROW_H = 80;
  const depthWidth = (depth: number) => totalWidth / Math.pow(2, depth);

  nodes.forEach((node) => {
    const slot = slots.get(node.id) ?? 0;
    const dw = depthWidth(node.depth);
    const x = (slot * dw + dw / 2) / totalWidth; // normalised 0..1
    const y = node.depth * ROW_H + 20;
    positions.set(node.id, { x, y });
  });

  return positions;
}

export default function DecisionTreeCanvas({ steps, currentStep, runId, isComplete }: Props) {
  const [metrics, setMetrics] = useState<ClassificationRunMetrics | null>(null);

  useEffect(() => {
    if (!runId || !isComplete) return;
    api.getRun(runId).then((run) => {
      const m = run.final_metrics as ClassificationRunMetrics | null;
      if (m?.task_type === "classification") setMetrics(m);
    }).catch((e) => console.warn("Failed to fetch run metrics:", e));
  }, [runId, isComplete]);

  const nodes    = useMemo(() => buildNodes(steps, currentStep), [steps, currentStep]);
  const positions = useMemo(() => layoutNodes(nodes), [nodes]);

  const maxDepth = Math.max(...nodes.map((n) => n.depth), 0);
  const canvasH  = (maxDepth + 1) * 80 + 60;

  const acc = metrics?.test?.accuracy;

  return (
    <div style={{ width: "100%", height: "100%", display: "flex", flexDirection: "column", gap: 10, overflow: "hidden" }}>
      {/* Metrics strip */}
      {metrics && (
        <div style={{ display: "flex", gap: 16, fontSize: "0.78rem", color: "var(--color-text-muted)", flexShrink: 0 }}>
          <span>Test acc: <strong style={{ color: "var(--color-brand-300)" }}>
            {((acc ?? 0) * 100).toFixed(1)}%
          </strong></span>
          <span>Val acc: <strong style={{ color: "var(--color-text-secondary)" }}>
            {metrics.validation?.accuracy != null ? (metrics.validation.accuracy * 100).toFixed(1) + "%" : "—"}
          </strong></span>
          <span style={{ color: "var(--color-text-muted)" }}>Nodes: {nodes.length}</span>
        </div>
      )}

      {/* Tree area */}
      <div style={{ flex: 1, overflowY: "auto", overflowX: "auto", position: "relative", minHeight: 0 }}>
        {steps.length === 0 ? (
          <div style={{
            display: "flex", alignItems: "center", justifyContent: "center",
            height: "100%", color: "var(--color-text-muted)",
            fontSize: "0.85rem", flexDirection: "column", gap: 8,
          }}>
            <span style={{ fontSize: "2rem", opacity: 0.3 }}>🌲</span>
            Start training to watch the tree grow
          </div>
        ) : (
          <svg
            width="100%"
            height={Math.max(canvasH, 200)}
            viewBox={`0 0 1000 ${Math.max(canvasH, 200)}`}
            preserveAspectRatio="xMidYMin meet"
            style={{ display: "block" }}
          >
            {/* Edges */}
            {nodes.map((node) => {
              if (node.parentId === null) return null;
              const parentPos = positions.get(node.parentId);
              const nodePos   = positions.get(node.id);
              if (!parentPos || !nodePos) return null;
              return (
                <line
                  key={`edge-${node.id}`}
                  x1={parentPos.x * 1000} y1={parentPos.y + 28}
                  x2={nodePos.x * 1000}   y2={nodePos.y - 2}
                  stroke="rgba(72,82,128,0.6)"
                  strokeWidth={1.5}
                />
              );
            })}

            {/* Nodes */}
            {nodes.map((node) => {
              const pos = positions.get(node.id);
              if (!pos) return null;
              const cx = pos.x * 1000;
              const cy = pos.y;
              const isHighlight = node.highlight;
              const fillColour = node.isLeaf
                ? (isHighlight ? "rgba(52,211,153,0.35)" : "rgba(52,211,153,0.15)")
                : (isHighlight ? "rgba(96,145,252,0.35)" : "rgba(96,145,252,0.12)");
              const strokeColour = node.isLeaf
                ? (isHighlight ? "rgba(52,211,153,0.9)" : "rgba(52,211,153,0.4)")
                : (isHighlight ? "rgba(96,145,252,0.9)" : "rgba(96,145,252,0.4)");

              return (
                <g key={`node-${node.id}`}>
                  <rect
                    x={cx - 80} y={cy - 4}
                    width={160} height={52}
                    rx={8}
                    fill={fillColour}
                    stroke={strokeColour}
                    strokeWidth={isHighlight ? 2 : 1}
                  />
                  <text x={cx} y={cy + 16} textAnchor="middle"
                    fill={isHighlight ? "rgba(255,255,255,0.95)" : "rgba(200,210,240,0.85)"}
                    fontSize={11} fontFamily="'JetBrains Mono', monospace"
                    fontWeight={isHighlight ? "bold" : "normal"}>
                    {node.label.length > 24 ? node.label.slice(0, 23) + "…" : node.label}
                  </text>
                  <text x={cx} y={cy + 36} textAnchor="middle"
                    fill="rgba(136,145,180,0.65)"
                    fontSize={9} fontFamily="Inter, sans-serif">
                    {node.sublabel.length > 32 ? node.sublabel.slice(0, 31) + "…" : node.sublabel}
                  </text>
                  {/* Left/right edge label */}
                  {node.parentId !== null && (
                    <text
                      x={cx + (node.isLeftChild ? -46 : 46)}
                      y={cy - 8}
                      textAnchor="middle"
                      fill="rgba(136,145,180,0.5)"
                      fontSize={9}
                      fontFamily="Inter, sans-serif"
                    >
                      {node.isLeftChild ? "T" : "F"}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        )}
      </div>
    </div>
  );
}
