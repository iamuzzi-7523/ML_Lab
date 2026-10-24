/**
 * StepAnnotation
 *
 * Contextual explanation card shown alongside the replay controls.
 * Generates a plain-English sentence for the current training step
 * based on the algorithm and the step data.
 *
 * Supported:
 *   - Gradient descent steps (TrainingStep) → loss delta, gradient norm
 *   - Decision tree BFS steps (DTStep) → feature, threshold, impurity drop
 */
"use client";
import type { TrainingStep, DTStep } from "@/types";

interface Props {
  step: unknown;
  algorithm: string;
  totalSteps: number;
}

function isTrainingStep(s: unknown): s is TrainingStep {
  return !!s && typeof s === "object" && "loss_after" in s && "theta_after" in s;
}

function isDTStep(s: unknown): s is DTStep {
  return !!s && typeof s === "object" && "feature_name" in s && "threshold" in s;
}

export default function StepAnnotation({ step, algorithm, totalSteps }: Props) {
  if (!step) return null;

  let annotation = "";
  let colour = "var(--color-text-muted)";

  if (isTrainingStep(step)) {
    const lossDelta = step.loss_after - step.loss_before;
    const gradNorm = Math.sqrt(step.gradient.reduce((s, g) => s + g * g, 0));
    const pct = totalSteps > 0 ? Math.round((step.step / totalSteps) * 100) : 0;

    if (lossDelta > 0.01) {
      annotation = `⚠ Step ${step.step} — Loss rose by ${lossDelta.toFixed(4)}. Learning rate may be too large.`;
      colour = "#fbbf24";
    } else if (gradNorm < 1e-4) {
      annotation = `✓ Step ${step.step} — Gradient is nearly zero (‖∇J‖=${gradNorm.toExponential(1)}). Model has converged.`;
      colour = "#4ade80";
    } else {
      const lossLabel = algorithm === "logistic_regression" ? "BCE" : "MSE";
      annotation = `Step ${step.step} / ${totalSteps} (${pct}%) — ${lossLabel} ${step.loss_after.toFixed(4)}  ‖∇J‖=${gradNorm.toFixed(3)}`;
    }
  } else if (isDTStep(step)) {
    const counts = Object.entries(step.class_counts)
      .map(([c, n]) => `${c}:${n}`).join(", ");
    const leftLeaf  = step.left_child.is_leaf  ? " → leaf" : "";
    const rightLeaf = step.right_child.is_leaf ? " → leaf" : "";
    annotation = `Node ${step.node_id}  depth=${step.depth}  ${step.feature_name} ≤ ${step.threshold.toFixed(3)}  [${counts}]` +
      `  L${leftLeaf}  R${rightLeaf}`;
  }

  if (!annotation) return null;

  return (
    <div style={{
      fontSize: "0.68rem",
      fontFamily: "var(--font-mono)",
      color: colour,
      maxWidth: 420,
      lineHeight: 1.5,
      padding: "4px 0",
      whiteSpace: "nowrap",
      overflow: "hidden",
      textOverflow: "ellipsis",
    }} title={annotation}>
      {annotation}
    </div>
  );
}
