"use client";
import { useState, useEffect, useCallback, Suspense } from "react";
import { useSearchParams } from "next/navigation";
import { api } from "@/lib/api";
import { useTrainingStream } from "@/hooks/useTrainingStream";
import { useReplay } from "@/hooks/useReplay";
import HyperparamLabel from "@/components/ui/HyperparamLabel";

// Regression components
import RegressionCanvas from "@/components/visualizers/regression/RegressionCanvas";
import LossCurve from "@/components/visualizers/regression/LossCurve";
import MathPanel from "@/components/math/MathPanel";
import PredictionExplainer from "@/components/visualizers/regression/PredictionExplainer";
import ReplayControls from "@/components/training/ReplayControls";
import StepAnnotation from "@/components/training/StepAnnotation";

// Classification components
import KNNCanvas from "@/components/visualizers/classification/KNNCanvas";
import LogisticCanvas from "@/components/visualizers/classification/LogisticCanvas";
import DecisionTreeCanvas from "@/components/visualizers/classification/DecisionTreeCanvas";
import NaiveBayesPanel from "@/components/visualizers/classification/NaiveBayesPanel";
import ClassificationMetricsPanel from "@/components/visualizers/classification/ClassificationMetricsPanel";
import ClassificationPredictionPanel from "@/components/visualizers/classification/ClassificationPredictionPanel";

import type {
  TrainingStep, DTStep,
  ClassificationRunMetrics,
} from "@/types";

// ── Tooltip definitions ────────────────────────────────────────────────────
const TT = {
  learningRate: {
    title: "Learning Rate α",
    desc: "How large a step to take toward the minimum each iteration. Too large → loss explodes. Too small → very slow convergence.",
    range: "Typical: 0.0001 – 0.1",
  },
  iterations: {
    title: "Iterations",
    desc: "Number of gradient descent steps. More iterations → closer to minimum, but slower training. Watch the loss curve to decide when to stop.",
    range: "Typical: 100 – 2000",
  },
  initStrategy: {
    title: "Init Strategy",
    desc: "How weights θ are initialised before training. Zero init is predictable and great for demos. Random init adds stochasticity.",
    range: "zeros | random (seeded)",
  },
  kValue: {
    title: "k (neighbours)",
    desc: "Number of nearest training points to vote on the class of a new point. Low k → complex, noisy boundary. High k → smoother, more generalised.",
    range: "Typical: 3 – 15  |  must be ≤ n_train",
  },
  maxDepth: {
    title: "Max Depth",
    desc: "Maximum number of levels in the tree. Deeper trees fit training data better but risk overfitting. Shallow trees are simpler and generalise better.",
    range: "1 – 8  (hard limit: 8)",
  },
  criterion: {
    title: "Split Criterion",
    desc: "How to measure the quality of a split. Gini is faster. Entropy (information gain) can give slightly better splits but is slower.",
    range: "gini | entropy",
  },
  varSmoothing: {
    title: "Var Smoothing (ε)",
    desc: "Adds a small fraction of the largest feature variance to all variances to prevent division by zero when a feature is constant in a class.",
    range: "Typical: 1e-9 – 1e-6",
  },
  scaling: {
    title: "Feature Scaling",
    desc: "Standard scaling (z-score) transforms each feature to mean 0, std 1. Essential for distance-based models (KNN, LogReg GD). Not needed for trees.",
    range: "none | standard (z-score)",
  },
};

// ── Preset configs ─────────────────────────────────────────────────────────
type PresetId = "beginner" | "default" | "tuned";
const PRESETS: Record<PresetId, { lr: number; iters: number; scaling: "none"|"standard" }> = {
  beginner: { lr: 0.001, iters: 100,  scaling: "none" },
  default:  { lr: 0.01,  iters: 500,  scaling: "standard" },
  tuned:    { lr: 0.05,  iters: 1000, scaling: "standard" },
};

// ── Algorithm definitions ──────────────────────────────────────────────────
type AlgoId =
  | "linear_regression"
  | "knn"
  | "logistic_regression"
  | "decision_tree"
  | "naive_bayes";

interface AlgoDef {
  id: AlgoId;
  label: string;
  taskType: "regression" | "classification";
  twoFeaturesOnly: boolean;
  methods: string[];
  defaultMethod: string;
}

const ALGORITHMS: AlgoDef[] = [
  { id: "linear_regression", label: "Linear Regression", taskType: "regression",
    twoFeaturesOnly: false, methods: ["gradient_descent", "normal_equation"], defaultMethod: "gradient_descent" },
  { id: "knn",               label: "KNN",                taskType: "classification",
    twoFeaturesOnly: true,  methods: ["default"], defaultMethod: "default" },
  { id: "logistic_regression", label: "Logistic Reg.",   taskType: "classification",
    twoFeaturesOnly: true,  methods: ["default"], defaultMethod: "default" },
  { id: "decision_tree",     label: "Decision Tree",      taskType: "classification",
    twoFeaturesOnly: true,  methods: ["default"], defaultMethod: "default" },
  { id: "naive_bayes",       label: "Naive Bayes",        taskType: "classification",
    twoFeaturesOnly: false, methods: ["default"], defaultMethod: "default" },
];

// ── Side-panel tab types ───────────────────────────────────────────────────
type RightTab = "math" | "metrics" | "predict";

function PlaygroundInner() {
  const params      = useSearchParams();
  const versionId   = params.get("version_id") ?? "";
  const datasetName = params.get("name") ?? "Dataset";

  // Algorithm selection
  const [algorithm, setAlgorithm] = useState<AlgoId>("linear_regression");
  const algoDef = ALGORITHMS.find((a) => a.id === algorithm)!;

  // Column config
  const [availableCols, setAvailableCols] = useState<string[]>([]);
  const [features,      setFeatures]      = useState<string[]>([]);
  const [target,        setTarget]        = useState("");

  // Algorithm hyperparams
  const [method,        setMethod]        = useState<string>("gradient_descent");
  const [learningRate,  setLearningRate]  = useState(0.01);
  const [iterations,    setIterations]    = useState(500);
  const [scaling,       setScaling]       = useState<"none"|"standard">("none");
  const [initStrategy,  setInitStrategy]  = useState<"zeros"|"random">("zeros");
  const [kValue,        setKValue]        = useState(5);
  const [maxDepth,      setMaxDepth]      = useState(5);
  const [criterion,     setCriterion]     = useState<"gini"|"entropy">("gini");
  const [varSmoothing,  setVarSmoothing]  = useState(1e-9);

  // Run state
  const [runId,      setRunId]      = useState<string | null>(null);
  const [expId,      setExpId]      = useState<string | null>(null);
  const [starting,   setStarting]   = useState(false);
  const [dataPoints, setDataPoints] = useState<{x:number;y:number}[]>([]);
  const [rightTab,   setRightTab]   = useState<RightTab>("math");
  const [metrics,    setMetrics]    = useState<ClassificationRunMetrics | null>(null);

  // Stream + replay
  const stream = useTrainingStream(runId);
  const replay = useReplay(stream.steps);

  const streaming = stream.status === "streaming";
  const complete  = stream.status === "complete";

  // Load columns from profile
  useEffect(() => {
    if (!versionId) return;
    api.profileDataset(versionId).then((p) => {
      const cols = p.columns.map((c) => c.name);
      setAvailableCols(cols);
      if (cols.length >= 2) {
        setFeatures(algoDef.twoFeaturesOnly ? [cols[0], cols[1]] : [cols[0]]);
        setTarget(cols[cols.length - 1]);
      }
    }).catch(console.error);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [versionId]);

  // Adapt feature list when algorithm changes
  useEffect(() => {
    setRunId(null);
    setExpId(null);
    setMetrics(null);
    setMethod(algoDef.defaultMethod);
    // If switching to a 2-feature-only algorithm, ensure exactly 2 features
    if (algoDef.twoFeaturesOnly && availableCols.length >= 2) {
      const f0 = features[0] ?? availableCols[0];
      const f1 = features[1] ?? availableCols[1];
      setFeatures([f0, f1 !== f0 ? f1 : availableCols.find((c) => c !== f0) ?? availableCols[1]]);
    } else if (!algoDef.twoFeaturesOnly && features.length > 1) {
      setFeatures([features[0]]);
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [algorithm]);

  // Load scatter data for regression canvas
  useEffect(() => {
    if (algorithm !== "linear_regression" || !versionId || !features[0] || !target) return;
    api.previewDataset(versionId, 200).then((prev) => {
      const xi = prev.columns.indexOf(features[0]);
      const yi = prev.columns.indexOf(target);
      if (xi < 0 || yi < 0) return;
      setDataPoints(
        prev.rows
          .map((r) => ({ x: Number((r as (string|number)[])[xi]), y: Number((r as (string|number)[])[yi]) }))
          .filter((p) => isFinite(p.x) && isFinite(p.y))
      );
    }).catch(console.error);
  }, [algorithm, versionId, features, target]);

  // Load classification metrics after completion
  useEffect(() => {
    if (!complete || !runId || algoDef.taskType !== "classification") return;
    api.getRun(runId).then((run) => {
      const m = run.final_metrics as ClassificationRunMetrics | null;
      if (m?.task_type === "classification") {
        setMetrics(m);
        setRightTab("metrics");
      }
    }).catch(console.error);
  }, [complete, runId, algoDef.taskType]);

  // ── Keyboard shortcuts for replay ──────────────────────────────────────
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      // Ignore when typing in inputs
      if (["INPUT","SELECT","TEXTAREA"].includes((e.target as HTMLElement)?.tagName)) return;
      switch (e.code) {
        case "Space":       e.preventDefault(); replay.setPlaying(!replay.playing); break;
        case "ArrowLeft":   e.preventDefault(); replay.goPrev(); break;
        case "ArrowRight":  e.preventDefault(); replay.goNext(); break;
        case "Home":        e.preventDefault(); replay.goFirst(); break;
        case "End":         e.preventDefault(); replay.goLast(); break;
        case "Digit1":      replay.setSpeed(0.5); break;
        case "Digit2":      replay.setSpeed(1);   break;
        case "Digit3":      replay.setSpeed(2);   break;
        case "Digit4":      replay.setSpeed(4);   break;
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [replay]);

  // ── Overfitting detector ────────────────────────────────────────────────
  const overfitWarning = (() => {
    if (!metrics) return null;
    const trainAcc = metrics.train.accuracy;
    const testAcc  = metrics.test.accuracy;
    const gap = trainAcc - testAcc;
    if (gap > 0.15) return {
      gap: (gap * 100).toFixed(1),
      tip: algorithm === "decision_tree"
        ? "Try reducing Max Depth."
        : algorithm === "knn"
          ? "Try increasing k for a smoother boundary."
          : "Try reducing iterations or adding regularisation.",
    };
    return null;
  })();

  const buildParams = () => {
    const base: Record<string, unknown> = { scaling };
    if (algorithm === "linear_regression") {
      base.learning_rate  = learningRate;
      base.iterations     = iterations;
      base.init_strategy  = initStrategy;
    } else if (algorithm === "knn") {
      base.k      = kValue;
      base.metric = "euclidean";
    } else if (algorithm === "logistic_regression") {
      base.learning_rate = learningRate;
      base.iterations    = iterations;
      base.init_strategy = initStrategy;
    } else if (algorithm === "decision_tree") {
      base.max_depth = maxDepth;
      base.criterion = criterion;
    } else if (algorithm === "naive_bayes") {
      base.var_smoothing = varSmoothing;
    }
    return base;
  };

  const handleStart = async () => {
    if (!versionId || !features.length || !target) return;
    setStarting(true);
    setRunId(null);
    setExpId(null);
    setMetrics(null);
    setRightTab(algoDef.taskType === "regression" ? "math" : "metrics");
    try {
      const exp = await api.createExperiment({
        dataset_version_id: versionId,
        algorithm,
        task_type: algoDef.taskType,
        method,
        features,
        target,
        parameters: buildParams(),
        split: { train: 0.70, validation: 0.15, test: 0.15, seed: 42 },
      });
      setExpId(exp.id);
      const run = await api.startTraining(exp.id);
      setRunId(run.run_id);
    } catch (e) { console.error(e); }
    finally { setStarting(false); }
  };

  const currentSt = replay.currentState as import("@/types").TrainingStep | null;

  // Right panel tab list depends on algorithm type
  const rightTabs: RightTab[] = algoDef.taskType === "regression"
    ? ["math", "predict"]
    : ["metrics", "predict"];

  // Determine if regression steps are available (only for GD-based algos)
  const regressionSteps = (algorithm === "linear_regression" || algorithm === "logistic_regression")
    ? stream.steps as TrainingStep[]
    : [];
  const dtSteps = algorithm === "decision_tree"
    ? stream.steps as unknown as DTStep[]
    : [];

  // Two-feature pair for classification canvases
  const feat2 = features.slice(0, 2) as [string, string];

  return (
    <div style={{ display: "flex", height: "100dvh", overflow: "hidden" }}>
      {/* ── Left sidebar ──────────────────────────────────────────────────── */}
      <aside style={{
        width: 248, minWidth: 248,
        background: "var(--color-surface-1)",
        borderRight: "1px solid var(--color-border)",
        display: "flex", flexDirection: "column",
        padding: "16px 14px", gap: 14, overflowY: "auto",
      }}>
        {/* Dataset badge */}
        <div>
          <div className="label">Dataset</div>
          <div className="badge badge-blue" style={{ fontSize: "0.73rem", padding: "4px 10px" }}>
            {datasetName}
          </div>
        </div>

        {/* Algorithm selector */}
        <div>
          <div className="label">Algorithm</div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5 }}>
            {ALGORITHMS.map((a) => (
              <button
                key={a.id}
                id={`algo-${a.id}`}
                className={`btn btn-ghost${algorithm === a.id ? " active" : ""}`}
                style={{
                  fontSize: "0.68rem", padding: "6px 4px", textAlign: "center",
                  borderColor: algorithm === a.id ? "var(--color-brand-500)" : undefined,
                  color: algorithm === a.id ? "var(--color-brand-300)" : undefined,
                  whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis",
                }}
                onClick={() => setAlgorithm(a.id)}
                disabled={streaming}
                title={a.label}
              >
                {a.label}
              </button>
            ))}
          </div>
        </div>

        <div className="divider" />

        {/* Feature selection */}
        {algoDef.twoFeaturesOnly ? (
          <>
            <div>
              <div className="label">Feature 1 (x₁)</div>
              <select className="input" value={features[0] ?? ""}
                onChange={(e) => setFeatures([e.target.value, features[1] ?? ""])}
                disabled={streaming}>
                {availableCols.filter((c) => c !== target && c !== features[1]).map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
            </div>
            <div>
              <div className="label">Feature 2 (x₂)</div>
              <select className="input" value={features[1] ?? ""}
                onChange={(e) => setFeatures([features[0] ?? "", e.target.value])}
                disabled={streaming}>
                {availableCols.filter((c) => c !== target && c !== features[0]).map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
            </div>
          </>
        ) : (
          <div>
            <div className="label">Feature (x)</div>
            <select className="input" value={features[0] ?? ""}
              onChange={(e) => setFeatures([e.target.value])}
              disabled={streaming}>
              {availableCols.filter((c) => c !== target).map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </div>
        )}
        <div>
          <div className="label">Target (y)</div>
          <select className="input" value={target}
            onChange={(e) => setTarget(e.target.value)}
            disabled={streaming}>
            {availableCols.filter((c) => !features.includes(c)).map((c) => (
              <option key={c} value={c}>{c}</option>
            ))}
          </select>
        </div>

        <div className="divider" />

        {/* Method selector (regression + logistic only) */}
        {algorithm === "linear_regression" && (
          <div>
            <div className="label">Method</div>
            <div style={{ display: "flex", gap: 6 }}>
              {(["gradient_descent", "normal_equation"] as const).map((m) => (
                <button key={m}
                  className={`btn btn-ghost${method === m ? " active" : ""}`}
                  style={{ flex: 1, fontSize: "0.7rem", padding: "6px 8px",
                    borderColor: method === m ? "var(--color-brand-500)" : undefined,
                    color: method === m ? "var(--color-brand-300)" : undefined }}
                  onClick={() => setMethod(m)} disabled={streaming}>
                  {m === "gradient_descent" ? "GD" : "NE"}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* ── Presets (GD-based algos only) ───────────────────────── */}
        {(algorithm === "linear_regression" || algorithm === "logistic_regression") &&
         method !== "normal_equation" && (
          <div>
            <div className="label" style={{ marginBottom: 6 }}>Quick Preset</div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 4 }}>
              {(["beginner", "default", "tuned"] as PresetId[]).map((p) => (
                <button key={p}
                  className="btn btn-ghost"
                  style={{ fontSize: "0.65rem", padding: "5px 4px", textAlign: "center" }}
                  onClick={() => {
                    setLearningRate(PRESETS[p].lr);
                    setIterations(PRESETS[p].iters);
                    setScaling(PRESETS[p].scaling);
                  }}
                  disabled={streaming}
                  title={`α=${PRESETS[p].lr}, ${PRESETS[p].iters} steps, ${PRESETS[p].scaling} scaling`}
                >
                  {p === "beginner" ? "🎓 Beginner" : p === "default" ? "⚡ Default" : "🔬 Tuned"}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* GD params (lin reg + logistic) */}
        {(algorithm === "linear_regression" || algorithm === "logistic_regression") && method !== "normal_equation" && (<>
          <div>
            <HyperparamLabel label="Learning Rate α" tooltip={TT.learningRate} />
            <input className="input" type="number" step="0.001" min="0.0001" max="10"
              value={learningRate} onChange={(e) => setLearningRate(Number(e.target.value))}
              disabled={streaming} />
          </div>
          <div>
            <HyperparamLabel label="Iterations" tooltip={TT.iterations} />
            <input className="input" type="number" step="50" min="10" max="5000"
              value={iterations} onChange={(e) => setIterations(Number(e.target.value))}
              disabled={streaming} />
          </div>
          <div>
            <HyperparamLabel label="Init Strategy" tooltip={TT.initStrategy} />
            <select className="input" value={initStrategy}
              onChange={(e) => setInitStrategy(e.target.value as "zeros"|"random")}
              disabled={streaming}>
              <option value="zeros">Zero (beginner)</option>
              <option value="random">Random (seeded)</option>
            </select>
          </div>
        </>)}

        {/* KNN params */}
        {algorithm === "knn" && (
          <div>
            <HyperparamLabel label="k (neighbours)" tooltip={TT.kValue} />
            <input className="input" type="number" min="1" max="50" step="1"
              value={kValue} onChange={(e) => setKValue(Number(e.target.value))}
              disabled={streaming} />
          </div>
        )}

        {/* Decision Tree params */}
        {algorithm === "decision_tree" && (<>
          <div>
            <HyperparamLabel label="Max Depth (1–8)" tooltip={TT.maxDepth} />
            <input className="input" type="number" min="1" max="8" step="1"
              value={maxDepth} onChange={(e) => setMaxDepth(Number(e.target.value))}
              disabled={streaming} />
          </div>
          <div>
            <HyperparamLabel label="Criterion" tooltip={TT.criterion} />
            <select className="input" value={criterion}
              onChange={(e) => setCriterion(e.target.value as "gini"|"entropy")}
              disabled={streaming}>
              <option value="gini">Gini impurity</option>
              <option value="entropy">Information gain</option>
            </select>
          </div>
        </>)}

        {/* Naive Bayes params */}
        {algorithm === "naive_bayes" && (
          <div>
            <HyperparamLabel label="Var Smoothing (ε)" tooltip={TT.varSmoothing} />
            <input className="input" type="number" step="1e-10" min="0" max="1"
              value={varSmoothing}
              onChange={(e) => setVarSmoothing(Number(e.target.value))}
              disabled={streaming} />
          </div>
        )}

        {/* Scaling */}
        <div>
          <HyperparamLabel label="Feature Scaling" tooltip={TT.scaling} />
          <select className="input" value={scaling}
            onChange={(e) => setScaling(e.target.value as "none"|"standard")}
            disabled={streaming}>
            <option value="none">None</option>
            <option value="standard">Standard (z-score)</option>
          </select>
        </div>

        <div className="divider" />

        {/* Train button */}
        <button
          id="btn-train"
          className={`btn btn-primary${streaming ? " pulse-glow" : ""}`}
          style={{ width: "100%" }}
          onClick={handleStart}
          disabled={!versionId || !features.length || !target || streaming || starting}
        >
          {starting ? "Starting…" : streaming ? "Training…" : "▶ Train"}
        </button>

        {/* Status dot */}
        {stream.status !== "idle" && (
          <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "0.78rem",
            color: "var(--color-text-muted)" }}>
            <span className={`status-dot ${stream.status}`} />
            {stream.status === "streaming" && `${stream.steps.length} steps`}
            {stream.status === "complete"  && "Complete ✓"}
            {stream.status === "error"     && stream.errorMessage}
          </div>
        )}
      </aside>

      {/* ── Main area ────────────────────────────────────────────────────── */}
      <div style={{ flex: 1, display: "flex", flexDirection: "column", overflow: "hidden" }}>
        <div style={{ flex: 1, display: "grid", gridTemplateColumns: "1fr 288px",
          gap: 0, overflow: "hidden" }}>

          {/* Canvas area */}
          <div style={{ display: "flex", flexDirection: "column", padding: "16px 16px 8px 16px",
            gap: 14, overflow: "hidden" }}>
            <div className="glass" style={{ flex: 1, minHeight: 0, padding: "14px", overflow: "hidden" }}>
              {/* Regression */}
              {algorithm === "linear_regression" && (
                <RegressionCanvas
                  steps={regressionSteps}
                  currentStep={replay.currentStep}
                  dataPoints={dataPoints}
                  featureLabel={features[0] ?? "x"}
                  targetLabel={target || "y"}
                />
              )}
              {/* KNN */}
              {algorithm === "knn" && (
                <KNNCanvas
                  runId={runId}
                  versionId={versionId}
                  features={feat2}
                  target={target}
                  isComplete={complete}
                />
              )}
              {/* Logistic Regression */}
              {algorithm === "logistic_regression" && (
                <LogisticCanvas
                  steps={regressionSteps}
                  currentStep={replay.currentStep}
                  runId={runId}
                  versionId={versionId}
                  features={feat2}
                  target={target}
                  isComplete={complete}
                />
              )}
              {/* Decision Tree */}
              {algorithm === "decision_tree" && (
                <DecisionTreeCanvas
                  steps={dtSteps}
                  currentStep={replay.currentStep}
                  runId={runId}
                  isComplete={complete}
                />
              )}
              {/* Naive Bayes */}
              {algorithm === "naive_bayes" && (
                <NaiveBayesPanel
                  runId={runId}
                  versionId={versionId}
                  features={features}
                  target={target}
                  isComplete={complete}
                />
              )}
            </div>

            {/* Loss curve — only for GD-based algorithms */}
            {(algorithm === "linear_regression" || algorithm === "logistic_regression") && (
              <div className="glass" style={{ padding: "14px 18px" }}>
                <LossCurve steps={regressionSteps} currentStep={replay.currentStep} />
              </div>
            )}
          </div>

          {/* Right panel */}
          <div style={{
            background: "var(--color-surface-1)", borderLeft: "1px solid var(--color-border)",
            display: "flex", flexDirection: "column", overflow: "hidden",
          }}>
            {/* Tabs */}
            <div style={{ display: "flex", borderBottom: "1px solid var(--color-border)" }}>
              {rightTabs.map((tab) => (
                <button key={tab}
                  id={`tab-${tab}`}
                  className="btn-ghost"
                  style={{
                    flex: 1, borderRadius: 0, borderBottom: "none",
                    fontSize: "0.78rem", padding: "11px 6px",
                    color: rightTab === tab ? "var(--color-brand-300)" : undefined,
                    borderBottomColor: rightTab === tab ? "var(--color-brand-500)" : "transparent",
                    borderBottomWidth: 2, borderBottomStyle: "solid",
                  }}
                  onClick={() => setRightTab(tab)}>
                  {tab === "math" ? "Math" : tab === "metrics" ? "Metrics" : "Predict"}
                </button>
              ))}
            </div>

            <div style={{ flex: 1, overflowY: "auto", padding: "16px" }}>
              {/* Math panel (regression only) */}
              {rightTab === "math" && algoDef.taskType === "regression" && (
                <MathPanel
                  step={currentSt}
                  features={features}
                  target={target}
                  learningRate={learningRate}
                />
              )}

              {/* Metrics panel (classification) */}
              {rightTab === "metrics" && metrics && (
                <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                  {/* ── Overfitting banner ── */}
                  {overfitWarning && (
                    <div className="overfit-banner">
                      <span className="overfit-icon">⚠️</span>
                      <div>
                        <strong>Possible overfitting</strong> — train accuracy is{" "}
                        {overfitWarning.gap}pp higher than test accuracy.{" "}
                        {overfitWarning.tip}
                      </div>
                    </div>
                  )}
                  <ClassificationMetricsPanel metrics={metrics} />
                </div>
              )}
              {rightTab === "metrics" && !metrics && (
                <div style={{ color: "var(--color-text-muted)", fontSize: "0.82rem",
                  textAlign: "center", padding: "32px 0" }}>
                  {streaming ? "Training in progress…" : "Train a model to see metrics"}
                </div>
              )}

              {/* Predict panel */}
              {rightTab === "predict" && algoDef.taskType === "regression" && (
                <PredictionExplainer runId={complete ? runId : null} features={features} />
              )}
              {rightTab === "predict" && algoDef.taskType === "classification" && (
                <ClassificationPredictionPanel runId={complete ? runId : null} features={features} />
              )}
            </div>
          </div>
        </div>

        {/* Replay controls (GD-based algorithms only) */}
        {(algorithm === "linear_regression" ||
          algorithm === "logistic_regression" ||
          algorithm === "decision_tree") && (
          <div style={{
            borderTop: "1px solid var(--color-border)",
            padding: "10px 20px",
            background: "var(--color-surface-1)",
            display: "flex", alignItems: "center", gap: 16,
            flexWrap: "wrap",
          }}>
            <ReplayControls replay={replay} total={stream.steps.length} />
            {/* Step annotation */}
            <StepAnnotation
              step={replay.currentState}
              algorithm={algorithm}
              totalSteps={stream.steps.length}
            />
            <span style={{
              marginLeft: "auto", fontSize: "0.65rem",
              color: "var(--color-text-muted)", fontFamily: "var(--font-mono)",
              display: "flex", gap: 8, alignItems: "center",
            }}>
              <kbd style={{ padding: "1px 5px", background: "var(--color-surface-3)",
                border: "1px solid var(--color-border)", borderRadius: 3 }}>Space</kbd> play
              <kbd style={{ padding: "1px 5px", background: "var(--color-surface-3)",
                border: "1px solid var(--color-border)", borderRadius: 3 }}>← →</kbd> step
              <kbd style={{ padding: "1px 5px", background: "var(--color-surface-3)",
                border: "1px solid var(--color-border)", borderRadius: 3 }}>1–4</kbd> speed
            </span>

          </div>
        )}
      </div>
    </div>
  );
}

export default function PlaygroundPage() {
  return (
    <Suspense fallback={
      <div style={{ display:"flex", alignItems:"center", justifyContent:"center",
        height:"100dvh", color:"var(--color-text-muted)" }}>
        Loading playground…
      </div>
    }>
      <PlaygroundInner />
    </Suspense>
  );
}
