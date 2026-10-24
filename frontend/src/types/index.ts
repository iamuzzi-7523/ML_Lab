// ── Training step (regression / logistic regression GD) ──────────────────
export interface TrainingStep {
  type: "step";
  step: number;
  theta_before: number[];
  gradient: number[];
  theta_after: number[];
  loss_before: number;
  loss_after: number;
  // LogReg-specific
  sigmoid_params?: { z_mean: number; sigma_mean: number };
  converging?: boolean;
}

export interface TrainingEvent {
  type: "complete" | "error";
  run_id?: string;
  detail?: string;
}

// ── KNN step (atomic fit, single message event) ───────────────────────────
export interface KNNStep {
  type: "step";
  step: number;
  message: string;
}

// ── Decision Tree step ────────────────────────────────────────────────────
export interface ChildDescriptor {
  node_id: number;
  is_leaf: boolean;
  predicted_class: string | null;
  class_distribution: Record<string, number> | null;
}

export interface DTStep {
  type: "step";
  step: number;
  node_id: number;
  parent_id: number | null;
  is_left_child: boolean | null;
  feature_idx: number;
  feature_name: string;
  threshold: number;
  criterion: string;
  criterion_before: number;
  criterion_after: number;
  n_samples: number;
  class_counts: Record<string, number>;
  depth: number;
  truncated: boolean;
  left_child: ChildDescriptor;
  right_child: ChildDescriptor;
  message?: string;
}

// ── Preprocessing (Fix D) ─────────────────────────────────────────────────
export interface PreprocessStep {
  feature: string;
  raw_value: number;
  mean_train: number;
  std_train: number;
  formula: string;
  scaled_value: number;
}

export interface PreprocessInfo {
  raw: number[];
  scaled: number[];
  steps: PreprocessStep[]; // empty if no scaling
}

// ── Model explanation ─────────────────────────────────────────────────────
export interface ExplainTerm {
  label: string;
  coef: number;
  feature_value: number;
  value: number;
}

export interface ExplainResult {
  formula: string;
  terms: ExplainTerm[];
  prediction: number;
}

export interface PredictResponse {
  preprocessing: PreprocessInfo;
  explanation: Record<string, unknown>;
  prediction: number | string;
  probabilities?: Record<string, number> | null;
}

// ── Classification metrics ────────────────────────────────────────────────
export interface PerClassMetrics {
  label: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ClassificationSplitMetrics {
  accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  confusion_matrix: number[][];
  per_class: PerClassMetrics[];
}

export interface ClassificationRunMetrics {
  task_type: "classification";
  train: ClassificationSplitMetrics;
  validation: ClassificationSplitMetrics;
  test: ClassificationSplitMetrics;
}

// ── Run result ────────────────────────────────────────────────────────────
export interface RunMetrics {
  train_mse: number;  train_rmse: number;  train_mae: number;  train_r2: number;
  validation_mse: number; validation_rmse: number; validation_mae: number; validation_r2: number;
  test_mse: number;   test_rmse: number;   test_mae: number;   test_r2: number;
}

export interface RunResult {
  id: string;
  experiment_id: string;
  status: string;
  seed: number;
  final_model_state: Record<string, unknown> | null;
  final_metrics: RunMetrics | ClassificationRunMetrics | null;
  started_at: string;
  completed_at: string | null;
  runtime_ms: number | null;
}

export interface TrainingHistory {
  run_id: string;
  steps: TrainingStep[];
}

// ── Split config ──────────────────────────────────────────────────────────
export interface SplitConfig {
  train: number;
  validation: number;
  test: number;
  seed: number;
}

// ── Experiment ────────────────────────────────────────────────────────────
export interface ExperimentConfig {
  dataset_version_id: string;
  algorithm: string;
  task_type: "regression" | "classification";
  method: string;
  features: string[];
  target: string;
  parameters: Record<string, unknown>;
  split: SplitConfig;
}

// ── Dataset ───────────────────────────────────────────────────────────────
export interface ColumnInfo {
  name: string;
  dtype: string;
  nullable: boolean;
  unique_count: number;
}

export interface DatasetProfile {
  row_count: number;
  column_count: number;
  columns: ColumnInfo[];
  stats: Record<string, Record<string, number | null>>;
}

export interface SampleDataset {
  key: string;
  name: string;
  description: string;
  task_type?: string;
}

export interface LoadedDataset {
  id: string;
  name: string;
  version_id: string;
  row_count: number;
  content_hash: string;
}

// ── Cost surface ──────────────────────────────────────────────────────────
export interface CostSurfaceData {
  theta0: number[];
  theta1: number[];
  cost: number[][];
  min_cost: number;
  max_cost: number;
  gradient_path: Array<{ theta0: number; theta1: number; loss: number }>;
}
