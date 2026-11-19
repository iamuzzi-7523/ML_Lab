"use client";
import { useState } from "react";
import Link from "next/link";

// ── Types ──────────────────────────────────────────────────────────────────
export type AlgoId =
  | "linear_regression"
  | "logistic_regression"
  | "knn"
  | "decision_tree"
  | "naive_bayes";

export interface HyperparamSpec {
  name: string;
  symbol: string;
  type: string;
  typical: string;
  description: string;
  impact: string;
}

export interface AlgoInfo {
  id: AlgoId;
  name: string;
  badge: string;
  badgeClass: "badge-blue" | "badge-green" | "badge-amber" | "badge-red";
  taskType: "Regression" | "Classification";
  targetType: "Continuous Numerical" | "Discrete Binary (0 or 1)" | "Discrete Multiclass / Binary";
  paradigm: "Parametric (Optimization)" | "Non-Parametric (Instance-based)" | "Non-Parametric (Rule-based)" | "Parametric (Generative / Probabilistic)";
  linearity: "Strictly Linear" | "Linear Decision Boundary" | "Non-Linear (Piecewise / Voronoi)" | "Non-Linear (Axis-aligned orthogonal splits)" | "Non-Linear / Quadratic Boundary";
  scalingSensitive: "High (Mandatory for Gradient Descent)" | "High (Mandatory for GD convergence)" | "Extremely High (Euclidean distance distortion)" | "Completely Invariant (0% sensitive)" | "Invariant / Standardized internally";
  outlierSensitive: "High (Squared error penalizes outliers quadratically)" | "Moderate (Squashed by sigmoid link function)" | "High for low k; Moderate for larger k" | "Low (Splits depend only on rank ordering)" | "High (Distorts class mean μ and variance σ²)";
  trainingComplexity: string;
  predictionComplexity: string;
  memoryComplexity: string;
  interpretability: "High (Direct weights θ)" | "High (Log-odds ratios)" | "High locally, Low globally" | "Highest (Human-readable If-Then rules)" | "High (Independent probabilistic likelihoods)";
  coreIntuition: string;
  mathematicalFormulation: {
    title: string;
    hypothesis: string;
    objective: string;
    updateRule: string;
    notes: string;
  };
  hyperparameters: HyperparamSpec[];
  whenToUse: string[];
  whenNotToUse: string[];
  pros: string[];
  cons: string[];
  visualizersInMLLab: string[];
  playgroundUrl: string;
  recommendedComparisons: { targetId: AlgoId; label: string }[];
}

export const ALGORITHM_DATA: Record<AlgoId, AlgoInfo> = {
  linear_regression: {
    id: "linear_regression",
    name: "Linear Regression",
    badge: "Regression",
    badgeClass: "badge-blue",
    taskType: "Regression",
    targetType: "Continuous Numerical",
    paradigm: "Parametric (Optimization)",
    linearity: "Strictly Linear",
    scalingSensitive: "High (Mandatory for Gradient Descent)",
    outlierSensitive: "High (Squared error penalizes outliers quadratically)",
    trainingComplexity: "O(iters · m · d) for GD  |  O(d³ + d²m) for Normal Eq",
    predictionComplexity: "O(d) (single vector dot-product)",
    memoryComplexity: "O(d) (stores only d+1 weights)",
    interpretability: "High (Direct weights θ)",
    coreIntuition:
      "Finds the best-fitting straight line (or hyperplane in higher dimensions) that minimizes the sum of squared vertical distances (residuals) between actual continuous targets and model predictions.",
    mathematicalFormulation: {
      title: "Ordinary Least Squares & Gradient Descent",
      hypothesis: "ŷ = θ₀ + θ₁x₁ + θ₂x₂ + ... + θ_d x_d = Xθ",
      objective: "J(θ) = (1 / 2m) · Σ [ (ŷ^(i) - y^(i))² ]",
      updateRule: "θ_j := θ_j - α · (1 / m) · Σ [ (ŷ^(i) - y^(i)) · x_j^(i) ]",
      notes: "Also solvable in one step via Normal Equation: θ = (XᵀX)⁻¹ Xᵀy (invertible when features are linearly independent).",
    },
    hyperparameters: [
      {
        name: "Learning Rate",
        symbol: "α",
        type: "Float",
        typical: "0.001 – 0.05",
        description: "Controls the magnitude of weight updates along the negative gradient vector at each epoch.",
        impact: "Too high causes divergence/explosion; too low leads to slow convergence.",
      },
      {
        name: "Iterations",
        symbol: "epochs",
        type: "Integer",
        typical: "200 – 1500",
        description: "Number of full passes over the dataset during batch gradient descent.",
        impact: "Higher values allow weights to reach the global convex minimum.",
      },
      {
        name: "Feature Scaling",
        symbol: "z-score",
        type: "Preprocess",
        typical: "Standard (μ=0, σ=1)",
        description: "Standardizes features so the cost surface forms spherical rather than elongated elliptical contours.",
        impact: "Dramatically accelerates gradient descent convergence and avoids zig-zagging.",
      },
      {
        name: "Init Strategy",
        symbol: "θ_init",
        type: "Categorical",
        typical: "Zeros | Random",
        description: "Initial starting coordinates for weights on the cost surface.",
        impact: "Because MSE is strictly convex, both strategies converge to the same global optimum.",
      },
    ],
    whenToUse: [
      "Predicting continuous numerical quantities (e.g. house prices, stock valuation, energy consumption, age).",
      "When a roughly linear relationship exists between features and the target variable.",
      "When strict model transparency, regulatory auditing, or coefficient interpretability is essential.",
      "As a fast, low-complexity baseline regression benchmark before trying complex non-linear models.",
    ],
    whenNotToUse: [
      "When predicting discrete classes or categorical labels (use Logistic Regression, Tree, or KNN).",
      "When target relationships exhibit heavy non-linearities, thresholds, or saturation without basis expansions.",
      "When severe multicollinearity exists without L1/L2 regularization.",
    ],
    pros: [
      "Simple, elegant, and mathematically transparent with guaranteed global minimum (strictly convex MSE loss).",
      "Instant O(d) prediction latency with minimal memory footprint.",
      "Coefficients directly quantify the marginal impact of each feature on the target.",
      "Provides analytical closed-form solution via Normal Equation.",
    ],
    cons: [
      "Cannot capture non-linear relationships without manual polynomial feature engineering.",
      "Highly vulnerable to extreme outliers due to quadratic penalty in the loss function.",
      "Prone to multicollinearity instabilities when features are highly correlated.",
    ],
    visualizersInMLLab: [
      "Animated fitted line with real-time vertical residual lines",
      "3D Cost Surface & Contour Plot tracking weight trajectories",
      "Live Mean Squared Error (MSE) convergence curve",
      "Mathematical derivation panel showing θ updates & gradients",
      "Step-by-step Prediction Explainer",
    ],
    playgroundUrl: "/playground?algorithm=linear_regression",
    recommendedComparisons: [
      { targetId: "logistic_regression", label: "Linear Reg vs Logistic Reg (Continuous vs Discrete Classification)" },
    ],
  },

  logistic_regression: {
    id: "logistic_regression",
    name: "Logistic Regression",
    badge: "Classification",
    badgeClass: "badge-green",
    taskType: "Classification",
    targetType: "Discrete Binary (0 or 1)",
    paradigm: "Parametric (Optimization)",
    linearity: "Linear Decision Boundary",
    scalingSensitive: "High (Mandatory for GD convergence)",
    outlierSensitive: "Moderate (Squashed by sigmoid link function)",
    trainingComplexity: "O(iters · m · d)",
    predictionComplexity: "O(d) (dot product + sigmoid)",
    memoryComplexity: "O(d) (stores weight vector w and bias b)",
    interpretability: "High (Log-odds ratios)",
    coreIntuition:
      "Models the probability that a given sample belongs to a binary class category (0 or 1) by passing a linear combination of inputs through the non-linear Sigmoid activation function, producing a linear decision boundary where probability equals 0.5.",
    mathematicalFormulation: {
      title: "Binary Cross-Entropy & Sigmoid Link",
      hypothesis: "z = wᵀx + b,    P(y=1|x) = σ(z) = 1 / (1 + e⁻ᶻ)",
      objective: "J(w, b) = - (1 / m) · Σ [ y^(i)·ln(p̂^(i)) + (1 - y^(i))·ln(1 - p̂^(i)) ]",
      updateRule: "w_j := w_j - α · (1 / m) · Σ [ (p̂^(i) - y^(i)) · x_j^(i) ]",
      notes: "The decision boundary is the hyperplane where wᵀx + b = 0, separating class 0 (z < 0) from class 1 (z ≥ 0).",
    },
    hyperparameters: [
      {
        name: "Learning Rate",
        symbol: "α",
        type: "Float",
        typical: "0.01 – 0.1",
        description: "Step size for updating logistic weights along negative cross-entropy gradient.",
        impact: "Balances speed of convergence against loss instability or overshoot.",
      },
      {
        name: "Iterations",
        symbol: "epochs",
        type: "Integer",
        typical: "300 – 1500",
        description: "Number of gradient descent iterations over the training set.",
        impact: "Ensures log-loss reaches convergence near maximum likelihood estimate.",
      },
      {
        name: "Feature Scaling",
        symbol: "z-score",
        type: "Preprocess",
        typical: "Standard (μ=0, σ=1)",
        description: "Standardizes features so gradients propagate uniformly across all dimensions.",
        impact: "Crucial for fast gradient descent convergence.",
      },
    ],
    whenToUse: [
      "Binary classification problems predicting discrete class labels (e.g. Fraud vs Legitimate, Spam vs Ham, Disease Present vs Absent).",
      "When calibrated probability estimates (confidence levels between 0.0 and 1.0) are required rather than just hard labels.",
      "When the classes are linearly separable or approximately linear in feature space.",
      "As a standard statistical and machine learning baseline for binary classification.",
    ],
    whenNotToUse: [
      "Predicting continuous numerical target values (use Linear Regression).",
      "Complex non-linear decision boundaries like concentric rings or spiral patterns (use KNN or Decision Trees).",
      "Multiclass settings without One-vs-Rest (OvR) or multinomial softmax extensions.",
    ],
    pros: [
      "Outputs smooth, well-calibrated class probabilities, not just binary classifications.",
      "Convex loss function (Log-Loss) guarantees a single global minimum without local optima traps.",
      "Weights directly indicate log-odds ratios: e^(w_j) is the odds multiplier per unit increase.",
      "Extremely fast and lightweight in both training and real-time inference.",
    ],
    cons: [
      "Restricted to linear decision boundaries in the original feature space.",
      "Susceptible to complete separation issues (weights can explode to infinity if classes are perfectly separable).",
      "Requires feature scaling when trained with first-order gradient descent.",
    ],
    visualizersInMLLab: [
      "2D Linear Decision Boundary with probability gradient shading",
      "Sigmoid probability S-curve visualizer",
      "Live Binary Cross-Entropy (Log-Loss) curve",
      "Interactive probe click-to-predict with calibrated probability",
      "Confusion Matrix & Precision / Recall / F1-Score breakdown",
    ],
    playgroundUrl: "/playground?algorithm=logistic_regression",
    recommendedComparisons: [
      { targetId: "decision_tree", label: "Logistic Reg vs Decision Tree (Linear Hyperplane vs Non-Linear Rules)" },
      { targetId: "naive_bayes", label: "Logistic Reg vs Naive Bayes (Discriminative vs Generative)" },
      { targetId: "linear_regression", label: "Logistic Reg vs Linear Reg (Classification vs Regression)" },
    ],
  },

  knn: {
    id: "knn",
    name: "K-Nearest Neighbours (KNN)",
    badge: "Classification",
    badgeClass: "badge-amber",
    taskType: "Classification",
    targetType: "Discrete Multiclass / Binary",
    paradigm: "Non-Parametric (Instance-based)",
    linearity: "Non-Linear (Piecewise / Voronoi)",
    scalingSensitive: "Extremely High (Euclidean distance distortion)",
    outlierSensitive: "High for low k; Moderate for larger k",
    trainingComplexity: "O(1) (zero training time, memorizes data)",
    predictionComplexity: "O(m · d + m log k) per query point",
    memoryComplexity: "O(m · d) (must store entire training dataset)",
    interpretability: "High locally, Low globally",
    coreIntuition:
      "Classifies any new query point by examining the 'k' closest training samples in feature space and taking a plurality majority vote among their discrete class categories. Closer points represent stronger evidence.",
    mathematicalFormulation: {
      title: "Euclidean Distance & Plurality Voting",
      hypothesis: "d(x, x^(i)) = √[ Σ_{j=1}^d (x_j - x_j^(i))² ] = ||x - x^(i)||₂",
      objective: "k-Neighborhood: N_k(x) = {k training samples with smallest d(x, x^(i))}",
      updateRule: "P(y = c | x) = (1 / k) · Σ_{i ∈ N_k(x)} 𝕀(y^(i) = c);    ŷ = argmax_c P(y = c | x)",
      notes: "No loss function or gradient updates; instance-based lazy learner that postpones all computation until query time.",
    },
    hyperparameters: [
      {
        name: "k (Neighbours)",
        symbol: "k",
        type: "Integer",
        typical: "3 – 15 (odd numbers prevent ties)",
        description: "Number of nearest training points that cast a vote for the query point's class.",
        impact: "Small k (1-3) creates intricate, noisy boundaries (overfitting). Large k produces smooth boundaries (underfitting).",
      },
      {
        name: "Distance Metric",
        symbol: "metric",
        type: "Metric",
        typical: "Euclidean (L2)",
        description: "Geometric distance measure used to calculate sample proximity.",
        impact: "Defines the shape of neighbourhood spheres in d-dimensional space.",
      },
    ],
    whenToUse: [
      "Non-linear classification problems with arbitrary, cluster-based, or interlocking decision boundaries.",
      "Small to moderate sized datasets where storing all training points in memory is negligible.",
      "When you need an intuitive, instance-based explanation ('Sample X was classified as Cat because its 5 closest neighbours are Cats').",
      "Multiclass classification with zero training setup overhead.",
    ],
    whenNotToUse: [
      "Large-scale datasets (inference is O(m·d) per point, making real-time prediction slow).",
      "High-dimensional feature spaces (Curse of Dimensionality: all points become equidistant in high dimensions).",
      "Imbalanced datasets without distance weighting (frequent classes dominate majority vote).",
      "Unscaled data where one feature has large magnitude (e.g. Salary vs Age).",
    ],
    pros: [
      "Zero training phase: instantly ready to predict as soon as data is loaded.",
      "Naturally models highly intricate, non-linear, multi-modal decision boundaries.",
      "Supports multiclass classification seamlessly without needing One-vs-Rest wrappers.",
      "Intuitive local explanations based on nearest real-world historical examples.",
    ],
    cons: [
      "High inference latency and heavy memory footprint: stores and searches all m training instances.",
      "Extremely sensitive to feature scaling and irrelevant/noisy features.",
      "Suffers severely from the Curse of Dimensionality in d > 15-20 spaces.",
    ],
    visualizersInMLLab: [
      "Interactive 2D Decision Boundary Canvas with Voronoi confidence shading",
      "Probe Tool with dynamic connection lines to the k nearest neighbours",
      "Distance breakdown metrics for query points",
      "Interactive k slider with immediate boundary regeneration",
      "Confusion Matrix & Class Accuracy Metrics",
    ],
    playgroundUrl: "/playground?algorithm=knn",
    recommendedComparisons: [
      { targetId: "decision_tree", label: "KNN vs Decision Tree (Instance-based vs Rule-based Splits)" },
      { targetId: "naive_bayes", label: "KNN vs Naive Bayes (Lazy Non-parametric vs Probabilistic Generative)" },
    ],
  },

  decision_tree: {
    id: "decision_tree",
    name: "Decision Tree",
    badge: "Classification",
    badgeClass: "badge-green",
    taskType: "Classification",
    targetType: "Discrete Multiclass / Binary",
    paradigm: "Non-Parametric (Rule-based)",
    linearity: "Non-Linear (Axis-aligned orthogonal splits)",
    scalingSensitive: "Completely Invariant (0% sensitive)",
    outlierSensitive: "Low (Splits depend only on rank ordering)",
    trainingComplexity: "O(d · m log m) for greedy induction",
    predictionComplexity: "O(depth) ≤ O(d) (ultra-fast tree traversal)",
    memoryComplexity: "O(number of nodes) ≤ O(2^depth)",
    interpretability: "Highest (Human-readable If-Then rules)",
    coreIntuition:
      "Recursively partitions the feature space into orthogonal rectangular regions using simple If-Then threshold rules (e.g., 'If Feature A ≤ 2.5, go left; else go right') that maximize class purity at each step.",
    mathematicalFormulation: {
      title: "Gini Impurity & Information Gain",
      hypothesis: "Gini Impurity: I_G(t) = 1 - Σ_{c=1}^C [ p(c|t)² ]",
      objective: "Entropy: H(t) = - Σ_{c=1}^C [ p(c|t) · log₂(p(c|t)) ]",
      updateRule: "Impurity Gain: ΔI = I(node) - [ (N_L / N)·I(node_L) + (N_R / N)·I(node_R) ]",
      notes: "Greedily searches all features j and candidate split thresholds s to maximize impurity gain ΔI.",
    },
    hyperparameters: [
      {
        name: "Max Depth",
        symbol: "depth",
        type: "Integer",
        typical: "2 – 6 (capped at 8 in MLLab)",
        description: "Maximum allowable length of the longest path from the root node to any leaf.",
        impact: "Shallow trees prevent overfitting and remain human-readable; deep trees memorize training noise.",
      },
      {
        name: "Split Criterion",
        symbol: "criterion",
        type: "Categorical",
        typical: "Gini | Entropy",
        description: "Mathematical metric used to evaluate the homogeneity of class distributions in child nodes.",
        impact: "Gini is faster to compute; Entropy (Information Gain) can produce slightly more balanced trees.",
      },
    ],
    whenToUse: [
      "When maximum interpretability, transparent decision logic, or white-box auditability is required.",
      "Datasets containing unscaled numerical features or raw measurements.",
      "Complex non-linear relationships with sharp categorical thresholds or condition interactions.",
      "Multiclass classification where decision flow needs to be clearly explained to domain stakeholders.",
    ],
    whenNotToUse: [
      "Smooth diagonal or spherical decision boundaries (trees must approximate these with awkward staircase steps).",
      "Deep unconstrained trees without depth limits (inevitably overfits training noise).",
      "Small sample sizes where minor data perturbations completely alter tree topology (high variance).",
    ],
    pros: [
      "Ultimate interpretability: decisions are transparent If-Else rules understandable by anyone.",
      "Completely immune to monotonic feature scaling and outliers in feature dimensions.",
      "Lightning-fast O(depth) prediction latency traversing root-to-leaf.",
      "Naturally handles multiclass classification and non-linear feature interactions.",
    ],
    cons: [
      "High variance: slight shifts in training data can produce a completely different tree topology.",
      "Prone to heavy overfitting if max_depth is not carefully constrained.",
      "Cannot model smooth diagonal boundaries efficiently (requires many staircase splits).",
    ],
    visualizersInMLLab: [
      "Interactive BFS Node-by-Node Tree Canvas with zoom and pan",
      "Real-time node inspection: feature split, threshold, sample count, purity score",
      "Interactive Replay: step through tree construction breadth-first",
      "Node color coding matching majority class",
      "Confusion Matrix, Precision, Recall, and Multiclass F1-Score",
    ],
    playgroundUrl: "/playground?algorithm=decision_tree",
    recommendedComparisons: [
      { targetId: "logistic_regression", label: "Decision Tree vs Logistic Reg (White-box Trees vs Linear Sigmoid)" },
      { targetId: "knn", label: "Decision Tree vs KNN (Axis-aligned Splits vs Voronoi Proximity)" },
    ],
  },

  naive_bayes: {
    id: "naive_bayes",
    name: "Gaussian Naive Bayes",
    badge: "Classification",
    badgeClass: "badge-blue",
    taskType: "Classification",
    targetType: "Discrete Multiclass / Binary",
    paradigm: "Parametric (Generative / Probabilistic)",
    linearity: "Non-Linear / Quadratic Boundary",
    scalingSensitive: "Invariant / Standardized internally",
    outlierSensitive: "High (Distorts class mean μ and variance σ²)",
    trainingComplexity: "O(m · d) (single pass over data)",
    predictionComplexity: "O(C · d) (evaluates Gaussian PDF per class)",
    memoryComplexity: "O(C · d) (stores only mean μ and variance σ² per class)",
    interpretability: "High (Independent probabilistic likelihoods)",
    coreIntuition:
      "A generative classifier applying Bayes' Theorem under the 'naive' assumption that all features are mutually independent given the class label. For continuous features, it models each feature's class-conditional likelihood as a 1D Gaussian distribution.",
    mathematicalFormulation: {
      title: "Bayes' Theorem & Gaussian Likelihood",
      hypothesis: "P(y = c | x) ∝ P(y = c) · Π_{j=1}^d P(x_j | y = c)",
      objective: "Gaussian PDF: P(x_j | y = c) = (1 / √(2π(σ_jc² + ε))) · exp( - (x_j - μ_jc)² / (2(σ_jc² + ε)) )",
      updateRule: "ŷ = argmax_c [ ln P(y = c) + Σ_{j=1}^d ln P(x_j | y = c) ]",
      notes: "Parameters μ_jc (mean) and σ_jc² (variance) are computed directly from the training samples of each class in a single pass.",
    },
    hyperparameters: [
      {
        name: "Var Smoothing",
        symbol: "ε",
        type: "Float",
        typical: "1e-9 – 1e-5",
        description: "Small constant added to all class variances to prevent zero-variance division when a feature is constant.",
        impact: "Provides numerical stability and prevents probability density spikes near zero.",
      },
    ],
    whenToUse: [
      "Extremely fast training on large-scale or streaming datasets where O(m·d) single-pass learning is needed.",
      "Multiclass classification where features are continuous and roughly bell-shaped (normally distributed) within each class.",
      "When probabilistic confidence scores and generative class likelihood distributions are needed.",
      "High-dimensional datasets (e.g. text/document classification, sensor analytics) where data is sparse.",
    ],
    whenNotToUse: [
      "When features are strongly correlated or collinear (violates the core conditional independence assumption).",
      "Complex multi-modal distributions where features within a class have multiple distinct clusters/peaks.",
      "Continuous numerical target regression (use Linear Regression).",
    ],
    pros: [
      "Blazing fast training: single pass O(m·d) to compute sample means and variances.",
      "Minimal memory footprint: only stores 2·d numbers per class.",
      "Naturally robust to irrelevant features that have uniform distributions across classes.",
      "Performs surprisingly well even when the conditional independence assumption is partially violated.",
    ],
    cons: [
      "The 'naive' independence assumption rarely holds strictly in real-world data.",
      "Cannot capture feature correlations or conditional covariance interactions.",
      "Sensitive to extreme outliers which distort class mean μ and inflate variance σ².",
    ],
    visualizersInMLLab: [
      "Live Gaussian PDF curve visualizer showing bell curves for each feature & class",
      "Prior Class Probability distribution bars P(y)",
      "Interactive class likelihood and posterior breakdown",
      "Decision boundary preview across continuous dimensions",
      "Confusion Matrix and Comprehensive Classification Metrics",
    ],
    playgroundUrl: "/playground?algorithm=naive_bayes",
    recommendedComparisons: [
      { targetId: "logistic_regression", label: "Naive Bayes vs Logistic Reg (Bayes Likelihoods vs Log-Loss GD)" },
      { targetId: "knn", label: "Naive Bayes vs KNN (Single-pass Parametric vs Memory Search)" },
    ],
  },
};

// ── Comparison Presets ─────────────────────────────────────────────────────
const COMPARISON_PRESETS = [
  { label: "Logistic Reg vs Decision Tree", a: "logistic_regression" as AlgoId, b: "decision_tree" as AlgoId },
  { label: "Linear Reg vs Logistic Reg", a: "linear_regression" as AlgoId, b: "logistic_regression" as AlgoId },
  { label: "KNN vs Decision Tree", a: "knn" as AlgoId, b: "decision_tree" as AlgoId },
  { label: "Naive Bayes vs Logistic Reg", a: "naive_bayes" as AlgoId, b: "logistic_regression" as AlgoId },
  { label: "KNN vs Naive Bayes", a: "knn" as AlgoId, b: "naive_bayes" as AlgoId },
];

export default function AlgorithmsPage() {
  const [activeTab, setActiveTab] = useState<"catalog" | "compare" | "flowchart">("catalog");
  const [selectedAlgoId, setSelectedAlgoId] = useState<AlgoId>("logistic_regression");
  const [taskFilter, setTaskFilter] = useState<"all" | "regression" | "classification">("all");

  // Comparison State
  const [compareA, setCompareA] = useState<AlgoId>("logistic_regression");
  const [compareB, setCompareB] = useState<AlgoId>("decision_tree");
  const [activeComparePreset, setActiveComparePreset] = useState<string>("Logistic Reg vs Decision Tree");

  const algoA = ALGORITHM_DATA[compareA];
  const algoB = ALGORITHM_DATA[compareB];
  const currentAlgo = ALGORITHM_DATA[selectedAlgoId];

  // Filtered algorithms for catalog
  const filteredAlgoIds = (Object.keys(ALGORITHM_DATA) as AlgoId[]).filter((id) => {
    if (taskFilter === "regression") return ALGORITHM_DATA[id].taskType === "Regression";
    if (taskFilter === "classification") return ALGORITHM_DATA[id].taskType === "Classification";
    return true;
  });

  const handleApplyPreset = (preset: typeof COMPARISON_PRESETS[0]) => {
    setCompareA(preset.a);
    setCompareB(preset.b);
    setActiveComparePreset(preset.label);
  };

  return (
    <div style={{ padding: "36px 40px 80px", maxWidth: 1240, margin: "0 auto" }}>
      {/* ── Page Header ── */}
      <div className="animate-fadeUp" style={{ marginBottom: 32 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 12 }}>
          <span className="badge badge-blue">Knowledge Hub &amp; Visual Reference</span>
          <span style={{ fontSize: "0.78rem", color: "var(--color-text-muted)" }}>
            5 Core Playground Algorithms
          </span>
        </div>
        <h1 style={{
          fontSize: "2.3rem",
          fontWeight: 800,
          letterSpacing: "-0.025em",
          lineHeight: 1.2,
          marginBottom: 12,
          background: "linear-gradient(135deg, var(--color-text-primary) 30%, var(--color-brand-300))",
          WebkitBackgroundClip: "text",
          WebkitTextFillColor: "transparent",
        }}>
          Algorithm Guide &amp; Comparison Matrix
        </h1>
        <p style={{
          fontSize: "0.98rem",
          color: "var(--color-text-secondary)",
          maxWidth: 820,
          lineHeight: 1.65,
          marginBottom: 16,
        }}>
          Explore the characteristics, mathematical foundations, target requirements, and sweet spots
          of every algorithm available in MLLab. Compare any two algorithms side-by-side with a single click.
        </p>

        {/* ── Fundamental Distinction: Continuous vs Discrete Categorical Targets ── */}
        <div className="glass" style={{
          padding: "16px 20px",
          background: "linear-gradient(135deg, rgba(20, 24, 34, 0.85), rgba(30, 41, 59, 0.7))",
          borderLeft: "4px solid var(--color-brand-500)",
          display: "flex",
          gap: 14,
          alignItems: "flex-start",
          marginBottom: 20,
          borderRadius: "var(--radius-md)",
        }}>
          <span style={{ fontSize: "1.4rem", lineHeight: 1 }}>💡</span>
          <div>
            <div style={{ fontWeight: 700, fontSize: "0.92rem", color: "var(--color-text-primary)", marginBottom: 4 }}>
              Core Principle: Continuous Targets vs. Discrete Class Categories
            </div>
            <div style={{ fontSize: "0.82rem", color: "var(--color-text-secondary)", lineHeight: 1.55 }}>
              <strong style={{ color: "var(--color-brand-300)" }}>Linear Regression</strong> predicts an unbounded <em>continuous numerical target</em> (e.g. house price, exam score, salary) by minimizing squared residuals.
              In contrast, all four <strong style={{ color: "#4ade80" }}>Classification Algorithms (Logistic Regression, KNN, Decision Tree, Gaussian Naive Bayes)</strong> predict <em>discrete class categories</em> (e.g., 0 vs 1, or multiclass labels). While Logistic Regression computes a continuous probability $\sigma(z) \in [0, 1]$, thresholding it at 0.5 maps directly to a discrete class decision.
            </div>
          </div>
        </div>

        {/* ── Main Navigation Tabs ── */}
        <div style={{
          display: "flex",
          gap: 8,
          marginTop: 24,
          borderBottom: "1px solid var(--color-border)",
          paddingBottom: 14,
        }}>
          <button
            onClick={() => setActiveTab("catalog")}
            className={`btn ${activeTab === "catalog" ? "btn-primary" : "btn-ghost"}`}
            style={{ fontSize: "0.88rem", padding: "8px 18px" }}
          >
            <span>📚</span> Algorithm Catalog &amp; Deep Dive
          </button>
          <button
            onClick={() => setActiveTab("compare")}
            className={`btn ${activeTab === "compare" ? "btn-primary" : "btn-ghost"}`}
            style={{ fontSize: "0.88rem", padding: "8px 18px" }}
          >
            <span>⚖️</span> Compare 2 Algorithms
          </button>
          <button
            onClick={() => setActiveTab("flowchart")}
            className={`btn ${activeTab === "flowchart" ? "btn-primary" : "btn-ghost"}`}
            style={{ fontSize: "0.88rem", padding: "8px 18px" }}
          >
            <span>🧭</span> When to Use What (Selection Guide)
          </button>
        </div>
      </div>

      {/* ────────────────────────────────────────────────────────────────────
          TAB 1: ALGORITHM CATALOG & DEEP DIVE
      ──────────────────────────────────────────────────────────────────── */}
      {activeTab === "catalog" && (
        <div className="animate-fadeUp">
          {/* Filter Pills & Algo Selector */}
          <div style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: 16,
            marginBottom: 24,
          }}>
            {/* Task Filter */}
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span className="label" style={{ margin: 0, marginRight: 6 }}>Filter:</span>
              <button
                onClick={() => setTaskFilter("all")}
                className={`btn btn-sm ${taskFilter === "all" ? "btn-primary" : "btn-ghost"}`}
                style={{ fontSize: "0.78rem", padding: "5px 12px" }}
              >
                All (5)
              </button>
              <button
                onClick={() => setTaskFilter("regression")}
                className={`btn btn-sm ${taskFilter === "regression" ? "btn-primary" : "btn-ghost"}`}
                style={{ fontSize: "0.78rem", padding: "5px 12px" }}
              >
                Regression (1)
              </button>
              <button
                onClick={() => setTaskFilter("classification")}
                className={`btn btn-sm ${taskFilter === "classification" ? "btn-primary" : "btn-ghost"}`}
                style={{ fontSize: "0.78rem", padding: "5px 12px" }}
              >
                Classification (4)
              </button>
            </div>

            {/* Quick Link into playground */}
            <Link
              href={currentAlgo.playgroundUrl}
              className="btn btn-primary"
              style={{ fontSize: "0.85rem", padding: "8px 16px" }}
            >
              Launch in Playground ⚗ →
            </Link>
          </div>

          {/* Algorithm Cards Row */}
          <div style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))",
            gap: 12,
            marginBottom: 32,
          }}>
            {filteredAlgoIds.map((id) => {
              const a = ALGORITHM_DATA[id];
              const isSelected = selectedAlgoId === id;
              return (
                <div
                  key={id}
                  onClick={() => setSelectedAlgoId(id)}
                  className="glass"
                  style={{
                    padding: "16px 18px",
                    cursor: "pointer",
                    border: isSelected
                      ? "1px solid var(--color-brand-400)"
                      : "1px solid var(--color-border)",
                    background: isSelected
                      ? "rgba(59, 110, 248, 0.12)"
                      : "rgba(20, 24, 34, 0.65)",
                    transition: "all 0.18s ease",
                    transform: isSelected ? "translateY(-2px)" : "none",
                    boxShadow: isSelected ? "0 4px 20px rgba(59, 110, 248, 0.25)" : "none",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 8 }}>
                    <span className={`badge ${a.badgeClass}`}>{a.badge}</span>
                    {isSelected && (
                      <span style={{ fontSize: "0.75rem", color: "var(--color-brand-300)", fontWeight: 600 }}>
                        Active ●
                      </span>
                    )}
                  </div>
                  <div style={{
                    fontSize: "1.05rem",
                    fontWeight: 700,
                    color: isSelected ? "#fff" : "var(--color-text-primary)",
                    marginBottom: 4,
                  }}>
                    {a.name}
                  </div>
                  <div style={{
                    fontSize: "0.74rem",
                    color: "var(--color-text-muted)",
                    lineHeight: 1.4,
                  }}>
                    Target: <strong style={{ color: "var(--color-text-secondary)" }}>{a.targetType.split(" ")[0]}</strong>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Deep Dive Card for Selected Algorithm */}
          <div className="glass" style={{ padding: "32px 34px", borderRadius: "var(--radius-xl)" }}>
            {/* Header info */}
            <div style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "flex-start",
              flexWrap: "wrap",
              gap: 16,
              borderBottom: "1px solid var(--color-border-soft)",
              paddingBottom: 22,
              marginBottom: 24,
            }}>
              <div>
                <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 8 }}>
                  <h2 style={{ fontSize: "1.75rem", fontWeight: 800, margin: 0 }}>
                    {currentAlgo.name}
                  </h2>
                  <span className={`badge ${currentAlgo.badgeClass}`} style={{ fontSize: "0.75rem" }}>
                    {currentAlgo.taskType}
                  </span>
                  <span className="badge badge-amber" style={{ fontSize: "0.72rem" }}>
                    {currentAlgo.linearity.split(" ")[0]}
                  </span>
                </div>
                <p style={{
                  fontSize: "0.95rem",
                  color: "var(--color-text-secondary)",
                  margin: 0,
                  maxWidth: 780,
                  lineHeight: 1.6,
                }}>
                  {currentAlgo.coreIntuition}
                </p>

                {/* 1-Click Contextual Comparison Pills */}
                <div style={{
                  display: "flex",
                  alignItems: "center",
                  flexWrap: "wrap",
                  gap: 8,
                  marginTop: 12,
                }}>
                  <span style={{ fontSize: "0.74rem", fontWeight: 700, color: "var(--color-brand-300)" }}>
                    ⚡ 1-Click Compare:
                  </span>
                  {currentAlgo.recommendedComparisons.map((rec) => (
                    <button
                      key={rec.targetId}
                      type="button"
                      onClick={() => {
                        setCompareA(currentAlgo.id);
                        setCompareB(rec.targetId);
                        setActiveComparePreset(`${currentAlgo.name} vs ${ALGORITHM_DATA[rec.targetId].name}`);
                        setActiveTab("compare");
                      }}
                      className="btn btn-sm btn-ghost"
                      style={{
                        fontSize: "0.74rem",
                        padding: "3px 10px",
                        border: "1px solid rgba(59, 110, 248, 0.35)",
                        background: "rgba(59, 110, 248, 0.08)",
                        color: "var(--color-text-primary)",
                      }}
                      title={rec.label}
                    >
                      vs {ALGORITHM_DATA[rec.targetId].name} ⚖️
                    </button>
                  ))}
                </div>
              </div>

              <div style={{ display: "flex", gap: 10 }}>
                <button
                  onClick={() => {
                    setCompareA(currentAlgo.id);
                    setActiveTab("compare");
                  }}
                  className="btn btn-ghost"
                  style={{ fontSize: "0.82rem" }}
                >
                  ⚖️ Compare this Model
                </button>
                <Link
                  href={currentAlgo.playgroundUrl}
                  className="btn btn-primary"
                  style={{ fontSize: "0.82rem" }}
                >
                  Open in Playground →
                </Link>
              </div>
            </div>

            {/* Quick Metrics & Characteristic Badges */}
            <div style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))",
              gap: 14,
              marginBottom: 28,
            }}>
              <div className="metric-card">
                <div className="metric-label">Target Variable</div>
                <div style={{ fontSize: "0.92rem", fontWeight: 600, color: "var(--color-brand-300)", marginTop: 4 }}>
                  {currentAlgo.targetType}
                </div>
                <div style={{ fontSize: "0.72rem", color: "var(--color-text-muted)", marginTop: 2 }}>
                  {currentAlgo.taskType === "Regression" ? "Continuous quantity" : "Discrete category labels"}
                </div>
              </div>

              <div className="metric-card">
                <div className="metric-label">Model Paradigm</div>
                <div style={{ fontSize: "0.92rem", fontWeight: 600, color: "#a78bfa", marginTop: 4 }}>
                  {currentAlgo.paradigm}
                </div>
                <div style={{ fontSize: "0.72rem", color: "var(--color-text-muted)", marginTop: 2 }}>
                  {currentAlgo.linearity}
                </div>
              </div>

              <div className="metric-card">
                <div className="metric-label">Feature Scaling</div>
                <div style={{ fontSize: "0.88rem", fontWeight: 600, color: "#fbbf24", marginTop: 4 }}>
                  {currentAlgo.scalingSensitive.split("(")[0]}
                </div>
                <div style={{ fontSize: "0.72rem", color: "var(--color-text-muted)", marginTop: 2 }}>
                  {currentAlgo.scalingSensitive.includes("Invariant") ? "No scaling required" : "Standard scaling needed"}
                </div>
              </div>

              <div className="metric-card">
                <div className="metric-label">Interpretability</div>
                <div style={{ fontSize: "0.88rem", fontWeight: 600, color: "#34d399", marginTop: 4 }}>
                  {currentAlgo.interpretability}
                </div>
                <div style={{ fontSize: "0.72rem", color: "var(--color-text-muted)", marginTop: 2 }}>
                  Prediction Transparency
                </div>
              </div>
            </div>

            {/* Two Column Layout: Math & Hyperparameters */}
            <div style={{
              display: "grid",
              gridTemplateColumns: "1.1fr 0.9fr",
              gap: 24,
              marginBottom: 32,
            }}>
              {/* Left: Mathematical Formulation */}
              <div className="glass-sm" style={{ padding: "20px 22px" }}>
                <div style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  marginBottom: 14,
                }}>
                  <div className="section-heading" style={{ padding: 0, margin: 0 }}>
                    Mathematical Formulation
                  </div>
                  <span className="badge badge-blue" style={{ fontSize: "0.68rem" }}>
                    {currentAlgo.mathematicalFormulation.title}
                  </span>
                </div>

                <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                  <div>
                    <span className="label" style={{ marginBottom: 3 }}>Hypothesis / Probability Model:</span>
                    <div className="math-block">
                      {currentAlgo.mathematicalFormulation.hypothesis}
                    </div>
                  </div>

                  <div>
                    <span className="label" style={{ marginBottom: 3 }}>Cost Function / Objective:</span>
                    <div className="math-block">
                      {currentAlgo.mathematicalFormulation.objective}
                    </div>
                  </div>

                  <div>
                    <span className="label" style={{ marginBottom: 3 }}>Update / Decision Rule:</span>
                    <div className="math-block">
                      {currentAlgo.mathematicalFormulation.updateRule}
                    </div>
                  </div>

                  <div style={{
                    fontSize: "0.78rem",
                    color: "var(--color-text-secondary)",
                    background: "rgba(59, 110, 248, 0.08)",
                    borderLeft: "3px solid var(--color-brand-500)",
                    padding: "8px 12px",
                    borderRadius: "0 6px 6px 0",
                    marginTop: 4,
                  }}>
                    💡 {currentAlgo.mathematicalFormulation.notes}
                  </div>
                </div>
              </div>

              {/* Right: Key Hyperparameters */}
              <div className="glass-sm" style={{ padding: "20px 22px" }}>
                <div className="section-heading" style={{ padding: 0, marginBottom: 14 }}>
                  Configurable Hyperparameters in Playground
                </div>

                <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                  {currentAlgo.hyperparameters.map((hp) => (
                    <div
                      key={hp.name}
                      style={{
                        background: "var(--color-surface-2)",
                        border: "1px solid var(--color-border-soft)",
                        borderRadius: "var(--radius-sm)",
                        padding: "10px 14px",
                      }}
                    >
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 3 }}>
                        <span style={{ fontWeight: 600, fontSize: "0.85rem", color: "var(--color-text-primary)" }}>
                          {hp.name} <code style={{ color: "var(--color-brand-300)", fontSize: "0.8rem" }}>({hp.symbol})</code>
                        </span>
                        <span style={{ fontSize: "0.7rem", fontFamily: "var(--font-mono)", color: "var(--color-brand-400)" }}>
                          {hp.typical}
                        </span>
                      </div>
                      <p style={{ fontSize: "0.76rem", color: "var(--color-text-secondary)", margin: 0, lineHeight: 1.45 }}>
                        {hp.description}
                      </p>
                      <div style={{ fontSize: "0.72rem", color: "var(--color-warning)", marginTop: 3 }}>
                        ⚠️ Impact: {hp.impact}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* When to Use vs When NOT to Use */}
            <div style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gap: 20,
              marginBottom: 32,
            }}>
              {/* When to Use */}
              <div style={{
                background: "rgba(34, 197, 94, 0.05)",
                border: "1px solid rgba(34, 197, 94, 0.25)",
                borderRadius: "var(--radius-md)",
                padding: "20px 22px",
              }}>
                <div style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  color: "#4ade80",
                  fontWeight: 700,
                  fontSize: "0.95rem",
                  marginBottom: 14,
                }}>
                  <span>✓</span> When to Use {currentAlgo.name}
                </div>
                <ul style={{
                  paddingLeft: 20,
                  margin: 0,
                  display: "flex",
                  flexDirection: "column",
                  gap: 8,
                  fontSize: "0.82rem",
                  color: "var(--color-text-secondary)",
                  lineHeight: 1.5,
                }}>
                  {currentAlgo.whenToUse.map((item, idx) => (
                    <li key={idx} style={{ color: "var(--color-text-primary)" }}>{item}</li>
                  ))}
                </ul>
              </div>

              {/* When NOT to Use */}
              <div style={{
                background: "rgba(239, 68, 68, 0.05)",
                border: "1px solid rgba(239, 68, 68, 0.25)",
                borderRadius: "var(--radius-md)",
                padding: "20px 22px",
              }}>
                <div style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  color: "#f87171",
                  fontWeight: 700,
                  fontSize: "0.95rem",
                  marginBottom: 14,
                }}>
                  <span>✕</span> When NOT to Use (Pitfalls &amp; Traps)
                </div>
                <ul style={{
                  paddingLeft: 20,
                  margin: 0,
                  display: "flex",
                  flexDirection: "column",
                  gap: 8,
                  fontSize: "0.82rem",
                  color: "var(--color-text-secondary)",
                  lineHeight: 1.5,
                }}>
                  {currentAlgo.whenNotToUse.map((item, idx) => (
                    <li key={idx} style={{ color: "var(--color-text-primary)" }}>{item}</li>
                  ))}
                </ul>
              </div>
            </div>

            {/* Pros, Cons, and Visualizers */}
            <div style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr 1fr",
              gap: 20,
            }}>
              {/* Pros */}
              <div className="glass-sm" style={{ padding: "18px 20px" }}>
                <div className="section-heading" style={{ padding: 0, color: "#4ade80", marginBottom: 12 }}>
                  Key Strengths
                </div>
                <ul style={{
                  paddingLeft: 18,
                  margin: 0,
                  fontSize: "0.78rem",
                  color: "var(--color-text-secondary)",
                  lineHeight: 1.6,
                }}>
                  {currentAlgo.pros.map((p, i) => <li key={i}>{p}</li>)}
                </ul>
              </div>

              {/* Cons */}
              <div className="glass-sm" style={{ padding: "18px 20px" }}>
                <div className="section-heading" style={{ padding: 0, color: "#fb923c", marginBottom: 12 }}>
                  Trade-offs &amp; Weaknesses
                </div>
                <ul style={{
                  paddingLeft: 18,
                  margin: 0,
                  fontSize: "0.78rem",
                  color: "var(--color-text-secondary)",
                  lineHeight: 1.6,
                }}>
                  {currentAlgo.cons.map((c, i) => <li key={i}>{c}</li>)}
                </ul>
              </div>

              {/* Visualizers Available in MLLab */}
              <div className="glass-sm" style={{ padding: "18px 20px" }}>
                <div className="section-heading" style={{ padding: 0, color: "var(--color-brand-300)", marginBottom: 12 }}>
                  Interactive Playground Features
                </div>
                <ul style={{
                  paddingLeft: 18,
                  margin: 0,
                  fontSize: "0.78rem",
                  color: "var(--color-text-secondary)",
                  lineHeight: 1.6,
                }}>
                  {currentAlgo.visualizersInMLLab.map((v, i) => (
                    <li key={i} style={{ color: "var(--color-text-primary)" }}>{v}</li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ────────────────────────────────────────────────────────────────────
          TAB 2: SIDE-BY-SIDE COMPARISON TOOL
      ──────────────────────────────────────────────────────────────────── */}
      {activeTab === "compare" && (
        <div className="animate-fadeUp">
          {/* Preset Buttons Header */}
          <div className="glass" style={{ padding: "20px 24px", marginBottom: 28 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 12, marginBottom: 14 }}>
              <div>
                <span className="label" style={{ margin: 0, marginBottom: 4 }}>1-Click Comparison Presets:</span>
                <div style={{ fontSize: "0.82rem", color: "var(--color-text-muted)" }}>
                  Instantly contrast classical algorithmic paradigms
                </div>
              </div>

              <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                {COMPARISON_PRESETS.map((preset) => {
                  const isActive = activeComparePreset === preset.label;
                  return (
                    <button
                      key={preset.label}
                      onClick={() => handleApplyPreset(preset)}
                      className={`btn btn-sm ${isActive ? "btn-primary" : "btn-ghost"}`}
                      style={{ fontSize: "0.76rem", padding: "6px 12px" }}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Custom Algorithm Selectors */}
            <div style={{
              display: "grid",
              gridTemplateColumns: "1fr auto 1fr",
              alignItems: "center",
              gap: 16,
              background: "var(--color-surface-2)",
              padding: "16px 20px",
              borderRadius: "var(--radius-md)",
              border: "1px solid var(--color-border-soft)",
            }}>
              <div>
                <label htmlFor="select-algo-a" className="label">Algorithm A (Primary)</label>
                <select
                  id="select-algo-a"
                  value={compareA}
                  onChange={(e) => {
                    setCompareA(e.target.value as AlgoId);
                    setActiveComparePreset("Custom Selection");
                  }}
                  className="input"
                  style={{ fontWeight: 600, color: "var(--color-brand-300)", cursor: "pointer" }}
                >
                  {(Object.keys(ALGORITHM_DATA) as AlgoId[]).map((id) => (
                    <option key={id} value={id}>
                      {ALGORITHM_DATA[id].name} ({ALGORITHM_DATA[id].taskType})
                    </option>
                  ))}
                </select>
              </div>

              <div style={{
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: 4,
                padding: "4px 8px",
              }}>
                <div style={{
                  fontSize: "1.2rem",
                  fontWeight: 800,
                  color: "var(--color-text-muted)",
                  lineHeight: 1,
                }}>
                  VS
                </div>
                <button
                  type="button"
                  onClick={() => {
                    const prevA = compareA;
                    setCompareA(compareB);
                    setCompareB(prevA);
                    setActiveComparePreset("Custom Selection");
                  }}
                  className="btn btn-ghost btn-sm"
                  title="Swap Algorithm A and Algorithm B"
                  style={{
                    fontSize: "0.72rem",
                    padding: "3px 8px",
                    color: "var(--color-brand-300)",
                    border: "1px solid var(--color-border-soft)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  ⇄ Swap
                </button>
              </div>

              <div>
                <label htmlFor="select-algo-b" className="label">Algorithm B (Contender)</label>
                <select
                  id="select-algo-b"
                  value={compareB}
                  onChange={(e) => {
                    setCompareB(e.target.value as AlgoId);
                    setActiveComparePreset("Custom Selection");
                  }}
                  className="input"
                  style={{ fontWeight: 600, color: "#a78bfa", cursor: "pointer" }}
                >
                  {(Object.keys(ALGORITHM_DATA) as AlgoId[]).map((id) => (
                    <option key={id} value={id}>
                      {ALGORITHM_DATA[id].name} ({ALGORITHM_DATA[id].taskType})
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {/* Identical algorithm selection reminder */}
            {compareA === compareB && (
              <div style={{
                marginTop: 14,
                padding: "10px 16px",
                background: "rgba(245, 158, 11, 0.12)",
                border: "1px solid rgba(245, 158, 11, 0.35)",
                borderRadius: "var(--radius-md)",
                fontSize: "0.82rem",
                color: "var(--color-warning)",
                display: "flex",
                alignItems: "center",
                gap: 10,
              }}>
                <span style={{ fontSize: "1.1rem" }}>⚠️</span>
                <span>
                  You are currently comparing <strong>{algoA.name}</strong> with itself. Select a different contender in <strong>Algorithm B</strong> or click any preset pill above to view contrastive trade-offs.
                </span>
              </div>
            )}
          </div>

          {/* Quick Head-to-Head Banner */}
          <div style={{
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: 20,
            marginBottom: 24,
          }}>
            <div className="glass" style={{
              padding: "20px 24px",
              borderTop: "3px solid var(--color-brand-500)",
            }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                <span className={`badge ${algoA.badgeClass}`}>{algoA.badge}</span>
                <Link href={algoA.playgroundUrl} style={{ fontSize: "0.75rem", color: "var(--color-brand-300)" }}>
                  Open A in Playground →
                </Link>
              </div>
              <h3 style={{ fontSize: "1.35rem", fontWeight: 800, margin: "0 0 8px" }}>
                {algoA.name}
              </h3>
              <p style={{ fontSize: "0.82rem", color: "var(--color-text-secondary)", margin: 0, lineHeight: 1.5 }}>
                {algoA.coreIntuition}
              </p>
            </div>

            <div className="glass" style={{
              padding: "20px 24px",
              borderTop: "3px solid #a78bfa",
            }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                <span className={`badge ${algoB.badgeClass}`}>{algoB.badge}</span>
                <Link href={algoB.playgroundUrl} style={{ fontSize: "0.75rem", color: "#a78bfa" }}>
                  Open B in Playground →
                </Link>
              </div>
              <h3 style={{ fontSize: "1.35rem", fontWeight: 800, margin: "0 0 8px" }}>
                {algoB.name}
              </h3>
              <p style={{ fontSize: "0.82rem", color: "var(--color-text-secondary)", margin: 0, lineHeight: 1.5 }}>
                {algoB.coreIntuition}
              </p>
            </div>
          </div>

          {/* Detailed Side-by-Side Comparison Matrix Table */}
          <div className="glass" style={{ overflow: "hidden", marginBottom: 28 }}>
            <div style={{
              padding: "16px 24px",
              background: "var(--color-surface-2)",
              borderBottom: "1px solid var(--color-border)",
              fontWeight: 700,
              fontSize: "0.95rem",
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
            }}>
              <span>Side-by-Side Architectural Matrix</span>
              <span style={{ fontSize: "0.75rem", color: "var(--color-text-muted)" }}>
                {algoA.name} vs {algoB.name}
              </span>
            </div>

            <table style={{
              width: "100%",
              borderCollapse: "collapse",
              fontSize: "0.84rem",
              textAlign: "left",
            }}>
              <thead>
                <tr style={{ background: "rgba(8, 9, 13, 0.5)", borderBottom: "1px solid var(--color-border)" }}>
                  <th style={{ padding: "12px 20px", color: "var(--color-text-muted)", width: "26%", fontSize: "0.75rem", textTransform: "uppercase" }}>
                    Dimension / Property
                  </th>
                  <th style={{ padding: "12px 20px", color: "var(--color-brand-300)", width: "37%", fontSize: "0.82rem", fontWeight: 700 }}>
                    {algoA.name}
                  </th>
                  <th style={{ padding: "12px 20px", color: "#a78bfa", width: "37%", fontSize: "0.82rem", fontWeight: 700 }}>
                    {algoB.name}
                  </th>
                </tr>
              </thead>
              <tbody>
                {/* 1. Task Type */}
                <tr style={{ borderBottom: "1px solid var(--color-border-soft)" }}>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)", fontWeight: 600 }}>Task Type</td>
                  <td style={{ padding: "12px 20px" }}>
                    <span className={`badge ${algoA.badgeClass}`}>{algoA.taskType}</span>
                  </td>
                  <td style={{ padding: "12px 20px" }}>
                    <span className={`badge ${algoB.badgeClass}`}>{algoB.taskType}</span>
                  </td>
                </tr>

                {/* 2. Target Variable Requirement */}
                <tr style={{ borderBottom: "1px solid var(--color-border-soft)", background: "rgba(20,24,34,0.3)" }}>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)", fontWeight: 600 }}>Target Variable Nature</td>
                  <td style={{ padding: "12px 20px", fontWeight: 600, color: "var(--color-text-primary)" }}>
                    {algoA.targetType}
                  </td>
                  <td style={{ padding: "12px 20px", fontWeight: 600, color: "var(--color-text-primary)" }}>
                    {algoB.targetType}
                  </td>
                </tr>

                {/* 3. Model Paradigm */}
                <tr style={{ borderBottom: "1px solid var(--color-border-soft)" }}>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)", fontWeight: 600 }}>Learning Paradigm</td>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)" }}>{algoA.paradigm}</td>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)" }}>{algoB.paradigm}</td>
                </tr>

                {/* 4. Decision Boundary Nature */}
                <tr style={{ borderBottom: "1px solid var(--color-border-soft)", background: "rgba(20,24,34,0.3)" }}>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)", fontWeight: 600 }}>Decision Boundary</td>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)" }}>{algoA.linearity}</td>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)" }}>{algoB.linearity}</td>
                </tr>

                {/* 5. Feature Scaling Requirement */}
                <tr style={{ borderBottom: "1px solid var(--color-border-soft)" }}>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)", fontWeight: 600 }}>Feature Scaling</td>
                  <td style={{ padding: "12px 20px" }}>
                    <span style={{
                      color: algoA.scalingSensitive.includes("Invariant") ? "#4ade80" : "#fbbf24",
                      fontWeight: 600,
                    }}>
                      {algoA.scalingSensitive}
                    </span>
                  </td>
                  <td style={{ padding: "12px 20px" }}>
                    <span style={{
                      color: algoB.scalingSensitive.includes("Invariant") ? "#4ade80" : "#fbbf24",
                      fontWeight: 600,
                    }}>
                      {algoB.scalingSensitive}
                    </span>
                  </td>
                </tr>

                {/* 6. Outlier Sensitivity */}
                <tr style={{ borderBottom: "1px solid var(--color-border-soft)", background: "rgba(20,24,34,0.3)" }}>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)", fontWeight: 600 }}>Outlier Robustness</td>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)" }}>{algoA.outlierSensitive}</td>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)" }}>{algoB.outlierSensitive}</td>
                </tr>

                {/* 7. Interpretability */}
                <tr style={{ borderBottom: "1px solid var(--color-border-soft)" }}>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)", fontWeight: 600 }}>Interpretability</td>
                  <td style={{ padding: "12px 20px", color: "#34d399", fontWeight: 600 }}>{algoA.interpretability}</td>
                  <td style={{ padding: "12px 20px", color: "#34d399", fontWeight: 600 }}>{algoB.interpretability}</td>
                </tr>

                {/* 8. Training Complexity */}
                <tr style={{ borderBottom: "1px solid var(--color-border-soft)", background: "rgba(20,24,34,0.3)" }}>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)", fontWeight: 600 }}>Training Complexity</td>
                  <td style={{ padding: "12px 20px", fontFamily: "var(--font-mono)", fontSize: "0.78rem" }}>{algoA.trainingComplexity}</td>
                  <td style={{ padding: "12px 20px", fontFamily: "var(--font-mono)", fontSize: "0.78rem" }}>{algoB.trainingComplexity}</td>
                </tr>

                {/* 9. Prediction Complexity */}
                <tr style={{ borderBottom: "1px solid var(--color-border-soft)" }}>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)", fontWeight: 600 }}>Prediction Latency</td>
                  <td style={{ padding: "12px 20px", fontFamily: "var(--font-mono)", fontSize: "0.78rem" }}>{algoA.predictionComplexity}</td>
                  <td style={{ padding: "12px 20px", fontFamily: "var(--font-mono)", fontSize: "0.78rem" }}>{algoB.predictionComplexity}</td>
                </tr>

                {/* 10. Memory Footprint */}
                <tr style={{ borderBottom: "1px solid var(--color-border-soft)", background: "rgba(20,24,34,0.3)" }}>
                  <td style={{ padding: "12px 20px", color: "var(--color-text-secondary)", fontWeight: 600 }}>Memory Storage</td>
                  <td style={{ padding: "12px 20px", fontFamily: "var(--font-mono)", fontSize: "0.78rem" }}>{algoA.memoryComplexity}</td>
                  <td style={{ padding: "12px 20px", fontFamily: "var(--font-mono)", fontSize: "0.78rem" }}>{algoB.memoryComplexity}</td>
                </tr>
              </tbody>
            </table>
          </div>

          {/* Head-to-Head Guidance Verdict */}
          <div className="glass" style={{
            padding: "24px 28px",
            background: "linear-gradient(135deg, rgba(20, 24, 34, 0.9), rgba(30, 36, 56, 0.7))",
            border: "1px solid var(--color-brand-500)",
          }}>
            <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 12 }}>
              <span style={{ fontSize: "1.3rem" }}>💡</span>
              <h4 style={{ fontSize: "1.1rem", fontWeight: 700, margin: 0, color: "var(--color-brand-300)" }}>
                Head-to-Head Verdict: When to choose {algoA.name} vs {algoB.name}
              </h4>
            </div>

            <div style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gap: 20,
              fontSize: "0.85rem",
              lineHeight: 1.6,
              color: "var(--color-text-secondary)",
            }}>
              <div>
                <strong style={{ color: "var(--color-text-primary)", display: "block", marginBottom: 6 }}>
                  Choose {algoA.name} if:
                </strong>
                <ul style={{ paddingLeft: 18, margin: 0 }}>
                  {algoA.whenToUse.slice(0, 3).map((u, i) => (
                    <li key={i} style={{ marginBottom: 4 }}>{u}</li>
                  ))}
                </ul>
              </div>

              <div>
                <strong style={{ color: "var(--color-text-primary)", display: "block", marginBottom: 6 }}>
                  Choose {algoB.name} if:
                </strong>
                <ul style={{ paddingLeft: 18, margin: 0 }}>
                  {algoB.whenToUse.slice(0, 3).map((u, i) => (
                    <li key={i} style={{ marginBottom: 4 }}>{u}</li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ────────────────────────────────────────────────────────────────────
          TAB 3: ALGORITHM SELECTION GUIDE & DECISION FLOWCHART
      ──────────────────────────────────────────────────────────────────── */}
      {activeTab === "flowchart" && (
        <div className="animate-fadeUp">
          <div className="glass" style={{ padding: "28px 32px", marginBottom: 28 }}>
            <div className="section-heading" style={{ padding: 0, marginBottom: 10 }}>
              Practical ML Selection Framework
            </div>
            <h2 style={{ fontSize: "1.6rem", fontWeight: 800, margin: "0 0 12px" }}>
              How to Select the Right Algorithm for Your Problem
            </h2>
            <p style={{
              fontSize: "0.92rem",
              color: "var(--color-text-secondary)",
              maxWidth: 820,
              lineHeight: 1.6,
              margin: 0,
            }}>
              Selecting an algorithm boils down to three core questions:
              <strong style={{ color: "var(--color-text-primary)" }}> (1) What is the target variable type?</strong>
              <strong style={{ color: "var(--color-text-primary)" }}> (2) Is the true relationship linear or non-linear?</strong>
              <strong style={{ color: "var(--color-text-primary)" }}> (3) Do you need human-readable explanations or instant training?</strong>
            </p>
          </div>

          {/* Decision Pathway Cards */}
          <div style={{
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: 20,
            marginBottom: 32,
          }}>
            {/* Pathway 1: Regression */}
            <div className="glass" style={{
              padding: "24px 26px",
              borderLeft: "4px solid var(--color-brand-500)",
            }}>
              <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 12 }}>
                <span className="badge badge-blue">Path 1: Regression</span>
                <span style={{ fontSize: "0.8rem", color: "var(--color-text-muted)" }}>Target is Continuous (Price, Temp, Sales)</span>
              </div>
              <h3 style={{ fontSize: "1.25rem", fontWeight: 700, margin: "0 0 10px" }}>
                Target is a Continuous Number
              </h3>
              <p style={{ fontSize: "0.84rem", color: "var(--color-text-secondary)", lineHeight: 1.55, marginBottom: 16 }}>
                If your label is an unbounded or real-valued continuous number, classification algorithms cannot be directly applied.
              </p>
              <div style={{
                background: "var(--color-surface-2)",
                padding: "14px 16px",
                borderRadius: "var(--radius-sm)",
                border: "1px solid var(--color-border-soft)",
              }}>
                <div style={{ fontWeight: 700, color: "var(--color-brand-300)", fontSize: "0.95rem", marginBottom: 4 }}>
                  → Recommended: Linear Regression
                </div>
                <div style={{ fontSize: "0.78rem", color: "var(--color-text-secondary)" }}>
                  Use Gradient Descent when n_features is large; use Normal Equation when n_features &lt; 2000.
                </div>
              </div>
            </div>

            {/* Pathway 2: Classification */}
            <div className="glass" style={{
              padding: "24px 26px",
              borderLeft: "4px solid #4ade80",
            }}>
              <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 12 }}>
                <span className="badge badge-green">Path 2: Classification</span>
                <span style={{ fontSize: "0.8rem", color: "var(--color-text-muted)" }}>Target is Discrete (Categories / Labels)</span>
              </div>
              <h3 style={{ fontSize: "1.25rem", fontWeight: 700, margin: "0 0 10px" }}>
                Target is Discrete Class Categories
              </h3>
              <p style={{ fontSize: "0.84rem", color: "var(--color-text-secondary)", lineHeight: 1.55, marginBottom: 16 }}>
                When predicting whether an instance belongs to Class 0, Class 1, or Class K, choose based on feature structure:
              </p>

              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <div style={{
                  background: "var(--color-surface-2)",
                  padding: "10px 14px",
                  borderRadius: "var(--radius-sm)",
                  border: "1px solid var(--color-border-soft)",
                }}>
                  <strong style={{ color: "#4ade80", fontSize: "0.84rem" }}>• Binary + Need Probabilities?</strong>
                  <span style={{ fontSize: "0.78rem", color: "var(--color-text-secondary)", marginLeft: 6 }}>
                    → <strong>Logistic Regression</strong> (smooth calibrated sigmoid probability).
                  </span>
                </div>

                <div style={{
                  background: "var(--color-surface-2)",
                  padding: "10px 14px",
                  borderRadius: "var(--radius-sm)",
                  border: "1px solid var(--color-border-soft)",
                }}>
                  <strong style={{ color: "#34d399", fontSize: "0.84rem" }}>• Need Transparent Rules &amp; No Scaling?</strong>
                  <span style={{ fontSize: "0.78rem", color: "var(--color-text-secondary)", marginLeft: 6 }}>
                    → <strong>Decision Tree</strong> (human-readable splits, completely scaling-invariant).
                  </span>
                </div>

                <div style={{
                  background: "var(--color-surface-2)",
                  padding: "10px 14px",
                  borderRadius: "var(--radius-sm)",
                  border: "1px solid var(--color-border-soft)",
                }}>
                  <strong style={{ color: "#fbbf24", fontSize: "0.84rem" }}>• Non-linear clusters &amp; small dataset?</strong>
                  <span style={{ fontSize: "0.78rem", color: "var(--color-text-secondary)", marginLeft: 6 }}>
                    → <strong>KNN</strong> (zero training time, flexible Voronoi boundaries).
                  </span>
                </div>

                <div style={{
                  background: "var(--color-surface-2)",
                  padding: "10px 14px",
                  borderRadius: "var(--radius-sm)",
                  border: "1px solid var(--color-border-soft)",
                }}>
                  <strong style={{ color: "var(--color-brand-300)", fontSize: "0.84rem" }}>• Fast single-pass on bell-curve features?</strong>
                  <span style={{ fontSize: "0.78rem", color: "var(--color-text-secondary)", marginLeft: 6 }}>
                    → <strong>Gaussian Naive Bayes</strong> (probabilistic generative model, lightning fast).
                  </span>
                </div>
              </div>
            </div>
          </div>

          {/* Target Type vs Algorithm Matrix */}
          <div className="glass" style={{ padding: "24px 28px" }}>
            <div className="section-heading" style={{ padding: 0, marginBottom: 12 }}>
              Summary Cheat Sheet: Target vs Algorithm Compatibility
            </div>

            <div style={{ overflowX: "auto" }}>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.84rem" }}>
                <thead>
                  <tr style={{ background: "rgba(8, 9, 13, 0.6)", borderBottom: "1px solid var(--color-border)" }}>
                    <th style={{ padding: "10px 16px", color: "var(--color-text-muted)", textAlign: "left" }}>Algorithm</th>
                    <th style={{ padding: "10px 16px", color: "var(--color-text-muted)", textAlign: "left" }}>Primary Task</th>
                    <th style={{ padding: "10px 16px", color: "var(--color-text-muted)", textAlign: "left" }}>Target Nature</th>
                    <th style={{ padding: "10px 16px", color: "var(--color-text-muted)", textAlign: "left" }}>Feature Scaling</th>
                    <th style={{ padding: "10px 16px", color: "var(--color-text-muted)", textAlign: "left" }}>Decision Surface</th>
                    <th style={{ padding: "10px 16px", color: "var(--color-text-muted)", textAlign: "left" }}>Playground Link</th>
                  </tr>
                </thead>
                <tbody>
                  {(Object.keys(ALGORITHM_DATA) as AlgoId[]).map((id) => {
                    const a = ALGORITHM_DATA[id];
                    return (
                      <tr key={id} style={{ borderBottom: "1px solid var(--color-border-soft)" }}>
                        <td style={{ padding: "12px 16px", fontWeight: 700, color: "var(--color-text-primary)" }}>
                          {a.name}
                        </td>
                        <td style={{ padding: "12px 16px" }}>
                          <span className={`badge ${a.badgeClass}`}>{a.taskType}</span>
                        </td>
                        <td style={{ padding: "12px 16px", color: "var(--color-text-secondary)" }}>
                          {a.targetType}
                        </td>
                        <td style={{ padding: "12px 16px" }}>
                          <span style={{ color: a.scalingSensitive.includes("Invariant") ? "#4ade80" : "#fbbf24" }}>
                            {a.scalingSensitive.includes("Invariant") ? "Not Required" : "Required"}
                          </span>
                        </td>
                        <td style={{ padding: "12px 16px", color: "var(--color-text-secondary)", fontSize: "0.8rem" }}>
                          {a.linearity.split(" ")[0]}
                        </td>
                        <td style={{ padding: "12px 16px" }}>
                          <Link href={a.playgroundUrl} className="btn btn-ghost" style={{ fontSize: "0.75rem", padding: "4px 10px" }}>
                            Open ⚗
                          </Link>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
