"""
Logistic Regression — Gradient Descent (binary classification).

Key design decisions:
  - Arbitrary label support: fit() maps any two-class labels to 0/1 internally
    and maps predictions back to original label type.
  - Numerically stable sigmoid: clip(z, -500, 500)
  - Numerically stable cross-entropy: clip(sigma, 1e-15, 1-1e-15)
  - Step state always internally consistent (theta_before/after, loss_before/after)
  - Non-convergence detection: {"converging": false} if loss increases 10+ steps
  - Divergence detection: NaN/inf → StopIteration → error SSE event
"""
from __future__ import annotations

from typing import Iterator
import numpy as np

from app.ml.base import BaseModel, StepwiseTrainer
from app.ml.metrics import compute_classification_metrics


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid: clip z before exp."""
    z_clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def _bce_loss(sigma: np.ndarray, y: np.ndarray) -> float:
    """Numerically stable binary cross-entropy."""
    s = np.clip(sigma, 1e-15, 1.0 - 1e-15)
    return float(-np.mean(y * np.log(s) + (1.0 - y) * np.log(1.0 - s)))


class LogisticRegressionGD(BaseModel, StepwiseTrainer):
    """Binary Logistic Regression via Gradient Descent."""

    implementation_version = "1.0.0"

    def __init__(
        self,
        learning_rate: float = 0.1,
        iterations:    int   = 500,
        init_strategy: str   = "zeros",
        seed:          int   = 42,
    ):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if iterations < 1:
            raise ValueError("iterations must be >= 1")
        if init_strategy not in ("zeros", "random"):
            raise ValueError("init_strategy must be 'zeros' or 'random'")

        self.learning_rate = learning_rate
        self.iterations    = iterations
        self.init_strategy = init_strategy
        self.seed          = seed

        self.theta: np.ndarray | None = None
        self.classes_: list = []   # [cls_neg, cls_pos] — sorted
        self.history: list = []
        self._fitted = False

    # ── BaseModel protocol ───────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Convenience wrapper: consume all fit_steps."""
        for _ in self.fit_steps(X, y):
            pass

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict original-type class labels (not 0/1)."""
        self._check_fitted()
        proba = self.predict_proba(X)
        indices = (proba[:, 1] >= 0.5).astype(int)
        return np.array([self.classes_[i] for i in indices])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        Returns shape (n, 2): columns [P(classes_[0]), P(classes_[1])].
        """
        self._check_fitted()
        X_b = np.c_[np.ones(len(X)), X]
        sigma = _sigmoid(X_b @ self.theta)
        return np.column_stack([1.0 - sigma, sigma])

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        self._check_fitted()
        preds = self.predict(X)
        return compute_classification_metrics(y, preds, self.classes_).to_dict()

    def explain(self, x: np.ndarray) -> dict:
        """
        Explanation for a single point.
        Shows z = theta^T x_b, sigma(z), predicted class by original label.
        """
        self._check_fitted()
        x = np.asarray(x, dtype=float)
        x_b = np.concatenate([[1.0], x])
        z = float(x_b @ self.theta)
        sigma = float(_sigmoid(np.array([z]))[0])
        predicted_idx = 1 if sigma >= 0.5 else 0
        terms = [
            {"label": "bias", "coef": float(self.theta[0]),
             "feature_value": 1.0, "value": float(self.theta[0])}
        ] + [
            {"label": f"x{i+1}", "coef": float(self.theta[i + 1]),
             "feature_value": float(x[i]), "value": float(self.theta[i + 1] * x[i])}
            for i in range(len(x))
        ]
        return {
            "formula": "sigma(z) = 1 / (1 + e^{-z}),  z = theta^T x",
            "z":               z,
            "sigma":           sigma,
            "threshold":       0.5,
            "predicted_class": str(self.classes_[predicted_idx]),
            "class_labels":    [str(c) for c in self.classes_],
            "terms":           terms,
            "prediction":      sigma,
        }

    # ── StepwiseTrainer protocol ──────────────────────────────────────────

    def fit_steps(self, X: np.ndarray, y: np.ndarray) -> Iterator[dict]:
        """
        Gradient descent step-by-step generator.

        Validates that y has exactly 2 distinct classes.
        Maps arbitrary labels → 0.0/1.0 internally.
        Yields one dict per iteration with internally consistent state.
        Emits {"converging": false} if loss increases 10+ consecutive steps.
        Terminates early (raises StopIteration) if loss is NaN/inf.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        # ── Label encoding ────────────────────────────────────────────────
        unique = sorted(set(y.tolist()))
        if len(unique) != 2:
            raise ValueError(
                f"LogisticRegressionGD requires exactly 2 classes, got {len(unique)}: {unique}"
            )
        self.classes_ = unique          # [cls_neg, cls_pos]
        cls_neg, cls_pos = unique
        y_enc = (y == cls_pos).astype(float)   # internal 0.0 / 1.0

        # ── Augmented feature matrix ──────────────────────────────────────
        m, n = X.shape
        X_b  = np.c_[np.ones(m), X]

        # ── Initialization (Fix 8: zeros by default) ──────────────────────
        rng = np.random.default_rng(self.seed)
        if self.init_strategy == "zeros":
            self.theta = np.zeros(n + 1)
        else:
            self.theta = rng.normal(0, 0.01, n + 1)

        self.history = []
        consecutive_increases = 0

        for step in range(self.iterations):
            theta_before = self.theta.copy()
            sigma_before = _sigmoid(X_b @ theta_before)
            loss_before  = _bce_loss(sigma_before, y_enc)

            # Divergence guard
            if not np.isfinite(loss_before):
                return   # caller's SSE handler will emit error event

            gradient = (1.0 / m) * (X_b.T @ (sigma_before - y_enc))
            self.theta = theta_before - self.learning_rate * gradient

            sigma_after = _sigmoid(X_b @ self.theta)
            loss_after  = _bce_loss(sigma_after, y_enc)

            # Non-convergence detection
            if loss_after > loss_before:
                consecutive_increases += 1
            else:
                consecutive_increases = 0

            converging = consecutive_increases < 10

            state = {
                "step":           step,
                "theta_before":   theta_before.tolist(),
                "theta_after":    self.theta.tolist(),
                "gradient":       gradient.tolist(),
                "loss_before":    loss_before,
                "loss_after":     loss_after,
                "sigmoid_params": {
                    "z_mean":     float((X_b @ self.theta).mean()),
                    "sigma_mean": float(sigma_after.mean()),
                },
                "converging":     converging,
            }
            self.history.append(state)
            yield state

        self._fitted = True

    # ── Internal helpers ─────────────────────────────────────────────────

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError(
                "LogisticRegressionGD must be fitted before calling predict/explain."
            )
