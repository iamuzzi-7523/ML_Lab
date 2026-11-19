"""
Gaussian Naive Bayes classifier.

Key design decisions:
  - Variance smoothing: epsilon = var_smoothing × max_j Var(X_j) on training data
    (sklearn-compatible formula)
  - All-constant feature edge case: max_feature_var replaced with 1.0
  - All computation in log-space; predict_proba normalised via log-sum-exp
  - predict_proba rows guaranteed to sum to 1.0
  - explain() shows the full Bayes breakdown per class
"""
from __future__ import annotations

import numpy as np
from app.ml.base import BaseModel
from app.ml.metrics import compute_classification_metrics


class GaussianNaiveBayes(BaseModel):
    """Gaussian Naive Bayes classifier with sklearn-compatible variance smoothing."""

    implementation_version = "1.0.0"

    def __init__(self, var_smoothing: float = 1e-9):
        if var_smoothing < 0:
            raise ValueError("var_smoothing must be >= 0")
        self.var_smoothing = var_smoothing

        self.classes_:    list        = []
        self.class_stats_: dict       = {}   # {class: {mean, var, log_prior}}
        self._fitted:     bool        = False

    # ── BaseModel protocol ───────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Compute per-class Gaussian parameters.
        Variance smoothing: epsilon = var_smoothing × max_j Var(X_j)
        All-constant feature fallback: use epsilon = var_smoothing × 1.0
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n_samples = len(X)

        self.classes_ = sorted(set(y.tolist()))

        # Compute smoothing epsilon relative to data scale (sklearn convention)
        feature_variances = np.var(X, axis=0)
        max_feature_var   = float(feature_variances.max())
        if max_feature_var == 0.0:
            # All features are constant — fall back to absolute smoothing
            max_feature_var = 1.0
        epsilon = self.var_smoothing * max_feature_var

        self.class_stats_ = {}
        for c in self.classes_:
            X_c = X[y == c]
            smoothed_var = X_c.var(axis=0) + epsilon
            smoothed_var = np.maximum(smoothed_var, 1e-15)
            self.class_stats_[c] = {
                "mean":      X_c.mean(axis=0),
                "var":       smoothed_var,   # smoothed — never zero
                "log_prior": np.log(len(X_c) / n_samples),
            }

        self._fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return np.array([self.classes_[i] for i in indices])

    def get_visualization_state(self) -> dict:
        """Return class parameters for the frontend distribution viewer."""
        self._check_fitted()
        result = {
            "class_labels": [str(c) for c in self.classes_],
            "class_stats": {
                str(c): {
                    "mean":      self.class_stats_[c]["mean"].tolist(),
                    "var":       self.class_stats_[c]["var"].tolist(),
                    "log_prior": float(self.class_stats_[c]["log_prior"]),
                }
                for c in self.classes_
            },
        }
        return result

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Compute posterior probabilities via log-sum-exp.
        Returns shape (n, n_classes); rows sum to 1.0.
        Columns ordered by sorted(classes_).
        """
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        log_posteriors = np.array([
            self._log_posterior(X, c) for c in self.classes_
        ]).T   # shape (n, n_classes)

        # Normalise via log-sum-exp for numerical stability
        log_sum = np.log(np.exp(log_posteriors - log_posteriors.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True))
        log_norm = log_posteriors - log_posteriors.max(axis=1, keepdims=True) - log_sum
        proba = np.exp(log_norm)
        # Guarantee rows sum to 1.0 (floating-point safety)
        proba /= proba.sum(axis=1, keepdims=True)
        return proba

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        self._check_fitted()
        preds = self.predict(X)
        return compute_classification_metrics(y, preds, self.classes_).to_dict()

    def explain(self, x: np.ndarray) -> dict:
        """
        Show full Bayes breakdown for a single point x.
        For each class: prior, log-likelihood, unnormalised posterior, posterior.
        x: 1D array (already preprocessed).
        """
        self._check_fitted()
        x = np.asarray(x, dtype=float)

        class_details = []
        log_unnorm = []
        for c in self.classes_:
            stats = self.class_stats_[c]
            log_lik = self._log_likelihood_single(x, stats["mean"], stats["var"])
            log_post_unnorm = log_lik + stats["log_prior"]
            log_unnorm.append(log_post_unnorm)
            class_details.append({
                "class":          str(c),
                "log_prior":      float(stats["log_prior"]),
                "prior":          float(np.exp(stats["log_prior"])),
                "log_likelihood": float(log_lik),
                "log_posterior_unnorm": float(log_post_unnorm),
                "feature_likelihoods": [
                    {
                        "feature_idx": fi,
                        "x_value":     float(x[fi]),
                        "mean":        float(stats["mean"][fi]),
                        "var":         float(stats["var"][fi]),
                        "log_lik":     float(self._log_gaussian(x[fi], stats["mean"][fi], stats["var"][fi])),
                    }
                    for fi in range(len(x))
                ],
            })

        # Normalise posteriors
        log_unnorm_arr = np.array(log_unnorm)
        log_max = log_unnorm_arr.max()
        posteriors = np.exp(log_unnorm_arr - log_max)
        posteriors /= posteriors.sum()

        for i, cd in enumerate(class_details):
            cd["posterior"] = float(posteriors[i])

        predicted_idx = int(np.argmax(posteriors))
        return {
            "formula": "P(C|x) propto P(x|C) * P(C)",
            "classes":         class_details,
            "predicted_class": str(self.classes_[predicted_idx]),
            "class_labels":    [str(c) for c in self.classes_],
        }

    # ── Internal helpers ─────────────────────────────────────────────────

    def _log_gaussian(self, x: float, mean: float, var: float) -> float:
        """Log-PDF of N(mean, var) at x."""
        return float(-0.5 * np.log(2 * np.pi * var) - ((x - mean) ** 2) / (2 * var))

    def _log_likelihood_single(self, x: np.ndarray, mean: np.ndarray, var: np.ndarray) -> float:
        """Sum of log-Gaussian PDFs over all features (naive independence)."""
        return float(np.sum(-0.5 * np.log(2 * np.pi * var) - ((x - mean) ** 2) / (2 * var)))

    def _log_posterior(self, X: np.ndarray, c) -> np.ndarray:
        """Log-posterior (unnormalised) for class c across all samples."""
        stats = self.class_stats_[c]
        mean, var = stats["mean"], stats["var"]
        # Vectorised log-likelihood: shape (n,)
        log_lik = np.sum(
            -0.5 * np.log(2 * np.pi * var) - ((X - mean) ** 2) / (2 * var),
            axis=1,
        )
        return log_lik + stats["log_prior"]

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError(
                "GaussianNaiveBayes must be fitted before calling predict/explain."
            )
