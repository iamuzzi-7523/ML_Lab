"""
K-Nearest Neighbours Classifier.

Contract:
  __init__: validate k is a positive integer only
  fit:      validate k <= n_train; store X_train, y_train
  predict:  fitted guard; majority vote with deterministic tie-breaking
  predict_proba: class proportion among k neighbours; columns sorted by class label
  explain:  return k neighbours with distances and vote tally
  get_visualization_state: 100x100 decision boundary grid (on demand)
"""
from __future__ import annotations

import numpy as np
from app.ml.base import BaseModel
from app.ml.metrics import compute_classification_metrics, ClassificationRunMetrics


_SENTINEL = object()


class KNNClassifier(BaseModel):
    """K-Nearest Neighbours classifier."""

    implementation_version = "1.0.0"

    def __init__(self, k: int = 5, metric: str = "euclidean"):
        # Validate at construction: k must be a positive integer
        if not isinstance(k, int) or isinstance(k, bool):
            raise ValueError(f"k must be a positive integer, got {k!r}")
        if k < 1:
            raise ValueError(f"k must be a positive integer, got {k}")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError(f"metric must be 'euclidean' or 'manhattan', got {metric!r}")

        self.k      = k
        self.metric = metric

        self.X_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None
        self.classes_: list             = []
        self._fitted: bool              = False

    # ── BaseModel protocol ───────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Store training data. Validates k <= n_train."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if self.k > len(X):
            raise ValueError(
                f"k={self.k} exceeds training set size n={len(X)}. "
                f"Choose k <= {len(X)}."
            )

        self.X_train = X
        self.y_train = y
        self.classes_ = sorted(set(y.tolist()))   # sorted for consistent column ordering
        self._fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels. Ties broken by smallest class label."""
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(x) for x in X])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities (proportion among k neighbours).
        Columns ordered by sorted(classes_).
        """
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        return np.array([self._proba_one(x) for x in X])

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Return classification metrics dict."""
        self._check_fitted()
        preds = self.predict(X)
        return compute_classification_metrics(y, preds, self.classes_).to_dict()

    def explain(self, x: np.ndarray) -> dict:
        """
        Return k nearest neighbours with distances and vote tally.
        x: 1D array of feature values (already preprocessed).
        """
        self._check_fitted()
        x = np.asarray(x, dtype=float)
        indices, dists = self._knn(x)
        neighbours = [
            {
                "index":    int(indices[i]),
                "distance": float(dists[i]),
                "label":    str(self.y_train[indices[i]]),
            }
            for i in range(len(indices))
        ]
        vote_tally = {str(c): 0 for c in self.classes_}
        for nb in neighbours:
            vote_tally[nb["label"]] += 1
        predicted = self._predict_one(x)
        return {
            "k":          self.k,
            "metric":     self.metric,
            "neighbours": neighbours,
            "vote_tally": vote_tally,
            "predicted_class": str(predicted),
        }

    def get_visualization_state(self) -> dict:
        """
        Compute 100×100 decision boundary grid (on demand, not during fit).
        Only valid when X_train has exactly 2 features.
        """
        self._check_fitted()
        if self.X_train.shape[1] != 2:
            return {"error": "Decision boundary requires exactly 2 features."}

        x0_min, x0_max = self.X_train[:, 0].min(), self.X_train[:, 0].max()
        x1_min, x1_max = self.X_train[:, 1].min(), self.X_train[:, 1].max()
        pad0 = (x0_max - x0_min) * 0.1 or 0.5
        pad1 = (x1_max - x1_min) * 0.1 or 0.5

        xx0, xx1 = np.meshgrid(
            np.linspace(x0_min - pad0, x0_max + pad0, 100),
            np.linspace(x1_min - pad1, x1_max + pad1, 100),
        )
        grid = np.c_[xx0.ravel(), xx1.ravel()]
        preds = self.predict(grid).reshape(100, 100)

        # Encode class labels as integers for JSON transport
        label_to_int = {c: i for i, c in enumerate(self.classes_)}

        return {
            "x0_range": [float(xx0.min()), float(xx0.max())],
            "x1_range": [float(xx1.min()), float(xx1.max())],
            "grid":     [[label_to_int[v] for v in row] for row in preds.tolist()],
            "class_labels": [str(c) for c in self.classes_],
            "training_points": [
                {"x0": float(self.X_train[i, 0]),
                 "x1": float(self.X_train[i, 1]),
                 "label": str(self.y_train[i])}
                for i in range(len(self.X_train))
            ],
        }

    # ── Internal helpers ─────────────────────────────────────────────────

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError(
                "KNNClassifier must be fitted before calling predict/explain/visualize."
            )

    def _distance(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Compute distances from a to each row of b."""
        if self.metric == "euclidean":
            return np.sqrt(((b - a) ** 2).sum(axis=1))
        # manhattan
        return np.abs(b - a).sum(axis=1)

    def _knn(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return indices and distances of k nearest neighbours."""
        dists = self._distance(x, self.X_train)
        # argsort is deterministic; for distance ties, lower-indexed sample wins
        idx = np.argsort(dists, kind="stable")[: self.k]
        return idx, dists[idx]

    def _predict_one(self, x: np.ndarray):
        """Majority vote; ties broken by smallest class label."""
        indices, _ = self._knn(x)
        neighbour_labels = self.y_train[indices]
        # Build tally
        tally = {c: 0 for c in self.classes_}
        for lb in neighbour_labels:
            tally[lb] += 1
        # Max count; among ties, sorted classes_ gives smallest label first
        max_votes = max(tally.values())
        for c in self.classes_:   # already sorted
            if tally[c] == max_votes:
                return c

    def _proba_one(self, x: np.ndarray) -> np.ndarray:
        """Class proportion among k neighbours, ordered by sorted classes_."""
        indices, _ = self._knn(x)
        neighbour_labels = self.y_train[indices]
        proba = np.zeros(len(self.classes_))
        for lb in neighbour_labels:
            proba[self.classes_.index(lb)] += 1
        return proba / self.k
