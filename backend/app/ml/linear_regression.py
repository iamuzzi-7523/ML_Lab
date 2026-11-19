from typing import Iterator
import numpy as np
from .base import BaseModel, StepwiseTrainer


class LinearRegressionGD(BaseModel, StepwiseTrainer):
    """Gradient Descent — educational implementation. Implements StepwiseTrainer."""

    def __init__(
        self,
        learning_rate: float = 0.01,
        iterations: int = 500,
        seed: int = 42,
        init_strategy: str = "zeros",  # "zeros" (beginner default) | "random"
    ):
        self.lr = learning_rate
        self.iterations = iterations
        self.seed = seed
        self.init_strategy = init_strategy
        self.theta: np.ndarray | None = None
        self.history: list[dict] = []

    def _cost(self, X_b: np.ndarray, y: np.ndarray) -> float:
        m = len(y)
        return float((1 / (2 * m)) * np.sum((X_b @ self.theta - y) ** 2))

    def _gradient(self, X_b: np.ndarray, y: np.ndarray) -> np.ndarray:
        m = len(y)
        return (1 / m) * X_b.T @ (X_b @ self.theta - y)

    def fit_steps(self, X: np.ndarray, y: np.ndarray) -> Iterator[dict]:
        """
        Yield one fully-consistent state per step for SSE streaming.

        Every emitted state is internally consistent:
        loss_before / theta_before / gradient / theta_after / loss_after
        are all computed in the correct order so the visualizer can show
        exactly which cost belongs to which parameter vector.
        """
        m, n = X.shape
        X_b = np.c_[np.ones((m, 1)), X]  # prepend bias column

        # Zero initialization is the beginner default — student sees the line
        # move from y=0 toward the data, making gradient descent intuitive.
        if self.init_strategy == "zeros":
            self.theta = np.zeros(n + 1)
        else:
            rng = np.random.default_rng(self.seed)
            self.theta = rng.standard_normal(n + 1)
        self.history = []

        for step in range(self.iterations):
            theta_before = self.theta.copy()
            loss_before  = self._cost(X_b, y)

            # Divergence guard
            if not np.isfinite(loss_before):
                return

            gradient     = self._gradient(X_b, y)
            if not np.all(np.isfinite(gradient)):
                return

            new_theta    = self.theta - self.lr * gradient  # parameter update
            if not np.all(np.isfinite(new_theta)):
                return

            self.theta   = new_theta
            loss_after   = self._cost(X_b, y)
            if not np.isfinite(loss_after):
                self.theta = theta_before
                return

            theta_after  = self.theta.copy()

            state = {
                "step":         step,
                "theta_before": theta_before.tolist(),
                "gradient":     gradient.tolist(),
                "theta_after":  theta_after.tolist(),
                "loss_before":  loss_before,
                "loss_after":   loss_after,
            }
            self.history.append(state)
            yield state

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        for _ in self.fit_steps(X, y):
            pass

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_b = np.c_[np.ones((len(X), 1)), X]
        return X_b @ self.theta

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        preds = self.predict(X)
        m = len(y)
        mse  = float(np.mean((preds - y) ** 2))
        rmse = float(np.sqrt(mse))
        ss_res = float(np.sum((y - preds) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0
        mae = float(np.mean(np.abs(preds - y)))
        return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2, "n": m}

    def explain(self, x: np.ndarray) -> dict:
        """Step-by-step math explanation for a single (already-scaled) prediction."""
        x_flat = np.atleast_1d(x)
        terms = [{"label": "Bias (θ₀)", "coef": float(self.theta[0]),
                  "feature_value": 1.0, "value": float(self.theta[0])}]
        for i, (xi, ti) in enumerate(zip(x_flat, self.theta[1:]), 1):
            terms.append({
                "label":         f"θ{i} × x{i}",
                "coef":          float(ti),
                "feature_value": float(xi),
                "value":         float(ti * xi),
            })
        prediction = float(sum(t["value"] for t in terms))
        return {
            "formula":    "ŷ = θ₀ + θ₁x₁ + … + θₙxₙ",
            "terms":      terms,
            "prediction": prediction,
        }

    def get_visualization_state(self) -> dict:
        return {
            "theta":   self.theta.tolist() if self.theta is not None else [],
            "history": self.history,
        }


class LinearRegressionNE(BaseModel):
    """Normal Equation: θ = (XᵀX)⁻¹Xᵀy — uses lstsq for numerical stability."""

    def __init__(self):
        self.theta: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X_b = np.c_[np.ones((len(X), 1)), X]
        self.theta, _, _, _ = np.linalg.lstsq(X_b, y, rcond=None)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_b = np.c_[np.ones((len(X), 1)), X]
        return X_b @ self.theta

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        preds = self.predict(X)
        m = len(y)
        mse  = float(np.mean((preds - y) ** 2))
        rmse = float(np.sqrt(mse))
        ss_res = float(np.sum((y - preds) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0
        mae = float(np.mean(np.abs(preds - y)))
        return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2, "n": m}

    def explain(self, x: np.ndarray) -> dict:
        """Shares the same formula structure as GD."""
        x_flat = np.atleast_1d(x)
        terms = [{"label": "Bias (θ₀)", "coef": float(self.theta[0]),
                  "feature_value": 1.0, "value": float(self.theta[0])}]
        for i, (xi, ti) in enumerate(zip(x_flat, self.theta[1:]), 1):
            terms.append({
                "label":         f"θ{i} × x{i}",
                "coef":          float(ti),
                "feature_value": float(xi),
                "value":         float(ti * xi),
            })
        prediction = float(sum(t["value"] for t in terms))
        return {
            "formula":    "ŷ = θ₀ + θ₁x₁ + … + θₙxₙ",
            "terms":      terms,
            "prediction": prediction,
        }

    def get_visualization_state(self) -> dict:
        return {"theta": self.theta.tolist() if self.theta is not None else []}
