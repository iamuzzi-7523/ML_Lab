import numpy as np


def compute_cost_surface(
    X: np.ndarray,
    y: np.ndarray,
    theta0_range: tuple[float, float],
    theta1_range: tuple[float, float],
    resolution: int = 60,
) -> dict:
    """
    Compute the 2D cost surface J(θ₀, θ₁) for a single-feature linear model.

    Returns a dict suitable for JSON serialization and D3 contour rendering:
    {
      "theta0": [...],   # grid values for θ₀ axis
      "theta1": [...],   # grid values for θ₁ axis
      "cost":   [[...]], # resolution × resolution cost matrix
      "min_cost": float,
      "max_cost": float,
    }
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2 or X.shape[1] != 1:
        raise ValueError(
            f"compute_cost_surface requires exactly 1 feature column, got {X.shape[1] if X.ndim == 2 else X.ndim}"
        )

    t0_vals = np.linspace(theta0_range[0], theta0_range[1], resolution)
    t1_vals = np.linspace(theta1_range[0], theta1_range[1], resolution)
    m = len(y)
    Z = np.zeros((resolution, resolution))

    for i, t0 in enumerate(t0_vals):
        for j, t1 in enumerate(t1_vals):
            preds = t0 + t1 * X[:, 0]
            Z[i, j] = (1 / (2 * m)) * np.sum((preds - y) ** 2)

    return {
        "theta0":   t0_vals.tolist(),
        "theta1":   t1_vals.tolist(),
        "cost":     Z.tolist(),
        "min_cost": float(Z.min()),
        "max_cost": float(Z.max()),
    }
