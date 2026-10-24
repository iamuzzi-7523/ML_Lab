"""
Backend unit tests — LinearRegression (GD + NE).
Covers Fix 7 (consistent step state), Fix 8 (zero-init), Fix 11 (improved assertions).
"""
import numpy as np
import pytest
from app.ml.linear_regression import LinearRegressionGD, LinearRegressionNE
from app.ml.base import BaseModel, StepwiseTrainer

# ── Shared fixtures ─────────────────────────────────────────────────────────
PERFECT_X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
PERFECT_Y = np.array([2.0,   4.0,   6.0,   8.0,   10.0])   # y = 2x


# ── Fix A: class hierarchy ───────────────────────────────────────────────────
def test_gd_is_stepwise_trainer():
    assert isinstance(LinearRegressionGD(), StepwiseTrainer)
    assert isinstance(LinearRegressionGD(), BaseModel)

def test_ne_is_not_stepwise_trainer():
    assert not isinstance(LinearRegressionNE(), StepwiseTrainer)
    assert isinstance(LinearRegressionNE(), BaseModel)


# ── Fix 8: default is zero initialization ────────────────────────────────────
def test_zero_initialization_is_default():
    model = LinearRegressionGD()
    assert model.init_strategy == "zeros"
    first = next(model.fit_steps(PERFECT_X, PERFECT_Y))
    assert first["theta_before"] == [0.0, 0.0], "Must start at zero vector"


def test_random_initialization_starts_nonzero():
    model = LinearRegressionGD(init_strategy="random", seed=99)
    first = next(model.fit_steps(PERFECT_X, PERFECT_Y))
    assert any(v != 0.0 for v in first["theta_before"]), "Random init must not be all-zero"


# ── Fix 7: each step state must be internally consistent ────────────────────
def test_step_state_schema():
    model = LinearRegressionGD(learning_rate=0.01, iterations=5)
    steps = list(model.fit_steps(PERFECT_X, PERFECT_Y))
    for s in steps:
        assert "step"         in s
        assert "theta_before" in s
        assert "theta_after"  in s
        assert "gradient"     in s
        assert "loss_before"  in s
        assert "loss_after"   in s


def test_step_state_mathematical_consistency():
    """loss_after must equal the cost computed from theta_after."""
    model = LinearRegressionGD(learning_rate=0.01, iterations=10)
    steps = list(model.fit_steps(PERFECT_X, PERFECT_Y))
    m = len(PERFECT_Y)
    X_b = np.c_[np.ones((len(PERFECT_X), 1)), PERFECT_X]
    for s in steps:
        theta_after = np.array(s["theta_after"])
        expected_loss = float((1 / (2 * m)) * np.sum((X_b @ theta_after - PERFECT_Y) ** 2))
        assert abs(s["loss_after"] - expected_loss) < 1e-9, \
            f"loss_after mismatch at step {s['step']}"


# ── Fix 11: improved convergence assertions ──────────────────────────────────
def test_gd_reduces_loss_on_clean_linear_data():
    """For a stable LR on clean data: final loss << initial loss."""
    model = LinearRegressionGD(learning_rate=0.01, iterations=1000)
    model.fit(PERFECT_X, PERFECT_Y)
    loss_initial = model.history[0]["loss_before"]
    loss_final   = model.history[-1]["loss_after"]
    assert loss_final < loss_initial, "Loss must decrease overall"
    assert loss_final < 1e-3, f"Should nearly converge on clean linear data, got {loss_final}"


def test_large_learning_rate_causes_divergence():
    """Educational: a learning rate that is too large causes loss to grow."""
    model = LinearRegressionGD(learning_rate=5.0, iterations=20)
    model.fit(PERFECT_X, PERFECT_Y)
    loss_initial = model.history[0]["loss_before"]
    loss_final   = model.history[-1]["loss_after"]
    assert loss_final > loss_initial, \
        f"High LR should diverge, but final={loss_final} <= initial={loss_initial}"


# ── Non-negativity ───────────────────────────────────────────────────────────
def test_all_losses_nonnegative():
    rng = np.random.default_rng(7)
    X = rng.random((20, 1))
    y = rng.random(20)
    model = LinearRegressionGD(iterations=50)
    model.fit(X, y)
    for s in model.history:
        assert s["loss_before"] >= 0.0
        assert s["loss_after"]  >= 0.0


# ── Normal Equation vs sklearn ───────────────────────────────────────────────
def test_ne_matches_sklearn():
    from sklearn.linear_model import LinearRegression as SkLearn
    rng = np.random.default_rng(42)
    X = rng.random((60, 2))
    y = 3 * X[:, 0] + 1.5 * X[:, 1] + 0.5
    ne = LinearRegressionNE()
    ne.fit(X, y)
    sk = SkLearn(fit_intercept=True).fit(X, y)
    expected = np.concatenate([[sk.intercept_], sk.coef_])
    np.testing.assert_allclose(ne.theta, expected, atol=1e-6)


def test_ne_perfect_fit():
    ne = LinearRegressionNE()
    ne.fit(PERFECT_X, PERFECT_Y)
    preds = ne.predict(np.array([[6.0]]))
    assert abs(preds[0] - 12.0) < 0.01, f"Expected ~12, got {preds[0]}"


# ── Evaluation ───────────────────────────────────────────────────────────────
def test_evaluate_returns_required_keys():
    model = LinearRegressionGD(iterations=200)
    model.fit(PERFECT_X, PERFECT_Y)
    metrics = model.evaluate(PERFECT_X, PERFECT_Y)
    for key in ("mse", "rmse", "mae", "r2", "n"):
        assert key in metrics, f"Missing metric: {key}"
    assert metrics["mse"] >= 0
    assert metrics["r2"] <= 1.0


# ── Explanation ──────────────────────────────────────────────────────────────
def test_explain_returns_correct_prediction():
    ne = LinearRegressionNE()
    ne.fit(PERFECT_X, PERFECT_Y)
    x_test = np.array([3.0])
    result = ne.explain(x_test)
    assert abs(result["prediction"] - 6.0) < 0.01
    assert "formula" in result
    assert "terms"   in result
    assert len(result["terms"]) == 2   # bias term + 1 feature term
