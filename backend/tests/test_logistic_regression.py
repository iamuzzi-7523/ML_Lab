"""
Tests for LogisticRegressionGD.
Covers: hierarchy, label mapping, step state consistency, numerical stability,
convergence, divergence, sklearn accuracy comparison, edge cases.
"""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression as SklearnLR
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from app.ml.logistic_regression import LogisticRegressionGD
from app.ml.base import BaseModel, StepwiseTrainer


# ── Hierarchy ────────────────────────────────────────────────────────────────

def test_logreg_is_base_model():
    assert isinstance(LogisticRegressionGD(), BaseModel)

def test_logreg_is_stepwise():
    assert isinstance(LogisticRegressionGD(), StepwiseTrainer)


# ── Initialization ────────────────────────────────────────────────────────────

def test_invalid_lr_raises():
    with pytest.raises(ValueError, match="learning_rate"):
        LogisticRegressionGD(learning_rate=-0.1)

def test_invalid_iterations_raises():
    with pytest.raises(ValueError, match="iterations"):
        LogisticRegressionGD(iterations=0)

def test_invalid_init_strategy_raises():
    with pytest.raises(ValueError, match="init_strategy"):
        LogisticRegressionGD(init_strategy="xavier")


# ── Predict before fit guard ──────────────────────────────────────────────────

def test_predict_before_fit_raises():
    model = LogisticRegressionGD()
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(np.array([[1.0, 2.0]]))

def test_predict_proba_before_fit_raises():
    model = LogisticRegressionGD()
    with pytest.raises(RuntimeError):
        model.predict_proba(np.array([[1.0, 2.0]]))


# ── Label mapping ─────────────────────────────────────────────────────────────

def _linearly_separable():
    rng = np.random.default_rng(0)
    X0 = rng.normal([-2, -2], 0.3, (50, 2))
    X1 = rng.normal([2, 2], 0.3, (50, 2))
    X  = np.vstack([X0, X1])
    y  = np.array(["cat"] * 50 + ["dog"] * 50)
    return X, y

def test_arbitrary_labels_predicted_back():
    X, y = _linearly_separable()
    model = LogisticRegressionGD(learning_rate=0.5, iterations=200)
    model.fit(X, y)
    preds = model.predict(X)
    assert set(preds.tolist()).issubset({"cat", "dog"})

def test_negative_one_labels():
    rng = np.random.default_rng(1)
    X  = rng.normal(0, 1, (40, 2))
    y  = np.array([-1] * 20 + [1] * 20)
    model = LogisticRegressionGD(iterations=100)
    model.fit(X, y)
    preds = model.predict(X)
    assert set(preds.tolist()).issubset({-1, 1})

def test_more_than_two_classes_raises():
    X = np.random.randn(30, 2)
    y = np.array([0]*10 + [1]*10 + [2]*10)
    model = LogisticRegressionGD()
    with pytest.raises(ValueError, match="2 classes"):
        model.fit(X, y)

def test_single_class_raises():
    X = np.random.randn(10, 2)
    y = np.zeros(10)
    model = LogisticRegressionGD()
    with pytest.raises(ValueError, match="2 classes"):
        model.fit(X, y)


# ── Zero initialization ───────────────────────────────────────────────────────

def test_zero_init_default():
    X = np.random.randn(20, 2)
    y = np.array([0]*10 + [1]*10)
    model = LogisticRegressionGD(iterations=1)
    steps = list(model.fit_steps(X, y))
    theta_before = np.array(steps[0]["theta_before"])
    np.testing.assert_array_equal(theta_before, np.zeros(3))

def test_random_init_nonzero():
    X = np.random.randn(20, 2)
    y = np.array([0]*10 + [1]*10)
    model = LogisticRegressionGD(iterations=1, init_strategy="random", seed=7)
    steps = list(model.fit_steps(X, y))
    theta_before = np.array(steps[0]["theta_before"])
    assert not np.all(theta_before == 0.0)


# ── Step state consistency ────────────────────────────────────────────────────

def _binary_data():
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, (60, 2))
    y = (X[:, 0] > 0).astype(int)
    return X, y

def test_step_count():
    X, y = _binary_data()
    model = LogisticRegressionGD(iterations=50)
    steps = list(model.fit_steps(X, y))
    assert len(steps) == 50

def test_step_keys():
    X, y = _binary_data()
    model = LogisticRegressionGD(iterations=5)
    step = list(model.fit_steps(X, y))[0]
    for key in ("step", "theta_before", "theta_after", "gradient",
                "loss_before", "loss_after", "sigmoid_params", "converging"):
        assert key in step, f"Missing key: {key}"

def test_step_theta_consistency():
    """theta_after in step N must equal theta_before in step N+1."""
    X, y = _binary_data()
    model = LogisticRegressionGD(iterations=10)
    steps = list(model.fit_steps(X, y))
    for i in range(len(steps) - 1):
        np.testing.assert_allclose(
            steps[i]["theta_after"], steps[i+1]["theta_before"], atol=1e-12
        )

def test_losses_finite():
    X, y = _binary_data()
    model = LogisticRegressionGD(iterations=20)
    for step in model.fit_steps(X, y):
        assert np.isfinite(step["loss_before"])
        assert np.isfinite(step["loss_after"])

def test_losses_nonnegative():
    X, y = _binary_data()
    model = LogisticRegressionGD(iterations=20)
    for step in model.fit_steps(X, y):
        assert step["loss_before"] >= 0.0
        assert step["loss_after"] >= 0.0


# ── Convergence ────────────────────────────────────────────────────────────────

def test_converges_on_separable_data():
    X, y = _linearly_separable()
    model = LogisticRegressionGD(learning_rate=0.5, iterations=300)
    model.fit(X, y)
    preds = model.predict(X)
    acc = (preds == y).mean()
    assert acc > 0.95, f"Expected >95% accuracy on separable data, got {acc:.2f}"


# ── Probability output ────────────────────────────────────────────────────────

def test_proba_shape():
    X, y = _binary_data()
    model = LogisticRegressionGD(iterations=30)
    model.fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)

def test_proba_sums_to_one():
    X, y = _binary_data()
    model = LogisticRegressionGD(iterations=30)
    model.fit(X, y)
    proba = model.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(len(X)), atol=1e-9)

def test_proba_columns_ordered():
    """P(classes_[0]) + P(classes_[1]) == 1; classes_ is sorted."""
    X, y = _linearly_separable()  # labels: cat, dog
    model = LogisticRegressionGD(iterations=50)
    model.fit(X, y)
    assert model.classes_ == ["cat", "dog"]
    proba = model.predict_proba(X[:2])
    assert proba.shape == (2, 2)


# ── Numerical stability ────────────────────────────────────────────────────────

def test_large_feature_values_no_nan():
    """Very large features should not produce NaN due to clipped sigmoid."""
    X = np.array([[1e8, -1e8], [-1e8, 1e8]])
    y = np.array([0, 1])
    model = LogisticRegressionGD(iterations=5)
    for step in model.fit_steps(X, y):
        assert np.isfinite(step["loss_before"])
        assert np.isfinite(step["loss_after"])


# ── Sklearn accuracy comparison ────────────────────────────────────────────────

def test_accuracy_close_to_sklearn():
    X, y = make_classification(n_samples=300, n_features=4, random_state=0)
    y_labels = np.where(y == 0, "neg", "pos")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_labels, test_size=0.3, random_state=0)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    scratch = LogisticRegressionGD(learning_rate=0.3, iterations=500)
    scratch.fit(X_tr_s, y_tr)
    acc_scratch = accuracy_score(y_te, scratch.predict(X_te_s))

    sk = SklearnLR(max_iter=500, random_state=0)
    sk.fit(X_tr_s, y_tr)
    acc_sk = accuracy_score(y_te, sk.predict(X_te_s))

    assert abs(acc_scratch - acc_sk) <= 0.08, (
        f"LogReg accuracy mismatch: scratch={acc_scratch:.3f}, sklearn={acc_sk:.3f}"
    )
