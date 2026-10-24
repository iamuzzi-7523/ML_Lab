"""
Tests for GaussianNaiveBayes.
Covers: hierarchy, var smoothing formula, proba sums, all-constant feature,
sklearn comparison, explain keys, multi-class, edge cases.
"""
import numpy as np
import pytest
from sklearn.naive_bayes import GaussianNB as SklearnGNB
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from app.ml.naive_bayes import GaussianNaiveBayes
from app.ml.base import BaseModel, StepwiseTrainer


# ── Hierarchy ────────────────────────────────────────────────────────────────

def test_gnb_is_base_model():
    assert isinstance(GaussianNaiveBayes(), BaseModel)

def test_gnb_is_not_stepwise():
    assert not isinstance(GaussianNaiveBayes(), StepwiseTrainer)


# ── Initialization ────────────────────────────────────────────────────────────

def test_negative_var_smoothing_raises():
    with pytest.raises(ValueError, match="var_smoothing"):
        GaussianNaiveBayes(var_smoothing=-1e-9)

def test_zero_var_smoothing_allowed():
    gnb = GaussianNaiveBayes(var_smoothing=0.0)
    assert gnb.var_smoothing == 0.0


# ── Predict guard ─────────────────────────────────────────────────────────────

def test_predict_before_fit_raises():
    gnb = GaussianNaiveBayes()
    with pytest.raises(RuntimeError, match="fitted"):
        gnb.predict(np.array([[1.0, 2.0]]))

def test_explain_before_fit_raises():
    gnb = GaussianNaiveBayes()
    with pytest.raises(RuntimeError):
        gnb.explain(np.array([1.0, 2.0]))


# ── Variance smoothing ────────────────────────────────────────────────────────

def test_class_stats_populated_after_fit():
    X = np.array([[1.0, 2.0], [1.5, 2.5], [5.0, 6.0], [5.5, 6.5]])
    y = np.array([0, 0, 1, 1])
    gnb = GaussianNaiveBayes()
    gnb.fit(X, y)
    assert 0 in gnb.class_stats_
    assert 1 in gnb.class_stats_
    for c in [0, 1]:
        assert "mean" in gnb.class_stats_[c]
        assert "var" in gnb.class_stats_[c]
        assert "log_prior" in gnb.class_stats_[c]

def test_smoothing_prevents_zero_variance():
    """Perfectly constant feature within a class should still have var > 0."""
    X = np.array([[3.0, 0.0], [3.0, 0.0], [7.0, 0.0], [7.0, 0.0]])
    y = np.array([0, 0, 1, 1])
    gnb = GaussianNaiveBayes(var_smoothing=1e-9)
    gnb.fit(X, y)
    for c in gnb.classes_:
        assert np.all(gnb.class_stats_[c]["var"] > 0.0)

def test_all_constant_features_no_division_error():
    """All-constant feature: max_feature_var=0 → fallback to 1.0."""
    X = np.ones((20, 3))  # constant everywhere
    y = np.array([0]*10 + [1]*10)
    gnb = GaussianNaiveBayes(var_smoothing=1e-9)
    gnb.fit(X, y)   # must not raise ZeroDivisionError
    proba = gnb.predict_proba(X)
    assert np.all(np.isfinite(proba))

def test_smoothing_epsilon_scaled_by_data():
    """epsilon should depend on feature variances, not be fixed."""
    X_small = np.array([[0.001, 0.001], [0.002, 0.002],
                         [0.003, 0.003], [0.004, 0.004]])
    X_large = X_small * 1000
    y = np.array([0, 0, 1, 1])
    vs = 1e-9

    gnb_small = GaussianNaiveBayes(var_smoothing=vs); gnb_small.fit(X_small, y)
    gnb_large = GaussianNaiveBayes(var_smoothing=vs); gnb_large.fit(X_large, y)

    # epsilon for large data should be much larger
    eps_small = gnb_small.class_stats_[0]["var"].min() - X_small[:2].var(axis=0).min()
    eps_large = gnb_large.class_stats_[0]["var"].min() - X_large[:2].var(axis=0).min()
    assert eps_large > eps_small * 100


# ── Predict proba ─────────────────────────────────────────────────────────────

def _gaussian_data():
    rng = np.random.default_rng(42)
    X0 = rng.normal([-3, -3], 0.5, (40, 2))
    X1 = rng.normal([3, 3], 0.5, (40, 2))
    X  = np.vstack([X0, X1])
    y  = np.array([0]*40 + [1]*40)
    return X, y

def test_proba_sums_to_one():
    X, y = _gaussian_data()
    gnb = GaussianNaiveBayes()
    gnb.fit(X, y)
    proba = gnb.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(len(X)), atol=1e-9)

def test_proba_shape():
    X, y = _gaussian_data()
    gnb = GaussianNaiveBayes()
    gnb.fit(X, y)
    proba = gnb.predict_proba(X)
    assert proba.shape == (len(X), 2)

def test_proba_columns_ordered_by_sorted_class():
    X, y = _gaussian_data()
    y_str = np.where(y == 0, "B", "A")
    gnb = GaussianNaiveBayes()
    gnb.fit(X, y_str)
    assert gnb.classes_ == ["A", "B"]   # sorted
    proba = gnb.predict_proba(X)
    assert proba.shape[1] == 2


# ── Correctness ───────────────────────────────────────────────────────────────

def test_high_accuracy_on_gaussian_data():
    X, y = _gaussian_data()
    gnb = GaussianNaiveBayes()
    gnb.fit(X, y)
    acc = accuracy_score(y, gnb.predict(X))
    assert acc > 0.95

def test_multiclass_iris():
    iris = load_iris()
    X_tr, X_te, y_tr, y_te = train_test_split(
        iris.data, iris.target, test_size=0.25, random_state=0
    )
    gnb = GaussianNaiveBayes()
    gnb.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, gnb.predict(X_te))
    assert acc > 0.80


# ── Sklearn comparison ────────────────────────────────────────────────────────

def test_accuracy_comparable_to_sklearn():
    X, y = make_classification(n_samples=400, n_features=4, random_state=3)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=3)

    scratch = GaussianNaiveBayes(var_smoothing=1e-9)
    scratch.fit(X_tr, y_tr)
    acc_scratch = accuracy_score(y_te, scratch.predict(X_te))

    sk = SklearnGNB(var_smoothing=1e-9)
    sk.fit(X_tr, y_tr)
    acc_sk = accuracy_score(y_te, sk.predict(X_te))

    assert abs(acc_scratch - acc_sk) <= 0.05, (
        f"NaiveBayes accuracy mismatch: scratch={acc_scratch:.3f}, sklearn={acc_sk:.3f}"
    )


# ── Explain ───────────────────────────────────────────────────────────────────

def test_explain_keys():
    X, y = _gaussian_data()
    gnb = GaussianNaiveBayes()
    gnb.fit(X, y)
    result = gnb.explain(np.array([-3.0, -3.0]))
    assert "formula" in result
    assert "classes" in result
    assert "predicted_class" in result
    assert len(result["classes"]) == 2

def test_explain_posterior_sums_to_one():
    X, y = _gaussian_data()
    gnb = GaussianNaiveBayes()
    gnb.fit(X, y)
    result = gnb.explain(np.array([-3.0, -3.0]))
    posteriors = [c["posterior"] for c in result["classes"]]
    assert abs(sum(posteriors) - 1.0) < 1e-9

def test_explain_consistent_with_predict():
    X, y = _gaussian_data()
    gnb = GaussianNaiveBayes()
    gnb.fit(X, y)
    x = np.array([3.0, 3.0])
    pred = str(gnb.predict(x.reshape(1, -1))[0])
    explained = gnb.explain(x)
    assert explained["predicted_class"] == pred
