"""
Tests for KNNClassifier.
Covers: hierarchy, init/fit/predict guards, deterministic tie-break,
proba ordering, distance metrics, sklearn comparison, edge cases.
"""
import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier as SklearnKNN
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from app.ml.knn import KNNClassifier
from app.ml.base import BaseModel, StepwiseTrainer


# ── Hierarchy ────────────────────────────────────────────────────────────────

def test_knn_is_base_model():
    assert isinstance(KNNClassifier(), BaseModel)

def test_knn_is_not_stepwise():
    assert not isinstance(KNNClassifier(), StepwiseTrainer)


# ── Initialization validation ─────────────────────────────────────────────────

def test_k_zero_raises():
    with pytest.raises(ValueError, match="positive integer"):
        KNNClassifier(k=0)

def test_k_negative_raises():
    with pytest.raises(ValueError, match="positive integer"):
        KNNClassifier(k=-1)

def test_k_float_raises():
    with pytest.raises(ValueError, match="positive integer"):
        KNNClassifier(k=3.0)

def test_k_bool_raises():
    with pytest.raises(ValueError, match="positive integer"):
        KNNClassifier(k=True)  # bool subclasses int — must be caught

def test_invalid_metric_raises():
    with pytest.raises(ValueError, match="metric"):
        KNNClassifier(metric="cosine")

def test_valid_construction():
    knn = KNNClassifier(k=3, metric="manhattan")
    assert knn.k == 3
    assert knn.metric == "manhattan"


# ── Fit-time validation ───────────────────────────────────────────────────────

def test_k_exceeds_n_train_raises():
    knn = KNNClassifier(k=10)
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([0, 1, 0])
    with pytest.raises(ValueError, match="exceeds training set size"):
        knn.fit(X, y)

def test_k_equals_n_train_is_valid():
    knn = KNNClassifier(k=3)
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([0, 1, 0])
    knn.fit(X, y)   # no error
    assert knn._fitted


# ── Predict guard ─────────────────────────────────────────────────────────────

def test_predict_before_fit_raises():
    knn = KNNClassifier()
    with pytest.raises(RuntimeError, match="fitted"):
        knn.predict(np.array([[1.0, 2.0]]))

def test_predict_proba_before_fit_raises():
    knn = KNNClassifier()
    with pytest.raises(RuntimeError):
        knn.predict_proba(np.array([[1.0, 2.0]]))

def test_explain_before_fit_raises():
    knn = KNNClassifier()
    with pytest.raises(RuntimeError):
        knn.explain(np.array([1.0, 2.0]))


# ── Correctness ───────────────────────────────────────────────────────────────

def _simple_data():
    X = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0],
                  [10.0, 0.0], [11.0, 0.0], [12.0, 0.0]])
    y = np.array(["A", "A", "A", "B", "B", "B"])
    return X, y

def test_k1_in_sample_predicts_exact():
    """k=1: predicting a training point returns its own label."""
    X, y = _simple_data()
    knn = KNNClassifier(k=1)
    knn.fit(X, y)
    preds = knn.predict(X)
    np.testing.assert_array_equal(preds, y)

def test_predict_correct_class():
    X, y = _simple_data()
    knn = KNNClassifier(k=3)
    knn.fit(X, y)
    assert knn.predict(np.array([[1.5, 0.0]]))[0] == "A"
    assert knn.predict(np.array([[11.0, 0.0]]))[0] == "B"


# ── Tie-breaking ──────────────────────────────────────────────────────────────

def test_deterministic_tie_break_smallest_class():
    """When votes are tied, smallest class label wins."""
    # 2 points per class, k=2 — point at midpoint creates tie
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array(["B", "A", "A", "B"])
    knn = KNNClassifier(k=2)
    knn.fit(X, y)
    # Query at 1.5: nearest are [1.0,"A"] and [2.0,"A"] → "A" wins by majority
    assert knn.predict(np.array([[1.5]]))[0] == "A"

def test_tie_resolves_to_smallest_label():
    """With equal votes, sorted smallest label wins."""
    X = np.array([[0.0], [1.0]])   # k=2 from both
    y = np.array(["zebra", "apple"])
    knn = KNNClassifier(k=2)
    knn.fit(X, y)
    pred = knn.predict(np.array([[0.5]]))[0]
    assert pred == "apple"   # "apple" < "zebra"


# ── Probability ordering ──────────────────────────────────────────────────────

def test_proba_columns_ordered_by_sorted_classes():
    X, y = _simple_data()
    knn = KNNClassifier(k=3)
    knn.fit(X, y)
    proba = knn.predict_proba(np.array([[1.5, 0.0]]))
    assert knn.classes_ == ["A", "B"]          # sorted
    assert proba.shape == (1, 2)
    assert proba[0, 0] > proba[0, 1]           # closer to "A" cluster

def test_proba_sums_to_one():
    X, y = _simple_data()
    knn = KNNClassifier(k=3)
    knn.fit(X, y)
    proba = knn.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(len(X)), atol=1e-9)


# ── Distance metrics ──────────────────────────────────────────────────────────

def test_manhattan_metric_works():
    X, y = _simple_data()
    knn = KNNClassifier(k=3, metric="manhattan")
    knn.fit(X, y)
    preds = knn.predict(np.array([[1.5, 0.0]]))
    assert preds[0] == "A"


# ── Explain ───────────────────────────────────────────────────────────────────

def test_explain_returns_k_neighbours():
    X, y = _simple_data()
    knn = KNNClassifier(k=3)
    knn.fit(X, y)
    result = knn.explain(np.array([1.5, 0.0]))
    assert len(result["neighbours"]) == 3
    assert "vote_tally" in result
    assert "predicted_class" in result

def test_explain_vote_tally_sums_to_k():
    X, y = _simple_data()
    knn = KNNClassifier(k=3)
    knn.fit(X, y)
    result = knn.explain(np.array([1.5, 0.0]))
    assert sum(result["vote_tally"].values()) == 3


# ── Sklearn comparison ────────────────────────────────────────────────────────

def test_accuracy_matches_sklearn():
    """Scratch KNN should achieve same accuracy as sklearn on clean data."""
    X, y = make_classification(n_samples=200, n_features=4, random_state=42)
    y_labels = np.where(y == 0, "neg", "pos")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_labels, test_size=0.3, random_state=42)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    knn_scratch = KNNClassifier(k=5)
    knn_scratch.fit(X_tr_s, y_tr)
    preds_scratch = knn_scratch.predict(X_te_s)

    sk = SklearnKNN(n_neighbors=5, metric="euclidean")
    sk.fit(X_tr_s, y_tr)
    preds_sk = sk.predict(X_te_s)

    from sklearn.metrics import accuracy_score
    acc_scratch = accuracy_score(y_te, preds_scratch)
    acc_sk      = accuracy_score(y_te, preds_sk)
    # Allow small discrepancy due to tie-breaking differences
    assert abs(acc_scratch - acc_sk) <= 0.05, (
        f"KNN accuracy mismatch: scratch={acc_scratch:.3f}, sklearn={acc_sk:.3f}"
    )


# ── Edge cases ────────────────────────────────────────────────────────────────

def test_single_class_proba_correct():
    """All training data is one class — predict_proba should give 1.0 to that class."""
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array(["A", "A", "A"])
    knn = KNNClassifier(k=2)
    knn.fit(X, y)
    proba = knn.predict_proba(np.array([[1.5]]))
    assert proba[0, 0] == pytest.approx(1.0)

def test_visualization_errors_on_non_2d():
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    y = np.array(["A", "B"])
    knn = KNNClassifier(k=1)
    knn.fit(X, y)
    state = knn.get_visualization_state()
    assert "error" in state
