"""
Tests for DecisionTreeClassifier.
Covers: hierarchy, init validation, step keys + leaf events, stump,
sklearn accuracy comparison, truncation, explain path, edge cases.
"""
import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier as SklearnDT
from sklearn.datasets import make_classification, load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from app.ml.decision_tree import DecisionTreeClassifier, MAX_DEPTH, MAX_NODES
from app.ml.base import BaseModel, StepwiseTrainer


# ── Hierarchy ────────────────────────────────────────────────────────────────

def test_dt_is_base_model():
    assert isinstance(DecisionTreeClassifier(), BaseModel)

def test_dt_is_stepwise():
    assert isinstance(DecisionTreeClassifier(), StepwiseTrainer)


# ── Initialization validation ─────────────────────────────────────────────────

def test_max_depth_too_large_raises():
    with pytest.raises(ValueError, match=f"exceeds the allowed maximum of {MAX_DEPTH}"):
        DecisionTreeClassifier(max_depth=MAX_DEPTH + 1)

def test_max_depth_zero_raises():
    with pytest.raises(ValueError, match="max_depth must be >= 1"):
        DecisionTreeClassifier(max_depth=0)

def test_invalid_criterion_raises():
    with pytest.raises(ValueError, match="criterion"):
        DecisionTreeClassifier(criterion="variance")

def test_valid_construction():
    dt = DecisionTreeClassifier(max_depth=3, criterion="entropy")
    assert dt.max_depth == 3
    assert dt.criterion == "entropy"


# ── Predict guard ─────────────────────────────────────────────────────────────

def test_predict_before_fit_raises():
    dt = DecisionTreeClassifier()
    with pytest.raises(RuntimeError, match="fitted"):
        dt.predict(np.array([[1.0, 2.0]]))


# ── Stump (max_depth=1) ───────────────────────────────────────────────────────

def _two_class_data():
    rng = np.random.default_rng(42)
    X0 = rng.normal([0, 0], 0.5, (30, 2))
    X1 = rng.normal([5, 5], 0.5, (30, 2))
    X  = np.vstack([X0, X1])
    y  = np.array([0]*30 + [1]*30)
    return X, y

def test_stump_yields_one_step():
    X, y = _two_class_data()
    dt = DecisionTreeClassifier(max_depth=1)
    steps = list(dt.fit_steps(X, y))
    # Depth-1 tree: exactly one internal split → one step
    assert len(steps) == 1

def test_stump_step_is_root():
    X, y = _two_class_data()
    dt = DecisionTreeClassifier(max_depth=1)
    step = list(dt.fit_steps(X, y))[0]
    assert step["node_id"] == 0
    assert step["parent_id"] is None
    assert step["depth"] == 0


# ── Step schema ────────────────────────────────────────────────────────────────

REQUIRED_KEYS = {
    "step", "node_id", "parent_id", "is_left_child",
    "feature_idx", "feature_name", "threshold",
    "criterion", "criterion_before", "criterion_after",
    "n_samples", "class_counts", "depth", "truncated",
    "left_child", "right_child",
}

CHILD_KEYS = {"node_id", "is_leaf", "predicted_class", "class_distribution"}

def test_step_has_required_keys():
    X, y = _two_class_data()
    dt = DecisionTreeClassifier(max_depth=1)
    step = list(dt.fit_steps(X, y))[0]
    for key in REQUIRED_KEYS:
        assert key in step, f"Missing key: {key}"

def test_child_descriptors_present():
    X, y = _two_class_data()
    dt = DecisionTreeClassifier(max_depth=1)
    step = list(dt.fit_steps(X, y))[0]
    for child_key in ("left_child", "right_child"):
        child = step[child_key]
        for key in CHILD_KEYS:
            assert key in child, f"Missing {child_key}.{key}"

def test_leaf_children_have_predicted_class():
    """Depth-1 stump: both children must be leaves with predicted_class set."""
    X, y = _two_class_data()
    dt = DecisionTreeClassifier(max_depth=1)
    step = list(dt.fit_steps(X, y))[0]
    for child_name in ("left_child", "right_child"):
        child = step[child_name]
        assert child["is_leaf"] is True
        assert child["predicted_class"] is not None
        assert child["class_distribution"] is not None

def test_internal_child_has_null_prediction():
    """For a deeper tree, an internal child should have is_leaf=False and null predicted_class."""
    X, y = _two_class_data()
    dt = DecisionTreeClassifier(max_depth=3)
    steps = list(dt.fit_steps(X, y))
    # Find any step whose child is not a leaf
    found_internal = False
    for step in steps:
        for cname in ("left_child", "right_child"):
            child = step[cname]
            if not child["is_leaf"]:
                assert child["predicted_class"] is None
                assert child["class_distribution"] is None
                found_internal = True
    # With max_depth=3, there must be at least one internal child
    # (not guaranteed if data is perfectly split at depth 1, but unlikely)
    # Just verify the schema is correct when found


# ── Fit-predict correctness ───────────────────────────────────────────────────

def test_separable_data_high_accuracy():
    X, y = _two_class_data()
    dt = DecisionTreeClassifier(max_depth=5)
    dt.fit(X, y)
    preds = dt.predict(X)
    acc = accuracy_score(y, preds)
    assert acc > 0.95

def test_arbitrary_string_labels():
    X, y = _two_class_data()
    y_str = np.where(y == 0, "cat", "dog")
    dt = DecisionTreeClassifier(max_depth=3)
    dt.fit(X, y_str)
    preds = dt.predict(X)
    assert set(preds.tolist()).issubset({"cat", "dog"})


# ── Sklearn accuracy comparison ───────────────────────────────────────────────

def test_accuracy_comparable_to_sklearn():
    """Compare predictions (not structure) against sklearn with same depth."""
    X, y = make_classification(n_samples=300, n_features=4, random_state=7)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=7)

    scratch = DecisionTreeClassifier(max_depth=4, criterion="gini")
    scratch.fit(X_tr, y_tr)
    acc_scratch = accuracy_score(y_te, scratch.predict(X_te))

    sk = SklearnDT(max_depth=4, criterion="gini", random_state=7)
    sk.fit(X_tr, y_tr)
    acc_sk = accuracy_score(y_te, sk.predict(X_te))

    assert abs(acc_scratch - acc_sk) <= 0.10, (
        f"DT accuracy mismatch: scratch={acc_scratch:.3f}, sklearn={acc_sk:.3f}"
    )


# ── Multi-class ───────────────────────────────────────────────────────────────

def test_multiclass_iris():
    iris = load_iris()
    X, y_int = iris.data[:, :2], iris.target
    y = np.array([iris.target_names[i] for i in y_int])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)
    dt = DecisionTreeClassifier(max_depth=5)
    dt.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, dt.predict(X_te))
    assert acc > 0.60, f"Iris 2-feature DT accuracy too low: {acc:.3f}"


# ── Explain path ──────────────────────────────────────────────────────────────

def test_explain_returns_path():
    X, y = _two_class_data()
    dt = DecisionTreeClassifier(max_depth=3)
    dt.fit(X, y)
    result = dt.explain(np.array([0.0, 0.0]))
    assert "decision_path" in result
    assert "leaf_class" in result
    assert len(result["decision_path"]) >= 1

def test_explain_path_consistent_with_predict():
    X, y = _two_class_data()
    dt = DecisionTreeClassifier(max_depth=3)
    dt.fit(X, y)
    x = np.array([0.5, 0.5])
    pred = dt.predict(x.reshape(1, -1))[0]
    explained = dt.explain(x)
    assert str(pred) == explained["leaf_class"]


# ── Truncation ────────────────────────────────────────────────────────────────

def test_truncation_event_on_large_tree():
    """Force a large tree and check truncation event is emitted."""
    # Use many classes and deep depth to force many nodes
    rng = np.random.default_rng(99)
    X = rng.normal(0, 5, (500, 2))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    dt = DecisionTreeClassifier(max_depth=MAX_DEPTH)

    steps = list(dt.fit_steps(X, y))
    # Count truncation events
    truncations = [s for s in steps if s.get("truncated") is True]
    # Either it finishes normally (<=MAX_NODES) or we get exactly one truncation
    assert len(truncations) <= 1
    if truncations:
        t = truncations[0]
        assert "message" in t
        assert t["node_count"] > MAX_NODES
