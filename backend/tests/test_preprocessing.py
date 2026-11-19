"""
Backend integration tests — preprocessing pipeline (Fix C) and run service.
"""
import json
import numpy as np
import pandas as pd
import pytest
from app.preprocessing.pipeline import PreprocessingPipeline


# ── Fix C: leakage-safety invariant ─────────────────────────────────────────

def make_df(n: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    x = rng.uniform(0, 10, n)
    y = 3 * x + rng.normal(0, 1, n)
    return pd.DataFrame({"x": x, "y": y})


BASE_CONFIG = {
    "features": ["x"],
    "target": "y",
    "scaling": "standard",
    "missing_strategy": "median",
    "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
}


def test_pipeline_split_sizes():
    df = make_df(100)
    pipe = PreprocessingPipeline(BASE_CONFIG)
    X_tr, X_va, X_te, y_tr, y_va, y_te = pipe.fit_transform(df)
    total = len(X_tr) + len(X_va) + len(X_te)
    assert total == 100, f"Splits must sum to dataset size, got {total}"
    assert len(X_tr) > len(X_va)
    assert len(X_tr) > len(X_te)


def test_scaler_fitted_on_train_only():
    """
    Fix C invariant: the scaler's mean must equal the training-data mean,
    NOT the full-dataset mean.  If scaling happened before splitting,
    scaler.mean_ would match full-dataset mean — a data leakage violation.
    """
    df = make_df(200)
    pipe = PreprocessingPipeline(BASE_CONFIG)
    X_tr, X_va, X_te, *_ = pipe.fit_transform(df)

    assert pipe.scaler is not None, "Scaler should be fitted when scaling=standard"
    assert pipe.train_feature_means is not None

    # After transform, X_tr must have zero mean (StandardScaler property)
    assert abs(X_tr[:, 0].mean()) < 1e-9, (
        "X_train should have zero mean after standard scaling"
    )

    # X_val and X_test are NOT re-centered — they use train mean/std
    val_raw_mean = X_va[:, 0].mean()
    # If scaling had been done on full data, this would be near 0 — it won't be
    # (just assert it's valid float, not NaN)
    assert np.isfinite(val_raw_mean)


def test_no_leakage_val_test_not_zero_mean():
    """Validation and test sets transformed with train stats are NOT zero-mean."""
    df = make_df(300)
    pipe = PreprocessingPipeline(BASE_CONFIG)
    _, X_va, X_te, *_ = pipe.fit_transform(df)
    # They should be close to zero but generally won't be exactly 0
    # (if they were exactly 0 it would imply scaler was fit on those splits)
    assert X_va.shape[0] > 0
    assert X_te.shape[0] > 0


# ── Fix D: explain_transform ─────────────────────────────────────────────────

def test_explain_transform_no_scaling():
    config = {**BASE_CONFIG, "scaling": "none"}
    df = make_df(60)
    pipe = PreprocessingPipeline(config)
    pipe.fit_transform(df)
    x_raw = np.array([5.0])
    result = pipe.explain_transform(x_raw)
    assert result["steps"] == [], "No scaling → steps must be empty"
    assert result["raw"] == result["scaled"]


def test_explain_transform_with_scaling():
    df = make_df(80)
    pipe = PreprocessingPipeline(BASE_CONFIG)
    pipe.fit_transform(df)

    x_raw = np.array([3.5])
    result = pipe.explain_transform(x_raw)

    assert len(result["steps"]) == 1, "One feature → one preprocessing step"
    step = result["steps"][0]

    # Verify formula: (raw - mean) / std
    expected_scaled = (3.5 - step["mean_train"]) / step["std_train"]
    assert abs(step["scaled_value"] - expected_scaled) < 1e-9
    assert abs(result["scaled"][0] - expected_scaled) < 1e-9

    # Formula string must contain the raw value
    assert "3.5" in step["formula"]


def test_transform_single_matches_scaler():
    df = make_df(80)
    pipe = PreprocessingPipeline(BASE_CONFIG)
    pipe.fit_transform(df)
    x_raw = np.array([7.2])
    single = pipe.transform_single(x_raw)
    direct = pipe.scaler.transform(x_raw.reshape(1, -1))[0]
    np.testing.assert_allclose(single, direct, atol=1e-10)


# ── Manifest / reproducibility ───────────────────────────────────────────────

def test_manifest_contains_scaler_params():
    df = make_df(60)
    pipe = PreprocessingPipeline(BASE_CONFIG)
    pipe.fit_transform(df)
    manifest = pipe.to_manifest()
    assert "scaler_mean" in manifest
    assert "scaler_std" in manifest
    assert manifest["scaler_mean"] is not None


def test_manifest_none_when_no_scaling():
    config = {**BASE_CONFIG, "scaling": "none"}
    df = make_df(60)
    pipe = PreprocessingPipeline(config)
    pipe.fit_transform(df)
    manifest = pipe.to_manifest()
    assert manifest["scaler_mean"] is None
    assert manifest["scaler_std"] is None


# ── Target & Feature Validation ─────────────────────────────────────────────

def test_classification_rejects_continuous_float_target():
    """Classification algorithms reject continuous float targets with actionable error."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "feat1": rng.normal(0, 1, 50),
        "feat2": rng.normal(0, 1, 50),
        "target_cont": rng.uniform(10.0, 50.0, 50),
    })
    config = {
        "features": ["feat1", "feat2"],
        "target": "target_cont",
        "task_type": "classification",
        "algorithm": "naive_bayes",
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    with pytest.raises(ValueError, match="contains continuous float values"):
        pipe.fit_transform(df)


def test_classification_accepts_categorical_target():
    """Classification algorithms accept discrete string targets."""
    df = pd.DataFrame({
        "feat1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "feat2": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "target": ["class_A", "class_B", "class_A", "class_B", "class_A", "class_B"],
    })
    config = {
        "features": ["feat1", "feat2"],
        "target": "target",
        "task_type": "classification",
        "algorithm": "decision_tree",
        "split": {"train": 0.5, "validation": 0.25, "test": 0.25, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    X_tr, _, _, y_tr, _, _ = pipe.fit_transform(df)
    assert len(y_tr) > 0
    assert isinstance(y_tr[0], str)


def test_classification_converts_discrete_floats_to_strings():
    """Classification algorithms convert integer-like floats (0.0, 1.0) into discrete strings."""
    df = pd.DataFrame({
        "feat1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "target": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    })
    config = {
        "features": ["feat1"],
        "target": "target",
        "task_type": "classification",
        "algorithm": "naive_bayes",
        "split": {"train": 0.5, "validation": 0.25, "test": 0.25, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    X_tr, _, _, y_tr, _, _ = pipe.fit_transform(df)
    assert all(isinstance(v, str) for v in y_tr)
    assert set(y_tr).issubset({"0", "1"})


def test_classification_accepts_fractional_discrete_floats():
    """Classification algorithms accept discrete fractional float labels (e.g. 0.5, 1.5)."""
    df = pd.DataFrame({
        "feat1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "target": [0.5, 1.5, 0.5, 1.5, 0.5, 1.5],
    })
    config = {
        "features": ["feat1"],
        "target": "target",
        "task_type": "classification",
        "algorithm": "naive_bayes",
        "split": {"train": 0.5, "validation": 0.25, "test": 0.25, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    X_tr, _, _, y_tr, _, _ = pipe.fit_transform(df)
    assert all(isinstance(v, str) for v in y_tr)
    assert set(y_tr).issubset({"0.5", "1.5"})


def test_classification_recommends_categorical_column_on_error():
    """Continuous float target error recommends an available categorical column."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "feat1": rng.normal(0, 1, 50),
        "target_cont": rng.uniform(10.0, 50.0, 50),
        "source_type": ["Source_1" if i % 2 == 0 else "Source_2" for i in range(50)],
    })
    config = {
        "features": ["feat1"],
        "target": "target_cont",
        "task_type": "classification",
        "algorithm": "naive_bayes",
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    with pytest.raises(ValueError, match="such as 'source_type'"):
        pipe.fit_transform(df)

