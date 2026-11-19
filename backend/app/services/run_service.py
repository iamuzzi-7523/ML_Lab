"""
Run service — builds the model from experiment config, trains it,
persists results, and handles prediction + explanation.

Phase 2: supports KNN, LogisticRegressionGD, DecisionTreeClassifier,
GaussianNaiveBayes in addition to LinearRegressionGD/NE.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.models.dataset import DatasetVersion
from app.models.experiment import Experiment, Run
from app.ml.linear_regression import LinearRegressionGD, LinearRegressionNE
from app.ml.knn import KNNClassifier
from app.ml.logistic_regression import LogisticRegressionGD
from app.ml.decision_tree import DecisionTreeClassifier
from app.ml.naive_bayes import GaussianNaiveBayes
from app.ml.base import BaseModel
from app.ml.metrics import compute_classification_metrics
from app.ml.cost_surface import compute_cost_surface
from app.preprocessing.pipeline import PreprocessingPipeline
from app.services.dataset_service import _sanitize_float, _resolve_storage_path

import pandas as pd


# ── Model factory ────────────────────────────────────────────────────────────

def build_model(algorithm: str, method: str, parameters: dict) -> BaseModel:
    """Instantiate the correct model class from experiment configuration."""
    p = parameters  # alias

    if algorithm == "linear_regression":
        if method == "gradient_descent":
            return LinearRegressionGD(
                learning_rate = p.get("learning_rate", 0.01),
                iterations    = p.get("iterations", 500),
                seed          = p.get("seed", 42),
                init_strategy = p.get("init_strategy", "zeros"),
            )
        elif method == "normal_equation":
            return LinearRegressionNE()

    elif algorithm == "knn":
        return KNNClassifier(
            k      = p.get("k", 5),
            metric = p.get("metric", "euclidean"),
        )

    elif algorithm == "logistic_regression":
        return LogisticRegressionGD(
            learning_rate = p.get("learning_rate", 0.1),
            iterations    = p.get("iterations", 500),
            init_strategy = p.get("init_strategy", "zeros"),
            seed          = p.get("seed", 42),
        )

    elif algorithm == "decision_tree":
        return DecisionTreeClassifier(
            max_depth         = p.get("max_depth", 5),
            criterion         = p.get("criterion", "gini"),
            min_samples_split = p.get("min_samples_split", 2),
            random_state      = p.get("random_state", 42),
        )

    elif algorithm == "naive_bayes":
        return GaussianNaiveBayes(
            var_smoothing = p.get("var_smoothing", 1e-9),
        )

    raise ValueError(f"Unknown algorithm/method: {algorithm}/{method}")


# ── Data loading ──────────────────────────────────────────────────────────────

async def load_splits(
    experiment: Experiment, db: AsyncSession
) -> tuple[np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, np.ndarray, np.ndarray,
           PreprocessingPipeline]:
    """Load dataset version, run pipeline, return splits + fitted pipeline."""
    result = await db.execute(
        select(DatasetVersion).where(DatasetVersion.id == experiment.dataset_version_id)
    )
    version = result.scalar_one_or_none()
    if version is None:
        raise ValueError(f"Dataset version '{experiment.dataset_version_id}' not found.")

    storage_path = _resolve_storage_path(version.storage_path)
    if not os.path.isfile(storage_path):
        raise ValueError(f"Dataset file not found: {Path(version.storage_path).name}")

    df = pd.read_csv(storage_path)
    cfg = json.loads(experiment.configuration)

    pipeline = PreprocessingPipeline(cfg["preprocessing"])
    X_train, X_val, X_test, y_train, y_val, y_test = pipeline.fit_transform(df)
    return X_train, X_val, X_test, y_train, y_val, y_test, pipeline


# ── Persist results ───────────────────────────────────────────────────────────

def _sanitize_metrics(obj: Any) -> Any:
    if isinstance(obj, float):
        return _sanitize_float(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_metrics(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_metrics(v) for v in obj]
    return obj


def _evaluate_split(model: BaseModel, X, y, task_type: str) -> dict:
    """Evaluate a split and return a JSON-serialisable metrics dict."""
    return model.evaluate(X, y)


async def persist_run_result(
    run_id: str,
    model:  BaseModel,
    pipeline: PreprocessingPipeline,
    X_train: np.ndarray, y_train: np.ndarray,
    X_val:   np.ndarray, y_val:   np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
    db: AsyncSession,
    started_at: datetime,
    task_type: str = "regression",
) -> None:
    """Save final model state, metrics, and training history to the Run row."""
    result = await db.execute(select(Run).where(Run.id == run_id))
    run: Run = result.scalar_one()

    train_metrics = model.evaluate(X_train, y_train)
    val_metrics   = model.evaluate(X_val,   y_val)
    test_metrics  = model.evaluate(X_test,  y_test)

    if task_type == "regression":
        # Flat metrics structure (existing schema)
        final_metrics = {
            "task_type":    "regression",
            "train_mse":    train_metrics["mse"],
            "train_rmse":   train_metrics["rmse"],
            "train_mae":    train_metrics["mae"],
            "train_r2":     train_metrics["r2"],
            "validation_mse":  val_metrics["mse"],
            "validation_rmse": val_metrics["rmse"],
            "validation_mae":  val_metrics["mae"],
            "validation_r2":   val_metrics["r2"],
            "test_mse":    test_metrics["mse"],
            "test_rmse":   test_metrics["rmse"],
            "test_mae":    test_metrics["mae"],
            "test_r2":     test_metrics["r2"],
        }
        vis_state = model.get_visualization_state()
        final_model_state = {
            "theta":         vis_state.get("theta", []),
            "algorithm":     "linear_regression",
            "preprocessing": pipeline.to_manifest(),
        }
        training_history = vis_state.get("history", [])

    else:
        # Structured classification metrics (ClassificationRunMetrics layout)
        final_metrics = {
            "task_type":  "classification",
            "train":      train_metrics,
            "validation": val_metrics,
            "test":       test_metrics,
        }
        vis_state = model.get_visualization_state()
        # Always persist classes_ for reliable predict/explain restoration
        classes_ = getattr(model, "classes_", [])
        final_model_state = {
            "algorithm":     model.__class__.__name__,
            "preprocessing": pipeline.to_manifest(),
            "class_labels":  [str(c) for c in classes_],
            "visualization": vis_state,
        }
        # For logistic regression, also persist the final theta directly
        if hasattr(model, "theta") and model.theta is not None:
            final_model_state["theta"] = model.theta.tolist()
        training_history = getattr(model, "history", [])

    now = datetime.now(timezone.utc)
    run.status            = "complete"
    run.final_model_state = json.dumps(final_model_state, default=str)
    run.final_metrics     = json.dumps(_sanitize_metrics(final_metrics), default=str)
    run.training_history  = json.dumps(training_history, default=str)
    run.completed_at      = now
    run.runtime_ms        = int((now - started_at).total_seconds() * 1000)

    await db.commit()


# ── Prediction + explanation ──────────────────────────────────────────────────

async def predict_and_explain(
    run_id: str,
    x_raw:  list[float],
    db:     AsyncSession,
) -> dict:
    """
    Load a completed run and produce a preprocessing-aware prediction + explanation.

    Returns:
      {preprocessing, prediction, probabilities (optional), explanation}
    """
    result = await db.execute(select(Run).where(Run.id == run_id))
    run: Run = result.scalar_one()

    if run.status != "complete" or run.final_model_state is None:
        raise ValueError("Run is not complete.")

    # Load experiment to get full configuration
    exp_result = await db.execute(
        select(Experiment).where(Experiment.id == run.experiment_id)
    )
    experiment: Experiment = exp_result.scalar_one()
    cfg = json.loads(experiment.configuration)
    task_type = getattr(experiment, "task_type", "regression")
    algorithm = experiment.algorithm
    method    = cfg.get("method", "default")

    model_state = json.loads(run.final_model_state)
    prep_cfg    = model_state.get("preprocessing", {})

    for val in x_raw:
        if not math.isfinite(val):
            raise ValueError("Input features must be finite numbers")

    expected_features = prep_cfg.get("features", [])
    if expected_features and len(x_raw) != len(expected_features):
        raise ValueError(
            f"Expected {len(expected_features)} features, got {len(x_raw)}"
        )

    # Reconstruct pipeline for explain_transform (Fix D)
    pipeline = PreprocessingPipeline(prep_cfg)
    if prep_cfg.get("scaling") == "standard" and prep_cfg.get("scaler_mean"):
        import sklearn.preprocessing as skp
        pipeline.scaler = skp.StandardScaler()
        pipeline.scaler.mean_  = np.array(prep_cfg["scaler_mean"])
        pipeline.scaler.scale_ = np.array(prep_cfg["scaler_std"])
        pipeline.train_feature_means = pipeline.scaler.mean_
        pipeline.train_feature_stds  = pipeline.scaler.scale_

    x_raw_arr      = np.array(x_raw, dtype=float)
    preprocess_info = pipeline.explain_transform(x_raw_arr)
    x_scaled       = np.array(preprocess_info["scaled"])

    # Rebuild model and restore state
    parameters     = cfg.get("parameters", {})
    model          = build_model(algorithm, method, parameters)
    history        = json.loads(run.training_history or "[]")
    _restore_model_state(model, model_state, history, task_type)

    # Predict
    x_2d = x_scaled.reshape(1, -1)
    prediction = model.predict(x_2d)[0]

    # Optional probabilities (only if model supports predict_proba)
    probabilities = None
    if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
        proba_row = model.predict_proba(x_2d)[0]
        probabilities = {
            str(cls): float(p)
            for cls, p in zip(model.classes_, proba_row)
        }

    # Explanation
    explanation = model.explain(x_scaled)

    # Normalise prediction to Python native type
    if isinstance(prediction, np.generic):
        prediction = prediction.item()

    return {
        "preprocessing": preprocess_info,
        "prediction":    prediction,
        "probabilities": probabilities,
        "explanation":   explanation,
    }


def _restore_model_state(
    model: BaseModel,
    model_state: dict,
    history: list,
    task_type: str,
) -> None:
    """
    Reconstruct enough model state from persisted data to call predict/explain.
    For regression: restore theta.
    For classification: re-train from stored visualization state (lightweight).
    """
    if task_type == "regression":
        theta = model_state.get("theta")
        if theta is not None:
            model.theta = np.array(theta)
            model._fitted = True
        return

    # Classification: restore from visualization state
    vis = model_state.get("visualization", {})

    if isinstance(model, KNNClassifier):
        # KNN needs X_train and y_train — stored in visualization state
        pts = vis.get("training_points", [])
        if pts:
            model.X_train = np.array([[p["x0"], p["x1"]] for p in pts])
            model.y_train = np.array([p["label"] for p in pts])
            model.classes_ = sorted(set(p["label"] for p in pts))
            model._fitted = True

    elif isinstance(model, LogisticRegressionGD):
        # theta is stored at top-level of model_state (persisted by persist_run_result)
        theta = model_state.get("theta")
        if theta is None and history:
            theta = history[-1].get("theta_after")
        if theta is not None:
            model.theta = np.array(theta)
        # class_labels stored at top-level
        classes = model_state.get("class_labels") or vis.get("class_labels")
        if classes:
            model.classes_ = classes
        if model.theta is not None and model.classes_:
            model._fitted = True

    elif isinstance(model, GaussianNaiveBayes):
        class_stats = vis.get("class_stats")
        if class_stats:
            model.class_stats_ = {
                k: {
                    "mean":      np.array(v["mean"]),
                    "var":       np.array(v["var"]),
                    "log_prior": v["log_prior"],
                }
                for k, v in class_stats.items()
            }
            model.classes_ = sorted(class_stats.keys())
            model._fitted = True

    elif isinstance(model, DecisionTreeClassifier):
        tree = vis.get("tree")
        if tree:
            model._tree = _deserialise_tree(tree)
            model.classes_ = vis.get("class_labels", [])
            model._fitted = True


def _deserialise_tree(node: dict) -> dict:
    """Recursively reconstruct the navigable tree dict from serialised form."""
    n = dict(node)
    if not n.get("is_leaf") and "left" in n and "right" in n:
        n["left"]  = _deserialise_tree(n["left"])
        n["right"] = _deserialise_tree(n["right"])
    return n


# ── Cost surface (regression only) ───────────────────────────────────────────

async def get_cost_surface_data(run_id: str, db: AsyncSession) -> dict:
    """Compute cost surface for a completed 1-feature linear regression run."""
    result = await db.execute(select(Run).where(Run.id == run_id))
    run: Run = result.scalar_one()

    if run.status != "complete":
        raise ValueError("Run not complete")

    exp_result = await db.execute(
        select(Experiment).where(Experiment.id == run.experiment_id)
    )
    experiment: Experiment = exp_result.scalar_one()

    if experiment.algorithm != "linear_regression":
        raise ValueError("Cost surface only available for linear regression runs")

    cfg = json.loads(experiment.configuration)

    if len(cfg["preprocessing"]["features"]) != 1:
        raise ValueError("Cost surface only available for single-feature models")

    dv_result = await db.execute(
        select(DatasetVersion).where(DatasetVersion.id == experiment.dataset_version_id)
    )
    version: DatasetVersion = dv_result.scalar_one()
    storage_path = _resolve_storage_path(version.storage_path)
    df = pd.read_csv(storage_path)

    pipeline = PreprocessingPipeline(cfg["preprocessing"])
    X_train, _, _, y_train, _, _ = pipeline.fit_transform(df)

    model_state = json.loads(run.final_model_state)
    theta_list  = model_state.get("theta")
    if theta_list is None:
        raise ValueError("Cost surface requires model parameters (theta)")
    theta       = np.array(theta_list)

    margin0 = max(abs(theta[0]) * 1.5, 5)
    margin1 = max(abs(theta[1]) * 1.5, 5)
    surface = compute_cost_surface(
        X_train, y_train,
        (theta[0] - margin0, theta[0] + margin0),
        (theta[1] - margin1, theta[1] + margin1),
    )

    history = json.loads(run.training_history or "[]")
    path    = [
        {"theta0": s["theta_after"][0], "theta1": s["theta_after"][1], "loss": s["loss_after"]}
        for s in history
    ]

    return {**surface, "gradient_path": path}
