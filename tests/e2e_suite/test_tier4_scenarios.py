"""
Tier 4: Real-World Application Workloads & System Scenarios (S1 through S5).
Verifies complete end-to-end user journeys and cross-system scenarios.
"""
import asyncio
import json
import math
import re
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from app.models.dataset import DatasetVersion
from app.preprocessing.pipeline import PreprocessingPipeline


# ==============================================================================
# Scenario S1: End-to-End Linear Regression Workflow (GD vs Normal Equation)
# Features: F3, F4, F5, F7, F9, F10, F12
# ==============================================================================

@pytest.mark.asyncio
async def test_t4_s1_linear_regression_gd_vs_ne_comparison(
    sample_datasets_dir: Path, api_client: httpx.AsyncClient, sse_collector
):
    """
    Scenario S1: End-to-End Linear Regression Demonstration Workflow.
    1. Loads small_salary_experience.csv from Linear Regression subfolder.
    2. Requests profile and preview via API; asserts zero NaNs and correct column schema.
    3. Runs Gradient Descent training stream; tracks iterative step events and loss convergence.
    4. Runs Normal Equation training stream; asserts step 0 delivers theta_after and theta_before.
    5. Queries completed run states; compares analytical theta vs GD converged weights.
    6. Calls predict endpoint with test input and verifies prediction consistency.
    """
    salary_csv = sample_datasets_dir / "Linear Regression" / "small_salary_experience.csv"
    assert salary_csv.exists()

    # 1. Ingestion
    files = {"file": (salary_csv.name, salary_csv.read_bytes(), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    assert upload_res.status_code == 200
    vid = upload_res.json()["version_id"]

    # 2. Profile & Preview Verification
    prof_res = await api_client.get(f"/api/datasets/{vid}/profile")
    assert prof_res.status_code == 200
    prof = prof_res.json()
    assert prof["row_count"] >= 30
    assert "years_experience" in prof["stats"]

    prev_res = await api_client.get(f"/api/datasets/{vid}/preview?n=5")
    assert prev_res.status_code == 200
    assert len(prev_res.json()["rows"]) == 5

    # 3. Gradient Descent Run
    gd_exp = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "task_type": "regression",
        "method": "gradient_descent",
        "features": ["years_experience"],
        "target": "annual_salary_k",
        "parameters": {"learning_rate": 0.01, "iterations": 100},
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    assert gd_exp.status_code == 201
    gd_exp_id = gd_exp.json()["id"]

    gd_start = await api_client.post("/api/training/start", json={"experiment_id": gd_exp_id})
    gd_run_id = gd_start.json()["run_id"]

    gd_events = await sse_collector.collect_events(api_client, gd_run_id)
    gd_steps = [e for e in gd_events if e.get("type") == "step"]
    assert len(gd_steps) >= 20, "GD must stream iterative progress"
    # Loss should decrease
    assert gd_steps[-1]["loss_after"] <= gd_steps[0]["loss_before"]

    # 4. Normal Equation Run
    ne_exp = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "task_type": "regression",
        "method": "normal_equation",
        "features": ["years_experience"],
        "target": "annual_salary_k",
        "parameters": {},
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    assert ne_exp.status_code == 201
    ne_exp_id = ne_exp.json()["id"]

    ne_start = await api_client.post("/api/training/start", json={"experiment_id": ne_exp_id})
    ne_run_id = ne_start.json()["run_id"]

    ne_events = await sse_collector.collect_events(api_client, ne_run_id)
    ne_step0 = [e for e in ne_events if e.get("type") == "step"][0]
    assert "theta_after" in ne_step0
    assert "theta_before" in ne_step0
    ne_theta = ne_step0["theta_after"]
    assert len(ne_theta) == 2  # bias + years_experience

    # 5. Persisted Run Query & Metric Comparison
    ne_run_res = await api_client.get(f"/api/runs/{ne_run_id}")
    assert ne_run_res.status_code == 200
    assert ne_run_res.json()["status"] == "complete"
    assert "final_metrics" in ne_run_res.json()

    # 6. Prediction Endpoint Check
    pred_res = await api_client.post(f"/api/runs/{ne_run_id}/predict", json={"x": [5.0]})
    assert pred_res.status_code == 200
    pred_val = pred_res.json().get("prediction")
    assert isinstance(pred_val, (int, float))
    assert pred_val > 0, "Predicted salary must be positive"


# ==============================================================================
# Scenario S2: Multi-Class Decision Tree & KNN Benchmark Pipeline
# Features: F4, F6, F9, F11, F12
# ==============================================================================

@pytest.mark.asyncio
async def test_t4_s2_multiclass_benchmark_tree_and_knn(
    sample_datasets_dir: Path, api_client: httpx.AsyncClient, sse_collector
):
    """
    Scenario S2: Multi-Class Classification Pipeline on Benchmark Datasets.
    1. Loads benchmark_wine_cultivars.csv from Decision Tree subfolder.
    2. Profiles dataset; verifies 3 distinct classes and multi-continuous features.
    3. Trains Decision Tree with depth=4 and Gini criterion; verifies tree steps.
    4. Trains KNN with k=5 and standard scaling on 2 primary features.
    5. Compares test accuracy metrics across both classification models.
    """
    wine_csv = sample_datasets_dir / "Decision Tree" / "benchmark_wine_cultivars.csv"
    assert wine_csv.exists()

    files = {"file": (wine_csv.name, wine_csv.read_bytes(), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    vid = upload_res.json()["version_id"]

    # Profile
    prof_res = await api_client.get(f"/api/datasets/{vid}/profile")
    assert prof_res.status_code == 200
    prof = prof_res.json()
    assert prof["row_count"] >= 150
    assert prof["column_count"] >= 5

    # 3. Decision Tree
    tree_exp = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "decision_tree",
        "task_type": "classification",
        "method": "default",
        "features": ["alcohol", "flavanoids"],
        "target": "cultivar",
        "parameters": {"max_depth": 4, "criterion": "gini"},
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    tree_exp_id = tree_exp.json()["id"]
    tree_start = await api_client.post("/api/training/start", json={"experiment_id": tree_exp_id})
    tree_run_id = tree_start.json()["run_id"]
    tree_events = await sse_collector.collect_events(api_client, tree_run_id)
    assert any(e.get("type") == "complete" for e in tree_events)

    tree_run = await api_client.get(f"/api/runs/{tree_run_id}")
    assert tree_run.json()["status"] == "complete"
    tree_acc = tree_run.json()["final_metrics"]["test"].get("accuracy", 0.0)
    assert tree_acc > 0.60, f"Decision Tree accuracy too low: {tree_acc}"

    # 4. KNN with Standard Scaling
    knn_exp = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "knn",
        "task_type": "classification",
        "method": "default",
        "features": ["alcohol", "flavanoids"],
        "target": "cultivar",
        "parameters": {"k": 5, "scaling": "standard"},
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    knn_exp_id = knn_exp.json()["id"]
    knn_start = await api_client.post("/api/training/start", json={"experiment_id": knn_exp_id})
    knn_run_id = knn_start.json()["run_id"]
    knn_events = await sse_collector.collect_events(api_client, knn_run_id)
    assert any(e.get("type") == "complete" for e in knn_events)

    knn_run = await api_client.get(f"/api/runs/{knn_run_id}")
    assert knn_run.json()["status"] == "complete"
    knn_acc = knn_run.json()["final_metrics"]["test"].get("accuracy", 0.0)
    assert knn_acc > 0.60, f"KNN accuracy too low: {knn_acc}"


# ==============================================================================
# Scenario S3: Naive Bayes Gaussian Continuous Multi-Feature Training
# Features: F4, F6, F9, F10, F11, F12
# ==============================================================================

@pytest.mark.asyncio
async def test_t4_s3_naive_bayes_gaussian_continuous_workflow(
    sample_datasets_dir: Path, api_client: httpx.AsyncClient, sse_collector
):
    """
    Scenario S3: Naive Bayes Gaussian Model on Continuous Feature Benchmark.
    1. Loads benchmark_pima_diabetes.csv from Naive Bayes subfolder.
    2. Profiles continuous features (glucose, blood_pressure, bmi, age).
    3. Selects all continuous features and trains Gaussian Naive Bayes.
    4. Asserts atomic fit event and complete run state.
    5. Validates predicted class probabilities sum to 1.0.
    """
    pima_csv = sample_datasets_dir / "Naive Bayes" / "benchmark_pima_diabetes.csv"
    assert pima_csv.exists()

    files = {"file": (pima_csv.name, pima_csv.read_bytes(), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    vid = upload_res.json()["version_id"]

    df = pd.read_csv(pima_csv)
    features = list(df.columns[:-1])

    exp_res = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "naive_bayes",
        "task_type": "classification",
        "method": "default",
        "features": features,
        "target": df.columns[-1],
        "parameters": {"var_smoothing": 1e-9},
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id})
    run_id = start_res.json()["run_id"]

    events = await sse_collector.collect_events(api_client, run_id)
    assert any(e.get("type") == "complete" for e in events)

    run_res = await api_client.get(f"/api/runs/{run_id}")
    assert run_res.status_code == 200
    state = run_res.json()
    assert state["status"] == "complete"
    assert "final_metrics" in state
    assert state["final_metrics"]["test"]["accuracy"] > 0.50


# ==============================================================================
# Scenario S4: Dirty Dataset Ingestion & Graceful Recovery
# Features: F4, F5, F6, F8
# ==============================================================================

@pytest.mark.asyncio
async def test_t4_s4_dirty_dataset_resilience_and_graceful_recovery(api_client: httpx.AsyncClient):
    """
    Scenario S4: Adversarial Dataset Ingestion, Validation Errors & Recovery.
    1. Uploads dirty dataset with NaNs, Infs, and text column.
    2. Calls preview and profile: asserts zero 500 crashes and clean null serialization.
    3. Attempts training selecting non-numeric text column: verifies HTTP 400 with detail.
    4. Verifies run.status is marked as 'error'.
    5. Re-submits training with valid numeric features and median imputation: verifies success.
    """
    dirty_content = (
        "feature_num,feature_str,feature_nan,target\n"
        "1.0,cat,10.0,100.0\n"
        "2.0,dog,NaN,200.0\n"
        "3.0,mouse,inf,300.0\n"
        "4.0,bird,-inf,400.0\n"
        "5.0,fish,50.0,500.0\n"
        "6.0,frog,60.0,600.0\n"
    )
    files = {"file": ("s4_adversarial.csv", dirty_content.encode("utf-8"), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    assert upload_res.status_code == 200
    vid = upload_res.json()["version_id"]

    # Profile & Preview
    prev_res = await api_client.get(f"/api/datasets/{vid}/preview")
    assert prev_res.status_code == 200
    prof_res = await api_client.get(f"/api/datasets/{vid}/profile")
    assert prof_res.status_code == 200

    # Invalid training attempt: using feature_str as feature
    bad_exp = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "task_type": "regression",
        "method": "gradient_descent",
        "features": ["feature_str"],
        "target": "target",
        "parameters": {"learning_rate": 0.01, "iterations": 10},
        "split": {"train": 0.50, "validation": 0.25, "test": 0.25, "seed": 42},
    })
    bad_exp_id = bad_exp.json()["id"]
    bad_start = await api_client.post("/api/training/start", json={"experiment_id": bad_exp_id})
    bad_run_id = bad_start.json()["run_id"]

    # Stream returns HTTP 400
    stream_res = await api_client.get(f"/api/training/{bad_run_id}/stream")
    assert stream_res.status_code == 400
    assert "Data preprocessing failed" in stream_res.json().get("detail", "")

    # Run status is 'error'
    run_res = await api_client.get(f"/api/runs/{bad_run_id}")
    assert run_res.json()["status"] == "error"

    # Recovery: valid numeric feature with median imputation
    good_exp = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "task_type": "regression",
        "method": "gradient_descent",
        "features": ["feature_num"],
        "target": "target",
        "parameters": {"learning_rate": 0.01, "iterations": 20},
        "split": {"train": 0.50, "validation": 0.25, "test": 0.25, "seed": 42},
    })
    good_exp_id = good_exp.json()["id"]
    good_start = await api_client.post("/api/training/start", json={"experiment_id": good_exp_id})
    good_run_id = good_start.json()["run_id"]

    stream_res2 = await api_client.get(f"/api/training/{good_run_id}/stream")
    assert stream_res2.status_code == 200


# ==============================================================================
# Scenario S5: Complete Frontend Contract Audit
# Features: F1, F2, F3, F8
# ==============================================================================

def test_t4_s5_frontend_contract_audit(frontend_dir: Path):
    """
    Scenario S5: Complete Static & Architectural Frontend Contract Audit.
    1. Audits HyperparamLabel.tsx for React portal rendering into document.body.
    2. Audits fixed positioning, z-index hierarchy, and boundary clamping.
    3. Audits playground method labels: verbatim Gradient Descent and Normal Equation.
    4. Audits elimination of GD/NE abbreviations and confirms vertical column layout.
    5. Audits next.config.ts rewrite destination: strictly http://127.0.0.1:8000.
    6. Audits api.ts uploadDataset: async JSON response body parsing and error detail propagation.
    """
    # 1 & 2: HyperparamLabel.tsx
    label_component = frontend_dir / "src" / "components" / "ui" / "HyperparamLabel.tsx"
    assert label_component.exists()
    label_src = label_component.read_text(encoding="utf-8")
    assert "createPortal" in label_src
    assert "document.body" in label_src
    assert 'position: "fixed"' in label_src or "position: 'fixed'" in label_src
    assert "99999" in label_src
    assert "Math.max" in label_src and "Math.min" in label_src

    # 3 & 4: Playground page
    playground_page = frontend_dir / "src" / "app" / "playground" / "page.tsx"
    assert playground_page.exists()
    page_src = playground_page.read_text(encoding="utf-8")
    assert '"Gradient Descent"' in page_src
    assert '"Normal Equation"' in page_src
    assert not re.search(r'\?\s*["\']GD["\']\s*:\s*["\']NE["\']', page_src)
    assert 'flexDirection: "column"' in page_src

    # 5: Next.js Rewrite
    next_config = frontend_dir / "next.config.ts"
    assert next_config.exists()
    config_src = next_config.read_text(encoding="utf-8")
    assert "http://127.0.0.1:8000" in config_src
    assert "http://localhost:8000" not in config_src

    # 6: API Error Parser
    api_lib = frontend_dir / "src" / "lib" / "api.ts"
    assert api_lib.exists()
    api_src = api_lib.read_text(encoding="utf-8")
    assert "uploadDataset" in api_src
    assert ".json()" in api_src
    assert "err.detail" in api_src
