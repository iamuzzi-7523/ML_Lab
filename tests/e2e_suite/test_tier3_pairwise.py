"""
Tier 3: Pairwise Combinatorial Interaction Tests.
Verifies cross-feature interactions across features F1 through F12 (>= 15 interaction tests).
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
from app.models.experiment import Run
from app.preprocessing.pipeline import PreprocessingPipeline
from app.services.dataset_service import _profile_df, _resolve_storage_path


# ==============================================================================
# Pair 1: F1 (UI Tooltips) x F2 (Method Labels)
# ==============================================================================

def test_t3_p01_f1_f2_tooltip_and_method_toggle(frontend_dir: Path):
    """T3.P01 (F1 x F2): Toggling between Gradient Descent and Normal Equation maintains tooltip integrity."""
    page_file = frontend_dir / "src" / "app" / "playground" / "page.tsx"
    content = page_file.read_text(encoding="utf-8")

    # Verifies both full labels are present
    assert '"Gradient Descent"' in content and '"Normal Equation"' in content
    # Verifies tooltips exist on active hyperparameters
    assert "tooltip={TT.learningRate}" in content
    assert "tooltip={TT.iterations}" in content
    # Verifies method button container has vertical column layout
    assert re.search(r'flexDirection\s*:\s*["\']column["\']|flex-col', content)


# ==============================================================================
# Pair 2: F2 (Method Labels) x F3 (Next.js IPv4 Proxy)
# ==============================================================================

@pytest.mark.asyncio
async def test_t3_p02_f2_f3_method_selection_and_ipv4_training(api_client: httpx.AsyncClient, sse_collector):
    """T3.P02 (F2 x F3): Normal Equation selection dispatches experiment & stream over IPv4 target."""
    ds_res = await api_client.post("/api/datasets/samples/study_hours/load")
    assert ds_res.status_code == 200
    vid = ds_res.json()["version_id"]

    exp_payload = {
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "task_type": "regression",
        "method": "normal_equation",
        "features": ["study_hours"],
        "target": "marks",
        "parameters": {},
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    assert exp_res.status_code == 201
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id})
    assert start_res.status_code == 200
    run_id = start_res.json()["run_id"]

    events = await sse_collector.collect_events(api_client, run_id)
    complete_events = [e for e in events if e.get("type") == "complete"]
    assert len(complete_events) == 1


# ==============================================================================
# Pair 3: F3 (IPv4 Proxy) x F4 (NaN/Inf Sanitization)
# ==============================================================================

@pytest.mark.asyncio
async def test_t3_p03_f3_f4_ipv4_proxy_profile_dirty_dataset(api_client: httpx.AsyncClient):
    """T3.P03 (F3 x F4): Ingesting dirty dataset with NaNs and Infs over IPv4 returns sanitized JSON."""
    dirty_csv = "val1,val2,target\nNaN,1.0,10.0\ninf,2.0,20.0\n-inf,3.0,30.0\n"
    files = {"file": ("p03_dirty.csv", dirty_csv.encode("utf-8"), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    assert upload_res.status_code == 200
    vid = upload_res.json()["version_id"]

    prof_res = await api_client.get(f"/api/datasets/{vid}/profile")
    assert prof_res.status_code == 200
    prof = prof_res.json()
    assert prof["row_count"] == 3
    # Check that allow_nan=False does not crash
    assert json.dumps(prof, allow_nan=False)


# ==============================================================================
# Pair 4: F3 (IPv4 Proxy) x F8 (Frontend Upload Error Parsing)
# ==============================================================================

@pytest.mark.asyncio
async def test_t3_p04_f3_f8_upload_error_bubbling_through_proxy(api_client: httpx.AsyncClient):
    """T3.P04 (F3 x F8): Invalid non-CSV / empty upload returns HTTP 400 with JSON error detail."""
    empty_csv = ""
    files = {"file": ("empty.csv", empty_csv.encode("utf-8"), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    assert upload_res.status_code == 400
    err_body = upload_res.json()
    assert "detail" in err_body
    assert len(err_body["detail"]) > 0


# ==============================================================================
# Pair 5: F4 (NaN/Inf Sanitization) x F5 (Resilient Storage Paths)
# ==============================================================================

@pytest.mark.asyncio
async def test_t3_p05_f4_f5_dirty_csv_with_relocated_storage_path(
    api_client: httpx.AsyncClient, db_session
):
    """T3.P05 (F4 x F5): Relocated dirty CSV resolved by F5 and profiled without 500 crash by F4."""
    dirty_csv = "a,b,c\n1.0,NaN,5.0\n2.0,inf,10.0\n"
    files = {"file": ("p05_dirty.csv", dirty_csv.encode("utf-8"), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    assert upload_res.status_code == 200
    vid = upload_res.json()["version_id"]

    # Deliberately modify DB storage path to foreign path retaining actual filename
    dv = await db_session.get(DatasetVersion, vid)
    actual_fname = Path(dv.storage_path).name
    dv.storage_path = rf"K:\foreign_workstation\uploads\{actual_fname}"
    await db_session.commit()
    await db_session.close()

    # Call preview and profile — F5 should auto-resolve and F4 should sanitize
    prev_res = await api_client.get(f"/api/datasets/{vid}/preview?n=10")
    assert prev_res.status_code == 200
    assert len(prev_res.json()["rows"]) == 2

    prof_res = await api_client.get(f"/api/datasets/{vid}/profile")
    assert prof_res.status_code == 200


# ==============================================================================
# Pair 6: F4 (NaN/Inf Sanitization) x F6 (Preprocessing Pipeline Validation)
# ==============================================================================

def test_t3_p06_f4_f6_profiling_then_imputed_training():
    """T3.P06 (F4 x F6): Profile identifies NaNs; pipeline imputation handles them cleanly."""
    df = pd.DataFrame({
        "feat1": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "feat2": [np.nan, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "target": list(range(10)),
    })
    schema, stats = _profile_df(df)
    assert stats["feat1"]["null_count"] == 1
    assert stats["feat2"]["null_count"] == 1

    config = {
        "features": ["feat1", "feat2"],
        "target": "target",
        "missing_strategy": "median",
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    X_tr, X_va, X_te, *_ = pipe.fit_transform(df)
    assert not np.isnan(X_tr).any()


# ==============================================================================
# Pair 7: F5 (Resilient Storage Paths) x F6 (Training Stream Data Prep)
# ==============================================================================

@pytest.mark.asyncio
async def test_t3_p07_f5_f6_relocated_dataset_training_stream(
    api_client: httpx.AsyncClient, db_session
):
    """T3.P07 (F5 x F6): Foreign storage path is resolved before F6 load_splits runs."""
    ds_res = await api_client.post("/api/datasets/samples/study_hours/load")
    vid = ds_res.json()["version_id"]

    dv = await db_session.get(DatasetVersion, vid)
    dv.storage_path = r"T:\foreign_drive\study_hours.csv"
    await db_session.commit()
    await db_session.close()

    exp_res = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "task_type": "regression",
        "method": "gradient_descent",
        "features": ["study_hours"],
        "target": "marks",
        "parameters": {"learning_rate": 0.01, "iterations": 10},
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id})
    run_id = start_res.json()["run_id"]

    stream_res = await api_client.get(f"/api/training/{run_id}/stream")
    assert stream_res.status_code == 200


# ==============================================================================
# Pair 8: F6 (Preprocessing Pipeline Validation) x F7 (Normal Equation Delivery)
# ==============================================================================

@pytest.mark.asyncio
async def test_t3_p08_f6_f7_ne_training_with_standard_scaling(api_client: httpx.AsyncClient, sse_collector):
    """T3.P08 (F6 x F7): Normal Equation with standard scaling emits finite theta_after and theta_before."""
    ds_res = await api_client.post("/api/datasets/samples/study_hours/load")
    vid = ds_res.json()["version_id"]

    exp_payload = {
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "task_type": "regression",
        "method": "normal_equation",
        "features": ["study_hours"],
        "target": "marks",
        "parameters": {"scaling": "standard"},
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id})
    run_id = start_res.json()["run_id"]

    events = await sse_collector.collect_events(api_client, run_id)
    step0 = [e for e in events if e.get("type") == "step"][0]
    assert "theta_after" in step0
    assert np.isfinite(step0["theta_after"]).all()


# ==============================================================================
# Pair 9: F4 (NaN/Inf Sanitization) x F7 (Normal Equation Delivery)
# ==============================================================================

@pytest.mark.asyncio
async def test_t3_p09_f4_f7_dirty_non_selected_columns_ne_fit(api_client: httpx.AsyncClient, sse_collector):
    """T3.P09 (F4 x F7): NaNs in unselected columns do not prevent Normal Equation training on clean columns."""
    csv_data = "feat_clean,dirty_feat,target\n1.0,NaN,10.0\n2.0,inf,20.0\n3.0,-inf,30.0\n4.0,5.0,40.0\n"
    files = {"file": ("p09_dirty.csv", csv_data.encode("utf-8"), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    vid = upload_res.json()["version_id"]

    exp_res = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "task_type": "regression",
        "method": "normal_equation",
        "features": ["feat_clean"],
        "target": "target",
        "parameters": {},
        "split": {"train": 0.50, "validation": 0.25, "test": 0.25, "seed": 42},
    })
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id})
    run_id = start_res.json()["run_id"]

    events = await sse_collector.collect_events(api_client, run_id)
    step0 = [e for e in events if e.get("type") == "step"][0]
    assert "theta_after" in step0
    assert len(step0["theta_after"]) == 2


# ==============================================================================
# Pair 10: F9 (Categorized Subfolders) x F10 (Programmatic Small Datasets)
# ==============================================================================

@pytest.mark.asyncio
async def test_t3_p10_f9_f10_linear_regression_small_gd_fit(
    sample_datasets_dir: Path, api_client: httpx.AsyncClient, sse_collector
):
    """T3.P10 (F9 x F10): Load small salary dataset from Linear Regression folder and run GD."""
    csv_file = sample_datasets_dir / "Linear Regression" / "small_salary_experience.csv"
    files = {"file": (csv_file.name, csv_file.read_bytes(), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    vid = upload_res.json()["version_id"]

    df = pd.read_csv(csv_file)
    target_col = df.columns[-1]

    exp_res = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "task_type": "regression",
        "method": "gradient_descent",
        "features": ["years_experience"],
        "target": target_col,
        "parameters": {"learning_rate": 0.01, "iterations": 50},
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id})
    run_id = start_res.json()["run_id"]

    events = await sse_collector.collect_events(api_client, run_id)
    steps = [e for e in events if e.get("type") == "step"]
    assert len(steps) >= 10, "GD must emit iterative steps"


# ==============================================================================
# Pair 11: F9 (Categorized Subfolders) x F11 (Benchmark Datasets)
# ==============================================================================

@pytest.mark.asyncio
async def test_t3_p11_f9_f11_decision_tree_multiclass_bench(
    sample_datasets_dir: Path, api_client: httpx.AsyncClient, sse_collector
):
    """T3.P11 (F9 x F11): Load wine cultivar benchmark from Decision Tree folder and train."""
    csv_file = sample_datasets_dir / "Decision Tree" / "benchmark_wine_cultivars.csv"
    files = {"file": (csv_file.name, csv_file.read_bytes(), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    vid = upload_res.json()["version_id"]

    exp_res = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "decision_tree",
        "task_type": "classification",
        "method": "default",
        "features": ["alcohol", "flavanoids"],
        "target": "cultivar",
        "parameters": {"max_depth": 3, "criterion": "gini"},
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id})
    run_id = start_res.json()["run_id"]

    events = await sse_collector.collect_events(api_client, run_id)
    complete = [e for e in events if e.get("type") == "complete"]
    assert len(complete) == 1


# ==============================================================================
# Pair 12: F9 (Categorized Subfolders) x F12 (Multi-Feature Demonstrations)
# ==============================================================================

@pytest.mark.asyncio
async def test_t3_p12_f9_f12_knn_feature_pair_selection(
    sample_datasets_dir: Path, api_client: httpx.AsyncClient, sse_collector
):
    """T3.P12 (F9 x F12): Select alternative feature pair from KNN multi-feature dataset and train."""
    csv_file = sample_datasets_dir / "KNN" / "small_fitness_membership.csv"
    files = {"file": (csv_file.name, csv_file.read_bytes(), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    vid = upload_res.json()["version_id"]

    # Select features cols[0] and cols[2] instead of [cols[0], cols[1]]
    df = pd.read_csv(csv_file)
    selected_features = [df.columns[0], df.columns[2]]

    exp_res = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "knn",
        "task_type": "classification",
        "method": "default",
        "features": selected_features,
        "target": df.columns[-1],
        "parameters": {"k": 3, "scaling": "standard"},
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id})
    run_id = start_res.json()["run_id"]

    events = await sse_collector.collect_events(api_client, run_id)
    assert any(e.get("type") == "complete" for e in events)


# ==============================================================================
# Pair 13: F9 (Categorized Subfolders) x F10 (Programmatic Small Datasets)
# ==============================================================================

@pytest.mark.asyncio
async def test_t3_p13_f9_f10_naive_bayes_continuous_gaussian(
    sample_datasets_dir: Path, api_client: httpx.AsyncClient, sse_collector
):
    """T3.P13 (F9 x F10): Train Gaussian Naive Bayes on clean small sensor quality dataset."""
    csv_file = sample_datasets_dir / "Naive Bayes" / "small_sensor_quality.csv"
    files = {"file": (csv_file.name, csv_file.read_bytes(), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    vid = upload_res.json()["version_id"]

    df = pd.read_csv(csv_file)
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


# ==============================================================================
# Pair 14: F10 (Programmatic Small Datasets) x F12 (Multi-Feature Demonstrations)
# ==============================================================================

@pytest.mark.asyncio
async def test_t3_p14_f10_f12_logistic_regression_2d_boundary(
    sample_datasets_dir: Path, api_client: httpx.AsyncClient, sse_collector
):
    """T3.P14 (F10 x F12): Train Logistic Regression on small exam admission 2D dataset."""
    csv_file = sample_datasets_dir / "Logistic Regression" / "small_exam_admission.csv"
    files = {"file": (csv_file.name, csv_file.read_bytes(), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    vid = upload_res.json()["version_id"]

    df = pd.read_csv(csv_file)
    exp_res = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "logistic_regression",
        "task_type": "classification",
        "method": "gradient_descent",
        "features": [df.columns[0], df.columns[1]],
        "target": df.columns[-1],
        "parameters": {"learning_rate": 0.05, "iterations": 50},
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id})
    run_id = start_res.json()["run_id"]

    events = await sse_collector.collect_events(api_client, run_id)
    step_events = [e for e in events if e.get("type") == "step"]
    assert len(step_events) >= 10


# ==============================================================================
# Pair 15: F11 (Benchmark Datasets) x F12 (Multi-Feature Demonstrations)
# ==============================================================================

@pytest.mark.asyncio
async def test_t3_p15_f11_f12_breast_cancer_feature_subsets(
    sample_datasets_dir: Path, api_client: httpx.AsyncClient
):
    """T3.P15 (F11 x F12): Swap between 2-feature pairs on Breast Cancer benchmark for 2D boundary."""
    csv_file = sample_datasets_dir / "Logistic Regression" / "benchmark_breast_cancer.csv"
    files = {"file": (csv_file.name, csv_file.read_bytes(), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    vid = upload_res.json()["version_id"]

    # Pair A: [mean_radius, mean_texture]
    expA = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "logistic_regression",
        "task_type": "classification",
        "method": "gradient_descent",
        "features": ["mean_radius", "mean_texture"],
        "target": "diagnosis",
        "parameters": {"learning_rate": 0.01, "iterations": 10},
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    assert expA.status_code == 201

    # Pair B: [mean_perimeter, mean_area]
    expB = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "logistic_regression",
        "task_type": "classification",
        "method": "gradient_descent",
        "features": ["mean_perimeter", "mean_area"],
        "target": "diagnosis",
        "parameters": {"learning_rate": 0.01, "iterations": 10},
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    assert expB.status_code == 201


# ==============================================================================
# Pair 16: F6 (Preprocessing Pipeline Validation) x F8 (Frontend Upload Error Parsing)
# ==============================================================================

@pytest.mark.asyncio
async def test_t3_p16_f6_f8_invalid_column_upload_and_pipeline_rejection(api_client: httpx.AsyncClient):
    """T3.P16 (F6 x F8): Invalid column configuration yields clean HTTP 400 with detail message."""
    csv_data = "col1,col2,col3\n1,2,3\n4,5,6\n"
    files = {"file": ("p16.csv", csv_data.encode("utf-8"), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    vid = upload_res.json()["version_id"]

    # Nonexistent feature column
    exp_res = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "task_type": "regression",
        "method": "gradient_descent",
        "features": ["nonexistent_feature"],
        "target": "col3",
        "parameters": {"learning_rate": 0.01, "iterations": 10},
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id})
    run_id = start_res.json()["run_id"]

    stream_res = await api_client.get(f"/api/training/{run_id}/stream")
    assert stream_res.status_code == 400
    detail = stream_res.json().get("detail", "")
    assert "Data preprocessing failed" in detail
