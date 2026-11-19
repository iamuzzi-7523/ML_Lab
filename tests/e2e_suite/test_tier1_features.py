"""
Tier 1: Isolated Feature Equivalence Tests (Category-Partition).
Verifies features F1 through F12 with >= 5 isolated test cases each (Total: >= 60 tests).
"""
import asyncio
import io
import json
import math
import re
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from app.models.dataset import Dataset, DatasetVersion
from app.models.experiment import Experiment, Run
from app.preprocessing.pipeline import PreprocessingPipeline
from app.services.dataset_service import _profile_df, _resolve_storage_path, get_preview, _sanitize_float
from app.ml.linear_regression import LinearRegressionNE


# ==============================================================================
# F1: UI Tooltips Foreground & Readability
# ==============================================================================

def test_f1_01_hyperparam_label_portal_contract(frontend_dir: Path):
    """F1: Assert HyperparamLabel imports createPortal and targets document.body."""
    target_file = frontend_dir / "src" / "components" / "ui" / "HyperparamLabel.tsx"
    assert target_file.exists(), f"Missing {target_file}"
    content = target_file.read_text(encoding="utf-8")
    assert "createPortal" in content, "HyperparamLabel must import and use createPortal"
    assert "document.body" in content, "HyperparamLabel portal must render into document.body"


def test_f1_02_hyperparam_label_fixed_positioning(frontend_dir: Path):
    """F1: Assert tooltip uses fixed positioning with high z-index."""
    target_file = frontend_dir / "src" / "components" / "ui" / "HyperparamLabel.tsx"
    content = target_file.read_text(encoding="utf-8")
    assert 'position: "fixed"' in content or "position: 'fixed'" in content, "Tooltip must specify position: 'fixed'"
    assert "zIndex: 99999" in content or "zIndex: 9999" in content or "z-index: 9999" in content, (
        "Tooltip must define high zIndex to escape stacking contexts"
    )


def test_f1_03_hyperparam_label_boundary_clamping(frontend_dir: Path):
    """F1: Assert viewport edge boundary clamping logic is present."""
    target_file = frontend_dir / "src" / "components" / "ui" / "HyperparamLabel.tsx"
    content = target_file.read_text(encoding="utf-8")
    assert "Math.max(" in content, "HyperparamLabel must use Math.max for upper boundary clamping"
    assert "Math.min(" in content, "HyperparamLabel must use Math.min for lower boundary clamping"
    assert "window.innerHeight" in content, "HyperparamLabel must reference window.innerHeight for boundary clamping"


def test_f1_04_hyperparam_label_scroll_resize_dismiss(frontend_dir: Path):
    """F1: Assert event listeners for scroll (capture phase) and resize are registered and cleaned up."""
    target_file = frontend_dir / "src" / "components" / "ui" / "HyperparamLabel.tsx"
    content = target_file.read_text(encoding="utf-8")
    assert 'addEventListener("scroll"' in content or "addEventListener('scroll'" in content, (
        "Must register scroll event listener"
    )
    assert 'addEventListener("resize"' in content or "addEventListener('resize'" in content, (
        "Must register resize event listener"
    )
    assert 'removeEventListener("scroll"' in content or "removeEventListener('scroll'" in content, (
        "Must clean up scroll listener on unmount"
    )
    assert 'removeEventListener("resize"' in content or "removeEventListener('resize'" in content, (
        "Must clean up resize listener on unmount"
    )


def test_f1_05_hyperparam_label_ssr_safety(frontend_dir: Path):
    """F1: Assert client-side mount guarding prevents portal rendering during SSR."""
    target_file = frontend_dir / "src" / "components" / "ui" / "HyperparamLabel.tsx"
    content = target_file.read_text(encoding="utf-8")
    assert "useSyncExternalStore" in content or "typeof document" in content or "mounted" in content, (
        "HyperparamLabel must guard portal rendering against SSR"
    )


def test_f1_06_playground_required_tooltips_presence(frontend_dir: Path):
    """F1: Assert playground page defines and mounts all four required tooltips."""
    page_file = frontend_dir / "src" / "app" / "playground" / "page.tsx"
    assert page_file.exists(), f"Missing {page_file}"
    content = page_file.read_text(encoding="utf-8")
    # All 4 required tooltips from ORIGINAL_REQUEST.md §R1:
    assert "learningRate" in content, "Missing learningRate tooltip definition"
    assert "iterations" in content, "Missing iterations tooltip definition"
    assert "initStrategy" in content, "Missing initStrategy tooltip definition"
    assert "scaling" in content, "Missing scaling tooltip definition"
    # Assert they are passed to HyperparamLabel
    assert "tooltip={TT.learningRate}" in content, "learningRate tooltip not passed to HyperparamLabel"
    assert "tooltip={TT.iterations}" in content, "iterations tooltip not passed to HyperparamLabel"
    assert "tooltip={TT.initStrategy}" in content, "initStrategy tooltip not passed to HyperparamLabel"
    assert "tooltip={TT.scaling}" in content, "scaling tooltip not passed to HyperparamLabel"


# ==============================================================================
# F2: Method Label Full Names ("Gradient Descent", "Normal Equation")
# ==============================================================================

def test_f2_01_method_labels_gradient_descent_verbatim(frontend_dir: Path):
    """F2: Assert playground renders verbatim string 'Gradient Descent'."""
    page_file = frontend_dir / "src" / "app" / "playground" / "page.tsx"
    content = page_file.read_text(encoding="utf-8")
    assert '"Gradient Descent"' in content or "'Gradient Descent'" in content, (
        "Playground must render verbatim 'Gradient Descent' for gradient_descent"
    )


def test_f2_02_method_labels_normal_equation_verbatim(frontend_dir: Path):
    """F2: Assert playground renders verbatim string 'Normal Equation'."""
    page_file = frontend_dir / "src" / "app" / "playground" / "page.tsx"
    content = page_file.read_text(encoding="utf-8")
    assert '"Normal Equation"' in content or "'Normal Equation'" in content, (
        "Playground must render verbatim 'Normal Equation' for normal_equation"
    )


def test_f2_03_method_labels_abbreviations_gd_ne_eliminated(frontend_dir: Path):
    """F2: Assert abbreviated GD/NE ternary operator is completely removed."""
    page_file = frontend_dir / "src" / "app" / "playground" / "page.tsx"
    content = page_file.read_text(encoding="utf-8")
    assert not re.search(r'\?\s*["\']GD["\']\s*:\s*["\']NE["\']', content), (
        "Ternary operator yielding abbreviations '? GD : NE' must be eliminated"
    )


def test_f2_04_method_labels_vertical_column_layout(frontend_dir: Path):
    """F2: Assert method button container specifies vertical column layout."""
    page_file = frontend_dir / "src" / "app" / "playground" / "page.tsx"
    content = page_file.read_text(encoding="utf-8")
    assert re.search(r'flexDirection\s*:\s*["\']column["\']|flex-col', content), (
        "Method button container must arrange buttons vertically (flexDirection: 'column')"
    )


def test_f2_05_method_labels_disabled_while_streaming(frontend_dir: Path):
    """F2: Assert method buttons are disabled during active streaming."""
    page_file = frontend_dir / "src" / "app" / "playground" / "page.tsx"
    content = page_file.read_text(encoding="utf-8")
    assert "disabled={streaming}" in content, "Method buttons must be disabled during streaming"


# ==============================================================================
# F3: Next.js Rewrite IPv4 Binding
# ==============================================================================

def test_f3_01_rewrite_target_ipv4_address(frontend_dir: Path):
    """F3: Assert next.config.ts rewrite specifies http://127.0.0.1:8000."""
    config_file = frontend_dir / "next.config.ts"
    assert config_file.exists(), f"Missing {config_file}"
    content = config_file.read_text(encoding="utf-8")
    assert "http://127.0.0.1:8000" in content, "next.config.ts must point to 127.0.0.1:8000"


def test_f3_02_rewrite_target_no_ipv6_localhost(frontend_dir: Path):
    """F3: Assert next.config.ts does not use http://localhost:8000 fallback."""
    config_file = frontend_dir / "next.config.ts"
    content = config_file.read_text(encoding="utf-8")
    assert "http://localhost:8000" not in content, (
        "next.config.ts must NOT default to localhost:8000 (prevents Windows IPv6 ECONNREFUSED)"
    )


def test_f3_03_rewrite_path_wildcard_preservation(frontend_dir: Path):
    """F3: Assert /api/:path* rewrite source maps to :path* destination."""
    config_file = frontend_dir / "next.config.ts"
    content = config_file.read_text(encoding="utf-8")
    assert '"/api/:path*"' in content or "'/api/:path*'" in content, "Rewrite source must be /api/:path*"
    assert "/api/:path*" in content, "Rewrite destination must preserve :path*"


def test_f3_04_rewrite_env_var_override_support(frontend_dir: Path):
    """F3: Assert NEXT_PUBLIC_API_URL environment variable is checked."""
    config_file = frontend_dir / "next.config.ts"
    content = config_file.read_text(encoding="utf-8")
    assert "process.env.NEXT_PUBLIC_API_URL" in content, (
        "next.config.ts must allow override via NEXT_PUBLIC_API_URL"
    )


@pytest.mark.asyncio
async def test_f3_05_backend_health_ipv4_response(api_client: httpx.AsyncClient):
    """F3: Assert backend responds with 200 OK to /api/health over IPv4 loopback."""
    response = await api_client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data.get("status") == "ok"
    assert "version" in data


# ==============================================================================
# F4: Dataset Profiling NaN/Inf Sanitization
# ==============================================================================

def test_f4_01_profile_all_nan_column_sanitized():
    """F4: Assert DataFrame with all NaN numeric column serializes to null without JSON error."""
    df = pd.DataFrame({"clean": [1.0, 2.0, 3.0], "all_nan": [np.nan, np.nan, np.nan]})
    schema, stats = _profile_df(df)
    assert stats["all_nan"]["null_count"] == 3
    assert stats["all_nan"]["mean"] is None
    assert stats["all_nan"]["std"] is None
    # Must serialize with allow_nan=False
    dumped = json.dumps(stats, allow_nan=False)
    assert '"mean":null' in dumped or '"mean": null' in dumped


def test_f4_02_profile_single_row_dataset_std_sanitized():
    """F4: Assert single row dataset (N=1) where std is NaN produces None."""
    df = pd.DataFrame({"single_val": [42.0]})
    schema, stats = _profile_df(df)
    assert stats["single_val"]["mean"] == 42.0
    assert stats["single_val"]["std"] is None, "std for N=1 must be sanitized from NaN to None"
    dumped = json.dumps(stats, allow_nan=False)
    assert '"std":null' in dumped or '"std": null' in dumped


def test_f4_03_profile_positive_and_negative_inf_sanitized():
    """F4: Assert positive and negative infs are sanitized to None."""
    df = pd.DataFrame({"infs": [float("inf"), float("-inf"), 5.0, 10.0]})
    schema, stats = _profile_df(df)
    # Inf values must not evaluate to float('inf') in JSON
    dumped = json.dumps(stats, allow_nan=False)
    assert "Infinity" not in dumped and "-Infinity" not in dumped


@pytest.mark.asyncio
async def test_f4_04_preview_inf_and_nan_replaced(backend_dir: Path):
    """F4: Assert get_preview replaces infs and nans with clean values."""
    df = pd.DataFrame({
        "val": [1.0, float("inf"), float("-inf"), np.nan, 2.5]
    })
    tmp_path = backend_dir / "data" / "samples" / "test_f4_preview_tmp.csv"
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(tmp_path, index=False)
    try:
        dummy_version = DatasetVersion(
            dataset_id="test-ds-id",
            content_hash="testhash",
            row_count=5,
            column_schema=json.dumps([]),
            storage_path=str(tmp_path),
        )
        preview = await get_preview(dummy_version, n=10)
        assert len(preview["rows"]) == 5
        # Ensure json compliant
        dumped = json.dumps(preview, allow_nan=False)
        assert "Infinity" not in dumped
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


@pytest.mark.asyncio
async def test_f4_05_profile_endpoint_live_dirty_data(api_client: httpx.AsyncClient):
    """F4: Assert live /api/datasets/{id}/profile returns 200 without Starlette 500 crash on dirty CSV."""
    dirty_csv = "feature1,feature2,target\n1.0,,10.0\nNaN,5.0,20.0\n3.0,inf,30.0\n"
    files = {"file": ("dirty_test.csv", dirty_csv.encode("utf-8"), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    assert upload_res.status_code == 200, f"Upload failed: {upload_res.text}"
    version_id = upload_res.json()["version_id"]

    profile_res = await api_client.get(f"/api/datasets/{version_id}/profile")
    assert profile_res.status_code == 200, f"Profile endpoint failed: {profile_res.text}"
    profile_data = profile_res.json()
    assert profile_data["row_count"] == 3
    assert "stats" in profile_data


# ==============================================================================
# F5: Resilient Storage Path Resolution
# ==============================================================================

def test_f5_01_resolve_valid_path(backend_dir: Path):
    """F5: Existing path resolves to itself."""
    sample = (backend_dir / "data" / "samples" / "study_hours.csv").resolve()
    assert sample.exists()
    resolved = _resolve_storage_path(str(sample))
    assert resolved == str(sample)


def test_f5_02_resolve_foreign_sample_path():
    """F5: Foreign absolute sample path resolves to local sample directory."""
    foreign = r"C:\old_system\another_folder\backend\data\samples\study_hours.csv"
    resolved = _resolve_storage_path(foreign)
    assert Path(resolved).exists(), f"Failed to resolve foreign path: {resolved}"
    assert Path(resolved).name == "study_hours.csv"


def test_f5_03_resolve_foreign_upload_path(backend_dir: Path):
    """F5: Foreign upload path resolves to local uploads directory if file exists."""
    upload_dir = (backend_dir / "data" / "uploads").resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)
    test_file = upload_dir / "test_path_resolution.csv"
    test_file.write_text("a,b\n1,2\n", encoding="utf-8")
    try:
        foreign = rf"Z:\moved_drive\data\uploads\{test_file.name}"
        resolved = _resolve_storage_path(foreign)
        assert Path(resolved).exists()
        assert Path(resolved).name == test_file.name
    finally:
        if test_file.exists():
            test_file.unlink()


@pytest.mark.asyncio
async def test_f5_04_load_sample_path_healing(api_client: httpx.AsyncClient, db_session):
    """F5: Loading an existing sample whose version has foreign path heals DB storage_path."""
    res = await api_client.post("/api/datasets/samples/study_hours/load")
    assert res.status_code == 200
    vid = res.json()["version_id"]

    # Deliberately modify storage_path in DB to foreign path
    dv = await db_session.get(DatasetVersion, vid)
    assert dv is not None
    dv.storage_path = r"X:\foreign_disk\missing_prefix\study_hours.csv"
    await db_session.commit()
    await db_session.close()

    # Call load_sample again
    res2 = await api_client.post("/api/datasets/samples/study_hours/load")
    assert res2.status_code == 200

    # Verify storage_path is healed
    dv_after = await db_session.get(DatasetVersion, vid)
    assert Path(dv_after.storage_path).exists()
    await db_session.close()


def test_f5_05_resolve_nonexistent_path_returns_original():
    """F5: Completely non-existent filename returns original path as fallback."""
    bogus = r"C:\random\nonexistent_dataset_987654.csv"
    resolved = _resolve_storage_path(bogus)
    assert resolved == bogus


# ==============================================================================
# F6: Preprocessing Validation in Training Stream
# ==============================================================================

def test_f6_01_missing_feature_column_rejected():
    """F6: PreprocessingPipeline raises ValueError if feature column missing."""
    df = pd.DataFrame({"x1": [1, 2, 3], "y": [4, 5, 6]})
    config = {
        "features": ["x1", "nonexistent_x2"],
        "target": "y",
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    with pytest.raises(KeyError):
        pipe.fit_transform(df)


def test_f6_02_missing_target_column_rejected():
    """F6: PreprocessingPipeline raises KeyError if target column missing."""
    df = pd.DataFrame({"x1": [1, 2, 3], "y": [4, 5, 6]})
    config = {
        "features": ["x1"],
        "target": "nonexistent_target",
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    with pytest.raises(KeyError):
        pipe.fit_transform(df)


def test_f6_03_non_numeric_feature_rejected():
    """F6: PreprocessingPipeline raises ValueError on non-numeric strings in features."""
    df = pd.DataFrame({"feature_text": ["cat", "dog", "mouse"], "y": [1.0, 2.0, 3.0]})
    config = {
        "features": ["feature_text"],
        "target": "y",
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    with pytest.raises(ValueError, match="contains non-numeric data"):
        pipe.fit_transform(df)


def test_f6_04_non_numeric_regression_target_rejected():
    """F6: Regression task rejects string target with descriptive ValueError."""
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "target_str": ["low", "medium", "high"]})
    config = {
        "algorithm": "linear_regression",
        "task_type": "regression",
        "features": ["x"],
        "target": "target_str",
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    with pytest.raises(ValueError, match="regression requires numeric values"):
        pipe.fit_transform(df)


@pytest.mark.asyncio
async def test_f6_05_training_stream_sets_run_error_status(api_client: httpx.AsyncClient, db_session):
    """F6: Training stream handles preprocessing failure gracefully, returns 400 and sets run.status='error'."""
    # Upload dataset with string feature
    csv_data = "name,val,target\nalice,1.0,10.0\nbob,2.0,20.0\ncharlie,3.0,30.0\n"
    files = {"file": ("bad_type.csv", csv_data.encode("utf-8"), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    assert upload_res.status_code == 200
    vid = upload_res.json()["version_id"]

    # Create experiment selecting 'name' (string) as feature
    exp_payload = {
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "task_type": "regression",
        "method": "gradient_descent",
        "features": ["name"],
        "target": "target",
        "parameters": {"learning_rate": 0.01, "iterations": 10},
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    assert exp_res.status_code == 201, f"Failed: {exp_res.text}"
    exp_id = exp_res.json()["id"]

    # Start training
    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id})
    assert start_res.status_code == 200
    run_id = start_res.json()["run_id"]

    # Stream should return HTTP 400 Bad Request
    stream_res = await api_client.get(f"/api/training/{run_id}/stream")
    assert stream_res.status_code == 400
    assert "Data preprocessing failed" in stream_res.json().get("detail", "")

    # DB Run record must have status 'error'
    run_obj = await db_session.get(Run, run_id)
    assert run_obj.status == "error"


# ==============================================================================
# F7: Normal Equation Parameter Delivery
# ==============================================================================

@pytest.mark.asyncio
async def test_f7_01_ne_fit_event_contains_theta_after(api_client: httpx.AsyncClient, sse_collector):
    """F7: Normal Equation training stream step 0 event contains theta_after."""
    # Load study hours
    ds_res = await api_client.post("/api/datasets/samples/study_hours/load")
    vid = ds_res.json()["version_id"]

    exp_payload = {
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "task_type": "regression",
        "method": "normal_equation",
        "features": ["study_hours"],
        "target": "marks",
        "parameters": {},
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    assert exp_res.status_code == 201, f"Failed: {exp_res.text}"
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id})
    run_id = start_res.json()["run_id"]

    events = await sse_collector.collect_events(api_client, run_id)
    step_events = [e for e in events if e.get("type") == "step"]
    assert len(step_events) >= 1
    step0 = step_events[0]
    assert "theta_after" in step0, "Step 0 event must deliver theta_after"
    assert isinstance(step0["theta_after"], list)
    assert len(step0["theta_after"]) == 2  # bias + study_hours


@pytest.mark.asyncio
async def test_f7_02_ne_fit_event_contains_theta_before(api_client: httpx.AsyncClient, sse_collector):
    """F7: Normal Equation step 0 event contains theta_before."""
    ds_res = await api_client.post("/api/datasets/samples/study_hours/load")
    vid = ds_res.json()["version_id"]

    exp_payload = {
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "task_type": "regression",
        "method": "normal_equation",
        "features": ["study_hours"],
        "target": "marks",
        "parameters": {},
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    assert exp_res.status_code == 201, f"Failed: {exp_res.text}"
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id})
    run_id = start_res.json()["run_id"]

    events = await sse_collector.collect_events(api_client, run_id)
    step0 = [e for e in events if e.get("type") == "step"][0]
    assert "theta_before" in step0, "Step 0 event must deliver theta_before"
    assert isinstance(step0["theta_before"], list)


def test_f7_03_ne_theta_dimensions_match_feature_count():
    """F7: LinearRegressionNE produces theta of length num_features + 1 (bias included)."""
    model = LinearRegressionNE()
    # 3 features, 20 samples
    X = np.random.randn(20, 3)
    y = X @ np.array([2.0, -1.0, 3.5]) + 4.0
    model.fit(X, y)
    assert model.theta is not None
    assert len(model.theta) == 4  # bias + 3 features


def test_f7_04_ne_analytical_solution_accuracy():
    """F7: Normal equation yields exact analytical OLS weights on synthetic linear data."""
    rng = np.random.default_rng(42)
    X = rng.uniform(1, 10, size=(100, 2))
    # y = 5 + 3*x1 + 2*x2
    y = 5.0 + 3.0 * X[:, 0] + 2.0 * X[:, 1]
    model = LinearRegressionNE()
    model.fit(X, y)
    assert math.isclose(model.theta[0], 5.0, rel_tol=1e-4)
    assert math.isclose(model.theta[1], 3.0, rel_tol=1e-4)
    assert math.isclose(model.theta[2], 2.0, rel_tol=1e-4)


@pytest.mark.asyncio
async def test_f7_05_ne_final_model_state_persisted(api_client: httpx.AsyncClient, sse_collector):
    """F7: Normal Equation run record persists final theta in final_model_state."""
    ds_res = await api_client.post("/api/datasets/samples/linear_simple/load")
    vid = ds_res.json()["version_id"]

    exp_res = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "task_type": "regression",
        "method": "normal_equation",
        "features": ["x"],
        "target": "y",
        "parameters": {},
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    assert exp_res.status_code == 201, f"Failed: {exp_res.text}"
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id})
    run_id = start_res.json()["run_id"]

    events = await sse_collector.collect_events(api_client, run_id)
    step0 = [e for e in events if e.get("type") == "step"][0]

    run_res = await api_client.get(f"/api/runs/{run_id}")
    assert run_res.status_code == 200
    run_data = run_res.json()
    assert run_data["status"] == "complete"
    assert "final_model_state" in run_data
    assert run_data["final_model_state"]["theta"] == step0["theta_after"]


# ==============================================================================
# F8: Frontend Upload Error Parsing
# ==============================================================================

def test_f8_01_api_upload_dataset_awaits_json(frontend_dir: Path):
    """F8: Assert api.ts uploadDataset parses json body asynchronously."""
    api_file = frontend_dir / "src" / "lib" / "api.ts"
    assert api_file.exists(), f"Missing {api_file}"
    content = api_file.read_text(encoding="utf-8")
    assert "uploadDataset" in content
    # uploadDataset must invoke res.json()
    assert ".json()" in content, "uploadDataset must parse response JSON"


def test_f8_02_api_upload_dataset_extracts_detail(frontend_dir: Path):
    """F8: Assert api.ts uploadDataset extracts err.detail from backend response."""
    api_file = frontend_dir / "src" / "lib" / "api.ts"
    content = api_file.read_text(encoding="utf-8")
    assert "err.detail" in content, "uploadDataset must extract err.detail from parsed JSON"


def test_f8_03_api_upload_dataset_no_generic_statustext(frontend_dir: Path):
    """F8: Assert unparsed 'Upload failed: ${r.statusText}' is eliminated."""
    api_file = frontend_dir / "src" / "lib" / "api.ts"
    content = api_file.read_text(encoding="utf-8")
    assert not re.search(r'throw new Error\([`"\']Upload failed:\s*\$\{r\.statusText\}', content), (
        "Unparsed statusText error in uploadDataset must be replaced"
    )


def test_f8_04_api_upload_dataset_has_json_parse_fallback(frontend_dir: Path):
    """F8: Assert .catch fallback prevents crash on non-JSON response bodies."""
    api_file = frontend_dir / "src" / "lib" / "api.ts"
    content = api_file.read_text(encoding="utf-8")
    assert ".catch(" in content, "res.json() must include .catch() fallback for non-JSON responses"


def test_f8_05_api_request_helper_consistent_detail_handling(frontend_dir: Path):
    """F8: Assert request<T>() helper extracts err.detail consistently."""
    api_file = frontend_dir / "src" / "lib" / "api.ts"
    content = api_file.read_text(encoding="utf-8")
    assert "err.detail ??" in content or "err.detail" in content, "request() must extract err.detail"


# ==============================================================================
# F9: Categorized Sample Dataset Subfolders
# ==============================================================================

def test_f9_01_all_five_algorithm_subfolders_exist(sample_datasets_dir: Path):
    """F9: Assert all 5 algorithm subfolders exist in Sample Datasets/."""
    expected_folders = [
        "Linear Regression",
        "Logistic Regression",
        "Decision Tree",
        "KNN",
        "Naive Bayes",
    ]
    for folder in expected_folders:
        target = sample_datasets_dir / folder
        assert target.exists() and target.is_dir(), f"Missing subfolder: {target}"


def test_f9_02_minimum_four_csvs_per_subfolder(sample_datasets_dir: Path):
    """F9: Assert each of the 5 algorithm subfolders contains >= 4 CSV files."""
    for folder in ["Linear Regression", "Logistic Regression", "Decision Tree", "KNN", "Naive Bayes"]:
        csvs = list((sample_datasets_dir / folder).glob("*.csv"))
        assert len(csvs) >= 4, f"Subfolder '{folder}' has fewer than 4 CSVs (found {len(csvs)})"


def test_f9_03_total_dataset_count(sample_datasets_dir: Path):
    """F9: Assert total CSV count across 5 subfolders is >= 20."""
    total = sum(
        len(list((sample_datasets_dir / folder).glob("*.csv")))
        for folder in ["Linear Regression", "Logistic Regression", "Decision Tree", "KNN", "Naive Bayes"]
    )
    assert total >= 20, f"Expected >= 20 sample datasets across 5 subfolders, found {total}"


def test_f9_04_generator_script_exists(backend_dir: Path):
    """F9: Assert backend/scripts/generate_sample_datasets.py exists."""
    script = backend_dir / "scripts" / "generate_sample_datasets.py"
    assert script.exists(), f"Missing generator script: {script}"


def test_f9_05_csv_filenames_snake_case(sample_datasets_dir: Path):
    """F9: Assert all CSV files in the 5 subfolders follow snake_case naming."""
    for folder in ["Linear Regression", "Logistic Regression", "Decision Tree", "KNN", "Naive Bayes"]:
        for csv_path in (sample_datasets_dir / folder).glob("*.csv"):
            stem = csv_path.stem
            assert re.match(r'^[a-z0-9_]+$', stem), f"File {csv_path.name} is not snake_case"


# ==============================================================================
# F10: Programmatic Clean Small Datasets (~30-50 rows)
# ==============================================================================

def test_f10_01_small_dataset_row_counts_bounded(sample_datasets_dir: Path):
    """F10: Assert all small datasets have 25 <= rows <= 60."""
    small_files = list(sample_datasets_dir.glob("*/small_*.csv"))
    assert len(small_files) >= 5, "Must have at least 5 small datasets"
    for file in small_files:
        df = pd.read_csv(file)
        assert 25 <= len(df) <= 60, f"{file.name} row count {len(df)} outside [25, 60]"


def test_f10_02_small_dataset_zero_nans(sample_datasets_dir: Path):
    """F10: Assert all small datasets have zero missing values."""
    for file in sample_datasets_dir.glob("*/small_*.csv"):
        df = pd.read_csv(file)
        assert df.isna().sum().sum() == 0, f"{file.name} contains NaNs"


def test_f10_03_small_dataset_no_unnamed_indices(sample_datasets_dir: Path):
    """F10: Assert small datasets do not contain 'Unnamed: 0' or 'index' columns."""
    for file in sample_datasets_dir.glob("*/small_*.csv"):
        df = pd.read_csv(file)
        lower_cols = [c.lower() for c in df.columns]
        assert "unnamed: 0" not in lower_cols, f"{file.name} has Unnamed: 0 column"
        assert "index" not in lower_cols, f"{file.name} has index column"


def test_f10_04_small_dataset_no_utf8_bom(sample_datasets_dir: Path):
    """F10: Assert small datasets do not contain UTF-8 BOM headers."""
    for file in sample_datasets_dir.glob("*/small_*.csv"):
        raw_header = file.read_bytes()[:3]
        assert raw_header != b"\xef\xbb\xbf", f"{file.name} contains UTF-8 BOM"


def test_f10_05_small_dataset_classification_balance(sample_datasets_dir: Path):
    """F10: Assert classification small datasets have >= 5 samples per class."""
    for folder in ["Logistic Regression", "Decision Tree", "KNN", "Naive Bayes"]:
        for file in (sample_datasets_dir / folder).glob("small_*.csv"):
            df = pd.read_csv(file)
            target_col = df.columns[-1]
            counts = df[target_col].value_counts()
            assert (counts >= 5).all(), f"{file.name} has classes with < 5 samples: {counts.to_dict()}"


# ==============================================================================
# F11: Standard Public Benchmark & Larger Datasets (~180-770 rows)
# ==============================================================================

def test_f11_01_benchmark_dataset_row_counts(sample_datasets_dir: Path):
    """F11: Assert benchmark datasets have 100 <= rows <= 800."""
    bench_files = list(sample_datasets_dir.glob("*/benchmark_*.csv"))
    assert len(bench_files) >= 5, "Must have at least 5 benchmark datasets"
    for file in bench_files:
        df = pd.read_csv(file)
        assert 100 <= len(df) <= 800, f"{file.name} row count {len(df)} outside [100, 800]"


def test_f11_02_benchmark_dataset_finite_continuous_features(sample_datasets_dir: Path):
    """F11: Assert continuous features in benchmarks have variance > 1e-4 and all finite values."""
    for file in sample_datasets_dir.glob("*/benchmark_*.csv"):
        df = pd.read_csv(file)
        feature_cols = df.columns[:-1]
        for col in feature_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                assert np.isfinite(df[col].values).all(), f"{file.name} col {col} has non-finite values"
                assert df[col].std() > 1e-4, f"{file.name} col {col} has zero or negligible variance"


def test_f11_03_benchmark_dataset_file_size_under_limit(sample_datasets_dir: Path):
    """F11: Assert benchmark CSV file sizes are under 500 KB."""
    for file in sample_datasets_dir.glob("*/benchmark_*.csv"):
        size_kb = file.stat().st_size / 1024
        assert size_kb < 500, f"{file.name} exceeds 500 KB ({size_kb:.1f} KB)"


def test_f11_04_benchmark_dataset_train_test_split_integrity(sample_datasets_dir: Path):
    """F11: Assert 70/15/15 split on benchmark datasets produces non-empty sets."""
    for file in sample_datasets_dir.glob("*/benchmark_*.csv"):
        df = pd.read_csv(file)
        config = {
            "features": list(df.columns[:-1]),
            "target": df.columns[-1],
            "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
        }
        pipe = PreprocessingPipeline(config)
        X_tr, X_va, X_te, y_tr, y_va, y_te = pipe.fit_transform(df)
        assert len(X_tr) > len(X_va) > 0
        assert len(X_tr) > len(X_te) > 0


@pytest.mark.asyncio
async def test_f11_05_benchmark_dataset_upload_and_profile_throughput(
    sample_datasets_dir: Path, api_client: httpx.AsyncClient
):
    """F11: Assert uploading and profiling a benchmark dataset completes with 200 OK."""
    bench_file = sample_datasets_dir / "Decision Tree" / "benchmark_wine_cultivars.csv"
    assert bench_file.exists()
    files = {"file": (bench_file.name, bench_file.read_bytes(), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    assert upload_res.status_code == 200
    vid = upload_res.json()["version_id"]

    prof_res = await api_client.get(f"/api/datasets/{vid}/profile")
    assert prof_res.status_code == 200
    assert prof_res.json()["row_count"] >= 100


# ==============================================================================
# F12: Multi-Feature (X) & Target (Y) Demonstrations
# ==============================================================================

def test_f12_01_first_two_columns_numeric_for_canvas(sample_datasets_dir: Path):
    """F12: Assert columns 0 and 1 are numeric in all 20 algorithm sample datasets."""
    for folder in ["Linear Regression", "Logistic Regression", "Decision Tree", "KNN", "Naive Bayes"]:
        for file in (sample_datasets_dir / folder).glob("*.csv"):
            df = pd.read_csv(file)
            assert len(df.columns) >= 3, f"{file.name} has fewer than 3 columns"
            assert pd.api.types.is_numeric_dtype(df[df.columns[0]]), f"{file.name} col 0 is not numeric"
            assert pd.api.types.is_numeric_dtype(df[df.columns[1]]), f"{file.name} col 1 is not numeric"


def test_f12_02_multi_feature_availability(sample_datasets_dir: Path):
    """F12: Assert at least 2 datasets per algorithm have >= 3 feature columns."""
    for folder in ["Linear Regression", "Logistic Regression", "Decision Tree", "KNN", "Naive Bayes"]:
        csvs = list((sample_datasets_dir / folder).glob("*.csv"))
        multi_feature = [f for f in csvs if len(pd.read_csv(f).columns) >= 4]
        assert len(multi_feature) >= 2, f"Folder {folder} has only {len(multi_feature)} multi-feature datasets"


def test_f12_03_target_in_last_column(sample_datasets_dir: Path):
    """F12: Assert target column is strictly placed at cols[-1] in all 20 datasets."""
    for folder in ["Linear Regression", "Logistic Regression", "Decision Tree", "KNN", "Naive Bayes"]:
        for file in (sample_datasets_dir / folder).glob("*.csv"):
            df = pd.read_csv(file)
            target = df.columns[-1]
            assert not target.startswith("unnamed"), f"{file.name} has unnamed target"
            assert len(target) > 0


def test_f12_04_target_type_compatibility(sample_datasets_dir: Path):
    """F12: Target is continuous for Linear Regression, discrete for classification."""
    # Linear Regression target must be numeric continuous with high unique count
    for file in (sample_datasets_dir / "Linear Regression").glob("*.csv"):
        df = pd.read_csv(file)
        target = df.columns[-1]
        assert pd.api.types.is_numeric_dtype(df[target])
        assert df[target].nunique() > 10

    # Classification algorithms have 2 to 5 classes
    for folder in ["Logistic Regression", "Decision Tree", "KNN", "Naive Bayes"]:
        for file in (sample_datasets_dir / folder).glob("*.csv"):
            df = pd.read_csv(file)
            target = df.columns[-1]
            assert 2 <= df[target].nunique() <= 5, f"{file.name} has {df[target].nunique()} classes"


def test_f12_05_column_headers_clean_snake_case(sample_datasets_dir: Path):
    """F12: Assert all column headers across all 20 datasets match ^[a-z][a-z0-9_]*$."""
    pattern = re.compile(r'^[a-z][a-z0-9_]*$')
    for folder in ["Linear Regression", "Logistic Regression", "Decision Tree", "KNN", "Naive Bayes"]:
        for file in (sample_datasets_dir / folder).glob("*.csv"):
            df = pd.read_csv(file)
            for col in df.columns:
                assert pattern.match(col), f"{file.name} col '{col}' does not match snake_case identifier"
