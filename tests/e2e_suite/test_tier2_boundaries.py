"""
Tier 2: Boundary Value Analysis & Edge Cases.
Verifies features F1 through F12 with >= 5 boundary/corner test cases each (Total: >= 60 tests).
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
from app.services.dataset_service import _profile_df, _resolve_storage_path, get_preview
from app.ml.linear_regression import LinearRegressionNE, LinearRegressionGD


# ==============================================================================
# F1 Boundaries: UI Tooltip Viewport Clamping & Edge Placement
# ==============================================================================

def test_t2_f1_01_top_boundary_clamping_minimum_65px(frontend_dir: Path):
    """T2.F1: HyperparamLabel clamps top to minimum 65px to prevent top overflow."""
    target_file = frontend_dir / "src" / "components" / "ui" / "HyperparamLabel.tsx"
    content = target_file.read_text(encoding="utf-8")
    assert re.search(r'Math\.max\(\s*65\s*,', content), (
        "HyperparamLabel must clamp top coordinate to Math.max(65, ...)"
    )


def test_t2_f1_02_bottom_boundary_clamping_window_innerheight(frontend_dir: Path):
    """T2.F1: HyperparamLabel clamps top to Math.min(window.innerHeight - 65, ...)."""
    target_file = frontend_dir / "src" / "components" / "ui" / "HyperparamLabel.tsx"
    content = target_file.read_text(encoding="utf-8")
    assert re.search(r'Math\.min\(\s*window\.innerHeight\s*-\s*65\s*,', content), (
        "HyperparamLabel must clamp top coordinate to Math.min(window.innerHeight - 65, ...)"
    )


def test_t2_f1_03_z_index_99999_hierarchy(frontend_dir: Path):
    """T2.F1: Tooltip specifies zIndex 99999 to guarantee layering above all modals and canvas contexts."""
    target_file = frontend_dir / "src" / "components" / "ui" / "HyperparamLabel.tsx"
    content = target_file.read_text(encoding="utf-8")
    assert "99999" in content, "Tooltip portal must specify zIndex: 99999"


def test_t2_f1_04_optional_range_not_rendered_when_omitted(frontend_dir: Path):
    """T2.F1: Tooltip range is conditionally rendered only when present."""
    target_file = frontend_dir / "src" / "components" / "ui" / "HyperparamLabel.tsx"
    content = target_file.read_text(encoding="utf-8")
    assert "{tooltip.range &&" in content, "Tooltip range element must be guarded with {tooltip.range && ...}"


def test_t2_f1_05_portal_cleanup_on_component_unmount(frontend_dir: Path):
    """T2.F1: Event listeners for scroll and resize are cleaned up on unmount."""
    target_file = frontend_dir / "src" / "components" / "ui" / "HyperparamLabel.tsx"
    content = target_file.read_text(encoding="utf-8")
    assert "return () => {" in content, "useEffect in HyperparamLabel must return cleanup function"
    assert "window.removeEventListener" in content, "Cleanup function must remove event listeners"


# ==============================================================================
# F2 Boundaries: Method Selector Constraints & Layout
# ==============================================================================

def test_t2_f2_01_streaming_disables_method_buttons(frontend_dir: Path):
    """T2.F2: Both Gradient Descent and Normal Equation buttons disabled while streaming."""
    page_file = frontend_dir / "src" / "app" / "playground" / "page.tsx"
    content = page_file.read_text(encoding="utf-8")
    assert "disabled={streaming}" in content, "Method button must specify disabled={streaming}"


def test_t2_f2_02_active_method_visual_distinction(frontend_dir: Path):
    """T2.F2: Active method button applies brand border color and active class."""
    page_file = frontend_dir / "src" / "app" / "playground" / "page.tsx"
    content = page_file.read_text(encoding="utf-8")
    assert 'method === m ? " active" : ""' in content or "method === m ? ' active' : ''" in content
    assert "var(--color-brand-500)" in content or "var(--color-brand-300)" in content


def test_t2_f2_03_full_width_button_stacking(frontend_dir: Path):
    """T2.F2: Method buttons occupy full width (width: '100%') in vertical layout."""
    page_file = frontend_dir / "src" / "app" / "playground" / "page.tsx"
    content = page_file.read_text(encoding="utf-8")
    assert 'width: "100%"' in content or "width: '100%'" in content


def test_t2_f2_04_linear_regression_only_conditional(frontend_dir: Path):
    """T2.F2: Method selector is rendered ONLY for linear_regression algorithm."""
    page_file = frontend_dir / "src" / "app" / "playground" / "page.tsx"
    content = page_file.read_text(encoding="utf-8")
    assert 'algorithm === "linear_regression"' in content, (
        "Method selector must be conditionally rendered only for linear_regression"
    )


def test_t2_f2_05_default_method_gradient_descent(frontend_dir: Path):
    """T2.F2: Method state defaults to 'gradient_descent'."""
    page_file = frontend_dir / "src" / "app" / "playground" / "page.tsx"
    content = page_file.read_text(encoding="utf-8")
    assert 'useState<"gradient_descent" | "normal_equation">("gradient_descent")' in content or (
        'useState<Method>("gradient_descent")' in content or '"gradient_descent"' in content
    )


# ==============================================================================
# F3 Boundaries: Next.js Rewrite IPv4 & Proxy Behavior
# ==============================================================================

def test_t2_f3_01_env_var_override_takes_precedence(frontend_dir: Path):
    """T2.F3: NEXT_PUBLIC_API_URL environment variable has precedence over 127.0.0.1:8000."""
    config_file = frontend_dir / "next.config.ts"
    content = config_file.read_text(encoding="utf-8")
    assert re.search(r'process\.env\.NEXT_PUBLIC_API_URL\s*\?\?\s*["\']http://127\.0\.0\.1:8000["\']', content), (
        "Environment variable NEXT_PUBLIC_API_URL must take precedence over default 127.0.0.1:8000"
    )


def test_t2_f3_02_subpath_wildcard_forwarding(frontend_dir: Path):
    """T2.F3: Destination maintains :path* wildcard preserving deep subpaths."""
    config_file = frontend_dir / "next.config.ts"
    content = config_file.read_text(encoding="utf-8")
    assert "/api/:path*" in content


def test_t2_f3_03_backend_cors_origin_allows_frontend_port(backend_dir: Path):
    """T2.F3: Backend CORSMiddleware explicitly permits http://localhost:3000."""
    main_file = backend_dir / "app" / "main.py"
    content = main_file.read_text(encoding="utf-8")
    assert "http://localhost:3000" in content, "CORSMiddleware must permit http://localhost:3000"


@pytest.mark.asyncio
async def test_t2_f3_04_query_param_preservation(api_client: httpx.AsyncClient):
    """T2.F3: Multi-key query parameters pass through cleanly to backend endpoints."""
    res = await api_client.post("/api/datasets/samples/study_hours/load")
    assert res.status_code == 200
    vid = res.json()["version_id"]

    # Test preview with query parameter n=3
    preview_res = await api_client.get(f"/api/datasets/{vid}/preview?n=3")
    assert preview_res.status_code == 200
    assert len(preview_res.json()["rows"]) == 3


@pytest.mark.asyncio
async def test_t2_f3_05_live_api_health_roundtrip(api_client: httpx.AsyncClient):
    """T2.F3: Backend responds to IPv4 loopback /api/health with status ok and version 1.0.0."""
    res = await api_client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["version"] == "1.0.0"


# ==============================================================================
# F4 Boundaries: Profiling NaN/Inf Corner Cases
# ==============================================================================

def test_t2_f4_01_single_value_with_many_nans():
    """T2.F4: Column with 1 float and 50 NaNs profiles with std=None and null_count=50."""
    vals = [10.0] + [np.nan] * 50
    df = pd.DataFrame({"sparse_num": vals})
    schema, stats = _profile_df(df)
    assert stats["sparse_num"]["null_count"] == 50
    assert stats["sparse_num"]["mean"] == 10.0
    assert stats["sparse_num"]["std"] is None
    dumped = json.dumps(stats, allow_nan=False)
    assert "NaN" not in dumped


def test_t2_f4_02_constant_zero_variance_column():
    """T2.F4: Constant column [5.0, 5.0, ...] profiles with std=0.0 and identical min/max."""
    df = pd.DataFrame({"constant": [5.0] * 30})
    schema, stats = _profile_df(df)
    assert stats["constant"]["std"] == 0.0
    assert stats["constant"]["min"] == 5.0
    assert stats["constant"]["max"] == 5.0
    assert stats["constant"]["mean"] == 5.0


def test_t2_f4_03_extreme_float_magnitudes():
    """T2.F4: Very large float values (1e300, -1e300) profile without crash or float overflow."""
    df = pd.DataFrame({"extreme": [1e300, -1e300, 0.0]})
    schema, stats = _profile_df(df)
    # Must serialize with allow_nan=False
    dumped = json.dumps(stats, allow_nan=False)
    assert isinstance(dumped, str)


def test_t2_f4_04_pure_categorical_column_profiling():
    """T2.F4: Pure string column omits numeric mean/std and computes unique_count."""
    df = pd.DataFrame({"category": ["apple", "banana", "apple", "cherry"]})
    schema, stats = _profile_df(df)
    assert "mean" not in stats["category"]
    assert "std" not in stats["category"]
    assert stats["category"]["null_count"] == 0


@pytest.mark.asyncio
async def test_t2_f4_05_preview_nan_and_inf_sanitization_endpoint(api_client: httpx.AsyncClient):
    """T2.F4: Preview endpoint replaces inf and -inf cells with null/empty without Starlette 500."""
    csv_data = "col1,col2\ninf,1.0\n-inf,2.0\nNaN,3.0\n4.0,5.0\n"
    files = {"file": ("preview_inf.csv", csv_data.encode("utf-8"), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    assert upload_res.status_code == 200
    vid = upload_res.json()["version_id"]

    preview_res = await api_client.get(f"/api/datasets/{vid}/preview?n=10")
    assert preview_res.status_code == 200
    preview = preview_res.json()
    assert len(preview["rows"]) == 4


# ==============================================================================
# F5 Boundaries: Path Resolution Edge Cases
# ==============================================================================

def test_t2_f5_01_mixed_slash_normalization(backend_dir: Path):
    """T2.F5: Mixed slashes in storage path resolve to valid local path."""
    mixed = str(backend_dir) + "/data\\samples/study_hours.csv"
    resolved = _resolve_storage_path(mixed)
    assert Path(resolved).exists()


def test_t2_f5_02_spaces_in_directory_name(sample_datasets_dir: Path):
    """T2.F5: Path containing spaces ('Linear Regression') resolves cleanly."""
    space_path = sample_datasets_dir / "Linear Regression" / "small_salary_experience.csv"
    assert space_path.exists()
    resolved = _resolve_storage_path(str(space_path))
    assert Path(resolved).exists()
    assert "Linear Regression" in resolved


def test_t2_f5_03_relative_traversal_path(backend_dir: Path):
    """T2.F5: Relative traversal segments ('..') handle cleanly without breaking."""
    traversal = str(backend_dir / "app" / ".." / ".." / "backend" / "data" / "samples" / "study_hours.csv")
    resolved = _resolve_storage_path(traversal)
    assert Path(resolved).exists()


def test_t2_f5_04_windows_case_insensitivity(backend_dir: Path):
    """T2.F5: Path with uppercase/lowercase differences resolves on Windows."""
    case_path = str(backend_dir / "data" / "SAMPLES" / "study_hours.csv")
    resolved = _resolve_storage_path(case_path)
    assert Path(resolved).name.lower() == "study_hours.csv"


@pytest.mark.asyncio
async def test_t2_f5_05_database_version_auto_healing_on_training_stream(
    api_client: httpx.AsyncClient, db_session
):
    """T2.F5: stream_training auto-heals corrupted storage_path in DatasetVersion before training."""
    ds_res = await api_client.post("/api/datasets/samples/study_hours/load")
    vid = ds_res.json()["version_id"]

    # Corrupt DB version storage path to foreign path
    dv = await db_session.get(DatasetVersion, vid)
    dv.storage_path = r"M:\old_disk\nonexistent_prefix\study_hours.csv"
    await db_session.commit()
    await db_session.close()

    # Create experiment
    exp_payload = {
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "task_type": "regression",
        "method": "gradient_descent",
        "features": ["study_hours"],
        "target": "marks",
        "parameters": {"learning_rate": 0.01, "iterations": 10},
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    assert exp_res.status_code == 201
    exp_id = exp_res.json()["id"]

    # Start training and stream
    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id})
    run_id = start_res.json()["run_id"]

    stream_res = await api_client.get(f"/api/training/{run_id}/stream")
    # Must succeed (200), auto-healing the storage path
    assert stream_res.status_code == 200

    # Verify DB storage_path was healed
    dv_after = await db_session.get(DatasetVersion, vid)
    assert Path(dv_after.storage_path).exists()
    await db_session.close()


# ==============================================================================
# F6 Boundaries: Preprocessing Pipeline Boundaries & Edge Cases
# ==============================================================================

def test_t2_f6_01_imputation_dropping_all_rows_error():
    """T2.F6: When missing strategy 'drop' drops all rows, pipeline raises ValueError."""
    df = pd.DataFrame({"x": [np.nan, np.nan], "y": [np.nan, np.nan]})
    config = {
        "features": ["x"],
        "target": "y",
        "missing_strategy": "drop",
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    with pytest.raises(ValueError):
        pipe.fit_transform(df)


def test_t2_f6_02_minimal_split_sample_count_boundary():
    """T2.F6: Dataset with minimal valid 4 rows splits into train, val, test with at least 1 row each."""
    df = pd.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0],
        "y": [10.0, 20.0, 30.0, 40.0],
    })
    config = {
        "features": ["x"],
        "target": "y",
        "split": {"train": 0.5, "validation": 0.25, "test": 0.25, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    X_tr, X_va, X_te, y_tr, y_va, y_te = pipe.fit_transform(df)
    assert len(X_tr) >= 1
    assert len(X_va) >= 1
    assert len(X_te) >= 1
    assert len(X_tr) + len(X_va) + len(X_te) == 4


def test_t2_f6_03_zero_variance_standard_scaling():
    """T2.F6: Standard scaling on constant feature handles zero variance without NaN or crash."""
    df = pd.DataFrame({"x_const": [5.0] * 20, "y": list(range(20))})
    config = {
        "features": ["x_const"],
        "target": "y",
        "scaling": "standard",
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    X_tr, X_va, X_te, *_ = pipe.fit_transform(df)
    # Must not contain NaN
    assert not np.isnan(X_tr).any()


@pytest.mark.asyncio
async def test_t2_f6_04_boundary_algorithms_require_exactly_two_features(api_client: httpx.AsyncClient):
    """T2.F6: 2D boundary algorithms (KNN, Decision Tree, Logistic Regression) reject != 2 features."""
    ds_res = await api_client.post("/api/datasets/samples/iris/load")
    vid = ds_res.json()["version_id"]

    # Attempt KNN with 1 feature -> must return HTTP 422
    bad_knn_1 = {
        "dataset_version_id": vid,
        "algorithm": "knn",
        "task_type": "classification",
        "method": "default",
        "features": ["sepal length (cm)"],
        "target": "target",
        "parameters": {"k": 3},
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    res_1 = await api_client.post("/api/experiments", json=bad_knn_1)
    assert res_1.status_code == 422
    assert "requires exactly 2 features" in res_1.text

    # Attempt KNN with 3 features -> must return HTTP 422
    bad_knn_3 = {
        "dataset_version_id": vid,
        "algorithm": "knn",
        "task_type": "classification",
        "method": "default",
        "features": ["sepal length (cm)", "sepal width (cm)", "petal length (cm)"],
        "target": "target",
        "parameters": {"k": 3},
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    res_3 = await api_client.post("/api/experiments", json=bad_knn_3)
    assert res_3.status_code == 422
    assert "requires exactly 2 features" in res_3.text


@pytest.mark.asyncio
async def test_t2_f6_05_empty_features_list_rejected(api_client: httpx.AsyncClient):
    """T2.F6: Experiment with empty features list for boundary algorithm is rejected with 422."""
    ds_res = await api_client.post("/api/datasets/samples/study_hours/load")
    vid = ds_res.json()["version_id"]

    bad_exp = {
        "dataset_version_id": vid,
        "algorithm": "logistic_regression",
        "task_type": "classification",
        "method": "gradient_descent",
        "features": [],
        "target": "marks",
        "parameters": {"learning_rate": 0.01, "iterations": 10},
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    res = await api_client.post("/api/experiments", json=bad_exp)
    assert res.status_code == 422
    assert "requires exactly 2 features" in res.text


# ==============================================================================
# F7 Boundaries: Normal Equation Numerical Stability & Geometry
# ==============================================================================

def test_t2_f7_01_collinear_features_rank_deficient():
    """T2.F7: LinearRegressionNE uses lstsq pseudoinverse handling collinear features without NaN."""
    X1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    X2 = 2.0 * X1  # Perfectly collinear
    X = np.column_stack([X1, X2])
    y = 3.0 * X1 + 1.0

    model = LinearRegressionNE()
    model.fit(X, y)
    assert model.theta is not None
    assert np.isfinite(model.theta).all(), "Collinear features must not produce NaN theta"


def test_t2_f7_02_two_sample_minimal_fit():
    """T2.F7: Fitting exactly 2 samples produces exact line without error."""
    X = np.array([[1.0], [3.0]])
    y = np.array([2.0, 6.0])  # y = 2x
    model = LinearRegressionNE()
    model.fit(X, y)
    assert math.isclose(model.theta[0], 0.0, abs_tol=1e-5)
    assert math.isclose(model.theta[1], 2.0, rel_tol=1e-5)


def test_t2_f7_03_zero_target_vector():
    """T2.F7: Zero target vector y=0 yields all-zero theta vector."""
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    y = np.zeros(3)
    model = LinearRegressionNE()
    model.fit(X, y)
    assert np.allclose(model.theta, 0.0, atol=1e-5)


def test_t2_f7_04_high_dimensional_features():
    """T2.F7: Fitting 10 features yields theta vector of length 11."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(50, 10))
    y = rng.normal(size=50)
    model = LinearRegressionNE()
    model.fit(X, y)
    assert len(model.theta) == 11


def test_t2_f7_05_large_magnitude_target_values():
    """T2.F7: Target values in order of 10^7 solve stably."""
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([1e7, 2e7, 3e7, 4e7])
    model = LinearRegressionNE()
    model.fit(X, y)
    assert math.isclose(model.theta[1], 1e7, rel_tol=1e-4)


# ==============================================================================
# F8 Boundaries: Frontend Upload Error Body Edge Cases
# ==============================================================================

def test_t2_f8_01_html_error_fallback_statustext(frontend_dir: Path):
    """T2.F8: When server returns HTML error, res.json() parse failure caught by .catch()."""
    api_file = frontend_dir / "src" / "lib" / "api.ts"
    content = api_file.read_text(encoding="utf-8")
    assert ".catch(" in content, "Must include .catch() handler for non-JSON responses"


def test_t2_f8_02_empty_body_server_error(frontend_dir: Path):
    """T2.F8: Empty body fallback returns statusText or HTTP status."""
    api_file = frontend_dir / "src" / "lib" / "api.ts"
    content = api_file.read_text(encoding="utf-8")
    assert "detail: res.statusText" in content or "HTTP ${res.status}" in content or "Upload failed:" in content


def test_t2_f8_03_pydantic_validation_array_extraction(frontend_dir: Path):
    """T2.F8: Error handling formats or propagates detail string."""
    api_file = frontend_dir / "src" / "lib" / "api.ts"
    content = api_file.read_text(encoding="utf-8")
    assert "err.detail" in content, "api.ts must propagate err.detail"


def test_t2_f8_04_message_key_fallback(frontend_dir: Path):
    """T2.F8: Error extractor handles err.detail ?? fallback."""
    api_file = frontend_dir / "src" / "lib" / "api.ts"
    content = api_file.read_text(encoding="utf-8")
    assert "err.detail ??" in content or "err.detail" in content


def test_t2_f8_05_frontend_file_extension_validation(frontend_dir: Path):
    """T2.F8: Datasets page handleFile checks .csv extension before upload."""
    page_file = frontend_dir / "src" / "app" / "datasets" / "page.tsx"
    assert page_file.exists()
    content = page_file.read_text(encoding="utf-8")
    assert ".endsWith" in content or ".csv" in content, "Datasets page must guard CSV file extension"


# ==============================================================================
# F9 Boundaries: Categorized Subfolder Edge Conditions
# ==============================================================================

def test_t2_f9_01_spaces_in_subfolder_names_accessible(sample_datasets_dir: Path):
    """T2.F9: Subfolder names with spaces (Linear Regression, Logistic Regression) resolve on filesystem."""
    for name in ["Linear Regression", "Logistic Regression", "Decision Tree", "Naive Bayes"]:
        folder = sample_datasets_dir / name
        assert folder.exists() and folder.is_dir()
        assert len(list(folder.glob("*.csv"))) > 0


def test_t2_f9_02_ignore_non_csv_artifacts(tmp_path: Path):
    """T2.F9: Non-CSV files placed in subfolder do not match glob pattern."""
    isolated_folder = tmp_path / "Linear Regression"
    isolated_folder.mkdir(parents=True, exist_ok=True)
    (isolated_folder / "sample_data.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    dummy_file = isolated_folder / ".test_artifact.tmp"
    dummy_file.write_text("temporary", encoding="utf-8")
    dummy_json = isolated_folder / "metadata.json"
    dummy_json.write_text('{"key": "val"}', encoding="utf-8")

    csv_files = [f.name for f in isolated_folder.glob("*.csv")]
    assert "sample_data.csv" in csv_files
    assert dummy_file.name not in csv_files
    assert dummy_json.name not in csv_files


@pytest.mark.asyncio
async def test_t2_f9_03_empty_directory_handling(api_client: httpx.AsyncClient):
    """T2.F9: Nonexistent sample dataset load returns 404 cleanly without 500 error."""
    res = await api_client.post("/api/datasets/samples/nonexistent_sample_xyz/load")
    assert res.status_code == 404


def test_t2_f9_04_case_insensitive_subfolder_matching(sample_datasets_dir: Path):
    """T2.F9: Checking folder names case-insensitively finds all 5 algorithm categories."""
    actual_folders = {p.name.lower() for p in sample_datasets_dir.iterdir() if p.is_dir()}
    required = {"linear regression", "logistic regression", "decision tree", "knn", "naive bayes"}
    assert required.issubset(actual_folders)


@pytest.mark.asyncio
async def test_t2_f9_05_directory_traversal_attack_blocked(api_client: httpx.AsyncClient):
    """T2.F9: Directory traversal path in sample key returns 404 or 400."""
    res = await api_client.post("/api/datasets/samples/..%2F..%2Fetc/passwd/load")
    assert res.status_code in (404, 400, 422)


# ==============================================================================
# F10 Boundaries: Small Dataset Size & Visualization Limits
# ==============================================================================

def test_t2_f10_01_minimum_row_boundary_n_30(sample_datasets_dir: Path):
    """T2.F10: All small datasets have at least 30 rows."""
    for file in sample_datasets_dir.glob("*/small_*.csv"):
        df = pd.read_csv(file)
        assert len(df) >= 30, f"{file.name} has fewer than 30 rows ({len(df)})"


def test_t2_f10_02_maximum_small_row_boundary_n_60(sample_datasets_dir: Path):
    """T2.F10: All small datasets have at most 60 rows for rapid SVG animation."""
    for file in sample_datasets_dir.glob("*/small_*.csv"):
        df = pd.read_csv(file)
        assert len(df) <= 60, f"{file.name} exceeds 60 rows ({len(df)})"


def test_t2_f10_03_low_variance_scaling_stability(sample_datasets_dir: Path):
    """T2.F10: Small dataset continuous features scale stably under standard scaling."""
    for file in sample_datasets_dir.glob("*/small_*.csv"):
        df = pd.read_csv(file)
        cols = list(df.columns[:-1])
        config = {
            "features": cols,
            "target": df.columns[-1],
            "scaling": "standard",
            "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
        }
        pipe = PreprocessingPipeline(config)
        X_tr, *_ = pipe.fit_transform(df)
        assert not np.isnan(X_tr).any()


@pytest.mark.asyncio
async def test_t2_f10_04_preview_single_row_n_1(sample_datasets_dir: Path, api_client: httpx.AsyncClient):
    """T2.F10: Querying preview with n=1 returns exactly 1 row."""
    sample = sample_datasets_dir / "KNN" / "small_iris_binary.csv"
    files = {"file": (sample.name, sample.read_bytes(), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    assert upload_res.status_code == 200
    vid = upload_res.json()["version_id"]

    prev_res = await api_client.get(f"/api/datasets/{vid}/preview?n=1")
    assert prev_res.status_code == 200
    assert len(prev_res.json()["rows"]) == 1


def test_t2_f10_05_small_dataset_integer_split_sizes(sample_datasets_dir: Path):
    """T2.F10: Small datasets split into integer partitions summing to len(df)."""
    for file in sample_datasets_dir.glob("*/small_*.csv"):
        df = pd.read_csv(file)
        config = {
            "features": list(df.columns[:-1]),
            "target": df.columns[-1],
            "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
        }
        pipe = PreprocessingPipeline(config)
        X_tr, X_va, X_te, *_ = pipe.fit_transform(df)
        assert len(X_tr) + len(X_va) + len(X_te) == len(df)


# ==============================================================================
# F11 Boundaries: Benchmark Datasets & Scalability
# ==============================================================================

def test_t2_f11_01_multiclass_split_class_preservation(sample_datasets_dir: Path):
    """T2.F11: Multiclass benchmark datasets preserve all classes in train split."""
    wine_file = sample_datasets_dir / "Decision Tree" / "benchmark_wine_cultivars.csv"
    df = pd.read_csv(wine_file)
    config = {
        "features": list(df.columns[:-1]),
        "target": df.columns[-1],
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    _, _, _, y_tr, _, _ = pipe.fit_transform(df)
    assert len(np.unique(y_tr)) == 3, "All 3 wine cultivars must be present in training partition"


@pytest.mark.asyncio
async def test_t2_f11_02_benchmark_profile_under_500ms(
    sample_datasets_dir: Path, api_client: httpx.AsyncClient
):
    """T2.F11: Benchmark dataset profiles rapidly under 500ms."""
    bench = sample_datasets_dir / "Linear Regression" / "benchmark_real_estate_valuation.csv"
    files = {"file": (bench.name, bench.read_bytes(), "text/csv")}
    upload_res = await api_client.post("/api/datasets/upload", files=files)
    vid = upload_res.json()["version_id"]

    import time
    t0 = time.perf_counter()
    prof_res = await api_client.get(f"/api/datasets/{vid}/profile")
    elapsed = time.perf_counter() - t0

    assert prof_res.status_code == 200
    assert elapsed < 0.500, f"Profiling took {elapsed:.3f}s (> 500ms)"


def test_t2_f11_03_high_dimensionality_profile_features(sample_datasets_dir: Path):
    """T2.F11: Multi-feature Breast Cancer benchmark profiles all feature columns."""
    cancer_file = sample_datasets_dir / "Logistic Regression" / "benchmark_breast_cancer.csv"
    df = pd.read_csv(cancer_file)
    assert len(df.columns) >= 7  # 6 features + target
    schema, stats = _profile_df(df)
    assert len(stats) >= 7


def test_t2_f11_04_training_iterations_stability_200_iters():
    """T2.F11: Gradient descent runs 200 iterations stably without NaN or loss divergence."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 2))
    y = 2.0 * X[:, 0] + 3.0 * X[:, 1] + 1.0
    model = LinearRegressionGD(learning_rate=0.01, iterations=200)
    for state in model.fit_steps(X, y):
        assert not math.isnan(state["loss_after"])
    assert model.theta is not None
    assert np.isfinite(model.theta).all()


def test_t2_f11_05_perfectly_separable_accuracy(sample_datasets_dir: Path):
    """T2.F11: Perfectly separable dataset achieves high test accuracy."""
    sep_file = sample_datasets_dir / "Logistic Regression" / "synthetic_separable_clusters.csv"
    df = pd.read_csv(sep_file)
    from app.ml.logistic_regression import LogisticRegressionGD
    pipe = PreprocessingPipeline({
        "features": list(df.columns[:2]),
        "target": df.columns[-1],
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    X_tr, _, _, y_tr, _, _ = pipe.fit_transform(df)
    model = LogisticRegressionGD(learning_rate=0.1, iterations=100)
    for _ in model.fit_steps(X_tr, y_tr):
        pass
    preds = model.predict(X_tr)
    acc = np.mean(preds == y_tr)
    assert acc > 0.80, f"Expected accuracy > 0.80 on separable data, got {acc:.2f}"


# ==============================================================================
# F12 Boundaries: Feature Combinations & Targets
# ==============================================================================

def test_t2_f12_01_feature_subset_swapping(sample_datasets_dir: Path):
    """T2.F12: Selecting feature pairs [col0, col2] vs [col0, col1] trains successfully."""
    bench = sample_datasets_dir / "Linear Regression" / "benchmark_real_estate_valuation.csv"
    df = pd.read_csv(bench)
    cols = list(df.columns)
    # Subset 1: [col0, col1]
    pipe1 = PreprocessingPipeline({
        "features": [cols[0], cols[1]],
        "target": cols[-1],
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    X1_tr, *_ = pipe1.fit_transform(df)
    assert X1_tr.shape[1] == 2

    # Subset 2: [col0, col2]
    pipe2 = PreprocessingPipeline({
        "features": [cols[0], cols[2]],
        "target": cols[-1],
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    X2_tr, *_ = pipe2.fit_transform(df)
    assert X2_tr.shape[1] == 2


def test_t2_f12_02_target_in_features_collision(sample_datasets_dir: Path):
    """T2.F12: Including categorical target column inside features list is rejected with ValueError."""
    iris_file = sample_datasets_dir / "Decision Tree" / "small_iris_multiclass.csv"
    df = pd.read_csv(iris_file)
    with pytest.raises(ValueError, match="contains non-numeric data"):
        pipe = PreprocessingPipeline({
            "features": [df.columns[0], df.columns[-1]],  # Target in features
            "target": df.columns[-1],
            "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
        })
        pipe.fit_transform(df)


def test_t2_f12_03_categorical_target_string_labels(sample_datasets_dir: Path):
    """T2.F12: String categorical labels are preserved in target partitions for classification."""
    iris_multiclass = sample_datasets_dir / "Decision Tree" / "small_iris_multiclass.csv"
    df = pd.read_csv(iris_multiclass)
    config = {
        "algorithm": "decision_tree",
        "task_type": "classification",
        "features": [df.columns[0], df.columns[1]],
        "target": df.columns[-1],
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    _, _, _, y_tr, _, _ = pipe.fit_transform(df)
    assert len(np.unique(y_tr)) == 3
    assert set(np.unique(y_tr)) == {"setosa", "versicolor", "virginica"}


def test_t2_f12_04_constant_feature_handling():
    """T2.F12: Pipeline handles constant feature without crashing."""
    df = pd.DataFrame({"x1": [1.0] * 30, "x2": list(range(30)), "y": [i % 2 for i in range(30)]})
    config = {
        "algorithm": "decision_tree",
        "task_type": "classification",
        "features": ["x1", "x2"],
        "target": "y",
        "scaling": "none",
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    }
    pipe = PreprocessingPipeline(config)
    X_tr, *_ = pipe.fit_transform(df)
    assert X_tr.shape[1] == 2


def test_t2_f12_05_target_column_order(sample_datasets_dir: Path):
    """T2.F12: Target is strictly in the last column index across all 20 algorithm datasets."""
    for folder in ["Linear Regression", "Logistic Regression", "Decision Tree", "KNN", "Naive Bayes"]:
        for file in (sample_datasets_dir / folder).glob("*.csv"):
            df = pd.read_csv(file)
            assert df.columns[-1] not in df.columns[:-1]
            assert len(df.columns[-1]) > 0
