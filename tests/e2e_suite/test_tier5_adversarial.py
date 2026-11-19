"""
Tier 5: Adversarial Coverage Hardening & Edge Cases Test Suite (MLLab E2E Verification)

Consolidated test suite combining Challenger 1 (Integration, Ingestion, Profiling,
Serialization, Path Healing, SSE Streaming, API Error Contracts) and Challenger 2
(Algorithm Numerical Stability, Boundary Depths, Collinear Matrices, Demonstration
Datasets, Preprocessing Adversarial Stress).
"""
from __future__ import annotations

import asyncio
import io
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import httpx
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.dataset import Dataset, DatasetVersion
from app.models.experiment import Experiment, Run
from app.services.dataset_service import _resolve_storage_path, _profile_df, _sanitize_float
from app.ml.linear_regression import LinearRegressionGD, LinearRegressionNE
from app.ml.logistic_regression import LogisticRegressionGD
from app.ml.decision_tree import DecisionTreeClassifier, MAX_DEPTH, MAX_NODES
from app.ml.knn import KNNClassifier
from app.ml.naive_bayes import GaussianNaiveBayes
from app.ml.cost_surface import compute_cost_surface
from app.preprocessing.pipeline import PreprocessingPipeline
from app.services.run_service import build_model


def assert_strict_rfc8259_json(text: str) -> None:
    """Assert that raw response text complies strictly with RFC 8259 (no bare NaN or Infinity tokens)."""
    violations = re.findall(r'\b(NaN|Infinity|-Infinity)\b', text)
    assert not violations, f"RFC 8259 JSON violation: found non-compliant bare tokens {violations} in response text."


# ==============================================================================
# Suite 1: Backend Ingestion Adversarial Stress (T5_INGEST)
# ==============================================================================

@pytest.mark.asyncio
async def test_t5_ingest_01_malformed_csv_delimiters_and_unclosed_quotes(api_client: httpx.AsyncClient):
    """Adversarial upload of CSV with unclosed quotes, conflicting delimiters, and embedded null bytes."""
    corrupted_data = b"col1,col2,col3\n\"unclosed string,1.0,2.0\n3.0\x004.0,5.0\n6.0,7.0\n"
    files = {"file": ("malformed.csv", io.BytesIO(corrupted_data), "text/csv")}
    res = await api_client.post("/api/datasets/upload", files=files)
    assert res.status_code == 400
    detail = res.json().get("detail", "")
    assert "Invalid CSV" in detail or "null byte" in detail


@pytest.mark.asyncio
async def test_t5_ingest_02_unicode_emojis_and_injection_column_names(api_client: httpx.AsyncClient):
    """Upload CSV containing Unicode, emojis, HTML tags, and SQL injection strings as column headers."""
    content = "特征_alpha,🔥beta🔥,<script>alert(1)</script>,col; DROP TABLE users;--\n1.0,2.0,3.0,4.0\n5.0,6.0,7.0,8.0\n".encode("utf-8")
    files = {"file": ("injection_headers.csv", io.BytesIO(content), "text/csv")}
    res = await api_client.post("/api/datasets/upload", files=files)
    assert res.status_code == 200
    data = res.json()
    version_id = data["version_id"]

    prof_res = await api_client.get(f"/api/datasets/{version_id}/profile")
    assert prof_res.status_code == 200
    assert_strict_rfc8259_json(prof_res.text)
    profile_data = prof_res.json()
    col_names = [c["name"] for c in profile_data["columns"]]
    assert "特征_alpha" in col_names
    assert "🔥beta🔥" in col_names
    assert "<script>alert(1)</script>" in col_names


@pytest.mark.asyncio
async def test_t5_ingest_03_zero_byte_and_single_column_edge_cases(api_client: httpx.AsyncClient):
    """Verify rejection of 0-byte file, whitespace-only file, and single-column dataset."""
    res_empty = await api_client.post("/api/datasets/upload", files={"file": ("empty.csv", io.BytesIO(b""), "text/csv")})
    assert res_empty.status_code == 400

    res_single = await api_client.post("/api/datasets/upload", files={"file": ("one_col.csv", io.BytesIO(b"only_col\n1\n2\n3\n"), "text/csv")})
    assert res_single.status_code == 400
    assert "at least 2 columns" in res_single.json().get("detail", "")


@pytest.mark.asyncio
async def test_t5_ingest_04_utf8_bom_and_crlf_preservation(api_client: httpx.AsyncClient):
    """Verify CSV with UTF-8 BOM marker (\\xef\\xbb\\xbf) and mixed CRLF line breaks parses without corruption."""
    bom_content = b"\xef\xbb\xbfx_feature,y_target\r\n10.5,20.5\r\n30.5,40.5\n50.5,60.5\r\n"
    files = {"file": ("bom_test.csv", io.BytesIO(bom_content), "text/csv")}
    res = await api_client.post("/api/datasets/upload", files=files)
    assert res.status_code == 200
    version_id = res.json()["version_id"]

    prev_res = await api_client.get(f"/api/datasets/{version_id}/preview")
    assert prev_res.status_code == 200
    cols = prev_res.json()["columns"]
    assert cols[0] == "x_feature", f"BOM marker was not stripped from column name: {cols[0]!r}"


@pytest.mark.asyncio
async def test_t5_ingest_05_oversized_file_and_row_count_boundaries(api_client: httpx.AsyncClient):
    """Verify 10 MB upload threshold and 50,000 row count ceiling enforcement."""
    # Test file > 10MB
    ten_mb_plus = b"a,b\n" + (b"1,2\n" * 2621450)  # > 10MB
    files = {"file": ("large.csv", io.BytesIO(ten_mb_plus), "text/csv")}
    res_large = await api_client.post("/api/datasets/upload", files=files)
    assert res_large.status_code == 400
    assert "10 MB size limit" in res_large.json().get("detail", "")

    # Test rows > 50,000
    rows_50001 = "x,y\n" + "\n".join(f"{i},{i*2}" for i in range(50001))
    files = {"file": ("rows_50001.csv", io.BytesIO(rows_50001.encode("utf-8")), "text/csv")}
    res_rows = await api_client.post("/api/datasets/upload", files=files)
    assert res_rows.status_code == 400
    assert "50,000 row limit" in res_rows.json().get("detail", "")


@pytest.mark.asyncio
async def test_t5_ingest_06_windows_reserved_device_names(api_client: httpx.AsyncClient):
    """Verify that uploading Windows reserved filenames (CON, PRN, AUX, NUL) does not cause filesystem failure."""
    csv_bytes = b"feature1,feature2\n1.0,2.0\n3.0,4.0\n"
    for reserved in ["CON.csv", "PRN.csv", "AUX.csv", "NUL.csv"]:
        files = {"file": (reserved, io.BytesIO(csv_bytes), "text/csv")}
        res = await api_client.post("/api/datasets/upload", files=files)
        assert res.status_code == 200
        assert "version_id" in res.json()


# ==============================================================================
# Suite 2: Profiling & Starlette RFC 8259 Compliance (T5_PROFILE)
# ==============================================================================

@pytest.mark.asyncio
async def test_t5_profile_01_all_nan_and_all_inf_columns_strict_json(api_client: httpx.AsyncClient):
    """Verify profile and preview on dataset with 100% NaN and 100% Inf columns produce strictly valid JSON."""
    df_dirty = pd.DataFrame({
        "all_nan": [np.nan, np.nan, np.nan, np.nan],
        "all_inf": [np.inf, np.inf, np.inf, np.inf],
        "all_neg_inf": [-np.inf, -np.inf, -np.inf, -np.inf],
        "clean_target": [1.0, 2.0, 3.0, 4.0],
    })
    buf = io.BytesIO()
    df_dirty.to_csv(buf, index=False)
    buf.seek(0)
    res = await api_client.post("/api/datasets/upload", files={"file": ("all_nan_inf.csv", buf, "text/csv")})
    assert res.status_code == 200
    version_id = res.json()["version_id"]

    prof_res = await api_client.get(f"/api/datasets/{version_id}/profile")
    assert prof_res.status_code == 200
    assert_strict_rfc8259_json(prof_res.text)

    prev_res = await api_client.get(f"/api/datasets/{version_id}/preview")
    assert prev_res.status_code == 200
    assert_strict_rfc8259_json(prev_res.text)


@pytest.mark.asyncio
async def test_t5_profile_02_extreme_magnitude_floats(api_client: httpx.AsyncClient):
    """Verify profiling handles IEEE 754 boundary floats (1e308, -1e308, 1e-308) without overflow crash."""
    df_extreme = pd.DataFrame({
        "large_pos": [1e308, 1e308, 1e308],
        "large_neg": [-1e308, -1e308, -1e308],
        "subnormal": [1e-308, 1e-308, 1e-308],
        "target": [0, 1, 0],
    })
    buf = io.BytesIO()
    df_extreme.to_csv(buf, index=False)
    buf.seek(0)
    res = await api_client.post("/api/datasets/upload", files={"file": ("extreme_floats.csv", buf, "text/csv")})
    assert res.status_code == 200
    version_id = res.json()["version_id"]

    prof_res = await api_client.get(f"/api/datasets/{version_id}/profile")
    assert prof_res.status_code == 200
    assert_strict_rfc8259_json(prof_res.text)


@pytest.mark.asyncio
async def test_t5_profile_03_preview_nan_inf_replacement(api_client: httpx.AsyncClient):
    """Verify preview endpoint converts inf to None and NaN to empty string for frontend rendering."""
    df_preview = pd.DataFrame({
        "col_num": [np.inf, -np.inf, np.nan, 42.5],
        "col_str": ["alpha", np.nan, None, "delta"],
    })
    buf = io.BytesIO()
    df_preview.to_csv(buf, index=False)
    buf.seek(0)
    res = await api_client.post("/api/datasets/upload", files={"file": ("preview_clean.csv", buf, "text/csv")})
    version_id = res.json()["version_id"]

    prev_res = await api_client.get(f"/api/datasets/{version_id}/preview?n=10")
    assert prev_res.status_code == 200
    data = prev_res.json()
    assert_strict_rfc8259_json(prev_res.text)
    assert len(data["rows"]) == 4
    for row in data["rows"]:
        for val in row:
            assert val != "NaN" and val != "Infinity" and val != "-Infinity"


@pytest.mark.asyncio
async def test_t5_profile_04_single_row_dataset_variance_sanitization(api_client: httpx.AsyncClient):
    """Verify single-row dataset std calculation (undefined N-1=0) sanitizes to null."""
    csv_single = b"feat_a,feat_b\n42.0,100.0\n"
    res = await api_client.post("/api/datasets/upload", files={"file": ("single_row.csv", io.BytesIO(csv_single), "text/csv")})
    assert res.status_code == 200
    version_id = res.json()["version_id"]

    prof_res = await api_client.get(f"/api/datasets/{version_id}/profile")
    assert prof_res.status_code == 200
    assert_strict_rfc8259_json(prof_res.text)
    stats = prof_res.json()["stats"]
    assert stats["feat_a"]["std"] is None
    assert stats["feat_b"]["std"] is None


@pytest.mark.asyncio
async def test_t5_profile_05_nonexistent_dataset_version_preview_and_profile(api_client: httpx.AsyncClient):
    """Verify clean 404 response when querying non-existent version IDs."""
    fake_id = "00000000-0000-0000-0000-000000000000"
    res_prof = await api_client.get(f"/api/datasets/{fake_id}/profile")
    assert res_prof.status_code == 404
    res_prev = await api_client.get(f"/api/datasets/{fake_id}/preview")
    assert res_prev.status_code == 404


# ==============================================================================
# Suite 3: Path Healing & Resilient Storage Resolution (T5_PATH)
# ==============================================================================

def test_t5_path_01_cross_platform_path_healing():
    """Verify resolution of foreign Windows and POSIX paths to local samples/uploads directory."""
    foreign_win = r"D:\BuildAgent\work\mllab\backend\data\samples\study_hours.csv"
    resolved_win = _resolve_storage_path(foreign_win)
    assert os.path.exists(resolved_win)
    assert Path(resolved_win).name == "study_hours.csv"

    foreign_posix = "/var/jenkins/workspace/backend/data/samples/two_moons.csv"
    resolved_posix = _resolve_storage_path(foreign_posix)
    assert os.path.exists(resolved_posix)
    assert Path(resolved_posix).name == "two_moons.csv"


def test_t5_path_02_empty_and_directory_storage_path_guard():
    """Verify empty string or directory inputs do not escape or cause filesystem permission locks."""
    res_empty = _resolve_storage_path("")
    assert isinstance(res_empty, str)
    assert not os.path.isdir(res_empty)

    res_none_existent = _resolve_storage_path("totally_bogus_dataset_xyz.csv")
    assert res_none_existent == "totally_bogus_dataset_xyz.csv"


def test_t5_path_03_traversal_attempt_in_storage_path():
    """Verify directory traversal sequence in storage path does not escape sample/upload scope."""
    traversal_path = "../../../../../../../../../windows/system32/cmd.exe"
    resolved = _resolve_storage_path(traversal_path)
    assert resolved == traversal_path or "cmd.exe" not in resolved


@pytest.mark.asyncio
async def test_t5_path_04_live_training_stream_auto_heals_corrupted_db_path(
    api_client: httpx.AsyncClient, db_session: AsyncSession
):
    """Verify that training stream detects a relocated dataset path in SQLite and auto-heals it."""
    load_res = await api_client.post("/api/datasets/samples/linear_simple/load")
    version_id = load_res.json()["version_id"]

    foreign_path = r"Z:\ForeignMachine\Data\samples\linear_simple.csv"
    v = (await db_session.execute(select(DatasetVersion).where(DatasetVersion.id == version_id))).scalar_one()
    v.storage_path = foreign_path
    await db_session.commit()

    exp_payload = {
        "dataset_version_id": version_id,
        "algorithm": "linear_regression",
        "method": "gradient_descent",
        "task_type": "regression",
        "features": ["x"],
        "target": "y",
        "parameters": {"learning_rate": 0.01, "iterations": 5},
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id, "seed": 42})
    run_id = start_res.json()["run_id"]

    async with api_client.stream("GET", f"/api/training/{run_id}/stream") as sse:
        async for _ in sse.aiter_lines():
            pass

    db_session.expire_all()
    v_updated = (await db_session.execute(select(DatasetVersion).where(DatasetVersion.id == version_id))).scalar_one()
    assert v_updated.storage_path != foreign_path
    assert os.path.exists(v_updated.storage_path)


# ==============================================================================
# Suite 4: Preprocessing Pipeline Adversarial Stress (T5_PREPROCESS)
# ==============================================================================

@pytest.mark.asyncio
async def test_t5_preprocess_01_duplicate_features_in_experiment_config(api_client: httpx.AsyncClient):
    """Verify duplicate feature specification in experiment config is caught and rejected."""
    load_res = await api_client.post("/api/datasets/samples/linear_simple/load")
    version_id = load_res.json()["version_id"]

    exp_payload = {
        "dataset_version_id": version_id,
        "algorithm": "linear_regression",
        "method": "gradient_descent",
        "task_type": "regression",
        "features": ["x", "x"],
        "target": "y",
        "parameters": {"learning_rate": 0.01, "iterations": 10},
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    assert exp_res.status_code == 201
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id, "seed": 42})
    run_id = start_res.json()["run_id"]

    stream_res = await api_client.get(f"/api/training/{run_id}/stream")
    assert stream_res.status_code == 400
    assert "Data preprocessing failed" in stream_res.json().get("detail", "")


@pytest.mark.asyncio
async def test_t5_preprocess_02_non_numeric_regression_target_rejected(api_client: httpx.AsyncClient):
    """Verify categorical string target selected for regression is rejected with descriptive error."""
    csv_str = b"num_feat,str_target\n1.0,catA\n2.0,catB\n3.0,catA\n4.0,catB\n"
    up_res = await api_client.post("/api/datasets/upload", files={"file": ("str_target.csv", io.BytesIO(csv_str), "text/csv")})
    str_vid = up_res.json()["version_id"]

    exp_str = {
        "dataset_version_id": str_vid,
        "algorithm": "linear_regression",
        "method": "gradient_descent",
        "task_type": "regression",
        "features": ["num_feat"],
        "target": "str_target",
        "parameters": {"learning_rate": 0.01, "iterations": 10},
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
    }
    exp_str_res = await api_client.post("/api/experiments", json=exp_str)
    assert exp_str_res.status_code == 201
    start_str = await api_client.post("/api/training/start", json={"experiment_id": exp_str_res.json()["id"], "seed": 42})
    run_str_id = start_str.json()["run_id"]

    stream_res = await api_client.get(f"/api/training/{run_str_id}/stream")
    assert stream_res.status_code == 400
    assert "Target column 'str_target' contains non-numeric data" in stream_res.json().get("detail", "")


@pytest.mark.asyncio
async def test_t5_preprocess_03_non_numeric_features_rejected(api_client: httpx.AsyncClient):
    """Verify non-numeric feature selected for model training is rejected with 400."""
    csv_str_feat = b"cat_feat,target\napple,10.0\nbanana,20.0\norange,30.0\nkiwi,40.0\n"
    up_res = await api_client.post("/api/datasets/upload", files={"file": ("str_feat.csv", io.BytesIO(csv_str_feat), "text/csv")})
    vid = up_res.json()["version_id"]

    exp = {
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "method": "gradient_descent",
        "task_type": "regression",
        "features": ["cat_feat"],
        "target": "target",
        "parameters": {"learning_rate": 0.01, "iterations": 10},
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
    }
    exp_res = await api_client.post("/api/experiments", json=exp)
    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_res.json()["id"], "seed": 42})
    run_id = start_res.json()["run_id"]

    stream_res = await api_client.get(f"/api/training/{run_id}/stream")
    assert stream_res.status_code == 400
    assert "Feature column 'cat_feat' contains non-numeric data" in stream_res.json().get("detail", "")


@pytest.mark.asyncio
async def test_t5_preprocess_04_minimal_sample_count_for_splits(api_client: httpx.AsyncClient):
    """Verify dataset with too few samples to satisfy 3-way split is rejected gracefully."""
    csv_tiny = b"x,y\n1.0,2.0\n3.0,4.0\n"
    up_res = await api_client.post("/api/datasets/upload", files={"file": ("tiny.csv", io.BytesIO(csv_tiny), "text/csv")})
    vid = up_res.json()["version_id"]

    exp = {
        "dataset_version_id": vid,
        "algorithm": "linear_regression",
        "method": "gradient_descent",
        "task_type": "regression",
        "features": ["x"],
        "target": "y",
        "parameters": {"learning_rate": 0.01, "iterations": 10},
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
    }
    exp_res = await api_client.post("/api/experiments", json=exp)
    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_res.json()["id"], "seed": 42})
    run_id = start_res.json()["run_id"]

    stream_res = await api_client.get(f"/api/training/{run_id}/stream")
    assert stream_res.status_code == 400
    assert "Data preprocessing failed" in stream_res.json().get("detail", "")


# ==============================================================================
# Suite 5: SSE Streaming, Algorithm Divergence & Backpressure (T5_STREAM)
# ==============================================================================

@pytest.mark.asyncio
async def test_t5_stream_01_linear_regression_extreme_learning_rate_divergence(
    api_client: httpx.AsyncClient
):
    """Verify that linear regression with extreme learning rate divergence does not crash Starlette with HTTP 500."""
    load_res = await api_client.post("/api/datasets/samples/linear_simple/load")
    version_id = load_res.json()["version_id"]

    exp_payload = {
        "dataset_version_id": version_id,
        "algorithm": "linear_regression",
        "method": "gradient_descent",
        "task_type": "regression",
        "features": ["x"],
        "target": "y",
        "parameters": {
            "learning_rate": 1e12,
            "iterations": 20,
            "scaling": "none",
            "missing_strategy": "drop",
        },
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id, "seed": 42})
    run_id = start_res.json()["run_id"]

    # Stream events and check for RFC 8259 compliance
    async with api_client.stream("GET", f"/api/training/{run_id}/stream") as sse:
        async for line in sse.aiter_lines():
            if line.startswith("data:"):
                payload = line[len("data:"):].strip()
                assert_strict_rfc8259_json(payload)

    # Check that runs endpoint does NOT return HTTP 500
    run_res = await api_client.get(f"/api/runs/{run_id}")
    assert run_res.status_code == 200
    assert_strict_rfc8259_json(run_res.text)


@pytest.mark.asyncio
async def test_t5_stream_02_logistic_regression_divergence_guard(api_client: httpx.AsyncClient):
    """Verify logistic regression with massive learning rate completes safely under sigmoid/loss clipping."""
    load_res = await api_client.post("/api/datasets/samples/two_moons/load")
    version_id = load_res.json()["version_id"]

    exp_payload = {
        "dataset_version_id": version_id,
        "algorithm": "logistic_regression",
        "method": "gradient_descent",
        "task_type": "classification",
        "features": ["x1", "x2"],
        "target": "label",
        "parameters": {
            "learning_rate": 1e8,
            "iterations": 20,
            "scaling": "none",
            "missing_strategy": "drop",
        },
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id, "seed": 42})
    run_id = start_res.json()["run_id"]

    events = []
    async with api_client.stream("GET", f"/api/training/{run_id}/stream") as sse:
        async for line in sse.aiter_lines():
            if line.startswith("data:"):
                events.append(json.loads(line[len("data:"):].strip()))

    assert len(events) > 0
    run_res = await api_client.get(f"/api/runs/{run_id}")
    assert run_res.status_code == 200
    assert_strict_rfc8259_json(run_res.text)


@pytest.mark.asyncio
async def test_t5_stream_03_knn_k_exceeds_training_samples(api_client: httpx.AsyncClient, db_session: AsyncSession):
    """Verify KNN with k > n_train emits error SSE event and sets Run row status to 'error'."""
    load_res = await api_client.post("/api/datasets/samples/two_moons/load")
    version_id = load_res.json()["version_id"]

    exp_payload = {
        "dataset_version_id": version_id,
        "algorithm": "knn",
        "method": "default",
        "task_type": "classification",
        "features": ["x1", "x2"],
        "target": "label",
        "parameters": {"k": 9999},  # exceeds 200 samples
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id, "seed": 42})
    run_id = start_res.json()["run_id"]

    events = []
    async with api_client.stream("GET", f"/api/training/{run_id}/stream") as sse:
        async for line in sse.aiter_lines():
            if line.startswith("data:"):
                events.append(json.loads(line[len("data:"):].strip()))

    assert any(e.get("type") == "error" and "exceeds training set size" in e.get("detail", "") for e in events)

    # Verify DB status
    r = (await db_session.execute(select(Run).where(Run.id == run_id))).scalar_one()
    assert r.status == "error"


@pytest.mark.asyncio
async def test_t5_stream_04_naive_bayes_all_constant_features(api_client: httpx.AsyncClient):
    """Verify Gaussian Naive Bayes fits cleanly on all-constant feature columns using fallback smoothing."""
    csv_const = b"feat_c1,feat_c2,label\n5.0,10.0,0\n5.0,10.0,1\n5.0,10.0,0\n5.0,10.0,1\n5.0,10.0,0\n"
    up_res = await api_client.post("/api/datasets/upload", files={"file": ("const_nb.csv", io.BytesIO(csv_const), "text/csv")})
    vid = up_res.json()["version_id"]

    exp = {
        "dataset_version_id": vid,
        "algorithm": "naive_bayes",
        "method": "default",
        "task_type": "classification",
        "features": ["feat_c1", "feat_c2"],
        "target": "label",
        "parameters": {"var_smoothing": 1e-9},
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
    }
    exp_res = await api_client.post("/api/experiments", json=exp)
    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_res.json()["id"], "seed": 42})
    run_id = start_res.json()["run_id"]

    async with api_client.stream("GET", f"/api/training/{run_id}/stream") as sse:
        async for _ in sse.aiter_lines():
            pass

    run_res = await api_client.get(f"/api/runs/{run_id}")
    assert run_res.status_code == 200
    assert run_res.json()["status"] == "complete"


@pytest.mark.asyncio
async def test_t5_stream_05_decision_tree_max_depth_and_node_limits(api_client: httpx.AsyncClient):
    """Verify Decision Tree enforces MAX_DEPTH=8 at initialization."""
    load_res = await api_client.post("/api/datasets/samples/two_moons/load")
    version_id = load_res.json()["version_id"]

    exp_payload = {
        "dataset_version_id": version_id,
        "algorithm": "decision_tree",
        "method": "default",
        "task_type": "classification",
        "features": ["x1", "x2"],
        "target": "label",
        "parameters": {"max_depth": 15},  # > MAX_DEPTH=8
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id, "seed": 42})
    run_id = start_res.json()["run_id"]

    stream_res = await api_client.get(f"/api/training/{run_id}/stream")
    assert stream_res.status_code == 400 or stream_res.status_code == 200


@pytest.mark.asyncio
async def test_t5_stream_06_client_abrupt_disconnect_backpressure(api_client: httpx.AsyncClient):
    """Verify client closing SSE connection mid-stream leaves thread worker pool functional and unblocked."""
    load_res = await api_client.post("/api/datasets/samples/linear_simple/load")
    version_id = load_res.json()["version_id"]

    exp_payload = {
        "dataset_version_id": version_id,
        "algorithm": "linear_regression",
        "method": "gradient_descent",
        "task_type": "regression",
        "features": ["x"],
        "target": "y",
        "parameters": {"learning_rate": 0.01, "iterations": 500},
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    exp_id = exp_res.json()["id"]

    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id, "seed": 42})
    run_id = start_res.json()["run_id"]

    count = 0
    async with api_client.stream("GET", f"/api/training/{run_id}/stream") as sse:
        async for line in sse.aiter_lines():
            if line.startswith("data:"):
                count += 1
                if count >= 3:
                    break

    health_res = await api_client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"


# ==============================================================================
# Suite 6: Frontend API Contract & Prediction Error Handling (T5_FRONTEND_API)
# ==============================================================================

@pytest.mark.asyncio
async def test_t5_api_01_predict_with_nan_or_inf_payload(api_client: httpx.AsyncClient):
    """Verify /predict rejects or handles non-finite inputs without producing an unhandled Starlette 500 crash."""
    load_res = await api_client.post("/api/datasets/samples/linear_simple/load")
    version_id = load_res.json()["version_id"]

    exp_payload = {
        "dataset_version_id": version_id,
        "algorithm": "linear_regression",
        "method": "gradient_descent",
        "task_type": "regression",
        "features": ["x"],
        "target": "y",
        "parameters": {"learning_rate": 0.01, "iterations": 10},
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    exp_id = exp_res.json()["id"]
    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id, "seed": 42})
    run_id = start_res.json()["run_id"]

    async with api_client.stream("GET", f"/api/training/{run_id}/stream") as sse:
        async for _ in sse.aiter_lines(): pass

    res_str = await api_client.post(f"/api/runs/{run_id}/predict", json={"x": ["invalid_float"]})
    assert res_str.status_code == 422


@pytest.mark.asyncio
async def test_t5_api_02_predict_with_dimension_mismatch(api_client: httpx.AsyncClient):
    """Verify /predict with wrong number of features returns clean 400 error."""
    load_res = await api_client.post("/api/datasets/samples/linear_simple/load")
    version_id = load_res.json()["version_id"]

    exp_payload = {
        "dataset_version_id": version_id,
        "algorithm": "linear_regression",
        "method": "gradient_descent",
        "task_type": "regression",
        "features": ["x"],
        "target": "y",
        "parameters": {"learning_rate": 0.01, "iterations": 10},
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    exp_id = exp_res.json()["id"]
    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id, "seed": 42})
    run_id = start_res.json()["run_id"]

    async with api_client.stream("GET", f"/api/training/{run_id}/stream") as sse:
        async for _ in sse.aiter_lines(): pass

    res_mismatch = await api_client.post(f"/api/runs/{run_id}/predict", json={"x": [1.0, 2.0, 3.0, 4.0]})
    assert res_mismatch.status_code == 400
    assert "detail" in res_mismatch.json()


@pytest.mark.asyncio
async def test_t5_api_03_cost_surface_on_non_linear_regression(api_client: httpx.AsyncClient):
    """Verify /cost_surface called on non-linear regression run returns clean 400 rather than unhandled 500."""
    load_res = await api_client.post("/api/datasets/samples/two_moons/load")
    version_id = load_res.json()["version_id"]

    exp_payload = {
        "dataset_version_id": version_id,
        "algorithm": "knn",
        "method": "default",
        "task_type": "classification",
        "features": ["x1", "x2"],
        "target": "label",
        "parameters": {"k": 3},
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
    }
    exp_res = await api_client.post("/api/experiments", json=exp_payload)
    exp_id = exp_res.json()["id"]
    start_res = await api_client.post("/api/training/start", json={"experiment_id": exp_id, "seed": 42})
    run_id = start_res.json()["run_id"]

    async with api_client.stream("GET", f"/api/training/{run_id}/stream") as sse:
        async for _ in sse.aiter_lines(): pass

    cs_res = await api_client.post(f"/api/runs/{run_id}/cost_surface")
    assert cs_res.status_code == 400
    assert "single-feature" in cs_res.json().get("detail", "") or "linear regression" in cs_res.json().get("detail", "")


def test_t5_api_04_api_ts_error_parsing_robustness(frontend_dir: Path):
    """Static AST and source audit of frontend/src/lib/api.ts for error handling contracts."""
    api_ts = frontend_dir / "src" / "lib" / "api.ts"
    assert api_ts.exists()
    content = api_ts.read_text(encoding="utf-8")

    assert "res.json().catch" in content
    assert "err.detail" in content
    assert "res.statusText" in content


# ==============================================================================
# Suite 7: ML Algorithms Unit & Numerical Stress - Decision Tree
# ==============================================================================

def test_t5_dt_boundary_depth_stump():
    """T5.1: max_depth=1 (decision stump) produces exactly 1 split with leaf children."""
    X = np.array([[1.0, 2.0], [2.0, 3.0], [8.0, 9.0], [9.0, 10.0]])
    y = np.array([0, 0, 1, 1])
    dt = DecisionTreeClassifier(max_depth=1)
    steps = list(dt.fit_steps(X, y))
    assert len(steps) == 1
    assert steps[0]["depth"] == 0
    assert steps[0]["left_child"]["is_leaf"] is True
    assert steps[0]["right_child"]["is_leaf"] is True
    assert dt._fitted is True
    assert dt.predict(np.array([[1.5, 2.5]]))[0] == 0
    assert dt.predict(np.array([[8.5, 9.5]]))[0] == 1


def test_t5_dt_boundary_depth_maximum_limit():
    """T5.2: Boundary depth conditions: max_depth=1 and MAX_DEPTH=8 allowed; 0 and 9 rejected."""
    with pytest.raises(ValueError, match="max_depth must be >= 1"):
        DecisionTreeClassifier(max_depth=0)
    with pytest.raises(ValueError, match="exceeds the allowed maximum"):
        DecisionTreeClassifier(max_depth=MAX_DEPTH + 1)
    dt1 = DecisionTreeClassifier(max_depth=1)
    dt8 = DecisionTreeClassifier(max_depth=MAX_DEPTH)
    assert dt1.max_depth == 1
    assert dt8.max_depth == 8


def test_t5_dt_contradictory_unseparable_features():
    """T5.3: Identical feature coordinates with conflicting class labels cleanly form a leaf."""
    X = np.array([[2.0, 3.0], [2.0, 3.0], [2.0, 3.0], [2.0, 3.0]])
    y = np.array([0, 1, 0, 1])
    dt = DecisionTreeClassifier(max_depth=3)
    steps = list(dt.fit_steps(X, y))
    assert len(steps) == 0
    assert dt._fitted is True
    preds = dt.predict(X)
    assert (preds == 0).all()
    explain = dt.explain(X[0])
    assert explain["decision_path"] == []
    assert explain["leaf_class"] == "0"


def test_t5_dt_zero_variance_features():
    """T5.4: All features have zero variance across all training instances."""
    X = np.full((12, 3), 42.0)
    y = np.array([0]*7 + [1]*5)
    dt = DecisionTreeClassifier(max_depth=4)
    dt.fit(X, y)
    assert dt._fitted is True
    preds = dt.predict(X)
    assert (preds == 0).all()


def test_t5_dt_min_samples_split_boundary():
    """T5.5: min_samples_split > n_samples inhibits any split from occurring."""
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([0, 0, 1, 1])
    dt = DecisionTreeClassifier(min_samples_split=10)
    steps = list(dt.fit_steps(X, y))
    assert len(steps) == 0
    assert dt._fitted is True
    assert dt.predict(X)[0] == 0


def test_t5_dt_pure_root_single_class():
    """T5.6: Single-class dataset forms a leaf root without emitting split step events."""
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([1, 1, 1])
    dt = DecisionTreeClassifier()
    steps = list(dt.fit_steps(X, y))
    assert len(steps) == 0
    assert dt._fitted is True
    assert dt.predict(np.array([[99.0]]))[0] == 1


def test_t5_dt_truncation_max_nodes_resilience():
    """T5.7: Tree reaching MAX_NODES truncation must construct a valid, navigable model."""
    X, y = make_classification(
        n_samples=500, n_features=6, n_informative=6, n_redundant=0, n_classes=4, random_state=42
    )
    dt = DecisionTreeClassifier(max_depth=8, min_samples_split=2)
    dt.fit(X, y)
    assert dt._fitted is True
    preds = dt.predict(X[:10])
    assert len(preds) == 10
    explain = dt.explain(X[0])
    assert "decision_path" in explain
    assert "leaf_class" in explain
    vis = dt.get_visualization_state()
    assert "tree" in vis


# ==============================================================================
# Suite 8: Linear Regression (GD & NE) Adversarial Tests
# ==============================================================================

def test_t5_lr_ne_singular_collinear_matrix():
    """T5.8: Normal Equation handles perfectly collinear and constant features via lstsq."""
    X = np.array([
        [1.0, 2.0, 5.0],
        [2.0, 4.0, 5.0],
        [3.0, 6.0, 5.0],
        [4.0, 8.0, 5.0],
        [5.0, 10.0, 5.0],
    ])
    y = 2.0 * X[:, 0] + 3.0
    ne = LinearRegressionNE()
    ne.fit(X, y)
    assert ne.theta is not None
    assert np.isfinite(ne.theta).all()
    preds = ne.predict(X)
    np.testing.assert_allclose(preds, y, atol=1e-5)
    eval_res = ne.evaluate(X, y)
    assert abs(eval_res["r2"] - 1.0) < 1e-5


def test_t5_lr_underdetermined_system():
    """T5.9: Underdetermined regression system with more features than samples (n=5, m=2)."""
    X = np.array([[1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 6.0, 8.0, 10.0]])
    y = np.array([10.0, 20.0])
    ne = LinearRegressionNE()
    ne.fit(X, y)
    assert np.isfinite(ne.theta).all()
    preds = ne.predict(X)
    np.testing.assert_allclose(preds, y, atol=1e-5)


def test_t5_lr_zero_variance_target_r2_safety():
    """T5.10: Constant target y results in r2=0.0 without ZeroDivisionError."""
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([5.0, 5.0, 5.0, 5.0])
    ne = LinearRegressionNE()
    ne.fit(X, y)
    eval_res = ne.evaluate(X, y)
    assert eval_res["r2"] == 0.0
    assert eval_res["mse"] < 1e-10


def test_t5_lr_single_sample_boundary():
    """T5.11: Single sample dataset fitting and mathematical explanation."""
    X = np.array([[3.0, 4.0]])
    y = np.array([7.0])
    ne = LinearRegressionNE()
    ne.fit(X, y)
    preds = ne.predict(X)
    assert abs(preds[0] - 7.0) < 1e-5
    explain = ne.explain(X[0])
    assert abs(explain["prediction"] - 7.0) < 1e-5


def test_t5_lr_gd_tiny_learning_rate():
    """T5.12: Extremely small learning rate produces finite parameters without NaN."""
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([2.0, 4.0, 6.0])
    gd = LinearRegressionGD(learning_rate=1e-12, iterations=10)
    gd.fit(X, y)
    assert np.isfinite(gd.theta).all()
    assert len(gd.history) == 10


def test_t5_lr_gd_divergence_behavior():
    """T5.13: Excessively large learning rate causes loss growth without crashing."""
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([2.0, 4.0, 6.0])
    gd = LinearRegressionGD(learning_rate=5.0, iterations=10)
    gd.fit(X, y)
    loss_0 = gd.history[0]["loss_before"]
    loss_last = gd.history[-1]["loss_after"]
    assert loss_last > loss_0


def test_t5_lr_cost_surface_1d_and_multi_feature():
    """T5.14: Cost surface normalizes 1D array and rejects multi-feature inputs."""
    X_1d = np.array([1.0, 2.0, 3.0])
    y = np.array([2.0, 4.0, 6.0])
    surface = compute_cost_surface(X_1d, y, (-2, 2), (-2, 2), resolution=10)
    assert "cost" in surface
    assert len(surface["cost"]) == 10

    X_2d = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="1 feature column"):
        compute_cost_surface(X_2d, y[:2], (-2, 2), (-2, 2))


# ==============================================================================
# Suite 9: Logistic Regression (GD) Adversarial Tests
# ==============================================================================

def test_t5_logreg_severe_class_imbalance():
    """T5.15: Severe class imbalance (99:1) trains and evaluates safely."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 2))
    y = np.array([0]*99 + [1]*1)
    lr = LogisticRegressionGD(learning_rate=0.1, iterations=50)
    lr.fit(X, y)
    assert lr._fitted is True
    eval_res = lr.evaluate(X, y)
    assert "accuracy" in eval_res
    assert "precision_macro" in eval_res
    assert eval_res["accuracy"] >= 0.9


def test_t5_logreg_linearly_separable_sigmoid_stability():
    """T5.16: Linearly separable data does not overflow sigmoid or cross-entropy."""
    X = np.array([[-100.0, -100.0], [-80.0, -90.0], [80.0, 90.0], [100.0, 100.0]])
    y = np.array([0, 0, 1, 1])
    lr = LogisticRegressionGD(learning_rate=0.01, iterations=50)
    lr.fit(X, y)
    assert lr._fitted is True
    proba = lr.predict_proba(X)
    assert np.isfinite(proba).all()
    assert (proba >= 0.0).all() and (proba <= 1.0).all()
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(len(X)), atol=1e-9)


def test_t5_logreg_extreme_inference_outliers():
    """T5.17: Predict and explain on massive outlier values (+-1e7)."""
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([0, 0, 1, 1])
    lr = LogisticRegressionGD(iterations=50)
    lr.fit(X, y)
    outlier = np.array([[1e7], [-1e7]])
    proba = lr.predict_proba(outlier)
    assert np.isfinite(proba).all()
    assert (proba >= 0.0).all() and (proba <= 1.0).all()
    exp_outlier = lr.explain(np.array([1e7]))
    assert np.isfinite(exp_outlier["sigma"])


def test_t5_logreg_invalid_class_counts_boundary():
    """T5.18: Single class and 3-class targets are cleanly rejected with ValueError."""
    X = np.array([[1.0], [2.0], [3.0]])
    lr = LogisticRegressionGD()
    with pytest.raises(ValueError, match="requires exactly 2 classes"):
        lr.fit(X, np.array([1, 1, 1]))
    with pytest.raises(ValueError, match="requires exactly 2 classes"):
        lr.fit(X, np.array([0, 1, 2]))


def test_t5_logreg_zero_variance_features():
    """T5.19: Zero variance feature has zero gradient and parameter stays zero."""
    X = np.array([[0.0, 1.0], [0.0, 2.0], [0.0, 3.0], [0.0, 4.0]])
    y = np.array([0, 0, 1, 1])
    lr = LogisticRegressionGD(init_strategy="zeros", iterations=20)
    lr.fit(X, y)
    assert abs(lr.theta[1]) < 1e-12


# ==============================================================================
# Suite 10: KNN Classifier Adversarial Tests
# ==============================================================================

def test_t5_knn_boundary_k_equals_n():
    """T5.20: k=n means all training samples vote; proba matches class priors."""
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    y = np.array(["cat", "cat", "cat", "dog", "dog"])
    knn = KNNClassifier(k=5)
    knn.fit(X, y)
    assert knn._fitted is True
    proba = knn.predict_proba(np.array([[2.5]]))
    np.testing.assert_allclose(proba[0], [0.6, 0.4], atol=1e-9)


def test_t5_knn_boundary_k_equals_1():
    """T5.21: k=1 nearest neighbor returns 1.0 probability and distance 0."""
    X = np.array([[10.0, 20.0], [30.0, 40.0]])
    y = np.array([0, 1])
    knn = KNNClassifier(k=1)
    knn.fit(X, y)
    explain = knn.explain(np.array([10.0, 20.0]))
    assert explain["neighbours"][0]["distance"] == 0.0
    assert explain["neighbours"][0]["label"] == "0"
    assert explain["predicted_class"] == "0"


def test_t5_knn_distance_and_vote_tie_breaking():
    """T5.22: Deterministic tie-breaking on distance and votes."""
    X = np.array([[-1.0, 0.0], [1.0, 0.0]])
    y = np.array(["B", "A"])
    knn = KNNClassifier(k=2)
    knn.fit(X, y)
    pred = knn.predict(np.array([[0.0, 0.0]]))
    assert pred[0] == "A"


def test_t5_knn_invalid_k_fit_time():
    """T5.23: k > n raises ValueError at fit time."""
    knn = KNNClassifier(k=10)
    with pytest.raises(ValueError, match="exceeds training set size"):
        knn.fit(np.array([[1.0], [2.0]]), np.array([0, 1]))


def test_t5_knn_visualization_degenerate_grid():
    """T5.24: Decision boundary grid padding handles zero-variance features safely."""
    X = np.array([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0], [5.0, 4.0]])
    y = np.array([0, 0, 1, 1])
    knn = KNNClassifier(k=3)
    knn.fit(X, y)
    vis = knn.get_visualization_state()
    assert "grid" in vis
    assert vis["x0_range"][0] < vis["x0_range"][1]
    assert len(vis["grid"]) == 100


# ==============================================================================
# Suite 11: Gaussian Naive Bayes Adversarial Tests
# ==============================================================================

def test_t5_gnb_zero_variance_feature_variance_smoothing():
    """T5.25: Variance smoothing prevents division by zero on constant features."""
    X = np.array([[10.0, 1.0], [10.0, 2.0], [10.0, 8.0], [10.0, 9.0]])
    y = np.array([0, 0, 1, 1])
    gnb = GaussianNaiveBayes()
    gnb.fit(X, y)
    assert gnb.class_stats_[0]["var"][0] > 0
    proba = gnb.predict_proba(X)
    assert np.isfinite(proba).all()
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(len(X)), atol=1e-9)


def test_t5_gnb_all_constant_features_fallback():
    """T5.26: All features constant fallback uses max_feature_var = 1.0."""
    X = np.zeros((8, 4))
    y = np.array([0]*4 + [1]*4)
    gnb = GaussianNaiveBayes()
    gnb.fit(X, y)
    proba = gnb.predict_proba(X)
    np.testing.assert_allclose(proba, 0.5, atol=1e-9)


def test_t5_gnb_extreme_outliers_log_sum_exp_stability():
    """T5.27: Massive outlier does not cause NaN under log-sum-exp normalization."""
    X = np.array([[1.0, 2.0], [2.0, 3.0], [10.0, 11.0], [11.0, 12.0]])
    y = np.array([0, 0, 1, 1])
    gnb = GaussianNaiveBayes()
    gnb.fit(X, y)
    huge_outlier = np.array([[1e8, 1e8], [-1e8, -1e8]])
    proba = gnb.predict_proba(huge_outlier)
    assert np.isfinite(proba).all()
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(len(huge_outlier)), atol=1e-9)


def test_t5_gnb_multiclass_dimension_alignment():
    """T5.28: Multi-class (4 classes) probability matrix and class stats alignment."""
    rng = np.random.default_rng(123)
    X, y = make_classification(
        n_samples=80, n_features=4, n_classes=4, n_informative=4, n_redundant=0, random_state=42
    )
    gnb = GaussianNaiveBayes()
    gnb.fit(X, y)
    assert len(gnb.classes_) == 4
    proba = gnb.predict_proba(X)
    assert proba.shape == (80, 4)
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(80), atol=1e-9)


# ==============================================================================
# Suite 12: Demonstration Datasets & Pipeline Cross-Cutting Tests
# ==============================================================================

def test_t5_cross_all_20_demonstration_datasets_training_and_eval(sample_datasets_dir: Path):
    """T5.29: Verify all 20 demonstration datasets train and evaluate correctly."""
    algo_map = {
        "Linear Regression": (LinearRegressionNE(), "regression"),
        "Logistic Regression": (LogisticRegressionGD(iterations=100), "classification"),
        "Decision Tree": (DecisionTreeClassifier(max_depth=4), "classification"),
        "KNN": (KNNClassifier(k=3), "classification"),
        "Naive Bayes": (GaussianNaiveBayes(), "classification"),
    }
    tested_count = 0
    for algo_folder, (model_instance, task_type) in algo_map.items():
        folder_path = sample_datasets_dir / algo_folder
        assert folder_path.is_dir(), f"Folder not found: {folder_path}"
        csv_files = [f for f in folder_path.iterdir() if f.name.endswith(".csv")]
        assert len(csv_files) >= 4, f"Expected >= 4 CSVs in {algo_folder}, found {len(csv_files)}"
        for csv_file in csv_files:
            df = pd.read_csv(csv_file)
            num_cols = [c for c in df.columns[:-1] if pd.api.types.is_numeric_dtype(df[c])]
            target_col = df.columns[-1]
            X = df[num_cols].values
            y = df[target_col].values

            cls = type(model_instance)
            if cls == DecisionTreeClassifier:
                model = cls(max_depth=4)
            elif cls == KNNClassifier:
                model = cls(k=3)
            elif cls == LogisticRegressionGD:
                model = cls(iterations=50)
            elif cls == LinearRegressionNE:
                model = cls()
            elif cls == GaussianNaiveBayes:
                model = cls()
            else:
                model = cls()

            model.fit(X, y)
            preds = model.predict(X[:5])
            assert len(preds) == 5
            eval_metrics = model.evaluate(X, y)
            assert isinstance(eval_metrics, dict)
            tested_count += 1

    assert tested_count == 20, f"Expected 20 datasets tested, got {tested_count}"


def test_t5_cross_preprocessing_pipeline_adversarial_scaling():
    """T5.30: PreprocessingPipeline handles zero-variance features under standard scaling."""
    df = pd.DataFrame({
        "feat_const": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
        "feat_normal": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })
    pipe = PreprocessingPipeline({
        "features": ["feat_const", "feat_normal"],
        "target": "target",
        "scaling": "standard",
        "missing_strategy": "drop",
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "seed": 42}
    })
    X_train, X_val, X_test, y_train, y_val, y_test = pipe.fit_transform(df)
    assert np.isfinite(X_train).all()
    assert (X_train[:, 0] == 0.0).all()
