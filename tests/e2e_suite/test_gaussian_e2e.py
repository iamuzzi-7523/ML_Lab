"""
Test full end-to-end training for Naive Bayes and Decision Tree on synthetic_gaussian_signals.
"""
import pytest
import httpx
from app.models.experiment import Run


@pytest.mark.asyncio
async def test_gaussian_signals_nb_and_dt_end_to_end(api_client: httpx.AsyncClient, sse_collector, db_session):
    # 1. Upload synthetic_gaussian_signals.csv
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent.parent
    csv_path = root / "Sample Datasets" / "Naive Bayes" / "synthetic_gaussian_signals.csv"
    with open(csv_path, "rb") as f:
        upload_res = await api_client.post("/api/datasets/upload", files={"file": ("synthetic_gaussian_signals.csv", f, "text/csv")})
    assert upload_res.status_code == 200
    vid = upload_res.json()["version_id"]

    # 2. Check profile
    prof_res = await api_client.get(f"/api/datasets/{vid}/profile")
    assert prof_res.status_code == 200
    cols = {c["name"]: c for c in prof_res.json()["columns"]}
    assert cols["source_type"]["unique_count"] == 3
    assert "float" in cols["signal_gamma"]["dtype"]

    # 3. Naive Bayes training with target=source_type
    exp_nb = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "naive_bayes",
        "task_type": "classification",
        "method": "default",
        "features": ["signal_alpha", "signal_beta"],
        "target": "source_type",
        "parameters": {"var_smoothing": 1e-9},
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    assert exp_nb.status_code == 201
    run_nb = await api_client.post("/api/training/start", json={"experiment_id": exp_nb.json()["id"]})
    assert run_nb.status_code == 200
    events_nb = await sse_collector.collect_events(api_client, run_nb.json()["run_id"])
    assert any(e.get("type") == "complete" for e in events_nb)

    run_nb_obj = await api_client.get(f"/api/runs/{run_nb.json()['run_id']}")
    assert run_nb_obj.status_code == 200
    metrics_nb = run_nb_obj.json()["final_metrics"]
    assert metrics_nb["task_type"] == "classification"
    assert metrics_nb["test"]["accuracy"] > 0.95
    assert len(metrics_nb["test"]["class_labels"]) == 3

    # 4. Decision Tree multi-feature training with target=source_type
    exp_dt = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "decision_tree",
        "task_type": "classification",
        "method": "default",
        "features": ["signal_alpha", "signal_beta", "signal_gamma"],
        "target": "source_type",
        "parameters": {"max_depth": 4, "criterion": "gini"},
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    assert exp_dt.status_code == 201
    run_dt = await api_client.post("/api/training/start", json={"experiment_id": exp_dt.json()["id"]})
    assert run_dt.status_code == 200
    events_dt = await sse_collector.collect_events(api_client, run_dt.json()["run_id"])
    assert any(e.get("type") == "complete" for e in events_dt)
    step_events = [e for e in events_dt if e.get("type") == "step"]
    assert len(step_events) >= 1

    run_dt_obj = await api_client.get(f"/api/runs/{run_dt.json()['run_id']}")
    assert run_dt_obj.status_code == 200
    metrics_dt = run_dt_obj.json()["final_metrics"]
    assert metrics_dt["task_type"] == "classification"
    assert metrics_dt["test"]["accuracy"] > 0.95

    # 5. Invalid target: signal_gamma (continuous float) rejected with 400
    exp_bad = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "naive_bayes",
        "task_type": "classification",
        "method": "default",
        "features": ["signal_alpha", "signal_beta"],
        "target": "signal_gamma",
        "parameters": {"var_smoothing": 1e-9},
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    assert exp_bad.status_code == 201
    run_bad = await api_client.post("/api/training/start", json={"experiment_id": exp_bad.json()["id"]})
    assert run_bad.status_code == 200

    stream_res = await api_client.get(f"/api/training/{run_bad.json()['run_id']}/stream")
    assert stream_res.status_code == 400
    detail = stream_res.json().get("detail", "")
    assert "continuous float values" in detail
    assert "source_type" in detail


@pytest.mark.asyncio
async def test_discrete_float_target_classification_e2e(api_client: httpx.AsyncClient, sse_collector):
    """Confirm datasets with float-encoded classes (e.g. 0.0, 1.0) train smoothly."""
    csv_content = b"feat_a,feat_b,class_float\n" + b"\n".join(
        f"{i * 1.5},{i * 2.5},{float(i % 2)}".encode() for i in range(40)
    )
    upload_res = await api_client.post(
        "/api/datasets/upload",
        files={"file": ("discrete_floats.csv", csv_content, "text/csv")},
    )
    assert upload_res.status_code == 200
    vid = upload_res.json()["version_id"]

    exp_res = await api_client.post("/api/experiments", json={
        "dataset_version_id": vid,
        "algorithm": "naive_bayes",
        "task_type": "classification",
        "method": "default",
        "features": ["feat_a", "feat_b"],
        "target": "class_float",
        "parameters": {"var_smoothing": 1e-9},
        "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    assert exp_res.status_code == 201
    run_res = await api_client.post("/api/training/start", json={"experiment_id": exp_res.json()["id"]})
    assert run_res.status_code == 200

    events = await sse_collector.collect_events(api_client, run_res.json()["run_id"])
    assert any(e.get("type") == "complete" for e in events)
    assert not any(e.get("type") == "error" for e in events)

    run_obj = await api_client.get(f"/api/runs/{run_res.json()['run_id']}")
    assert run_obj.status_code == 200
    metrics = run_obj.json()["final_metrics"]
    assert metrics["task_type"] == "classification"
    assert "0" in metrics["test"]["class_labels"] and "1" in metrics["test"]["class_labels"]
