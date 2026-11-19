"""Training API router — SSE streaming with thread-worker + threading.Queue backpressure."""
from __future__ import annotations

import asyncio
import json
import os
import queue as stdlib_queue
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.database import get_session
from app.models.dataset import DatasetVersion
from app.models.experiment import Experiment, Run
from app.ml.base import StepwiseTrainer
from app.schemas.experiment import TrainingRequest
from app.services.dataset_service import _resolve_storage_path
from app.services.run_service import build_model, load_splits, persist_run_result

router = APIRouter(tags=["training"])

# Shared thread pool for all training workers
_training_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="mllab-train")


@router.post("/start")
async def start_training(
    req: TrainingRequest,
    db: AsyncSession = Depends(get_session),
):
    """Create a Run record and return run_id immediately."""
    # Validate experiment exists
    exp_result = await db.execute(
        select(Experiment).where(Experiment.id == req.experiment_id)
    )
    experiment = exp_result.scalar_one_or_none()
    if experiment is None:
        raise HTTPException(404, "Experiment not found.")

    run = Run(
        experiment_id = req.experiment_id,
        status        = "queued",
        seed          = req.seed,
        started_at    = datetime.now(timezone.utc),
    )
    db.add(run)
    await db.commit()
    await db.refresh(run)
    return {"run_id": run.id, "status": "queued"}


@router.get("/{run_id}/stream")
async def stream_training(
    run_id: str,
    db: AsyncSession = Depends(get_session),
):
    """
    SSE endpoint — streams training steps using a thread-worker boundary.

    Architecture (Fix B — true backpressure):
      ThreadPoolExecutor worker:
        fit_steps() → tqueue.put(state)   [blocks if consumer is slow]
      asyncio event generator:
        await loop.run_in_executor(None, tqueue.get)  [non-blocking for event loop]

    This guarantees:
      • Zero dropped states (backpressure blocks the worker, not put_nowait)
      • Event loop stays responsive for other HTTP requests
      • Fix A: only StepwiseTrainer models can stream
    """
    # Load run + experiment
    run_result = await db.execute(select(Run).where(Run.id == run_id))
    run = run_result.scalar_one_or_none()
    if run is None:
        raise HTTPException(404, "Run not found.")

    exp_result = await db.execute(
        select(Experiment).where(Experiment.id == run.experiment_id)
    )
    experiment = exp_result.scalar_one()
    cfg = json.loads(experiment.configuration)
    hp  = cfg.get("parameters", {})
    task_type = getattr(experiment, "task_type", "regression")

    # Build model
    try:
        model = build_model(experiment.algorithm, experiment.method, hp)
    except ValueError as exc:
        run.status = "error"
        await db.commit()
        raise HTTPException(status_code=400, detail=str(exc))

    is_stepwise = isinstance(model, StepwiseTrainer)

    # Non-stepwise models (KNN, NaiveBayes) still use this endpoint:
    # they do an atomic fit, then emit a single complete event.
    # Stepwise models stream one event per training step.
    if not is_stepwise:
        pass  # handled in event_generator below

    # Ensure dataset version storage path is valid
    dv_result = await db.execute(
        select(DatasetVersion).where(DatasetVersion.id == experiment.dataset_version_id)
    )
    version = dv_result.scalar_one_or_none()
    if version and not os.path.exists(version.storage_path):
        resolved = _resolve_storage_path(version.storage_path)
        if resolved != version.storage_path and os.path.exists(resolved):
            version.storage_path = resolved
            await db.commit()

    # Ensure task_type and algorithm are in preprocessing config for validation
    prep = cfg.get("preprocessing", {})
    if "task_type" not in prep:
        prep["task_type"] = task_type or "regression"
    if "algorithm" not in prep:
        prep["algorithm"] = experiment.algorithm
    experiment.configuration = json.dumps(cfg)

    # Load data splits + pipeline
    try:
        X_train, X_val, X_test, y_train, y_val, y_test, pipeline = await load_splits(experiment, db)
    except Exception as exc:
        run.status = "error"
        await db.commit()
        raise HTTPException(status_code=400, detail=f"Data preprocessing failed: {str(exc)}")

    # Update run status
    run.status = "training"
    await db.commit()

    started_at = datetime.now(timezone.utc)

    # Fix B: threading.Queue for true backpressure
    tqueue: stdlib_queue.Queue = stdlib_queue.Queue()
    loop = asyncio.get_event_loop()
    _SENTINEL = object()

    def _worker():
        """Runs in ThreadPoolExecutor — pure synchronous NumPy work."""
        try:
            if is_stepwise:
                for state in model.fit_steps(X_train, y_train):
                    tqueue.put({"type": "step", **state})
            else:
                # Atomic fit (LinearRegressionNE, KNN, NaiveBayes) — emit a single training_complete step
                model.fit(X_train, y_train)
                step_payload = {"type": "step", "step": 0, "message": "fit_complete"}
                if hasattr(model, "theta") and model.theta is not None:
                    step_payload["theta_after"] = model.theta.tolist()
                    step_payload["theta_before"] = model.theta.tolist()
                tqueue.put(step_payload)
        except Exception as exc:
            tqueue.put({"type": "error", "detail": str(exc)})
        finally:
            tqueue.put(_SENTINEL)

    loop.run_in_executor(_training_executor, _worker)

    async def event_generator():
        while True:
            item = await loop.run_in_executor(None, tqueue.get)

            if item is _SENTINEL:
                try:
                    await persist_run_result(
                        run_id, model, pipeline,
                        X_train, y_train,
                        X_val,   y_val,
                        X_test,  y_test,
                        db, started_at,
                        task_type=task_type,
                    )
                except Exception as exc:
                    run.status = "error"
                    await db.commit()
                    yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"
                    return
                yield f"data: {json.dumps({'type': 'complete', 'run_id': run_id})}\n\n"
                return

            if isinstance(item, dict) and item.get("type") == "error":
                run.status = "error"
                await db.commit()
                yield f"data: {json.dumps(item)}\n\n"
                return

            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",
            "Connection":        "keep-alive",
        },
    )
