"""Runs API router — results, history, prediction, cost surface."""
from __future__ import annotations

import json
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.database import get_session
from app.models.experiment import Run
from app.schemas.experiment import PredictRequest
from app.services.run_service import predict_and_explain, get_cost_surface_data

router = APIRouter(tags=["runs"])


@router.get("")
async def list_runs(db: AsyncSession = Depends(get_session)):
    """List all runs, most recent first."""
    result = await db.execute(select(Run).order_by(Run.started_at.desc()))
    runs = result.scalars().all()
    return [
        {
            "id":            r.id,
            "experiment_id": r.experiment_id,
            "status":        r.status,
            "final_metrics": json.loads(r.final_metrics) if r.final_metrics else None,
            "started_at":    r.started_at,
            "completed_at":  r.completed_at,
            "runtime_ms":    r.runtime_ms,
        }
        for r in runs
    ]


@router.get("/{run_id}")
async def get_run(run_id: str, db: AsyncSession = Depends(get_session)):
    """Get a completed run's final state and metrics (no history blob)."""
    result = await db.execute(select(Run).where(Run.id == run_id))
    run = result.scalar_one_or_none()
    if run is None:
        raise HTTPException(404, "Run not found.")
    return {
        "id":                run.id,
        "experiment_id":     run.experiment_id,
        "status":            run.status,
        "seed":              run.seed,
        "final_model_state": json.loads(run.final_model_state) if run.final_model_state else None,
        "final_metrics":     json.loads(run.final_metrics)     if run.final_metrics     else None,
        "started_at":        run.started_at,
        "completed_at":      run.completed_at,
        "runtime_ms":        run.runtime_ms,
    }


@router.get("/{run_id}/history")
async def get_run_history(run_id: str, db: AsyncSession = Depends(get_session)):
    """
    Return the full training history (used for replay).
    Fetched separately so the Experiments list doesn't download the full blob.
    """
    result = await db.execute(select(Run).where(Run.id == run_id))
    run = result.scalar_one_or_none()
    if run is None:
        raise HTTPException(404, "Run not found.")
    if run.training_history is None:
        raise HTTPException(404, "Training history not available for this run.")
    return {
        "run_id": run_id,
        "steps":  json.loads(run.training_history),
    }


@router.post("/{run_id}/predict")
async def predict(
    run_id: str,
    body: PredictRequest,
    db: AsyncSession = Depends(get_session),
):
    """
    Single-point prediction with preprocessing-aware explanation (Fix D).
    Returns preprocessing block (raw → scaled) + model block (θᵀx) + final prediction.
    """
    try:
        return await predict_and_explain(run_id, body.x, db)
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(400, f"Prediction error: {str(exc)}")


@router.post("/{run_id}/cost_surface")
async def cost_surface(run_id: str, db: AsyncSession = Depends(get_session)):
    """
    Compute and return 2D cost surface + gradient path for a completed
    single-feature linear regression run.
    """
    try:
        return await get_cost_surface_data(run_id, db)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(400, f"Cost surface computation failed: {str(exc)}")
