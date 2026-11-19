"""Experiments API router."""
from __future__ import annotations

import json
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.database import get_session
from app.models.dataset import DatasetVersion
from app.models.experiment import Experiment
from app.schemas.experiment import ExperimentCreate, ExperimentOut

router = APIRouter(tags=["experiments"])


@router.post("", status_code=201)
async def create_experiment(
    body: ExperimentCreate,
    db: AsyncSession = Depends(get_session),
):
    """Create a new experiment record."""
    # Verify dataset version exists
    dv_res = await db.execute(
        select(DatasetVersion).where(DatasetVersion.id == body.dataset_version_id)
    )
    if dv_res.scalar_one_or_none() is None:
        raise HTTPException(404, f"Dataset version '{body.dataset_version_id}' not found.")

    configuration = json.dumps({
        "method": body.method,
        "preprocessing": {
            "features":         body.features,
            "target":           body.target,
            "scaling":          body.parameters.get("scaling", "none"),
            "missing_strategy": body.parameters.get("missing_strategy", "median"),
            "task_type":        body.task_type,
            "algorithm":        body.algorithm,
            "split": {
                "train":      body.split.train,
                "validation": body.split.validation,
                "test":       body.split.test,
                "seed":       body.split.seed,
            },
        },
        "parameters": {k: v for k, v in body.parameters.items()
                       if k not in ("scaling", "missing_strategy")},
    })
    experiment = Experiment(
        dataset_version_id = body.dataset_version_id,
        algorithm          = body.algorithm,
        task_type          = body.task_type,
        method             = body.method,
        configuration      = configuration,
    )
    db.add(experiment)
    await db.commit()
    await db.refresh(experiment)
    return {"id": experiment.id, "created_at": experiment.created_at}


@router.get("")
async def list_experiments(db: AsyncSession = Depends(get_session)):
    """List all experiments, most recent first."""
    result = await db.execute(
        select(Experiment).order_by(Experiment.created_at.desc())
    )
    exps = result.scalars().all()
    return [
        {
            "id":                  e.id,
            "dataset_version_id":  e.dataset_version_id,
            "algorithm":           e.algorithm,
            "method":              e.method,
            "created_at":          e.created_at,
        }
        for e in exps
    ]


@router.get("/{experiment_id}")
async def get_experiment(
    experiment_id: str,
    db: AsyncSession = Depends(get_session),
):
    result = await db.execute(
        select(Experiment).where(Experiment.id == experiment_id)
    )
    exp = result.scalar_one_or_none()
    if exp is None:
        raise HTTPException(404, "Experiment not found.")
    return {
        "id":                 exp.id,
        "dataset_version_id": exp.dataset_version_id,
        "algorithm":          exp.algorithm,
        "method":             exp.method,
        "configuration":      json.loads(exp.configuration),
        "created_at":         exp.created_at,
    }
