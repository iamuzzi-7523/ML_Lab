"""Dataset API router."""
from __future__ import annotations

import json
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.database import get_session
from app.models.dataset import Dataset, DatasetVersion
from app.services.dataset_service import (
    load_sample, store_upload, get_preview, get_profile, SAMPLE_DATASETS
)

router = APIRouter(tags=["datasets"])


@router.get("/samples")
async def list_samples():
    """List all built-in sample datasets."""
    return [
        {"key": k, "name": v["name"], "description": v["description"]}
        for k, v in SAMPLE_DATASETS.items()
    ]


@router.post("/samples/{sample_key}/load")
async def load_sample_dataset(
    sample_key: str,
    db: AsyncSession = Depends(get_session),
):
    """Load a named sample dataset and return its Dataset + DatasetVersion."""
    try:
        dataset, version = await load_sample(db, sample_key)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {
        "id":         dataset.id,
        "name":       dataset.name,
        "source":     dataset.source,
        "version_id": version.id,
        "row_count":  version.row_count,
        "content_hash": version.content_hash,
    }


@router.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_session),
):
    """Upload a CSV file. Returns Dataset + DatasetVersion IDs."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Only CSV files are accepted.")
    csv_bytes = await file.read()
    if len(csv_bytes) > 10 * 1024 * 1024:  # 10 MB limit
        raise HTTPException(400, "File exceeds 10 MB size limit.")
    try:
        dataset, version = await store_upload(db, file.filename, csv_bytes)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc))
    return {
        "id":         dataset.id,
        "name":       dataset.name,
        "version_id": version.id,
        "row_count":  version.row_count,
    }


@router.get("")
async def list_datasets(db: AsyncSession = Depends(get_session)):
    """List all datasets."""
    result = await db.execute(select(Dataset).order_by(Dataset.created_at.desc()))
    datasets = result.scalars().all()
    return [
        {"id": ds.id, "name": ds.name, "source": ds.source, "created_at": ds.created_at}
        for ds in datasets
    ]


@router.get("/{dataset_id}/versions")
async def list_versions(
    dataset_id: str,
    db: AsyncSession = Depends(get_session),
):
    result = await db.execute(
        select(DatasetVersion)
        .where(DatasetVersion.dataset_id == dataset_id)
        .order_by(DatasetVersion.created_at.desc())
    )
    versions = result.scalars().all()
    return [
        {
            "id":           v.id,
            "row_count":    v.row_count,
            "content_hash": v.content_hash,
            "column_schema": json.loads(v.column_schema),
            "created_at":   v.created_at,
        }
        for v in versions
    ]


@router.get("/{version_id}/preview")
async def preview_dataset(
    version_id: str,
    n: int = 50,
    db: AsyncSession = Depends(get_session),
):
    result = await db.execute(
        select(DatasetVersion).where(DatasetVersion.id == version_id)
    )
    version = result.scalar_one_or_none()
    if version is None:
        raise HTTPException(404, "Dataset version not found.")
    return await get_preview(version, n)


@router.get("/{version_id}/profile")
async def profile_dataset(
    version_id: str,
    db: AsyncSession = Depends(get_session),
):
    result = await db.execute(
        select(DatasetVersion).where(DatasetVersion.id == version_id)
    )
    version = result.scalar_one_or_none()
    if version is None:
        raise HTTPException(404, "Dataset version not found.")
    return await get_profile(version)
