"""
Dataset service — handles CSV storage, profiling, sample data, and
DatasetVersion creation with SHA-256 content hashing.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.models.dataset import Dataset, DatasetVersion

# Where uploaded and sample CSVs are stored
_DATA_DIR = Path(__file__).parent.parent.parent / "data"
_UPLOAD_DIR = _DATA_DIR / "uploads"
_SAMPLE_DIR = _DATA_DIR / "samples"
_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_DATASETS = {
    # ── Regression ────────────────────────────────────────────────────────
    "study_hours": {
        "name":        "Study Hours vs Marks",
        "description": "80 students — study hours → exam marks (linear relationship)",
        "file":        "study_hours.csv",
        "task_type":   "regression",
    },
    "linear_simple": {
        "name":        "Perfect Linear (y = 3x + 5)",
        "description": "60 clean samples for GD convergence demos",
        "file":        "linear_simple.csv",
        "task_type":   "regression",
    },
    # ── Classification ────────────────────────────────────────────────────
    "two_moons": {
        "name":        "Two Moons",
        "description": "200 points — two interleaving half-circles (binary classification)",
        "file":        "two_moons.csv",
        "task_type":   "classification",
    },
    "iris": {
        "name":        "Iris",
        "description": "150 samples, 4 features, 3 species (multi-class)",
        "file":        "iris.csv",
        "task_type":   "classification",
    },
    "breast_cancer": {
        "name":        "Breast Cancer (Wisconsin)",
        "description": "569 samples, 10 features — malignant vs benign (binary)",
        "file":        "breast_cancer.csv",
        "task_type":   "classification",
    },
}



# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _profile_df(df: pd.DataFrame) -> tuple[list[dict], dict]:
    """Return (column_schema, stats_dict)."""
    schema = []
    stats: dict = {}

    for col in df.columns:
        nullable    = bool(df[col].isna().any())
        unique_cnt  = int(df[col].nunique())
        dtype_str   = str(df[col].dtype)

        schema.append({
            "name":         col,
            "dtype":        dtype_str,
            "nullable":     nullable,
            "unique_count": unique_cnt,
        })

        col_stats: dict = {"null_count": int(df[col].isna().sum())}
        if pd.api.types.is_numeric_dtype(df[col]):
            desc = df[col].describe()
            col_stats.update({
                "mean":  round(float(desc["mean"]),  4),
                "std":   round(float(desc["std"]),   4),
                "min":   round(float(desc["min"]),   4),
                "q25":   round(float(desc["25%"]),   4),
                "q50":   round(float(desc["50%"]),   4),
                "q75":   round(float(desc["75%"]),   4),
                "max":   round(float(desc["max"]),   4),
            })
        stats[col] = col_stats

    return schema, stats


async def _get_or_create_dataset(
    db: AsyncSession, name: str, source: str
) -> Dataset:
    result = await db.execute(
        select(Dataset).where(Dataset.name == name, Dataset.source == source)
    )
    ds = result.scalar_one_or_none()
    if ds is None:
        ds = Dataset(name=name, source=source)
        db.add(ds)
        await db.flush()
    return ds


async def _create_version(
    db: AsyncSession,
    dataset: Dataset,
    csv_bytes: bytes,
    storage_path: str,
) -> DatasetVersion:
    df = pd.read_csv(storage_path)
    schema, _ = _profile_df(df)
    version = DatasetVersion(
        dataset_id    = dataset.id,
        content_hash  = _hash_bytes(csv_bytes),
        row_count     = len(df),
        column_schema = json.dumps(schema),
        storage_path  = storage_path,
    )
    db.add(version)
    await db.flush()
    return version


# ------------------------------------------------------------------
# Public API used by the router
# ------------------------------------------------------------------

async def load_sample(
    db: AsyncSession, sample_key: str
) -> tuple[Dataset, DatasetVersion]:
    """Load a built-in sample dataset and return Dataset + DatasetVersion."""
    if sample_key not in SAMPLE_DATASETS:
        raise ValueError(f"Unknown sample: {sample_key}")

    meta     = SAMPLE_DATASETS[sample_key]
    csv_path = str(_SAMPLE_DIR / meta["file"])
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Sample file not found: {csv_path}")

    csv_bytes = Path(csv_path).read_bytes()
    h         = _hash_bytes(csv_bytes)

    # Re-use existing version if hash matches
    result = await db.execute(
        select(DatasetVersion).where(DatasetVersion.content_hash == h)
    )
    existing_version = result.scalar_one_or_none()
    if existing_version is not None:
        ds_result = await db.execute(
            select(Dataset).where(Dataset.id == existing_version.dataset_id)
        )
        return ds_result.scalar_one(), existing_version

    dataset = await _get_or_create_dataset(db, meta["name"], "sample")
    version = await _create_version(db, dataset, csv_bytes, csv_path)
    await db.commit()
    return dataset, version


async def store_upload(
    db: AsyncSession, filename: str, csv_bytes: bytes
) -> tuple[Dataset, DatasetVersion]:
    """Store an uploaded CSV and return Dataset + DatasetVersion."""
    # Validate CSV
    import io
    try:
        df = pd.read_csv(io.BytesIO(csv_bytes))
    except Exception as exc:
        raise ValueError(f"Invalid CSV: {exc}") from exc

    if len(df) == 0:
        raise ValueError("CSV has no rows.")
    if len(df.columns) < 2:
        raise ValueError("CSV must have at least 2 columns.")
    if len(df) > 50_000:
        raise ValueError("CSV exceeds the 50,000 row limit.")

    # Save to disk
    safe_name = "".join(c for c in Path(filename).stem if c.isalnum() or c in "_-")
    dest = str(_UPLOAD_DIR / f"{safe_name}_{uuid4().hex[:8]}.csv")
    df.to_csv(dest, index=False)

    dataset = await _get_or_create_dataset(db, Path(filename).stem, "upload")
    version = await _create_version(db, dataset, csv_bytes, dest)
    await db.commit()
    return dataset, version


async def get_preview(version: DatasetVersion, n: int = 50) -> dict:
    """Return first n rows of a dataset version."""
    df = pd.read_csv(version.storage_path)
    return {
        "columns": df.columns.tolist(),
        "rows":    df.head(n).fillna("").values.tolist(),
        "total_rows": len(df),
    }


async def get_profile(version: DatasetVersion) -> dict:
    """Return a rich profile of a dataset version."""
    df = pd.read_csv(version.storage_path)
    schema, stats = _profile_df(df)
    return {
        "row_count":    len(df),
        "column_count": len(df.columns),
        "columns":      schema,
        "stats":        stats,
    }
