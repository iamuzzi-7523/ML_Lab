"""
Dataset service — handles CSV storage, profiling, sample data, and
DatasetVersion creation with SHA-256 content hashing.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.models.dataset import Dataset, DatasetVersion

# Where uploaded and sample CSVs are stored
_DATA_DIR = Path(__file__).parent.parent.parent / "data"
_UPLOAD_DIR = _DATA_DIR / "uploads"
_SAMPLE_DIR = _DATA_DIR / "samples"
_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_DATASETS = {
    # ── Linear Regression ───────────────────────────────────────────────────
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
    "student_performance": {
        "name":        "Student Exam Performance (35 rows)",
        "description": "Study hours, attendance, practice tests → final score",
        "file":        "small_student_performance.csv",
        "task_type":   "regression",
    },
    "salary_experience": {
        "name":        "Salary vs Experience (30 rows)",
        "description": "Years of experience, age, education → salary",
        "file":        "small_salary_experience.csv",
        "task_type":   "regression",
    },
    "real_estate_valuation": {
        "name":        "Real Estate Valuation (414 rows)",
        "description": "House age, distance to MRT, stores → unit price",
        "file":        "benchmark_real_estate_valuation.csv",
        "task_type":   "regression",
    },
    "synthetic_housing": {
        "name":        "Synthetic Housing Prices (500 rows)",
        "description": "Area, bedrooms, neighborhood score → sale price",
        "file":        "synthetic_housing_prices.csv",
        "task_type":   "regression",
    },

    # ── Decision Tree ───────────────────────────────────────────────────────
    "loan_approval": {
        "name":        "Loan Approval (36 rows)",
        "description": "Credit score, income, debt ratio → Approved/Denied",
        "file":        "small_loan_approval.csv",
        "task_type":   "classification",
    },
    "iris_multiclass": {
        "name":        "Iris Multi-Class (45 rows)",
        "description": "Sepal & petal dimensions → Setosa, Versicolor, Virginica",
        "file":        "small_iris_multiclass.csv",
        "task_type":   "classification",
    },
    "wine_cultivars": {
        "name":        "Wine Cultivars (178 rows)",
        "description": "Alcohol, malic acid, flavonoids, color → 3 Cultivars",
        "file":        "benchmark_wine_cultivars.csv",
        "task_type":   "classification",
    },
    "orthogonal_regions": {
        "name":        "Orthogonal Spatial Zones (600 rows)",
        "description": "2D coordinates + sensor flux → 4 quadrant zones",
        "file":        "synthetic_orthogonal_regions.csv",
        "task_type":   "classification",
    },

    # ── Naive Bayes ─────────────────────────────────────────────────────────
    "medical_screening": {
        "name":        "Medical Screening (40 rows)",
        "description": "Glucose, insulin, BMI, blood pressure → Normal vs Diabetic",
        "file":        "small_medical_screening.csv",
        "task_type":   "classification",
    },
    "sensor_quality": {
        "name":        "Sensor Quality (45 rows)",
        "description": "Temperature, vibration, pressure → Grade A, B, C",
        "file":        "small_sensor_quality.csv",
        "task_type":   "classification",
    },
    "pima_diabetes": {
        "name":        "Pima Indians Diabetes (768 rows)",
        "description": "8 clinical features → Positive vs Negative outcome",
        "file":        "benchmark_pima_diabetes.csv",
        "task_type":   "classification",
    },
    "gaussian_signals": {
        "name":        "Gaussian Signal Sources (450 rows)",
        "description": "Signal Alpha, Beta, Gamma → Source 1, 2, 3",
        "file":        "synthetic_gaussian_signals.csv",
        "task_type":   "classification",
    },

    # ── Logistic Regression & KNN ───────────────────────────────────────────
    "exam_admission": {
        "name":        "Exam Admission (32 rows)",
        "description": "Exam 1 & Exam 2 scores → Admitted vs Rejected",
        "file":        "small_exam_admission.csv",
        "task_type":   "classification",
    },
    "customer_churn": {
        "name":        "Customer Churn (40 rows)",
        "description": "Tenure, monthly charges, tickets → Retained vs Churned",
        "file":        "small_customer_churn.csv",
        "task_type":   "classification",
    },
    "breast_cancer": {
        "name":        "Breast Cancer Wisconsin (569 rows)",
        "description": "Cell nuclei characteristics → Benign vs Malignant",
        "file":        "benchmark_breast_cancer.csv",
        "task_type":   "classification",
    },
    "two_moons": {
        "name":        "Two Moons (200 points)",
        "description": "Interleaving half-circles for non-linear boundaries",
        "file":        "two_moons.csv",
        "task_type":   "classification",
    },
    "fitness_membership": {
        "name":        "Fitness Membership (36 rows)",
        "description": "Visits per week & months active → Standard vs VIP",
        "file":        "small_fitness_membership.csv",
        "task_type":   "classification",
    },
    "haberman_survival": {
        "name":        "Haberman Survival (306 rows)",
        "description": "Age, operation year, positive nodes → 5yr Survival",
        "file":        "benchmark_haberman_survival.csv",
        "task_type":   "classification",
    },
    "iris": {
        "name":        "Iris Standard (150 rows)",
        "description": "150 samples, 4 features, 3 species (multi-class)",
        "file":        "iris.csv",
        "task_type":   "classification",
    },
}



# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sanitize_float(val: float | None) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, 4)
    except (ValueError, TypeError):
        return None


def _resolve_storage_path(stored_path: str) -> str:
    if not stored_path or not stored_path.strip():
        return stored_path
    if os.path.isfile(stored_path):
        return stored_path
    fname = Path(stored_path).name
    if not fname:
        return stored_path
    sample_candidate = _SAMPLE_DIR / fname
    if sample_candidate.is_file():
        return str(sample_candidate)
    upload_candidate = _UPLOAD_DIR / fname
    if upload_candidate.is_file():
        return str(upload_candidate)
    # Check Sample Datasets workspace directory and all subdirectories
    workspace_sample_dirs = [
        Path(__file__).parent.parent.parent.parent / "Sample Datasets",
        Path(__file__).parent.parent.parent / "Sample Datasets",
        Path("Sample Datasets"),
    ]
    for sdir in workspace_sample_dirs:
        if sdir.is_dir():
            for match in sdir.rglob(fname):
                if match.is_file():
                    return str(match.resolve())
    return stored_path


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
                "mean": _sanitize_float(desc.get("mean")),
                "std":  _sanitize_float(desc.get("std")),
                "min":  _sanitize_float(desc.get("min")),
                "q25":  _sanitize_float(desc.get("25%")),
                "q50":  _sanitize_float(desc.get("50%")),
                "q75":  _sanitize_float(desc.get("75%")),
                "max":  _sanitize_float(desc.get("max")),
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
    resolved_path = _resolve_storage_path(storage_path)
    df = pd.read_csv(resolved_path)
    schema, _ = _profile_df(df)
    version = DatasetVersion(
        dataset_id    = dataset.id,
        content_hash  = _hash_bytes(csv_bytes),
        row_count     = len(df),
        column_schema = json.dumps(schema),
        storage_path  = resolved_path,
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
        resolved_path = _resolve_storage_path(existing_version.storage_path)
        if not os.path.exists(existing_version.storage_path) or existing_version.storage_path != resolved_path:
            existing_version.storage_path = resolved_path
            await db.commit()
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
    stem = Path(filename).stem
    safe_name = "".join(c for c in stem if c.isalnum() or c in "_-")[:48]
    if not safe_name:
        safe_name = "upload"
    dest = str(_UPLOAD_DIR / f"{safe_name}_{uuid4().hex[:8]}.csv")
    try:
        df.to_csv(dest, index=False)
    except OSError as exc:
        raise ValueError(f"Failed to save uploaded file: {exc}") from exc

    dataset_name = stem[:100] if stem else "upload"
    dataset = await _get_or_create_dataset(db, dataset_name, "upload")
    version = await _create_version(db, dataset, csv_bytes, dest)
    await db.commit()
    return dataset, version


async def get_preview(version: DatasetVersion, n: int = 50) -> dict:
    """Return first n rows of a dataset version."""
    storage_path = _resolve_storage_path(version.storage_path)
    if not os.path.isfile(storage_path):
        raise HTTPException(status_code=404, detail=f"Dataset file not found: {Path(version.storage_path).name}")
    try:
        df = pd.read_csv(storage_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read dataset: {str(exc)}")
    clean_df = df.head(n).replace([float("inf"), float("-inf")], None).fillna("")
    return {
        "columns": [str(c) for c in df.columns],
        "rows":    clean_df.values.tolist(),
        "total_rows": len(df),
    }


async def get_profile(version: DatasetVersion) -> dict:
    """Return a rich profile of a dataset version."""
    storage_path = _resolve_storage_path(version.storage_path)
    if not os.path.isfile(storage_path):
        raise HTTPException(status_code=404, detail=f"Dataset file not found: {Path(version.storage_path).name}")
    try:
        df = pd.read_csv(storage_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read dataset: {str(exc)}")
    schema, stats = _profile_df(df)
    return {
        "row_count":    len(df),
        "column_count": len(df.columns),
        "columns":      schema,
        "stats":        stats,
    }
