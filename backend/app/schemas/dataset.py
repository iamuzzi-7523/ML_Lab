from __future__ import annotations
from datetime import datetime
from pydantic import BaseModel


class ColumnInfo(BaseModel):
    name: str
    dtype: str
    nullable: bool
    unique_count: int | None = None


class DatasetVersionOut(BaseModel):
    id: str
    dataset_id: str
    content_hash: str
    row_count: int
    column_schema: list[ColumnInfo]
    storage_path: str
    created_at: datetime

    class Config:
        from_attributes = True


class DatasetOut(BaseModel):
    id: str
    name: str
    source: str
    created_at: datetime
    versions: list[DatasetVersionOut] = []

    class Config:
        from_attributes = True


class DatasetProfileOut(BaseModel):
    row_count: int
    column_count: int
    columns: list[ColumnInfo]
    stats: dict  # {col_name: {mean, std, min, max, q25, q50, q75, null_count}}
