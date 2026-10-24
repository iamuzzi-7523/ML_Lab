from __future__ import annotations
from datetime import datetime
from uuid import uuid4
from sqlalchemy import String, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.core.database import Base


class Dataset(Base):
    """Logical dataset — the user-facing named entity."""
    __tablename__ = "datasets"

    id:         Mapped[str]      = mapped_column(String, primary_key=True, default=lambda: str(uuid4()))
    name:       Mapped[str]      = mapped_column(String, nullable=False)
    source:     Mapped[str]      = mapped_column(String, nullable=False)  # "upload" | "sample" | "synthetic"
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)

    versions: Mapped[list["DatasetVersion"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )


class DatasetVersion(Base):
    """Immutable snapshot of a dataset's actual content."""
    __tablename__ = "dataset_versions"

    id:            Mapped[str]      = mapped_column(String, primary_key=True, default=lambda: str(uuid4()))
    dataset_id:    Mapped[str]      = mapped_column(ForeignKey("datasets.id"), nullable=False)
    content_hash:  Mapped[str]      = mapped_column(String, nullable=False)  # SHA-256 of CSV bytes
    row_count:     Mapped[int]
    column_schema: Mapped[str]      = mapped_column(String, nullable=False)  # JSON: [{name, dtype, nullable}]
    storage_path:  Mapped[str]      = mapped_column(String, nullable=False)  # abs path to stored CSV
    created_at:    Mapped[datetime] = mapped_column(default=datetime.utcnow)

    dataset: Mapped["Dataset"] = relationship(back_populates="versions")
