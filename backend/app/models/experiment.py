from __future__ import annotations
from datetime import datetime
from typing import Optional
from uuid import uuid4
from sqlalchemy import String, Integer, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.core.database import Base


class Experiment(Base):
    """An experiment ties a DatasetVersion to an algorithm + configuration."""
    __tablename__ = "experiments"

    id:                  Mapped[str]      = mapped_column(String, primary_key=True, default=lambda: str(uuid4()))
    dataset_version_id:  Mapped[str]      = mapped_column(ForeignKey("dataset_versions.id"), nullable=False)
    algorithm:           Mapped[str]      = mapped_column(String, nullable=False)
    task_type:           Mapped[str]      = mapped_column(String, nullable=False, default="regression")
    # "regression" | "classification"
    method:              Mapped[str]      = mapped_column(String, nullable=False)
    configuration:       Mapped[str]      = mapped_column(String, nullable=False)  # JSON blob
    created_at:          Mapped[datetime] = mapped_column(default=datetime.utcnow)

    runs: Mapped[list["Run"]] = relationship(
        back_populates="experiment", cascade="all, delete-orphan"
    )


class Run(Base):
    """A single training execution of an Experiment."""
    __tablename__ = "runs"

    id:                Mapped[str]           = mapped_column(String, primary_key=True, default=lambda: str(uuid4()))
    experiment_id:     Mapped[str]           = mapped_column(ForeignKey("experiments.id"), nullable=False)
    status:            Mapped[str]           = mapped_column(String, nullable=False, default="queued")
    # "queued" | "training" | "complete" | "error"
    seed:              Mapped[int]           = mapped_column(Integer, default=42)

    # Separated fields (Fix 6)
    final_model_state: Mapped[Optional[str]] = mapped_column(String, nullable=True)  # JSON: {theta, method}
    final_metrics:     Mapped[Optional[str]] = mapped_column(String, nullable=True)  # JSON: {train_mse, val_mse, test_mse, ...}
    training_history:  Mapped[Optional[str]] = mapped_column(String, nullable=True)  # JSON: [{step, ...}]

    started_at:        Mapped[datetime]      = mapped_column(default=datetime.utcnow)
    completed_at:      Mapped[Optional[datetime]] = mapped_column(nullable=True)
    runtime_ms:        Mapped[Optional[int]]      = mapped_column(nullable=True)

    experiment: Mapped["Experiment"] = relationship(back_populates="runs")
