"""FastAPI application — MLLab backend."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.database import run_migrations
from app.api import datasets, experiments, training, runs


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run Alembic migrations on startup (Fix 3 + Fix 4 — no on_event)."""
    run_migrations()
    yield


app = FastAPI(
    title       = "MLLab API",
    version     = "1.0.0",
    description = "Interactive Machine Learning Playground — backend API",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["http://localhost:3000"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
    allow_credentials = True,
)

app.include_router(datasets.router,    prefix="/api/datasets")
app.include_router(experiments.router, prefix="/api/experiments")
app.include_router(training.router,    prefix="/api/training")
app.include_router(runs.router,        prefix="/api/runs")


@app.get("/api/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}
