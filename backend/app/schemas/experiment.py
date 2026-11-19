from __future__ import annotations
import math
from datetime import datetime
from typing import Any
from pydantic import BaseModel, field_validator, model_validator


# Algorithms that require exactly 2 features for 2D boundary visualisation
_BOUNDARY_ALGORITHMS = {"knn", "logistic_regression"}

# Valid (algorithm, task_type) combinations
_ALGORITHM_TASK_TYPES: dict[str, str] = {
    "linear_regression":   "regression",
    "knn":                 "classification",
    "logistic_regression": "classification",
    "decision_tree":       "classification",
    "naive_bayes":         "classification",
}


class SplitConfig(BaseModel):
    train:      float = 0.70
    validation: float = 0.15
    test:       float = 0.15
    seed:       int   = 42

    @field_validator("train", "validation", "test")
    @classmethod
    def must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Split ratios must be positive")
        return v


class ExperimentCreate(BaseModel):
    dataset_version_id: str
    algorithm:          str
    task_type:          str          # "regression" | "classification"
    method:             str          # "gradient_descent" | "normal_equation" | "default"
    features:           list[str]
    target:             str
    parameters:         dict[str, Any]
    split:              SplitConfig

    @field_validator("algorithm")
    @classmethod
    def valid_algorithm(cls, v: str) -> str:
        known = set(_ALGORITHM_TASK_TYPES.keys())
        if v not in known:
            raise ValueError(f"Unknown algorithm '{v}'. Choose from: {sorted(known)}")
        return v

    @field_validator("task_type")
    @classmethod
    def valid_task_type(cls, v: str) -> str:
        if v not in ("regression", "classification"):
            raise ValueError("task_type must be 'regression' or 'classification'")
        return v

    @model_validator(mode="after")
    def check_algorithm_task_compatibility(self) -> "ExperimentCreate":
        expected = _ALGORITHM_TASK_TYPES.get(self.algorithm)
        if expected and self.task_type != expected:
            raise ValueError(
                f"Algorithm '{self.algorithm}' requires task_type='{expected}', "
                f"got '{self.task_type}'."
            )
        # 2D Learning Mode: boundary algorithms require exactly 2 features
        if self.algorithm in _BOUNDARY_ALGORITHMS and len(self.features) != 2:
            raise ValueError(
                f"Algorithm '{self.algorithm}' requires exactly 2 features for boundary "
                f"visualization (2D Learning Mode). Got {len(self.features)} feature(s)."
            )
        return self


class ExperimentOut(BaseModel):
    id:                 str
    dataset_version_id: str
    algorithm:          str
    method:             str
    configuration:      str  # raw JSON
    created_at:         datetime

    class Config:
        from_attributes = True


class TrainingRequest(BaseModel):
    experiment_id: str
    seed:          int = 42


class RunOut(BaseModel):
    id:                str
    experiment_id:     str
    status:            str
    seed:              int
    final_model_state: dict | None = None
    final_metrics:     dict | None = None
    started_at:        datetime
    completed_at:      datetime | None = None
    runtime_ms:        int | None = None

    class Config:
        from_attributes = True


class PredictRequest(BaseModel):
    x: list[float]

    @field_validator("x")
    @classmethod
    def check_finite(cls, v: list[float]) -> list[float]:
        for val in v:
            if math.isnan(val) or math.isinf(val):
                raise ValueError("Input features must be finite numbers")
        return v


class PreprocessStep(BaseModel):
    feature:      str
    raw_value:    float
    mean_train:   float
    std_train:    float
    formula:      str
    scaled_value: float


class ExplainTerm(BaseModel):
    label:         str
    coef:          float
    feature_value: float
    value:         float


class ExplainResult(BaseModel):
    formula:    str
    terms:      list[ExplainTerm]
    prediction: float


class PredictResponse(BaseModel):
    preprocessing:  dict        # {raw, scaled, steps}
    explanation:    dict        # algorithm-specific
    prediction:     Any         # float (regression) | str/int (classification)
    probabilities:  dict | None = None  # {class_label: prob} | None if model has no predict_proba
