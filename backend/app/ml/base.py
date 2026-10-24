from abc import ABC, abstractmethod
from typing import Iterator
import numpy as np


class BaseModel(ABC):
    """Contract that every ML model must satisfy."""
    implementation_version = "1.0.0"

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None: ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict: ...

    @abstractmethod
    def explain(self, x: np.ndarray) -> dict:
        """Return a preprocessing-aware explanation (see Fix D)."""
        ...

    def get_visualization_state(self) -> dict:
        return {}


class StepwiseTrainer(ABC):
    """
    Mixin for models that expose step-by-step training.

    Implementing classes (Phase 1 → beyond):
      LinearRegressionGD  → BaseModel + StepwiseTrainer
      KMeans              → BaseModel + StepwiseTrainer
      DecisionTree        → BaseModel + StepwiseTrainer (animated construction)

    Non-stepwise models (fit() is atomic):
      LinearRegressionNE  → BaseModel only
      KNN                 → BaseModel only
      NaiveBayes          → BaseModel only

    The SSE training endpoint checks isinstance(model, StepwiseTrainer)
    to decide whether to stream steps or emit a single completion event.
    """

    @abstractmethod
    def fit_steps(self, X: np.ndarray, y: np.ndarray) -> Iterator[dict]:
        """
        Yield one fully-consistent state dict per training step.
        Each dict must contain at minimum:
          step, theta_before, gradient, theta_after, loss_before, loss_after
        """
        ...
