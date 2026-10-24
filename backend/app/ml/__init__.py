"""ML engine package."""
from .base import BaseModel, StepwiseTrainer
from .linear_regression import LinearRegressionGD, LinearRegressionNE
from .knn import KNNClassifier
from .logistic_regression import LogisticRegressionGD
from .decision_tree import DecisionTreeClassifier
from .naive_bayes import GaussianNaiveBayes
from .metrics import (
    PerClassMetrics,
    ClassificationMetrics,
    ClassificationRunMetrics,
    compute_classification_metrics,
)

__all__ = [
    "BaseModel",
    "StepwiseTrainer",
    # Regression
    "LinearRegressionGD",
    "LinearRegressionNE",
    # Classification
    "KNNClassifier",
    "LogisticRegressionGD",
    "DecisionTreeClassifier",
    "GaussianNaiveBayes",
    # Metrics
    "PerClassMetrics",
    "ClassificationMetrics",
    "ClassificationRunMetrics",
    "compute_classification_metrics",
]
