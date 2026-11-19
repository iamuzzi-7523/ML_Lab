"""
Shared classification metric types used by all Phase 2 algorithms.
Uses dataclasses (not Pydantic) since these are internal ML-layer types
that get serialised to JSON when stored in Run.final_metrics.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class PerClassMetrics:
    label:     Any    # str | int — original class label
    precision: float  # zero_division=0
    recall:    float  # zero_division=0
    f1:        float  # zero_division=0
    support:   int    # number of true instances in this class


@dataclass
class ClassificationMetrics:
    accuracy:             float
    # Macro — all classes weighted equally
    precision_macro:      float
    recall_macro:         float
    f1_macro:             float
    # Weighted — accounts for class imbalance
    precision_weighted:   float
    recall_weighted:      float
    f1_weighted:          float
    # Structured per-class detail
    class_labels:         list   # sorted list of unique class labels
    per_class:            list[PerClassMetrics]
    # 2D confusion matrix — row=true, col=predicted, ordered by class_labels
    confusion_matrix:     list[list[int]]
    n:                    int
    zero_division:        int = 0   # convention used throughout (sklearn zero_division=0)

    def to_dict(self) -> dict:
        """JSON-serialisable representation."""
        d = asdict(self)
        # Convert numpy types to Python native
        d["class_labels"] = [str(l) for l in self.class_labels]
        # Frontend compatibility aliases
        d["macro_f1"] = float(self.f1_macro) if self.f1_macro is not None else 0.0
        d["weighted_f1"] = float(self.f1_weighted) if self.f1_weighted is not None else 0.0
        return d


@dataclass
class ClassificationRunMetrics:
    """Holds train / validation / test classification metrics separately."""
    train:      ClassificationMetrics
    validation: ClassificationMetrics
    test:       ClassificationMetrics

    def to_dict(self) -> dict:
        return {
            "train":      self.train.to_dict(),
            "validation": self.validation.to_dict(),
            "test":       self.test.to_dict(),
        }


def compute_classification_metrics(
    y_true, y_pred, class_labels: list | None = None
) -> ClassificationMetrics:
    """
    Compute all classification metrics from true and predicted labels.
    Uses sklearn with zero_division=0 throughout.
    """
    import numpy as np
    from sklearn.metrics import (
        accuracy_score, precision_recall_fscore_support,
        confusion_matrix as sk_confusion_matrix,
    )

    y_true = np.asarray([str(x) for x in y_true])
    y_pred = np.asarray([str(x) for x in y_pred])

    if class_labels is None:
        class_labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    class_labels = sorted([str(l) for l in class_labels])
    labels_str   = class_labels

    acc = float(accuracy_score(y_true, y_pred))

    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", labels=class_labels, zero_division=0
    )
    p_weighted, r_weighted, f_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", labels=class_labels, zero_division=0
    )
    p_per, r_per, f_per, sup_per = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=class_labels, zero_division=0
    )

    per_class = [
        PerClassMetrics(
            label=labels_str[i],
            precision=float(p_per[i]),
            recall=float(r_per[i]),
            f1=float(f_per[i]),
            support=int(sup_per[i]),
        )
        for i in range(len(class_labels))
    ]

    cm = sk_confusion_matrix(y_true, y_pred, labels=class_labels)

    return ClassificationMetrics(
        accuracy=acc,
        precision_macro=float(p_macro),
        recall_macro=float(r_macro),
        f1_macro=float(f_macro),
        precision_weighted=float(p_weighted),
        recall_weighted=float(r_weighted),
        f1_weighted=float(f_weighted),
        class_labels=labels_str,
        per_class=per_class,
        confusion_matrix=cm.tolist(),
        n=int(len(y_true)),
    )
