"""
Preprocessing pipeline — deterministic, recordable, leakage-safe.

INVARIANT (no data leakage):
  1. Split raw data into train / validation / test FIRST.
  2. Fit scaler ONLY on X_train.
  3. Transform X_val and X_test separately using the fitted scaler.
  Any helper that scales before splitting violates this invariant.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class PreprocessingPipeline:
    """Deterministic, recordable, leakage-safe preprocessing pipeline."""

    def __init__(self, config: dict):
        """
        config keys:
          features        : list[str]
          target          : str
          scaling         : "none" | "standard"
          missing_strategy: "drop" | "mean" | "median"
          split           : {train: float, validation: float, test: float, seed: int}
        """
        self.config = config
        self.scaler: StandardScaler | None = None
        self.train_feature_means: np.ndarray | None = None
        self.train_feature_stds: np.ndarray | None = None
        self._is_fitted = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray,
               np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns: X_train, X_val, X_test, y_train, y_val, y_test

        Internal order (leakage-safe):
          1. Select + impute
          2. Split FIRST
          3. Fit scaler on X_train ONLY
          4. Transform all three splits
        """
        cfg = self.config
        features = cfg["features"]
        target   = cfg["target"]

        # Step 1: select columns
        X_raw = df[features].copy()
        y_raw = df[target].copy()

        # Validate numeric features before conversion
        for col in features:
            if not pd.api.types.is_numeric_dtype(X_raw[col]):
                try:
                    X_raw[col] = pd.to_numeric(X_raw[col])
                except Exception:
                    raise ValueError(f"Feature column '{col}' contains non-numeric data and cannot be used for training.")

        # Validate numeric target for regression
        is_regression = (
            cfg.get("task_type") == "regression"
            or cfg.get("algorithm") == "linear_regression"
        )
        if is_regression:
            if not pd.api.types.is_numeric_dtype(y_raw):
                try:
                    y_raw = pd.to_numeric(y_raw)
                except Exception:
                    raise ValueError(f"Target column '{target}' contains non-numeric data but regression requires numeric values.")

        is_classification = (
            cfg.get("task_type") == "classification"
            or cfg.get("algorithm") in ("decision_tree", "naive_bayes", "knn", "logistic_regression")
        )
        if is_classification:
            # Check if target is continuous float
            if pd.api.types.is_float_dtype(y_raw):
                valid_y = y_raw.dropna()
                unique_vals = valid_y.unique()
                has_non_integers = any(not float(v).is_integer() for v in unique_vals if pd.notna(v))
                is_continuous = (
                    len(unique_vals) > 25
                    or (has_non_integers and len(unique_vals) > 10)
                    or (has_non_integers and len(unique_vals) > 3 and len(unique_vals) / max(len(valid_y), 1) > 0.25)
                )
                if is_continuous:
                    cat_cols = [
                        c for c in df.columns
                        if c != target and (not pd.api.types.is_numeric_dtype(df[c]) or df[c].nunique() <= 25)
                    ]
                    rec_msg = f" such as '{cat_cols[0]}'" if cat_cols else ""
                    raise ValueError(
                        f"Target column '{target}' contains continuous float values ({len(unique_vals)} unique values). "
                        f"Classification algorithms ({cfg.get('algorithm', 'classifier')}) require discrete class labels. "
                        f"Please select a categorical target{rec_msg} or switch to Linear Regression."
                    )
                # If target is discrete float (e.g. 0.0, 1.0, 2.0 or 0.5, 1.5), convert to discrete strings
                if not has_non_integers:
                    y_raw = y_raw.map(lambda v: str(int(v)) if pd.notna(v) and float(v).is_integer() else (str(v) if pd.notna(v) else np.nan))
                else:
                    y_raw = y_raw.map(lambda v: str(v) if pd.notna(v) else np.nan)
            elif not pd.api.types.is_string_dtype(y_raw) and not pd.api.types.is_object_dtype(y_raw):
                # Integer or boolean target for classification (e.g., 0, 1) -> ensure discrete string representation
                y_raw = y_raw.map(lambda v: str(v) if pd.notna(v) else np.nan)

        # Detect target type: numeric (regression) vs categorical (classification)
        _y_numeric = pd.api.types.is_numeric_dtype(y_raw)

        # Missing value handling
        strategy = cfg.get("missing_strategy", "median")
        if strategy == "drop":
            mask = X_raw.notna().all(axis=1) & y_raw.notna()
            X_raw = X_raw[mask]
            y_raw = y_raw[mask]
        elif strategy in ("mean", "median"):
            for col in features:
                if strategy == "mean":
                    X_raw[col] = X_raw[col].fillna(X_raw[col].mean())
                else:
                    X_raw[col] = X_raw[col].fillna(X_raw[col].median())
            # Only fill numeric targets; categorical targets: drop rows with missing
            if _y_numeric:
                y_raw = y_raw.fillna(y_raw.median())
            else:
                keep = X_raw.index[y_raw.notna()]
                X_raw = X_raw.loc[keep]
                y_raw = y_raw.loc[keep]

        X = X_raw.values.astype(float)
        # Keep categorical y as object array (do not cast to float)
        y = y_raw.values.astype(float) if _y_numeric else y_raw.values

        # Step 2: split FIRST (leakage-safe invariant)
        split_cfg  = cfg["split"]
        seed       = split_cfg["seed"]
        val_ratio  = split_cfg["validation"]
        test_ratio = split_cfg["test"]

        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_ratio, random_state=seed
        )
        val_ratio_adj = val_ratio / (1.0 - test_ratio)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val,
            test_size=val_ratio_adj, random_state=seed
        )

        # Step 3: fit scaler on X_train ONLY
        if cfg.get("scaling", "none") == "standard":
            self.scaler = StandardScaler()
            X_train = self.scaler.fit_transform(X_train)  # fit + transform
            X_val   = self.scaler.transform(X_val)        # transform only
            X_test  = self.scaler.transform(X_test)       # transform only
            self.train_feature_means = self.scaler.mean_
            self.train_feature_stds  = self.scaler.scale_

        self._is_fitted = True
        return X_train, X_val, X_test, y_train, y_val, y_test

    def transform_single(self, x_raw: np.ndarray) -> np.ndarray:
        """Transform a single raw input vector at prediction time."""
        if self.scaler is not None:
            return self.scaler.transform(x_raw.reshape(1, -1))[0]
        return x_raw

    def explain_transform(self, x_raw: np.ndarray) -> dict:
        """
        Return the preprocessing steps applied to a raw input so the UI
        can show the student what happened before the model saw the data.

        Returns:
          {
            "raw":    [6.5],
            "scaled": [0.839],
            "steps":  [{"feature": "study_hours", "raw_value": 6.5,
                        "mean_train": 4.2, "std_train": 2.74,
                        "formula": "(6.5 - 4.2) / 2.74",
                        "scaled_value": 0.839}]
          }
        When no scaling is active, `steps` is an empty list and
        `scaled` equals `raw`.
        """
        if self.scaler is None:
            return {"raw": x_raw.tolist(), "scaled": x_raw.tolist(), "steps": []}

        steps = []
        for i, (raw_val, mean, std) in enumerate(
            zip(x_raw, self.train_feature_means, self.train_feature_stds)
        ):
            feat_name  = self.config["features"][i]
            scaled_val = float((raw_val - mean) / std)
            steps.append({
                "feature":      feat_name,
                "raw_value":    float(raw_val),
                "mean_train":   float(mean),
                "std_train":    float(std),
                "formula":      f"({raw_val:.4g} - {mean:.4g}) / {std:.4g}",
                "scaled_value": scaled_val,
            })

        scaled = self.scaler.transform(x_raw.reshape(1, -1))[0].tolist()
        return {"raw": x_raw.tolist(), "scaled": scaled, "steps": steps}

    def to_manifest(self) -> dict:
        """Serializable preprocessing config for experiment reproducibility."""
        return {
            **self.config,
            "scaler_mean": self.train_feature_means.tolist()
                           if self.train_feature_means is not None else None,
            "scaler_std":  self.train_feature_stds.tolist()
                           if self.train_feature_stds is not None else None,
        }
