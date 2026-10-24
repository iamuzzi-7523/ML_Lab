"""Generate all Phase 2 sample CSV files."""
from sklearn.datasets import load_breast_cancer
import pandas as pd
from pathlib import Path

sample_dir = Path(__file__).parent.parent / "data" / "samples"
sample_dir.mkdir(parents=True, exist_ok=True)

# ── breast_cancer ──────────────────────────────────────────────────────────
bc = load_breast_cancer()
df = pd.DataFrame(bc.data, columns=bc.feature_names)
df["diagnosis"] = pd.Series(bc.target).map({0: "malignant", 1: "benign"})

# Keep 10 most informative features for a manageable UI
keep = [
    "mean radius", "mean texture", "mean perimeter", "mean area",
    "mean smoothness", "mean compactness", "mean concavity",
    "mean concave points", "mean symmetry", "mean fractal dimension",
]
df = df[keep + ["diagnosis"]]
df.to_csv(sample_dir / "breast_cancer.csv", index=False)
print(f"breast_cancer.csv: {len(df)} rows, {len(df.columns)} cols")

# ── Verify existing samples ────────────────────────────────────────────────
for fname in ["study_hours.csv", "linear_simple.csv", "two_moons.csv", "iris.csv"]:
    p = sample_dir / fname
    status = "exists" if p.exists() else "MISSING"
    print(f"{fname}: {status}")

print("Done.")
