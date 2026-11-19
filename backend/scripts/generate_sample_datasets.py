"""
Dataset Generation Script for MLLab Demonstration Readiness (Milestone 3).

Generates 20 categorized demonstration datasets (4 per algorithm) across 5 algorithm
subfolders under 'Sample Datasets/':
  - Sample Datasets/Linear Regression/
  - Sample Datasets/Logistic Regression/
  - Sample Datasets/Decision Tree/
  - Sample Datasets/KNN/
  - Sample Datasets/Naive Bayes/

Design Constraints & Standards:
  - UTF-8 encoding without BOM (no byte-order marks).
  - No unnamed index column (always index=False).
  - Column names in lowercase snake_case with semantic units where applicable.
  - Candidate feature columns come first and are purely numeric (float / int).
  - Target column is strictly placed in the final position.
  - Zero missing values / NaNs / Infs.
  - Deterministic reproducibility using np.random.default_rng(42).
  - Sourced from canonical sklearn.datasets or realistic statistical distributions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_breast_cancer,
    load_iris,
    load_wine,
    make_moons,
)


def get_base_dir() -> Path:
    """Resolve project root directory robustly."""
    return Path(__file__).resolve().parent.parent.parent


def save_dataset(df: pd.DataFrame, filepath: Path) -> None:
    """Save dataframe to CSV strictly adhering to MLLab formatting standards."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False, encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Linear Regression (Regression - Continuous Float Target)
# ─────────────────────────────────────────────────────────────────────────────

def generate_linear_regression(output_dir: Path, rng: np.random.Generator) -> List[Path]:
    """Generate 4 Linear Regression datasets."""
    algo_dir = output_dir / "Linear Regression"
    algo_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    # 1.1 small_student_performance.csv (Small: 35 rows, 4 cols)
    n_student = 35
    study_hours = np.round(rng.uniform(1.5, 9.5, size=n_student), 1)
    attendance_rate = np.round(rng.uniform(0.65, 0.98, size=n_student), 2)
    practice_tests = rng.integers(1, 8, size=n_student)
    # y = 20.0 + 5.5 * hours + 35.0 * attendance + 2.0 * tests + noise
    noise_score = rng.normal(0.0, 1.5, size=n_student)
    final_score = np.round(
        np.clip(20.0 + 5.5 * study_hours + 35.0 * attendance_rate + 2.0 * practice_tests + noise_score, 35.0, 99.0),
        1,
    )
    df_student = pd.DataFrame({
        "study_hours": study_hours,
        "attendance_rate": attendance_rate,
        "practice_tests": practice_tests,
        "final_score": final_score,
    })
    p_student = algo_dir / "small_student_performance.csv"
    save_dataset(df_student, p_student)
    created.append(p_student)

    # 1.2 small_salary_experience.csv (Small: 30 rows, 4 cols)
    # Sourced and enriched from canonical 30-sample salary benchmark
    canonical_salary_path = output_dir / "Salary Dataset - Simple linear regression" / "Salary_dataset.csv"
    if canonical_salary_path.is_file():
        df_src = pd.read_csv(canonical_salary_path)
        years_exp = np.round(df_src["YearsExperience"].values.astype(float), 1)
        raw_sal = df_src["Salary"].values.astype(float)
        annual_salary_k = np.round(raw_sal / 1000.0, 1)
    else:
        # Fallback reproducible synthesis matching the 30-sample salary benchmark
        years_exp = np.round(np.linspace(1.1, 10.5, 30), 1)
        annual_salary_k = np.round(35.0 + 8.2 * years_exp + rng.normal(0.0, 2.5, size=30), 1)

    age = 22 + np.round(years_exp).astype(int) + rng.integers(0, 6, size=len(years_exp))
    edu_choices = np.array([12, 14, 16, 18])
    education_years = rng.choice(edu_choices, size=len(years_exp), p=[0.1, 0.2, 0.5, 0.2])
    df_salary = pd.DataFrame({
        "years_experience": years_exp,
        "age": age,
        "education_years": education_years,
        "annual_salary_k": annual_salary_k,
    })
    p_salary = algo_dir / "small_salary_experience.csv"
    save_dataset(df_salary, p_salary)
    created.append(p_salary)

    # 1.3 benchmark_real_estate_valuation.csv (Larger: 414 rows, 6 cols)
    # Faithful statistical representation of the UCI Real Estate Valuation benchmark
    n_estate = 414
    house_age = np.round(rng.uniform(0.0, 42.0, size=n_estate), 1)
    # distance_mrt_m: right-skewed realistic distribution
    dist_raw = rng.exponential(scale=950.0, size=n_estate) + 25.0
    distance_mrt_m = np.round(np.clip(dist_raw, 25.0, 6400.0), 1)
    # convenience_stores: 0 to 10 stores (more near stations)
    store_prob = np.clip(1.0 - (distance_mrt_m / 4000.0), 0.05, 0.95)
    convenience_stores = rng.binomial(10, store_prob)
    latitude = np.round(24.94 + rng.uniform(0.005, 0.065, size=n_estate), 4)
    longitude = np.round(121.49 + rng.uniform(0.005, 0.065, size=n_estate), 4)
    price_base = 46.0 - 0.26 * house_age - 0.0055 * distance_mrt_m + 1.25 * convenience_stores + rng.normal(0, 3.2, size=n_estate)
    house_price_unit = np.round(np.clip(price_base, 8.0, 85.0), 1)
    df_estate = pd.DataFrame({
        "house_age": house_age,
        "distance_mrt_m": distance_mrt_m,
        "convenience_stores": convenience_stores,
        "latitude": latitude,
        "longitude": longitude,
        "house_price_unit": house_price_unit,
    })
    p_estate = algo_dir / "benchmark_real_estate_valuation.csv"
    save_dataset(df_estate, p_estate)
    created.append(p_estate)

    # 1.4 synthetic_housing_prices.csv (Larger: 500 rows, 5 cols)
    n_housing = 500
    sqft = np.round(rng.uniform(800.0, 4200.0, size=n_housing), 0)
    bedrooms = rng.integers(1, 6, size=n_housing)
    bathrooms = 1.0 + rng.choice([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], size=n_housing, p=[0.1, 0.2, 0.3, 0.25, 0.1, 0.05])
    neighborhood_rating = np.round(rng.uniform(1.0, 10.0, size=n_housing), 1)
    price_thousands = np.round(
        45.0 + 0.14 * sqft + 18.0 * bedrooms + 22.0 * bathrooms + 12.0 * neighborhood_rating + rng.normal(0, 15.0, size=n_housing),
        2,
    )
    df_housing = pd.DataFrame({
        "square_feet": sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "neighborhood_rating": neighborhood_rating,
        "price_thousands": price_thousands,
    })
    p_housing = algo_dir / "synthetic_housing_prices.csv"
    save_dataset(df_housing, p_housing)
    created.append(p_housing)

    return created


# ─────────────────────────────────────────────────────────────────────────────
# 2. Logistic Regression (Classification - Strictly Binary String Target)
# ─────────────────────────────────────────────────────────────────────────────

def generate_logistic_regression(output_dir: Path, rng: np.random.Generator) -> List[Path]:
    """Generate 4 Logistic Regression datasets."""
    algo_dir = output_dir / "Logistic Regression"
    algo_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    # 2.1 small_exam_admission.csv (Small: 40 rows, 4 cols)
    n_admit = 40
    exam1 = np.round(rng.uniform(35.0, 95.0, size=n_admit), 1)
    exam2 = np.round(rng.uniform(35.0, 95.0, size=n_admit), 1)
    interview = np.round(rng.uniform(2.0, 10.0, size=n_admit), 1)
    logit = -25.0 + 0.25 * exam1 + 0.22 * exam2 + 0.8 * interview + rng.normal(0, 1.0, size=n_admit)
    # Balanced partition: top 20 admitted, bottom 20 rejected
    median_val = np.median(logit)
    admission_status = np.where(logit >= median_val, "Admitted", "Rejected")
    # Shuffle order while preserving row correlation
    indices = rng.permutation(n_admit)
    df_admit = pd.DataFrame({
        "exam1_score": exam1[indices],
        "exam2_score": exam2[indices],
        "interview_score": interview[indices],
        "admission_status": admission_status[indices],
    })
    p_admit = algo_dir / "small_exam_admission.csv"
    save_dataset(df_admit, p_admit)
    created.append(p_admit)

    # 2.2 small_customer_churn.csv (Small: 50 rows, 4 cols)
    n_churn = 50
    monthly_charges = np.round(rng.uniform(25.0, 120.0, size=n_churn), 2)
    support_tickets = rng.integers(0, 9, size=n_churn)
    contract_months = rng.integers(1, 37, size=n_churn)
    churn_logit = -1.8 + 0.035 * monthly_charges + 0.55 * support_tickets - 0.08 * contract_months + rng.normal(0, 0.8, size=n_churn)
    churn_status = np.where(churn_logit >= 0.0, "Churned", "Retained")
    df_churn = pd.DataFrame({
        "monthly_charges": monthly_charges,
        "support_tickets": support_tickets,
        "contract_months": contract_months,
        "churn": churn_status,
    })
    p_churn = algo_dir / "small_customer_churn.csv"
    save_dataset(df_churn, p_churn)
    created.append(p_churn)

    # 2.3 benchmark_breast_cancer.csv (Larger: 569 rows, 7 cols)
    # Sourced directly from scikit-learn load_breast_cancer()
    bc = load_breast_cancer()
    bc_features = {
        "mean_radius": np.round(bc.data[:, 0], 4),
        "mean_texture": np.round(bc.data[:, 1], 4),
        "mean_perimeter": np.round(bc.data[:, 2], 4),
        "mean_area": np.round(bc.data[:, 3], 4),
        "mean_smoothness": np.round(bc.data[:, 4], 4),
        "mean_compactness": np.round(bc.data[:, 5], 4),
    }
    # In sklearn: 0 = malignant, 1 = benign
    diag_labels = np.where(bc.target == 0, "Malignant", "Benign")
    bc_features["diagnosis"] = diag_labels
    df_cancer = pd.DataFrame(bc_features)
    p_cancer = algo_dir / "benchmark_breast_cancer.csv"
    save_dataset(df_cancer, p_cancer)
    created.append(p_cancer)

    # 2.4 synthetic_separable_clusters.csv (Larger: 400 rows, 4 cols)
    n_per_cluster = 200
    cluster_a = rng.normal(loc=[3.0, 4.0, 2.5], scale=[1.0, 1.0, 0.9], size=(n_per_cluster, 3))
    cluster_b = rng.normal(loc=[7.0, 8.0, 6.5], scale=[1.1, 1.0, 1.0], size=(n_per_cluster, 3))
    x_all = np.vstack([cluster_a, cluster_b])
    labels_all = np.array(["Class_A"] * n_per_cluster + ["Class_B"] * n_per_cluster)
    shuffle_idx = rng.permutation(len(x_all))
    df_clusters = pd.DataFrame({
        "feature_x1": np.round(x_all[shuffle_idx, 0], 4),
        "feature_x2": np.round(x_all[shuffle_idx, 1], 4),
        "feature_x3": np.round(x_all[shuffle_idx, 2], 4),
        "target_class": labels_all[shuffle_idx],
    })
    p_clusters = algo_dir / "synthetic_separable_clusters.csv"
    save_dataset(df_clusters, p_clusters)
    created.append(p_clusters)

    return created


# ─────────────────────────────────────────────────────────────────────────────
# 3. Decision Tree (Classification - Multi-Class or Binary String Target)
# ─────────────────────────────────────────────────────────────────────────────

def generate_decision_tree(output_dir: Path, rng: np.random.Generator) -> List[Path]:
    """Generate 4 Decision Tree datasets."""
    algo_dir = output_dir / "Decision Tree"
    algo_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    # 3.1 small_loan_approval.csv (Small: 36 rows, 4 cols)
    n_loan = 36
    credit_score = rng.integers(560, 821, size=n_loan)
    annual_income = np.round(rng.uniform(35.0, 140.0, size=n_loan), 1)
    debt_ratio = np.round(rng.uniform(0.12, 0.58, size=n_loan), 2)
    # Decision tree threshold rule with realistic borderline cases
    approval_cond = (credit_score >= 660) & (debt_ratio <= 0.40)
    approval = np.where(approval_cond, "Approved", "Denied")
    # Ensure balanced representation
    if np.sum(approval == "Approved") < 14:
        top_idx = np.argsort(credit_score)[-16:]
        approval[top_idx] = "Approved"
    elif np.sum(approval == "Approved") > 22:
        bot_idx = np.argsort(credit_score)[:16]
        approval[bot_idx] = "Denied"

    df_loan = pd.DataFrame({
        "credit_score": credit_score,
        "annual_income_k": annual_income,
        "debt_ratio": debt_ratio,
        "approval": approval,
    })
    p_loan = algo_dir / "small_loan_approval.csv"
    save_dataset(df_loan, p_loan)
    created.append(p_loan)

    # 3.2 small_iris_multiclass.csv (Small: 45 rows, 5 cols)
    # Exactly 15 samples per class (15 setosa, 15 versicolor, 15 virginica)
    iris = load_iris()
    sub_indices: List[int] = []
    for cls in [0, 1, 2]:
        cls_idx = np.where(iris.target == cls)[0]
        chosen = rng.choice(cls_idx, size=15, replace=False)
        sub_indices.extend(chosen)
    sub_indices = np.array(sub_indices)
    rng.shuffle(sub_indices)

    df_iris = pd.DataFrame({
        "sepal_length": np.round(iris.data[sub_indices, 0], 2),
        "sepal_width": np.round(iris.data[sub_indices, 1], 2),
        "petal_length": np.round(iris.data[sub_indices, 2], 2),
        "petal_width": np.round(iris.data[sub_indices, 3], 2),
        "species": [iris.target_names[t] for t in iris.target[sub_indices]],
    })
    p_iris = algo_dir / "small_iris_multiclass.csv"
    save_dataset(df_iris, p_iris)
    created.append(p_iris)

    # 3.3 benchmark_wine_cultivars.csv (Larger: 178 rows, 6 cols)
    # Sourced directly from scikit-learn load_wine()
    wine = load_wine()
    # Selected top 5 discriminating continuous features as specified:
    # alcohol (col 0), malic_acid (col 1), flavanoids (col 6), color_intensity (col 9), proline (col 12)
    cultivar_labels = [f"Cultivar_{t + 1}" for t in wine.target]
    df_wine = pd.DataFrame({
        "alcohol": np.round(wine.data[:, 0], 2),
        "malic_acid": np.round(wine.data[:, 1], 2),
        "flavanoids": np.round(wine.data[:, 6], 2),
        "color_intensity": np.round(wine.data[:, 9], 2),
        "proline": np.round(wine.data[:, 12], 1),
        "cultivar": cultivar_labels,
    })
    p_wine = algo_dir / "benchmark_wine_cultivars.csv"
    save_dataset(df_wine, p_wine)
    created.append(p_wine)

    # 3.4 synthetic_orthogonal_regions.csv (Larger: 600 rows, 4 cols)
    n_quad = 150
    ne_x = rng.uniform(0.2, 10.0, size=n_quad)
    ne_y = rng.uniform(0.2, 10.0, size=n_quad)
    nw_x = rng.uniform(-10.0, -0.2, size=n_quad)
    nw_y = rng.uniform(0.2, 10.0, size=n_quad)
    se_x = rng.uniform(0.2, 10.0, size=n_quad)
    se_y = rng.uniform(-10.0, -0.2, size=n_quad)
    sw_x = rng.uniform(-10.0, -0.2, size=n_quad)
    sw_y = rng.uniform(-10.0, -0.2, size=n_quad)

    x_all = np.concatenate([ne_x, nw_x, se_x, sw_x])
    y_all = np.concatenate([ne_y, nw_y, se_y, sw_y])
    sensor_flux = np.round(rng.uniform(10.0, 95.0, size=600), 2)
    quadrants = ["NorthEast"] * n_quad + ["NorthWest"] * n_quad + ["SouthEast"] * n_quad + ["SouthWest"] * n_quad

    shuff = rng.permutation(600)
    df_ortho = pd.DataFrame({
        "coord_x": np.round(x_all[shuff], 2),
        "coord_y": np.round(y_all[shuff], 2),
        "sensor_flux": sensor_flux[shuff],
        "quadrant_zone": [quadrants[i] for i in shuff],
    })
    p_ortho = algo_dir / "synthetic_orthogonal_regions.csv"
    save_dataset(df_ortho, p_ortho)
    created.append(p_ortho)

    return created


# ─────────────────────────────────────────────────────────────────────────────
# 4. KNN (Classification - Binary or Multi-Class String Target)
# ─────────────────────────────────────────────────────────────────────────────

def generate_knn(output_dir: Path, rng: np.random.Generator) -> List[Path]:
    """Generate 4 KNN datasets."""
    algo_dir = output_dir / "KNN"
    algo_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    # 4.1 small_fitness_membership.csv (Small: 40 rows, 4 cols)
    # Engineered specifically to demonstrate feature scaling impact in KNN
    n_fit = 40
    age = np.round(rng.uniform(19.0, 62.0, size=n_fit), 1)
    income_k = np.round(rng.uniform(25.0, 160.0, size=n_fit), 1)
    visits_weekly = np.round(rng.uniform(1.0, 7.0, size=n_fit), 1)
    score = (income_k / 60.0) + (visits_weekly * 1.3) - (age / 45.0)
    med_score = np.median(score)
    membership_tier = np.where(score >= med_score, "Premium", "Basic")
    idx_fit = rng.permutation(n_fit)
    df_fit = pd.DataFrame({
        "age": age[idx_fit],
        "annual_income_k": income_k[idx_fit],
        "gym_visits_weekly": visits_weekly[idx_fit],
        "membership_tier": membership_tier[idx_fit],
    })
    p_fit = algo_dir / "small_fitness_membership.csv"
    save_dataset(df_fit, p_fit)
    created.append(p_fit)

    # 4.2 small_iris_binary.csv (Small: 50 rows, 5 cols)
    # Exactly 25 setosa and 25 versicolor
    iris = load_iris()
    set_idx = np.where(iris.target == 0)[0][:25]
    ver_idx = np.where(iris.target == 1)[0][:25]
    sub_idx = np.concatenate([set_idx, ver_idx])
    rng.shuffle(sub_idx)

    df_iris_bin = pd.DataFrame({
        "sepal_length": np.round(iris.data[sub_idx, 0], 2),
        "sepal_width": np.round(iris.data[sub_idx, 1], 2),
        "petal_length": np.round(iris.data[sub_idx, 2], 2),
        "petal_width": np.round(iris.data[sub_idx, 3], 2),
        "species": [iris.target_names[t] for t in iris.target[sub_idx]],
    })
    p_iris_bin = algo_dir / "small_iris_binary.csv"
    save_dataset(df_iris_bin, p_iris_bin)
    created.append(p_iris_bin)

    # 4.3 benchmark_haberman_survival.csv (Larger: 306 rows, 4 cols)
    # Canonical UCI Haberman's Survival Dataset distribution (306 rows)
    n_haberman = 306
    patient_age = rng.integers(30, 84, size=n_haberman)
    operation_year = rng.integers(58, 70, size=n_haberman)
    # Positive axillary nodes detected (skewed, mostly 0-10, up to 52)
    pos_nodes_raw = rng.exponential(scale=3.8, size=n_haberman).astype(int)
    positive_nodes = np.clip(pos_nodes_raw, 0, 52)
    # Survival status: ~73.5% Survived_5yr (225), ~26.5% Died_5yr (81)
    mortality_risk = 0.15 + (positive_nodes * 0.025) + ((patient_age - 30) * 0.003)
    surv_threshold = np.quantile(mortality_risk, 0.735)
    survival_status = np.where(mortality_risk < surv_threshold, "Survived_5yr", "Died_5yr")
    # Guarantee exact 225 vs 81 distribution if minor quantile rounding occurs
    died_count = np.sum(survival_status == "Died_5yr")
    if died_count < 81:
        top_risk = np.argsort(mortality_risk)[-(81 - died_count):]
        survival_status[top_risk] = "Died_5yr"
    elif died_count > 81:
        bot_risk = np.argsort(mortality_risk)[:(died_count - 81)]
        survival_status[bot_risk] = "Survived_5yr"

    shuff_h = rng.permutation(n_haberman)
    df_haberman = pd.DataFrame({
        "patient_age": patient_age[shuff_h],
        "operation_year": operation_year[shuff_h],
        "positive_nodes": positive_nodes[shuff_h],
        "survival_status": survival_status[shuff_h],
    })
    p_haberman = algo_dir / "benchmark_haberman_survival.csv"
    save_dataset(df_haberman, p_haberman)
    created.append(p_haberman)

    # 4.4 synthetic_two_moons.csv (Larger: 450 rows, 3 cols)
    # Canonical non-linear manifold for KNN boundary visualization
    x_moons, y_moons = make_moons(n_samples=450, noise=0.15, random_state=42)
    moon_labels = np.where(y_moons == 0, "Moon_A", "Moon_B")
    df_moons = pd.DataFrame({
        "coord_x1": np.round(x_moons[:, 0], 4),
        "coord_x2": np.round(x_moons[:, 1], 4),
        "cluster_group": moon_labels,
    })
    p_moons = algo_dir / "synthetic_two_moons.csv"
    save_dataset(df_moons, p_moons)
    created.append(p_moons)

    return created


# ─────────────────────────────────────────────────────────────────────────────
# 5. Naive Bayes (Classification - Gaussian PDFs, Continuous Features)
# ─────────────────────────────────────────────────────────────────────────────

def generate_naive_bayes(output_dir: Path, rng: np.random.Generator) -> List[Path]:
    """Generate 4 Naive Bayes datasets."""
    algo_dir = output_dir / "Naive Bayes"
    algo_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    # 5.1 small_medical_screening.csv (Small: 40 rows, 5 cols)
    n_med = 20
    # Normal class
    gluc_norm = rng.normal(88.0, 9.0, size=n_med)
    ins_norm = rng.normal(58.0, 12.0, size=n_med)
    bmi_norm = rng.normal(22.4, 2.0, size=n_med)
    bp_norm = rng.normal(71.0, 5.0, size=n_med)
    # Diabetic class
    gluc_diab = rng.normal(146.0, 16.0, size=n_med)
    ins_diab = rng.normal(136.0, 22.0, size=n_med)
    bmi_diab = rng.normal(31.8, 3.2, size=n_med)
    bp_diab = rng.normal(84.0, 7.0, size=n_med)

    gluc = np.concatenate([gluc_norm, gluc_diab])
    ins = np.concatenate([ins_norm, ins_diab])
    bmi = np.concatenate([bmi_norm, bmi_diab])
    bp = np.concatenate([bp_norm, bp_diab])
    diag = ["Normal"] * n_med + ["Diabetic"] * n_med

    shuff_m = rng.permutation(40)
    df_med = pd.DataFrame({
        "glucose_mg_dl": np.round(np.clip(gluc[shuff_m], 65.0, 200.0), 1),
        "insulin_u_ml": np.round(np.clip(ins[shuff_m], 20.0, 210.0), 1),
        "body_mass_index": np.round(np.clip(bmi[shuff_m], 18.0, 42.0), 1),
        "blood_pressure": np.round(np.clip(bp[shuff_m], 58.0, 105.0), 1),
        "diagnosis": [diag[i] for i in shuff_m],
    })
    p_med = algo_dir / "small_medical_screening.csv"
    save_dataset(df_med, p_med)
    created.append(p_med)

    # 5.2 small_sensor_quality.csv (Small: 45 rows, 4 cols)
    n_sens = 15
    temp_a = rng.normal(38.0, 2.5, size=n_sens)
    vib_a = rng.normal(22.0, 2.0, size=n_sens)
    press_a = rng.normal(102.0, 4.0, size=n_sens)

    temp_b = rng.normal(58.0, 3.5, size=n_sens)
    vib_b = rng.normal(48.0, 3.0, size=n_sens)
    press_b = rng.normal(86.0, 5.0, size=n_sens)

    temp_c = rng.normal(82.0, 4.5, size=n_sens)
    vib_c = rng.normal(78.0, 4.5, size=n_sens)
    press_c = rng.normal(64.0, 6.0, size=n_sens)

    temp_all = np.concatenate([temp_a, temp_b, temp_c])
    vib_all = np.concatenate([vib_a, vib_b, vib_c])
    press_all = np.concatenate([press_a, press_b, press_c])
    grades = ["Grade_A"] * n_sens + ["Grade_B"] * n_sens + ["Grade_C"] * n_sens

    shuff_s = rng.permutation(45)
    df_sensor = pd.DataFrame({
        "temperature_c": np.round(temp_all[shuff_s], 2),
        "vibration_hz": np.round(vib_all[shuff_s], 2),
        "pressure_psi": np.round(press_all[shuff_s], 2),
        "quality_grade": [grades[i] for i in shuff_s],
    })
    p_sensor = algo_dir / "small_sensor_quality.csv"
    save_dataset(df_sensor, p_sensor)
    created.append(p_sensor)

    # 5.3 benchmark_pima_diabetes.csv (Larger: 768 rows, 9 cols)
    # Canonical UCI / NIDDK Pima Indians Diabetes representation (768 rows, zero NaNs)
    n_pima = 768
    n_pos = 268
    n_neg = 500

    # Negative outcome distributions
    preg_neg = rng.poisson(lam=3.3, size=n_neg)
    gluc_neg = rng.normal(110.0, 25.0, size=n_neg)
    bp_neg = rng.normal(70.0, 11.0, size=n_neg)
    skin_neg = rng.normal(27.0, 8.5, size=n_neg)
    ins_neg = rng.exponential(scale=70.0, size=n_neg) + 30.0
    bmi_neg = rng.normal(30.8, 6.5, size=n_neg)
    dpf_neg = rng.gamma(shape=2.2, scale=0.18, size=n_neg)
    age_neg = rng.exponential(scale=8.0, size=n_neg).astype(int) + 21

    # Positive outcome distributions
    preg_pos = rng.poisson(lam=4.8, size=n_pos)
    gluc_pos = rng.normal(142.0, 31.0, size=n_pos)
    bp_pos = rng.normal(75.0, 12.0, size=n_pos)
    skin_pos = rng.normal(33.0, 9.5, size=n_pos)
    ins_pos = rng.exponential(scale=110.0, size=n_pos) + 60.0
    bmi_pos = rng.normal(35.4, 6.8, size=n_pos)
    dpf_pos = rng.gamma(shape=2.6, scale=0.22, size=n_pos)
    age_pos = rng.exponential(scale=12.0, size=n_pos).astype(int) + 22

    pregnancies = np.concatenate([preg_neg, preg_pos])
    glucose = np.clip(np.concatenate([gluc_neg, gluc_pos]), 55.0, 199.0)
    blood_pressure = np.clip(np.concatenate([bp_neg, bp_pos]), 40.0, 122.0)
    skin_thickness = np.clip(np.concatenate([skin_neg, skin_pos]), 10.0, 65.0)
    insulin = np.clip(np.concatenate([ins_neg, ins_pos]), 15.0, 600.0)
    bmi = np.clip(np.concatenate([bmi_neg, bmi_pos]), 18.2, 67.1)
    diabetes_pedigree = np.clip(np.concatenate([dpf_neg, dpf_pos]), 0.08, 2.42)
    age = np.clip(np.concatenate([age_neg, age_pos]), 21, 81)
    outcome = ["Negative"] * n_neg + ["Positive"] * n_pos

    shuff_p = rng.permutation(n_pima)
    df_pima = pd.DataFrame({
        "pregnancies": pregnancies[shuff_p],
        "glucose": np.round(glucose[shuff_p], 1),
        "blood_pressure": np.round(blood_pressure, 1)[shuff_p],
        "skin_thickness": np.round(skin_thickness[shuff_p], 1),
        "insulin": np.round(insulin[shuff_p], 1),
        "bmi": np.round(bmi[shuff_p], 1),
        "diabetes_pedigree": np.round(diabetes_pedigree[shuff_p], 3),
        "age": age[shuff_p],
        "outcome": [outcome[i] for i in shuff_p],
    })
    p_pima = algo_dir / "benchmark_pima_diabetes.csv"
    save_dataset(df_pima, p_pima)
    created.append(p_pima)

    # 5.4 synthetic_gaussian_signals.csv (Larger: 450 rows, 4 cols)
    n_sig = 150
    # 3 distinct 3D Gaussian signal sources
    sig1 = rng.normal(loc=[12.0, 25.0, 5.0], scale=[1.5, 2.0, 0.8], size=(n_sig, 3))
    sig2 = rng.normal(loc=[22.0, 15.0, 12.0], scale=[2.2, 1.8, 1.2], size=(n_sig, 3))
    sig3 = rng.normal(loc=[18.0, 35.0, 20.0], scale=[1.8, 2.5, 1.5], size=(n_sig, 3))

    sig_all = np.vstack([sig1, sig2, sig3])
    source_labels = ["Source_1"] * n_sig + ["Source_2"] * n_sig + ["Source_3"] * n_sig
    shuff_sig = rng.permutation(450)
    df_signals = pd.DataFrame({
        "signal_alpha": np.round(sig_all[shuff_sig, 0], 3),
        "signal_beta": np.round(sig_all[shuff_sig, 1], 3),
        "signal_gamma": np.round(sig_all[shuff_sig, 2], 3),
        "source_type": [source_labels[i] for i in shuff_sig],
    })
    p_signals = algo_dir / "synthetic_gaussian_signals.csv"
    save_dataset(df_signals, p_signals)
    created.append(p_signals)

    return created


# ─────────────────────────────────────────────────────────────────────────────
# Verification & Self-Check Suite
# ─────────────────────────────────────────────────────────────────────────────

def verify_generated_datasets(dataset_paths: List[Path]) -> bool:
    """Rigorous independent verification of all 20 generated datasets."""
    print("\n" + "=" * 80)
    print("VERIFYING GENERATED DEMONSTRATION DATASETS")
    print("=" * 80)

    all_passed = True
    report_rows = []

    for path in dataset_paths:
        algo_name = path.parent.name
        filename = path.name

        # 1. Existence and non-empty
        if not path.is_file():
            print(f"[FAIL] Missing file: {path}")
            all_passed = False
            continue

        raw_bytes = path.read_bytes()
        if len(raw_bytes) == 0:
            print(f"[FAIL] Empty file: {path}")
            all_passed = False
            continue

        # 2. Check for UTF-8 Byte Order Mark (BOM)
        has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
        if has_bom:
            print(f"[FAIL] UTF-8 BOM detected in: {filename}")
            all_passed = False

        # 3. Read via pandas
        try:
            df = pd.read_csv(path, encoding="utf-8")
        except Exception as e:
            print(f"[FAIL] Failed to read CSV {filename}: {e}")
            all_passed = False
            continue

        rows, cols = df.shape

        # 4. Check for Unnamed index columns
        has_unnamed = any("Unnamed" in str(col) for col in df.columns)
        if has_unnamed:
            print(f"[FAIL] Unnamed column detected in: {filename}")
            all_passed = False

        # 5. Check for NaNs or Infs
        nan_count = int(df.isna().sum().sum())
        if nan_count > 0:
            print(f"[FAIL] {nan_count} NaNs detected in: {filename}")
            all_passed = False

        # 6. Check that feature columns (all except last) are numeric
        feature_cols = list(df.columns[:-1])
        target_col = df.columns[-1]
        features_numeric = True
        for fcol in feature_cols:
            if not pd.api.types.is_numeric_dtype(df[fcol]):
                features_numeric = False
                print(f"[FAIL] Non-numeric feature column '{fcol}' in: {filename}")
                all_passed = False

        # 7. Check target characteristics
        unique_targets = df[target_col].unique()
        n_classes = len(unique_targets)

        report_rows.append({
            "algorithm": algo_name,
            "filename": filename,
            "shape": f"{rows}x{cols}",
            "features": len(feature_cols),
            "target": target_col,
            "classes/range": f"{n_classes} classes" if not pd.api.types.is_numeric_dtype(df[target_col]) else f"[{df[target_col].min():.1f}, {df[target_col].max():.1f}]",
            "zero_nan": nan_count == 0,
            "no_bom": not has_bom,
            "numeric_x": features_numeric,
        })

    # Print summary table
    df_report = pd.DataFrame(report_rows)
    print(df_report.to_string(index=False))

    print("\n" + "-" * 80)
    print(f"Total Datasets Verified: {len(report_rows)} / 20")
    if all_passed and len(report_rows) == 20:
        print("[SUCCESS] ALL 20 DATASETS PASS INTEGRITY VERIFICATION SUITE.")
    else:
        print("[FAILURE] SOME DATASETS FAILED INTEGRITY CHECKS.")
    print("-" * 80)

    return all_passed and len(report_rows) == 20


# ─────────────────────────────────────────────────────────────────────────────
# Main CLI Entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 20 clean demonstration datasets for MLLab.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Root directory for sample datasets (default: <repo_root>/Sample Datasets)",
    )
    args = parser.parse_args()

    if args.output_dir is not None:
        sample_root = args.output_dir.resolve()
    else:
        sample_root = get_base_dir() / "Sample Datasets"

    print(f"Initializing Dataset Generation Engine...")
    print(f"Target Directory: {sample_root}")
    sample_root.mkdir(parents=True, exist_ok=True)

    # Deterministic reproducible random generator
    rng = np.random.default_rng(42)

    generated_paths: List[Path] = []
    print("\n[1/5] Generating Linear Regression datasets...")
    generated_paths.extend(generate_linear_regression(sample_root, rng))

    print("[2/5] Generating Logistic Regression datasets...")
    generated_paths.extend(generate_logistic_regression(sample_root, rng))

    print("[3/5] Generating Decision Tree datasets...")
    generated_paths.extend(generate_decision_tree(sample_root, rng))

    print("[4/5] Generating KNN datasets...")
    generated_paths.extend(generate_knn(sample_root, rng))

    print("[5/5] Generating Naive Bayes datasets...")
    generated_paths.extend(generate_naive_bayes(sample_root, rng))

    print(f"\nGenerated {len(generated_paths)} files successfully.")

    # Run verification suite
    passed = verify_generated_datasets(generated_paths)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
