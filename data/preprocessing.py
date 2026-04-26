"""
=============================================================================
AI-Based Academic Risk Prediction System
Module: Data Preprocessing Pipeline
Author: Senior ML Engineer
Description: Modular, reusable preprocessing functions covering missing
             value imputation, outlier handling, scaling, splitting,
             correlation analysis, feature engineering, and class balancing.
=============================================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Optional

from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "attendance_pct",
    "internal_marks",
    "assignment_score",
    "prev_gpa",
    "study_hours_daily",
    "backlogs",
    "participation_score",
    "lms_activity_score",
]

TARGET_COL = "risk_binary"


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(path: str) -> pd.DataFrame:
    """Load dataset from CSV. Validates required columns exist."""
    df = pd.read_csv(path)
    required = FEATURE_COLS + [TARGET_COL]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")
    print(f"[✓] Loaded dataset: {df.shape[0]} rows × {df.shape[1]} cols")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. MISSING VALUE HANDLING
# ─────────────────────────────────────────────────────────────────────────────

def handle_missing_values(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    """
    Impute missing values for numeric feature columns.

    Args:
        df       : Input DataFrame
        strategy : 'mean', 'median', or 'most_frequent'
    Returns:
        DataFrame with no missing values in feature columns.
    """
    df = df.copy()
    imputer = SimpleImputer(strategy=strategy)
    before = df[FEATURE_COLS].isnull().sum().sum()
    df[FEATURE_COLS] = imputer.fit_transform(df[FEATURE_COLS])
    after = df[FEATURE_COLS].isnull().sum().sum()
    print(f"[✓] Missing values: {before} → {after} (strategy='{strategy}')")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. OUTLIER DETECTION & CAPPING (IQR Method)
# ─────────────────────────────────────────────────────────────────────────────

def detect_and_cap_outliers(df: pd.DataFrame, factor: float = 1.5) -> Tuple[pd.DataFrame, Dict]:
    """
    Detect outliers using IQR method and cap (Winsorize) them.

    Capping is preferred over removal in academic datasets because extreme
    values often represent genuine struggling students — we don't want to
    discard them.

    Args:
        df     : Input DataFrame (post imputation)
        factor : IQR multiplier (1.5 = standard, 3.0 = conservative)
    Returns:
        Tuple of (cleaned DataFrame, outlier stats dict)
    """
    df = df.copy()
    stats = {}

    for col in FEATURE_COLS:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr

        n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower=lower, upper=upper)
        stats[col] = {"lower_bound": lower, "upper_bound": upper, "outliers_capped": int(n_outliers)}

    total_outliers = sum(v["outliers_capped"] for v in stats.values())
    print(f"[✓] Outliers capped (IQR×{factor}): {total_outliers} total across all features")
    return df, stats


# ─────────────────────────────────────────────────────────────────────────────
# 4. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-informed composite features.

    New Features:
        - academic_performance_index : Weighted blend of GPA, marks, assignments
        - engagement_score           : Blend of attendance, participation, LMS
        - study_efficiency           : Assignment score per study hour (productivity)
        - risk_flag_backlogs         : Binary: 1 if student has any backlogs
    """
    df = df.copy()

    # Academic Performance Index (API): Normalized weighted academic output
    df["academic_performance_index"] = (
        0.40 * (df["prev_gpa"] / 10)
        + 0.35 * (df["internal_marks"] / 50)
        + 0.25 * (df["assignment_score"] / 100)
    ).round(4)

    # Engagement Score: How active/present is the student
    df["engagement_score"] = (
        0.45 * (df["attendance_pct"] / 100)
        + 0.30 * (df["participation_score"] / 10)
        + 0.25 * (df["lms_activity_score"] / 100)
    ).round(4)

    # Study Efficiency: Proxy for quality of study time
    df["study_efficiency"] = (
        df["assignment_score"] / (df["study_hours_daily"] + 0.1)
    ).round(4)

    # Backlog Flag
    df["risk_flag_backlogs"] = (df["backlogs"] > 0).astype(int)

    print(f"[✓] Feature engineering complete. New shape: {df.shape}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. FEATURE SELECTION (All engineered + base features)
# ─────────────────────────────────────────────────────────────────────────────

ENGINEERED_FEATURE_COLS = FEATURE_COLS + [
    "academic_performance_index",
    "engagement_score",
    "study_efficiency",
    "risk_flag_backlogs",
]


def get_X_y(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract features matrix X and target vector y."""
    X = df[ENGINEERED_FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()
    print(f"[✓] X shape: {X.shape} | y distribution:\n{y.value_counts()}")
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# 6. TRAIN-TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────

def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = 42
) -> Tuple:
    """
    Stratified train-test split to preserve class proportions.

    Returns:
        X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"[✓] Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────────────────────────────────────
# 7. FEATURE SCALING
# ─────────────────────────────────────────────────────────────────────────────

def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    method: str = "standard"
) -> Tuple[np.ndarray, np.ndarray, object]:
    """
    Scale features. Fit on train, transform both sets.

    Args:
        method: 'standard' (StandardScaler) or 'minmax' (MinMaxScaler)
    Returns:
        X_train_scaled, X_test_scaled, fitted_scaler
    """
    scaler = StandardScaler() if method == "standard" else MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    print(f"[✓] Scaling applied: {method}")
    return X_train_scaled, X_test_scaled, scaler


# ─────────────────────────────────────────────────────────────────────────────
# 8. CLASS BALANCING (SMOTE)
# ─────────────────────────────────────────────────────────────────────────────

def balance_classes(
    X_train: np.ndarray,
    y_train: pd.Series,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE (Synthetic Minority Over-sampling Technique) to training set.
    NEVER apply SMOTE to test set.

    Returns:
        X_resampled, y_resampled (as numpy arrays)
    """
    before_counts = pd.Series(y_train).value_counts().to_dict()
    if not SMOTE_AVAILABLE:
        print("[WARN] imblearn not installed. Skipping SMOTE. Install with: pip install imbalanced-learn")
        return X_train, np.array(y_train)
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    after_counts  = pd.Series(y_res).value_counts().to_dict()
    print(f"[✓] SMOTE applied: {before_counts} → {after_counts}")
    return X_res, y_res


# ─────────────────────────────────────────────────────────────────────────────
# 9. CORRELATION ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def compute_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Pearson correlation matrix on all numeric columns.
    Returns correlation DataFrame sorted by |correlation with target|.
    """
    numeric_cols = ENGINEERED_FEATURE_COLS + [TARGET_COL]
    corr_matrix = df[numeric_cols].corr()
    target_corr = corr_matrix[TARGET_COL].drop(TARGET_COL).abs().sort_values(ascending=False)
    print(f"[✓] Top features correlated with '{TARGET_COL}':")
    print(target_corr.to_string())
    return corr_matrix


# ─────────────────────────────────────────────────────────────────────────────
# 10. FULL PIPELINE RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_preprocessing_pipeline(csv_path: str):
    """
    End-to-end preprocessing pipeline. Returns all artifacts needed for modeling.

    Returns:
        dict with keys: X_train, X_test, y_train, y_test,
                        X_train_scaled, X_test_scaled,
                        X_balanced, y_balanced,
                        scaler, corr_matrix, df_processed, feature_names
    """
    print("\n" + "="*60)
    print(" ACADEMIC RISK — PREPROCESSING PIPELINE")
    print("="*60)

    df = load_dataset(csv_path)
    df = handle_missing_values(df, strategy="median")
    df, outlier_stats = detect_and_cap_outliers(df, factor=1.5)
    df = engineer_features(df)
    corr_matrix = compute_correlation(df)

    X, y = get_X_y(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    X_balanced, y_balanced = balance_classes(X_train_scaled, y_train)

    print("\n[✓] Preprocessing pipeline complete.\n")

    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled":  X_test_scaled,
        "X_balanced":     X_balanced,
        "y_balanced":     y_balanced,
        "scaler":         scaler,
        "corr_matrix":    corr_matrix,
        "df_processed":   df,
        "feature_names":  ENGINEERED_FEATURE_COLS,
    }


if __name__ == "__main__":
    base = Path(__file__).parent
    pipeline = run_preprocessing_pipeline(str(base / "academic_dataset.csv"))
    print("Pipeline keys:", list(pipeline.keys()))
