"""
=============================================================================
AI-Based Academic Risk Prediction System
Module: Synthetic Dataset Generation
Author: Senior ML Engineer
Description: Generates a realistic synthetic academic dataset with
             logically-engineered risk labels based on domain knowledge.
=============================================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)


def generate_academic_dataset(n_samples: int = 1500, save_path: str = "academic_dataset.csv") -> pd.DataFrame:
    """
    Generate a realistic synthetic academic dataset.

    Feature Engineering Logic:
    --------------------------
    Each feature is drawn from realistic distributions observed in academic settings.
    Risk is computed as a weighted composite score, then thresholded into classes.

    Risk Score Formula:
        risk_score = (
            - 0.30 * normalized(attendance)
            - 0.20 * normalized(prev_gpa)
            - 0.15 * normalized(internal_marks)
            - 0.15 * normalized(assignment_score)
            - 0.10 * normalized(study_hours)
            + 0.15 * normalized(backlogs)         # positive = more risk
            - 0.10 * normalized(participation)
            - 0.05 * normalized(lms_activity)
        )
    Higher score → Higher risk.
    Thresholds: <33rd percentile = Low, 33-66th = Medium, >66th = High

    Returns:
        pd.DataFrame: Generated academic dataset
    """

    # ------------------------------------------------------------------ #
    #  1. BASE FEATURE GENERATION WITH REALISTIC DISTRIBUTIONS           #
    # ------------------------------------------------------------------ #

    # Attendance: Bimodal — most students attend 60–90%, some chronic absentees
    attendance = np.clip(
        np.where(
            np.random.rand(n_samples) < 0.15,                     # 15% at-risk cluster
            np.random.normal(45, 10, n_samples),                   # low attenders
            np.random.normal(78, 12, n_samples)                    # normal attenders
        ),
        20, 100
    ).astype(float)

    # Previous GPA: Range 0–10, skewed slightly right (most students average)
    prev_gpa = np.clip(
        np.random.beta(a=4, b=2, size=n_samples) * 10,
        1.5, 10.0
    ).round(2)

    # Internal Marks: Out of 50, correlated with GPA
    internal_marks = np.clip(
        prev_gpa * 3.8 + np.random.normal(0, 5, n_samples),
        5, 50
    ).round(1)

    # Assignment Score: Out of 100, correlated with study hours
    study_hours = np.clip(
        np.random.gamma(shape=3, scale=1.5, size=n_samples),
        0.5, 10.0
    ).round(1)

    assignment_score = np.clip(
        study_hours * 8 + np.random.normal(20, 10, n_samples),
        10, 100
    ).round(1)

    # Backlogs: Most students have 0, at-risk have 1–5
    backlogs = np.where(
        np.random.rand(n_samples) < 0.25,
        np.random.randint(1, 6, n_samples),
        0
    ).astype(int)

    # Participation Score: Out of 10
    participation = np.clip(
        np.random.normal(6.2, 2.1, n_samples),
        0, 10
    ).round(1)

    # LMS Activity Score: 0–100, correlated with attendance
    lms_activity = np.clip(
        attendance * 0.7 + np.random.normal(10, 10, n_samples),
        0, 100
    ).round(1)

    # ------------------------------------------------------------------ #
    #  2. COMPOSITE RISK SCORE (Academically Grounded Weighting)         #
    # ------------------------------------------------------------------ #

    def minmax(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-8)

    risk_score = (
        - 0.30 * minmax(attendance)
        - 0.20 * minmax(prev_gpa)
        - 0.15 * minmax(internal_marks)
        - 0.15 * minmax(assignment_score)
        - 0.10 * minmax(study_hours)
        + 0.15 * minmax(backlogs)
        - 0.10 * minmax(participation)
        - 0.05 * minmax(lms_activity)
    )

    # Add small noise to avoid perfect separability
    risk_score += np.random.normal(0, 0.02, n_samples)

    # ------------------------------------------------------------------ #
    #  3. RISK LABEL ENGINEERING (Percentile-Based Thresholds)           #
    # ------------------------------------------------------------------ #

    p33 = np.percentile(risk_score, 33)
    p66 = np.percentile(risk_score, 66)

    risk_label = np.where(risk_score < p33, "Low",
                 np.where(risk_score < p66, "Medium", "High"))

    # Binary label for classification (1 = At Risk = Medium or High)
    risk_binary = (risk_score >= p33).astype(int)

    # ------------------------------------------------------------------ #
    #  4. ASSEMBLE DATAFRAME                                              #
    # ------------------------------------------------------------------ #

    df = pd.DataFrame({
        "student_id":        [f"STU{str(i).zfill(4)}" for i in range(1, n_samples + 1)],
        "attendance_pct":    attendance.round(1),
        "internal_marks":    internal_marks,
        "assignment_score":  assignment_score,
        "prev_gpa":          prev_gpa,
        "study_hours_daily": study_hours,
        "backlogs":          backlogs,
        "participation_score": participation,
        "lms_activity_score":  lms_activity,
        "risk_label":        risk_label,
        "risk_binary":       risk_binary,
    })

    # ------------------------------------------------------------------ #
    #  5. INTRODUCE CONTROLLED MISSINGNESS (~3% per feature)             #
    # ------------------------------------------------------------------ #

    feature_cols = [
        "attendance_pct", "internal_marks", "assignment_score",
        "prev_gpa", "study_hours_daily", "participation_score", "lms_activity_score"
    ]
    for col in feature_cols:
        missing_idx = np.random.choice(n_samples, size=int(0.03 * n_samples), replace=False)
        df.loc[missing_idx, col] = np.nan

    # ------------------------------------------------------------------ #
    #  6. SAVE                                                             #
    # ------------------------------------------------------------------ #

    out_path = Path(save_path)
    df.to_csv(out_path, index=False)
    print(f"[✓] Dataset saved → {out_path.resolve()}")
    print(f"    Shape       : {df.shape}")
    print(f"    Risk Dist   :\n{df['risk_label'].value_counts()}")
    print(f"    Missing vals:\n{df[feature_cols].isnull().sum()}")

    return df


if __name__ == "__main__":
    df = generate_academic_dataset(
        n_samples=1500,
        save_path=str(Path(__file__).parent / "academic_dataset.csv")
    )
    print("\nSample rows:")
    print(df.head())
