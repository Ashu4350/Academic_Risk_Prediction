"""
=============================================================================
AI-Based Academic Risk Prediction System
Module: Master Training Pipeline
Author: Senior ML Engineer
Description: Orchestrates the full ML pipeline end-to-end:
             dataset → preprocessing → EDA → train → compare →
             hyperparameter tune → SHAP → save artifacts
=============================================================================
"""

import sys
from pathlib import Path

# ── Path setup ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "model"))

from data.generate_dataset import generate_academic_dataset
from data.preprocessing    import run_preprocessing_pipeline, ENGINEERED_FEATURE_COLS
from eda                   import run_eda
from model.train_models    import (
    train_all_models, plot_confusion_matrices, plot_roc_curves,
    select_best_model, hyperparameter_tuning, save_artifacts,
    plot_model_comparison
)
from model.shap_analysis   import run_shap_analysis


def run_full_pipeline():
    print("\n" + "█"*65)
    print("  AI-BASED ACADEMIC RISK PREDICTION SYSTEM")
    print("  Full Training Pipeline — B.Tech Major Project")
    print("█"*65 + "\n")

    CSV_PATH = ROOT / "data" / "academic_dataset.csv"

    # ── STEP 1: Generate Dataset ─────────────────────────────────────────
    print("\n[STEP 1/7] Generating synthetic academic dataset...")
    df_raw = generate_academic_dataset(n_samples=1500, save_path=str(CSV_PATH))

    # ── STEP 2: Preprocessing ────────────────────────────────────────────
    print("\n[STEP 2/7] Running preprocessing pipeline...")
    pipeline = run_preprocessing_pipeline(str(CSV_PATH))

    X_train_s = pipeline["X_balanced"]     # SMOTE-balanced + scaled
    y_train   = pipeline["y_balanced"]
    X_test_s  = pipeline["X_test_scaled"]
    y_test    = pipeline["y_test"]
    scaler    = pipeline["scaler"]
    df_proc   = pipeline["df_processed"]
    feat_names = pipeline["feature_names"]

    # ── STEP 3: EDA ──────────────────────────────────────────────────────
    print("\n[STEP 3/7] Running Exploratory Data Analysis...")
    run_eda(df_proc)

    # ── STEP 4: Train & Compare Models ───────────────────────────────────
    print("\n[STEP 4/7] Training and comparing all models...")
    results, comparison_df = train_all_models(X_train_s, X_test_s, y_train, y_test, feat_names)

    plot_confusion_matrices(results, y_test)
    plot_roc_curves(results, y_test)
    plot_model_comparison(comparison_df)

    # ── STEP 5: Select Best Model ─────────────────────────────────────────
    best_name, best_model = select_best_model(comparison_df, results)

    # ── STEP 6: Hyperparameter Tuning ────────────────────────────────────
    print("\n[STEP 6/7] Hyperparameter optimization...")
    optimized_model, tuning_results = hyperparameter_tuning(
        best_name, X_train_s, y_train, X_test_s, y_test, cv=5
    )

    # ── STEP 7: SHAP Explainability ───────────────────────────────────────
    print("\n[STEP 7/7] Running SHAP explainability analysis...")
    shap_results = run_shap_analysis(
        optimized_model, X_train_s, X_test_s, feat_names, sample_idx=0
    )

    # ── SAVE ALL ARTIFACTS ────────────────────────────────────────────────
    save_artifacts(optimized_model, scaler, feat_names)

    print("\n" + "█"*65)
    print("  PIPELINE COMPLETE ✓")
    print("  Model artifacts → ./model/")
    print("  EDA plots       → ./eda_plots/")
    print("  Run app.py for Streamlit deployment")
    print("█"*65 + "\n")

    return optimized_model, scaler, feat_names


if __name__ == "__main__":
    run_full_pipeline()
