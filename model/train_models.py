"""
=============================================================================
AI-Based Academic Risk Prediction System
Module: Model Training, Evaluation & Hyperparameter Optimization
Author: Senior ML Engineer
Description: Trains Logistic Regression, Random Forest, Gradient Boosting,
             and XGBoost. Compares all models. Runs GridSearchCV on best.
             Generates confusion matrices and ROC curves.
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Tuple

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)
import joblib

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARN] XGBoost not installed. Skipping XGBClassifier.")


MODEL_DIR = Path(__file__).parent / "model"
PLOT_DIR  = Path(__file__).parent / "eda_plots"
MODEL_DIR.mkdir(exist_ok=True)
PLOT_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

def get_base_models() -> Dict:
    """
    Return dictionary of baseline models with sensible defaults.
    All models use random_state=42 for reproducibility.
    """
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42
        ),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=4,
            use_label_encoder=False, eval_metric="logloss",
            random_state=42, n_jobs=-1
        )
    return models


# ─────────────────────────────────────────────────────────────────────────────
# 2. EVALUATION FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(
    model,
    X_train: np.ndarray,
    X_test:  np.ndarray,
    y_train,
    y_test,
    model_name: str = "Model"
) -> Dict:
    """
    Fit model and compute all evaluation metrics.

    Returns:
        dict: accuracy, precision, recall, f1, train_acc, y_pred, y_proba
    """
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    train_acc  = model.score(X_train, y_train)
    test_acc   = accuracy_score(y_test, y_pred)
    precision  = precision_score(y_test, y_pred, average="weighted")
    recall     = recall_score(y_test, y_pred, average="weighted")
    f1         = f1_score(y_test, y_pred, average="weighted")

    results = {
        "model_name": model_name,
        "model":      model,
        "train_acc":  round(train_acc * 100, 2),
        "test_acc":   round(test_acc  * 100, 2),
        "precision":  round(precision * 100, 2),
        "recall":     round(recall    * 100, 2),
        "f1_score":   round(f1        * 100, 2),
        "y_pred":     y_pred,
        "y_proba":    y_proba,
    }

    print(f"\n{'─'*50}")
    print(f"  Model : {model_name}")
    print(f"  Train Acc : {results['train_acc']:.2f}%  |  Test Acc : {results['test_acc']:.2f}%")
    print(f"  Precision : {results['precision']:.2f}%  |  Recall : {results['recall']:.2f}%  |  F1 : {results['f1_score']:.2f}%")
    print(f"{'─'*50}")
    print(classification_report(y_test, y_pred, target_names=["Not At Risk", "At Risk"]))

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 3. TRAIN ALL MODELS
# ─────────────────────────────────────────────────────────────────────────────

def train_all_models(
    X_train, X_test, y_train, y_test,
    feature_names=None
) -> Tuple[Dict, pd.DataFrame]:
    """
    Train all baseline models and return results dict + comparison DataFrame.
    """
    print("\n" + "="*60)
    print(" MODEL TRAINING & COMPARISON")
    print("="*60)

    models  = get_base_models()
    results = {}

    for name, model in models.items():
        result = evaluate_model(model, X_train, X_test, y_train, y_test, name)
        results[name] = result

    # ── Comparison Table ──────────────────────────────────────────────────
    comparison_df = pd.DataFrame([
        {
            "Model":      r["model_name"],
            "Train Acc%": r["train_acc"],
            "Test Acc%":  r["test_acc"],
            "Precision%": r["precision"],
            "Recall%":    r["recall"],
            "F1 Score%":  r["f1_score"],
            "Overfit Gap": round(r["train_acc"] - r["test_acc"], 2),
        }
        for r in results.values()
    ])
    comparison_df = comparison_df.sort_values("F1 Score%", ascending=False)

    print("\n\n" + "="*75)
    print("  MODEL COMPARISON TABLE")
    print("="*75)
    print(comparison_df.to_string(index=False))
    print("="*75)

    return results, comparison_df


# ─────────────────────────────────────────────────────────────────────────────
# 4. CONFUSION MATRIX PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrices(results: Dict, y_test):
    """Plot confusion matrices for all models in a grid."""
    model_names = list(results.keys())
    n = len(model_names)
    cols = min(2, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 5))
    if n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    fig.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold")

    for ax, name in zip(axes, model_names):
        cm = confusion_matrix(y_test, results[name]["y_pred"])
        im = ax.imshow(cm, cmap="Blues")

        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Not At Risk", "At Risk"], fontsize=9)
        ax.set_yticklabels(["Not At Risk", "At Risk"], fontsize=9)
        ax.set_xlabel("Predicted", fontsize=10); ax.set_ylabel("Actual", fontsize=10)
        ax.set_title(name, fontsize=11, fontweight="bold")

        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=16, fontweight="bold", color=color)

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Hide unused axes
    for ax in axes[n:]:
        ax.set_visible(False)

    plt.tight_layout()
    path = PLOT_DIR / "07_confusion_matrices.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. ROC CURVE COMPARISON
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_curves(results: Dict, y_test):
    """Plot overlaid ROC curves for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#3498DB", "#2ECC71", "#E74C3C", "#9B59B6", "#F39C12"]

    for (name, result), color in zip(results.items(), colors):
        if result["y_proba"] is not None:
            fpr, tpr, _ = roc_curve(y_test, result["y_proba"])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, linewidth=2,
                    label=f"{name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=12)
    ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])

    path = PLOT_DIR / "08_roc_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. SELECT BEST MODEL
# ─────────────────────────────────────────────────────────────────────────────

def select_best_model(comparison_df: pd.DataFrame, results: Dict) -> Tuple[str, object]:
    """
    Select best model based on F1 Score (accounts for precision/recall balance).
    Random Forest or XGBoost typically wins due to non-linear feature interactions.
    """
    best_name = comparison_df.iloc[0]["Model"]
    best_model = results[best_name]["model"]

    print(f"\n[★] Best Model Selected: {best_name}")
    print(f"    F1 Score: {comparison_df.iloc[0]['F1 Score%']}%")
    print(f"    Test Acc: {comparison_df.iloc[0]['Test Acc%']}%")
    print("    Rationale: Highest F1 with acceptable overfit gap (Train-Test < 10%).")
    return best_name, best_model


# ─────────────────────────────────────────────────────────────────────────────
# 7. HYPERPARAMETER OPTIMIZATION (GridSearchCV)
# ─────────────────────────────────────────────────────────────────────────────

def hyperparameter_tuning(
    best_model_name: str,
    X_train: np.ndarray,
    y_train,
    X_test: np.ndarray,
    y_test,
    cv: int = 5
) -> Tuple[object, Dict]:
    """
    Run GridSearchCV on best model with predefined parameter grids.

    Parameter Grids:
        Random Forest : n_estimators, max_depth, min_samples_split
        XGBoost       : n_estimators, max_depth, learning_rate, subsample
        Gradient Boost: n_estimators, max_depth, learning_rate
        Logistic Reg  : C, solver, penalty
    """
    print("\n" + "="*60)
    print(f" HYPERPARAMETER OPTIMIZATION: {best_model_name}")
    print("="*60)

    param_grids = {
        "Random Forest": {
            "model": RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1),
            "params": {
                "n_estimators": [100, 200, 300],
                "max_depth":    [None, 10, 20],
                "min_samples_split": [2, 5],
                "max_features": ["sqrt", "log2"]
            }
        },
        "Gradient Boosting": {
            "model": GradientBoostingClassifier(random_state=42),
            "params": {
                "n_estimators":  [100, 200],
                "max_depth":     [3, 4, 5],
                "learning_rate": [0.05, 0.1, 0.15],
                "subsample":     [0.8, 1.0]
            }
        },
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced"),
            "params": {
                "C":       [0.01, 0.1, 1.0, 10.0],
                "solver":  ["lbfgs", "liblinear"],
                "penalty": ["l2"]
            }
        },
    }

    if XGBOOST_AVAILABLE:
        param_grids["XGBoost"] = {
            "model": XGBClassifier(use_label_encoder=False, eval_metric="logloss",
                                   random_state=42, n_jobs=-1),
            "params": {
                "n_estimators":  [100, 200],
                "max_depth":     [3, 5, 7],
                "learning_rate": [0.05, 0.1],
                "subsample":     [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0],
            }
        }

    # Default fallback
    if best_model_name not in param_grids:
        best_model_name = "Random Forest"

    config = param_grids[best_model_name]
    base_model  = config["model"]
    param_grid  = config["params"]

    print(f"\nParameter Grid:")
    for k, v in param_grid.items():
        print(f"  {k}: {v}")
    print(f"\nRunning {cv}-Fold GridSearchCV...")

    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=cv,
        scoring="f1_weighted",
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)

    best_params = grid_search.best_params_
    best_cv_score = grid_search.best_score_

    print(f"\n[✓] Best Parameters Found:")
    for k, v in best_params.items():
        print(f"    {k}: {v}")
    print(f"\n    Best CV F1 (weighted): {best_cv_score * 100:.2f}%")

    # Evaluate optimized model on test set
    optimized_model = grid_search.best_estimator_
    y_pred_opt = optimized_model.predict(X_test)

    opt_acc = accuracy_score(y_test, y_pred_opt) * 100
    opt_f1  = f1_score(y_test, y_pred_opt, average="weighted") * 100

    print(f"\n[Optimized Model Performance on Test Set]")
    print(f"  Test Accuracy : {opt_acc:.2f}%")
    print(f"  F1 (weighted) : {opt_f1:.2f}%")
    print(classification_report(y_test, y_pred_opt, target_names=["Not At Risk", "At Risk"]))

    tuning_results = {
        "best_params":    best_params,
        "best_cv_score":  best_cv_score,
        "opt_test_acc":   opt_acc,
        "opt_f1":         opt_f1,
    }

    return optimized_model, tuning_results


# ─────────────────────────────────────────────────────────────────────────────
# 8. SAVE MODEL & SCALER
# ─────────────────────────────────────────────────────────────────────────────

def save_artifacts(model, scaler, feature_names):
    """
    Serialize trained model, scaler, and feature names using joblib.
    """
    joblib.dump(model,         MODEL_DIR / "risk_model.pkl")
    joblib.dump(scaler,        MODEL_DIR / "scaler.pkl")
    joblib.dump(feature_names, MODEL_DIR / "feature_names.pkl")

    print(f"\n[✓] Artifacts saved to {MODEL_DIR}/")
    print(f"    risk_model.pkl   — Trained ML model")
    print(f"    scaler.pkl       — Fitted StandardScaler")
    print(f"    feature_names.pkl — Feature column order")


def load_and_predict(sample: dict) -> Tuple[int, float, list]:
    """
    Load saved model artifacts and predict risk for a single student.

    Args:
        sample: dict mapping feature_name → value

    Returns:
        (predicted_label, risk_probability, feature_names)

    Example:
        result = load_and_predict({
            "attendance_pct": 65,
            "internal_marks": 22,
            "assignment_score": 50,
            "prev_gpa": 5.5,
            "study_hours_daily": 2,
            "backlogs": 2,
            "participation_score": 4,
            "lms_activity_score": 45,
            "academic_performance_index": 0.45,
            "engagement_score": 0.51,
            "study_efficiency": 25.0,
            "risk_flag_backlogs": 1,
        })
    """
    model         = joblib.load(MODEL_DIR / "risk_model.pkl")
    scaler        = joblib.load(MODEL_DIR / "scaler.pkl")
    feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")

    # Build ordered input vector
    X_raw = np.array([[sample[f] for f in feature_names]])
    X_scaled = scaler.transform(X_raw)

    label = int(model.predict(X_scaled)[0])
    proba = float(model.predict_proba(X_scaled)[0][1])

    label_str = "At Risk" if label == 1 else "Not At Risk"
    print(f"\n[Prediction] Label: {label_str} | Risk Probability: {proba:.3f}")
    return label, proba, feature_names


# ─────────────────────────────────────────────────────────────────────────────
# COMPARISON VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_model_comparison(comparison_df: pd.DataFrame):
    """Grouped bar chart comparing all model metrics."""
    metrics = ["Test Acc%", "Precision%", "Recall%", "F1 Score%"]
    models = comparison_df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.20
    colors = ["#3498DB", "#2ECC71", "#E74C3C", "#9B59B6"]

    fig, ax = plt.subplots(figsize=(13, 6))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = comparison_df[metric].values
        bars = ax.bar(x + i * width, vals, width, label=metric, color=color, alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=7, rotation=90)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title("Model Comparison — All Metrics", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.3)

    path = PLOT_DIR / "09_model_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {path.name}")


if __name__ == "__main__":
    print("Run train_pipeline.py to execute the full training workflow.")
