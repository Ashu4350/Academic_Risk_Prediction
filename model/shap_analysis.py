"""
=============================================================================
AI-Based Academic Risk Prediction System
Module: Explainable AI — SHAP Integration
Author: Senior ML Engineer
Description: Uses SHAP (SHapley Additive exPlanations) to:
             1. Generate global feature importance summary plot
             2. Explain individual student prediction
             3. Produce report-ready interpretation text
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("[WARN] SHAP not installed. Run: pip install shap")

PLOT_DIR = Path(__file__).parent / "eda_plots"
PLOT_DIR.mkdir(exist_ok=True)


def run_shap_analysis(
    model,
    X_train: np.ndarray,
    X_test:  np.ndarray,
    feature_names: list,
    sample_idx: int = 0
):
    """
    Generate SHAP explainability artifacts for the trained model.

    Args:
        model        : Trained sklearn/XGBoost model (tree-based)
        X_train      : Scaled training features (numpy array)
        X_test       : Scaled test features (numpy array)
        feature_names: List of feature names in column order
        sample_idx   : Index of test sample to explain individually

    Outputs:
        - SHAP summary plot (global feature importance)
        - SHAP waterfall plot for sample student
        - Printed interpretation
    """
    if not SHAP_AVAILABLE:
        print("[✗] SHAP unavailable. Skipping explainability module.")
        return None

    print("\n" + "="*60)
    print(" EXPLAINABLE AI — SHAP ANALYSIS")
    print("="*60)

    # ── 1. Compute SHAP values ────────────────────────────────────────────
    print("[1] Computing SHAP values (TreeExplainer)...")

    # TreeExplainer works for RF, XGBoost, GradientBoosting
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
    except Exception as e:
        print(f"[WARN] TreeExplainer failed ({e}). Trying KernelExplainer (slower)...")
        background = shap.sample(X_train, 100)
        explainer = shap.KernelExplainer(model.predict_proba, background)
        shap_values = explainer.shap_values(X_test)

    # For binary classifiers, shap_values may be [class0_vals, class1_vals]
    if isinstance(shap_values, list):
        sv = shap_values[1]  # Use positive class (At Risk)
    else:
        sv = shap_values

    print(f"    SHAP values shape: {sv.shape}")

    # ── 2. GLOBAL SUMMARY PLOT ────────────────────────────────────────────
    print("[2] Generating SHAP summary plot...")

    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        sv,
        X_test,
        feature_names=feature_names,
        show=False,
        plot_size=None,
        max_display=12
    )
    plt.title("SHAP Summary — Feature Impact on At-Risk Prediction", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = PLOT_DIR / "10_shap_summary.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    [saved] {path.name}")

    # ── 3. MEAN |SHAP| FEATURE IMPORTANCE BAR CHART ───────────────────────
    print("[3] Generating mean |SHAP| importance bar chart...")

    mean_abs_shap = np.abs(sv).mean(axis=0)
    importance_df = pd.DataFrame({
        "Feature":    feature_names,
        "Mean |SHAP|": mean_abs_shap
    }).sort_values("Mean |SHAP|", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.RdYlGn_r(np.linspace(0.15, 0.85, len(importance_df)))
    bars = ax.barh(importance_df["Feature"], importance_df["Mean |SHAP|"],
                   color=colors, edgecolor="white")
    for bar, val in zip(bars, importance_df["Mean |SHAP|"]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8)
    ax.set_xlabel("Mean |SHAP Value| (Average Impact on Model Output)", fontsize=11)
    ax.set_title("Global Feature Importance via SHAP", fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    path2 = PLOT_DIR / "11_shap_feature_importance.png"
    plt.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    [saved] {path2.name}")

    # ── 4. INDIVIDUAL STUDENT EXPLANATION ─────────────────────────────────
    print(f"[4] Explaining sample student (index {sample_idx})...")

    sample_shap = sv[sample_idx]
    sample_vals = X_test[sample_idx]

    # Manual waterfall-style bar chart (portable without shap.plots.waterfall)
    sorted_idx = np.argsort(np.abs(sample_shap))[::-1][:10]  # Top-10
    feats  = [feature_names[i] for i in sorted_idx]
    svals  = [sample_shap[i]   for i in sorted_idx]
    fvals  = [sample_vals[i]   for i in sorted_idx]
    colors = ["#E74C3C" if s > 0 else "#2ECC71" for s in svals]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(len(feats)), svals, color=colors, edgecolor="white", height=0.6)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([f"{f}\n(val={v:.2f})" for f, v in zip(feats, fvals)], fontsize=9)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("SHAP Value (← Reduces Risk  |  Increases Risk →)", fontsize=10)
    ax.set_title(f"Individual SHAP Explanation — Student #{sample_idx}", fontsize=13, fontweight="bold")

    red_patch   = plt.Rectangle((0, 0), 1, 1, fc="#E74C3C")
    green_patch = plt.Rectangle((0, 0), 1, 1, fc="#2ECC71")
    ax.legend([red_patch, green_patch], ["Increases At-Risk prob", "Decreases At-Risk prob"], fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    path3 = PLOT_DIR / "12_shap_individual_student.png"
    plt.savefig(path3, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    [saved] {path3.name}")

    # ── 5. PRINT INTERPRETATION REPORT ────────────────────────────────────
    print("\n" + "─"*60)
    print("  SHAP INTERPRETATION — STUDENT #{} REPORT".format(sample_idx))
    print("─"*60)
    print(f"\n  Top influencing features for this student's prediction:\n")
    for i, (feat, sv_val, fv) in enumerate(zip(feats, svals, fvals), 1):
        direction = "↑ Increases" if sv_val > 0 else "↓ Decreases"
        print(f"  {i:2}. {feat:<30}  value={fv:7.2f}  SHAP={sv_val:+.4f}  → {direction} at-risk probability")

    print("\n  Global Interpretation:")
    top3 = importance_df.sort_values("Mean |SHAP|", ascending=False).head(3)
    for _, row in top3.iterrows():
        print(f"  • '{row['Feature']}' — mean impact: {row['Mean |SHAP|']:.4f}")
    print("\n  Note: Negative SHAP = protective factor. Positive SHAP = risk factor.")
    print("─"*60 + "\n")

    return {
        "shap_values": sv,
        "explainer":   explainer,
        "importance_df": importance_df,
    }


if __name__ == "__main__":
    print("Import and call run_shap_analysis() from train_pipeline.py")
