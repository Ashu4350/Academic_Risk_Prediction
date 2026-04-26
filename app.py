"""
=============================================================================
AI-Based Academic Risk Prediction System
Module: Streamlit Web Application (app.py)
Author: Senior ML Engineer
Description: Production-ready Streamlit application with:
             - Professional sidebar form for student inputs
             - Risk prediction + probability display
             - Confidence gauge visualization
             - Dynamic, personalized improvement suggestions
             - Error handling for missing model artifacts
=============================================================================
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import os

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Academic Risk Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main {
        background: radial-gradient(circle at top right, rgba(255, 102, 204, 0.14), transparent 28%),
                    radial-gradient(circle at bottom left, rgba(0, 221, 255, 0.12), transparent 28%),
                    linear-gradient(180deg, #070b2e 0%, #0f1b4c 35%, #4f45af 70%, #0e1f47 100%);
        color: #f3f4f8;
    }
    .stApp { font-family: 'Inter', 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }

    .risk-card {
        padding: 28px;
        border-radius: 24px;
        text-align: center;
        margin: 22px 0;
        box-shadow: 0 18px 60px rgba(0, 125, 255, 0.18);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        border: 1px solid rgba(255,255,255,0.2);
        backdrop-filter: blur(18px);
        background: rgba(15, 23, 54, 0.86);
        position: relative;
        overflow: hidden;
    }
    .risk-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.18), transparent);
        animation: shimmer 2.5s infinite;
    }
    .risk-card:hover {
        transform: translateY(-8px) scale(1.01);
        box-shadow: 0 22px 72px rgba(0, 125, 255, 0.26);
    }
    .risk-high   { background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 50%, #ffb347 100%); color: white; }
    .risk-medium { background: linear-gradient(135deg, #f8a80f 0%, #ffe066 50%, #ffec96 100%); color: #111827; }
    .risk-low    { background: linear-gradient(135deg, #2af598 0%, #009efd 50%, #4f00bc 100%); color: white; }

    .metric-box {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 45%, #22d3ee 100%);
        color: white;
        padding: 20px;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 10px 30px rgba(79, 70, 229, 0.24);
        margin: 8px 0;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        border: 1px solid rgba(255,255,255,0.16);
    }
    .metric-box:hover {
        transform: scale(1.05);
        box-shadow: 0 14px 38px rgba(79, 70, 229, 0.35);
    }
    .metric-label { font-size: 13px; color: rgba(255,255,255,0.82); font-weight: 600; }
    .metric-value { font-size: 28px; font-weight: 800; color: white; }

    .suggestion-card {
        background: linear-gradient(135deg, rgba(20, 20, 60, 0.95) 0%, rgba(41, 128, 185, 0.15) 100%);
        border-left: 6px solid #ffb347;
        padding: 16px 20px;
        border-radius: 0 16px 16px 0;
        margin: 10px 0;
        box-shadow: 0 6px 20px rgba(0,0,0,0.15);
        transition: all 0.3s ease;
        position: relative;
    }
    .suggestion-card:hover {
        box-shadow: 0 10px 28px rgba(0,0,0,0.18);
        transform: translateX(8px);
        border-left-color: #00d9ff;
    }

    .header-banner {
        background: linear-gradient(135deg, #050d27 0%, #0f2b5a 30%, #1e81b0 60%, #fd746c 100%);
        color: #ffffff;
        padding: 36px 30px;
        border-radius: 24px;
        margin-bottom: 28px;
        text-align: center;
        position: relative;
        overflow: hidden;
        box-shadow: 0 24px 70px rgba(0, 0, 0, 0.32);
    }
    .header-banner::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.18), transparent);
        animation: shimmer 3.2s infinite;
    }

    .student-search {
        background: linear-gradient(135deg, #00ffd5 0%, #2b8a7a 35%, #6f42c1 100%);
        border-radius: 20px;
        padding: 26px;
        margin: 16px 0;
        color: white;
        text-align: center;
        border: 2px solid rgba(255,255,255,0.22);
        box-shadow: 0 18px 50px rgba(0, 255, 213, 0.18);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .student-search:hover {
        transform: translateY(-6px);
        box-shadow: 0 26px 80px rgba(0, 255, 213, 0.26);
    }

    .header-badge {
        display: inline-block;
        background: rgba(255,255,255,0.18);
        color: white;
        padding: 9px 16px;
        border-radius: 999px;
        font-size: 0.95rem;
        margin: 6px 6px 0 0;
        border: 1px solid rgba(255,255,255,0.24);
        box-shadow: 0 12px 28px rgba(255,255,255,0.12);
    }

    .header-info {
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        gap: 10px;
        margin-top: 18px;
    }

    .stSidebar .block-container {
        background: linear-gradient(180deg, #0b1a45 0%, #13233f 25%, #1f375b 55%, #172640 100%);
        border-radius: 28px;
        padding: 26px 22px 32px 22px;
        box-shadow: 0 16px 44px rgba(0, 0, 0, 0.28);
    }

    .stButton > button {
        border-radius: 16px;
        font-weight: 700;
        letter-spacing: 0.02em;
        transition: all 0.25s ease;
        background: linear-gradient(135deg, #ff416c 0%, #ff928b 100%);
        color: #ffffff;
        border: none;
        box-shadow: 0 12px 30px rgba(255, 65, 108, 0.22);
    }
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 18px 45px rgba(255, 65, 108, 0.28);
    }

    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    .fade-in-up {
        animation: fadeInUp 0.6s ease-out;
    }

    .sidebar-content {
        background: linear-gradient(180deg, rgba(255,255,255,0.05) 0%, rgba(255,255,255,0.08) 100%);
        padding: 22px;
        border-radius: 18px;
        margin: 10px 0;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.16);
    }

    .sidebar-dataset-panel {
        background: linear-gradient(135deg, rgba(0, 157, 255, 0.18), rgba(146, 111, 255, 0.18));
        border: 1px solid rgba(255,255,255,0.2);
        border-radius: 24px;
        padding: 18px 18px 16px 18px;
        margin-bottom: 18px;
        backdrop-filter: blur(12px);
        box-shadow: 0 18px 45px rgba(90, 75, 255, 0.12);
    }
    .sidebar-dataset-panel h3 {
        margin: 0;
        color: #ffffff;
        font-size: 1.2rem;
        letter-spacing: 0.01em;
    }
    .sidebar-dataset-panel p {
        margin: 8px 0 0 0;
        color: rgba(255,255,255,0.88);
        font-size: 0.95rem;
        line-height: 1.5;
    }
    .dataset-meta {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 10px;
        margin-top: 16px;
    }
    .dataset-chip {
        background: rgba(255,255,255,0.14);
        border: 1px solid rgba(255,255,255,0.22);
        border-radius: 999px;
        padding: 8px 12px;
        color: #ffffff;
        font-size: 0.85rem;
        font-weight: 600;
        text-align: center;
    }
    .upload-status {
        background: rgba(255,255,255,0.14);
        border: 1px dashed rgba(255,255,255,0.25);
        border-radius: 18px;
        padding: 16px 18px;
        color: #e9f5ff;
        margin-top: 16px;
        box-shadow: inset 0 0 0 1px rgba(255,255,255,0.09);
    }
    .stFileUploader {
        border-radius: 20px;
        border: 1px solid rgba(255,255,255,0.18);
        background: rgba(255,255,255,0.05);
        box-shadow: inset 0 0 0 1px rgba(255,255,255,0.06);
    }
    .stDownloadButton>button {
        background: linear-gradient(135deg, #4f46e5, #0ea5e9);
        color: white;
        border-radius: 16px;
        border: none;
        box-shadow: 0 10px 30px rgba(79, 70, 229, 0.25);
    }

    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #ff416c, #ffb347, #00ffd5, #0066ff);
    }

    .stButton > button {
        border-radius: 12px;
        font-weight: 600;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
    }

    .dataframe {
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 10px 30px rgba(0,0,0,0.18);
    }

    .student-profile-card {
        background: radial-gradient(circle at top left, rgba(255, 255, 255, 0.22), transparent 35%),
                    linear-gradient(135deg, #ff416c 0%, #ff6b6b 30%, #ffb347 70%, #00ffd5 100%);
        color: white;
        border-radius: 20px;
        padding: 26px;
        margin: 22px 0;
        box-shadow: 0 20px 60px rgba(255, 65, 108, 0.22);
        border: 1px solid rgba(255,255,255,0.2);
        position: relative;
        overflow: hidden;
    }
    .student-profile-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.25), transparent);
        animation: shimmer 3s infinite;
    }
    .student-profile-card h2 {
        margin: 0;
        font-size: 1.9rem;
        letter-spacing: 0.02em;
    }

    .student-profile-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        margin-top: 16px;
        color: rgba(255,255,255,0.95);
        font-size: 0.98rem;
    }

    .student-profile-chip {
        background: rgba(255,255,255,0.2);
        padding: 11px 16px;
        border-radius: 999px;
        font-weight: 700;
        letter-spacing: 0.01em;
        transition: transform 0.2s ease;
    }
    .student-profile-chip:hover {
        transform: scale(1.05);
    }

    .dashboard-highlight {
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.14);
        border-radius: 24px;
        padding: 22px;
        margin-bottom: 20px;
        box-shadow: inset 0 0 0 1px rgba(255,255,255,0.08);
    }

    .stMarkdown h2 {
        letter-spacing: 0.02em;
    }

    .stMetric {
        border-radius: 20px;
        padding: 20px;
        background: linear-gradient(135deg, rgba(255,255,255,0.12) 0%, rgba(255,255,255,0.08) 100%);
        box-shadow: 0 14px 38px rgba(0, 0, 0, 0.18);
        transition: transform 0.2s ease;
    }
    .stMetric:hover {
        transform: scale(1.02);
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING (cached)
# ─────────────────────────────────────────────────────────────────────────────

MODEL_DIR = Path(__file__).parent / "model"


@st.cache_resource
def load_model_artifacts():
    """Load model, scaler, and feature names from disk. Cache for performance."""
    try:
        model         = joblib.load(MODEL_DIR / "risk_model.pkl")
        scaler        = joblib.load(MODEL_DIR / "scaler.pkl")
        feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")
        return model, scaler, feature_names, True
    except FileNotFoundError:
        return None, None, None, False


model, scaler, feature_names, model_loaded = load_model_artifacts()

# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────

if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = "auto_fill"

st.markdown("""
<div class="header-banner">
    <h1 style="margin:0; font-size:2.4em;">🎓 Academic Risk Prediction System</h1>
    <p style="margin:8px 0 0 0; font-size:1.15em; opacity:0.9; line-height:1.6;">
        AI-powered early warning system for student academic performance and proactive counseling.
    </p>
</div>
""", unsafe_allow_html=True)

tab_col1, tab_col2, tab_col3, tab_col4 = st.columns(4)
with tab_col1:
    if st.button("Auto-fill Student Data", key="tab_auto_fill"):
        st.session_state["active_tab"] = "auto_fill"
with tab_col2:
    if st.button("Live Risk Score", key="tab_live_score"):
        st.session_state["active_tab"] = "live_score"
with tab_col3:
    if st.button("Cohort Insights", key="tab_cohort_insights"):
        st.session_state["active_tab"] = "cohort_insights"
with tab_col4:
    if st.button("Export Reports", key="tab_export_reports"):
        st.session_state["active_tab"] = "export_reports"

active_tab = st.session_state.get("active_tab", "auto_fill")
if active_tab == "auto_fill":
    st.info("🔎 Click the sidebar search or quick student selection to auto-fill student metrics from your uploaded dataset.")
elif active_tab == "live_score":
    st.info("📈 Use the Analyze button to generate the live risk score and personalized recommendations for the selected student.")
elif active_tab == "cohort_insights":
    st.info("📊 Explore cohort insights from your upload below, including dataset overview, filters, and risk metrics.")
else:
    st.info("📥 Use export controls in the results area to download your risk analysis report.")

# ─────────────────────────────────────────────────────────────────────────────
# MODEL STATUS WARNING
# ─────────────────────────────────────────────────────────────────────────────

if not model_loaded:
    st.error("""
    ⚠️ **Model not found.** Please run the training pipeline first:
    ```bash
    python train_pipeline.py
    ```
    This will generate `model/risk_model.pkl`, `model/scaler.pkl`, and `model/feature_names.pkl`.
    """)
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def normalize_student_columns(df_students):
    """
    Normalize common student identifier column names for robust dataset handling.
    """
    alias_id_cols = ["student_id", "id", "studentid", "student id", "studentID", "Student_ID"]
    alias_name_cols = ["student_name", "name", "studentname", "student name", "studentName", "Student_Name"]

    if "student_id" not in df_students.columns:
        for col in alias_id_cols:
            if col in df_students.columns:
                df_students["student_id"] = df_students[col].astype(str)
                break

    if "student_name" not in df_students.columns:
        for col in alias_name_cols:
            if col in df_students.columns:
                df_students["student_name"] = df_students[col].astype(str)
                break

    if "student_identifier" not in df_students.columns:
        if "student_id" in df_students.columns:
            df_students["student_identifier"] = df_students["student_id"].astype(str)
        elif "student_name" in df_students.columns:
            df_students["student_identifier"] = df_students["student_name"].astype(str)
        else:
            df_students["student_identifier"] = [f"Student {i+1}" for i in range(len(df_students))]

    return df_students


def find_student_by_id_or_name(df_students, search_term):
    """
    Find student by ID or name (case-insensitive partial match).
    Returns the student data if found, None otherwise.
    """
    if df_students is None or not search_term.strip():
        return None

    search_term = search_term.strip().lower()

    # Search in student_id column
    if "student_id" in df_students.columns:
        student_id_matches = df_students[df_students["student_id"].astype(str).str.lower().str.contains(search_term, na=False)]
        if not student_id_matches.empty:
            return student_id_matches.iloc[0]

    # Search in student_name column
    if "student_name" in df_students.columns:
        student_name_matches = df_students[df_students["student_name"].astype(str).str.lower().str.contains(search_term, na=False)]
        if not student_name_matches.empty:
            return student_name_matches.iloc[0]

    # Search in student_identifier column (fallback)
    if "student_identifier" in df_students.columns:
        identifier_matches = df_students[df_students["student_identifier"].astype(str).str.lower().str.contains(search_term, na=False)]
        if not identifier_matches.empty:
            return identifier_matches.iloc[0]

    return None


def compute_derived_features(inputs: dict) -> dict:
    """
    Compute engineered features from raw inputs.
    Must mirror the feature engineering in preprocessing.py.
    """
    gpa        = inputs["prev_gpa"]
    marks      = inputs["internal_marks"]
    assignment = inputs["assignment_score"]
    att        = inputs["attendance_pct"]
    part       = inputs["participation_score"]
    lms        = inputs["lms_activity_score"]
    study_hrs  = inputs["study_hours_daily"]
    backlogs   = inputs["backlogs"]

    academic_performance_index = round(
        0.40 * (gpa / 10) + 0.35 * (marks / 50) + 0.25 * (assignment / 100), 4
    )
    engagement_score = round(
        0.45 * (att / 100) + 0.30 * (part / 10) + 0.25 * (lms / 100), 4
    )
    study_efficiency = round(assignment / (study_hrs + 0.1), 4)
    risk_flag_backlogs = 1 if backlogs > 0 else 0

    return {**inputs,
            "academic_performance_index": academic_performance_index,
            "engagement_score":           engagement_score,
            "study_efficiency":           study_efficiency,
            "risk_flag_backlogs":         risk_flag_backlogs}


def predict_risk(full_inputs: dict):
    """Run prediction and return label, probability, and risk level string."""
    X_raw    = np.array([[full_inputs[f] for f in feature_names]])
    X_scaled = scaler.transform(X_raw)
    label    = int(model.predict(X_scaled)[0])
    proba    = float(model.predict_proba(X_scaled)[0][1])
    return label, proba


def get_risk_level(proba: float) -> str:
    if proba >= 0.70:
        return "High"
    elif proba >= 0.40:
        return "Medium"
    else:
        return "Low"


def generate_suggestions(inputs: dict, risk_level: str) -> list:
    """
    Generate personalized improvement suggestions based on input values and risk level.
    Returns list of (icon, color_hex, suggestion_text) tuples.
    """
    suggestions = []

    if inputs["attendance_pct"] < 75:
        suggestions.append(("📅", "#E74C3C",
            f"Attendance is critically low at {inputs['attendance_pct']:.0f}%. "
            "Minimum 75% is mandatory. Aim for 85%+ to avoid academic penalties."))

    if inputs["prev_gpa"] < 5.0:
        suggestions.append(("📚", "#C0392B",
            f"Previous GPA of {inputs['prev_gpa']:.1f}/10 is below average. "
            "Schedule bi-weekly sessions with your academic mentor to create a structured study plan."))

    if inputs["internal_marks"] < 25:
        suggestions.append(("📝", "#E67E22",
            f"Internal marks ({inputs['internal_marks']:.0f}/50) are below passing threshold. "
            "Reattempt internal assessments and focus on unit-test preparation."))

    if inputs["assignment_score"] < 50:
        suggestions.append(("✏️", "#D35400",
            f"Assignment score ({inputs['assignment_score']:.0f}/100) indicates incomplete submissions. "
            "Prioritize assignment completion — they directly count toward internal evaluation."))

    if inputs["study_hours_daily"] < 2:
        suggestions.append(("⏰", "#8E44AD",
            f"Only {inputs['study_hours_daily']:.1f} hrs/day of study is insufficient. "
            "Gradually build to 3–4 hrs/day. Use the Pomodoro technique (25 min study + 5 min break)."))

    if inputs["backlogs"] > 0:
        suggestions.append(("⚠️", "#E74C3C",
            f"You have {inputs['backlogs']} backlog(s). "
            "Create a semester-wise clearance plan. Consult the backlog exam schedule immediately."))

    if inputs["participation_score"] < 5:
        suggestions.append(("🙋", "#2980B9",
            f"Participation score ({inputs['participation_score']:.1f}/10) is low. "
            "Engage actively in class discussions, seminars, and group projects to build soft skills."))

    if inputs["lms_activity_score"] < 40:
        suggestions.append(("💻", "#27AE60",
            f"LMS activity ({inputs['lms_activity_score']:.0f}/100) shows low digital engagement. "
            "Access course materials, watch recorded lectures, and attempt practice quizzes regularly."))

    if not suggestions:
        if risk_level == "Low":
            suggestions.append(("🌟", "#27AE60",
                "Excellent performance profile! Continue your study habits. "
                "Consider joining research groups or competitive coding teams to further excel."))
        else:
            suggestions.append(("🔎", "#F39C12",
                "Overall profile looks borderline. Monitor your scores in the next cycle "
                "and consult with your faculty advisor proactively."))

    return suggestions


def plot_risk_gauge(proba: float, risk_level: str) -> plt.Figure:
    """Create a semicircular gauge showing risk probability."""
    fig, ax = plt.subplots(figsize=(5, 3), subplot_kw=dict(aspect="equal"))
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    # Background arc
    theta = np.linspace(np.pi, 0, 200)
    ax.plot(np.cos(theta), np.sin(theta), color="#E0E0E0", linewidth=18, solid_capstyle="round")

    # Colored fill
    fill_end = np.pi - proba * np.pi
    theta_fill = np.linspace(np.pi, fill_end, 200)
    color_map = {"Low": "#2ECC71", "Medium": "#F39C12", "High": "#E74C3C"}
    ax.plot(np.cos(theta_fill), np.sin(theta_fill),
            color=color_map[risk_level], linewidth=18, solid_capstyle="round")

    # Center text
    ax.text(0, 0.15, f"{proba*100:.1f}%", ha="center", va="center",
            fontsize=24, fontweight="bold", color="#2D2D2D")
    ax.text(0, -0.18, f"{risk_level} Risk", ha="center", va="center",
            fontsize=13, color=color_map[risk_level], fontweight="bold")

    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.4, 1.2)
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — INPUT FORM
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div class="sidebar-content">
        <div class="sidebar-dataset-panel">
            <h3>📁 Dataset Management</h3>
            <p>Upload your student records and automatically unlock smart search, preview, and cohort analysis.</p>
            <div class="dataset-meta">
                <div class="dataset-chip">Fast CSV Upload</div>
                <div class="dataset-chip">Auto-fill Search</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # File uploader for student dataset
    uploaded_file = st.file_uploader(
        "Upload Student Dataset (CSV)",
        type=["csv"],
        help="Upload a CSV file containing student records with required academic metrics."
    )

    # Sample dataset download
    with open("sample_student_dataset.csv", "rb") as f:
        sample_data = f.read()
    st.download_button(
        label="📥 Download Sample Dataset",
        data=sample_data,
        file_name="sample_student_dataset.csv",
        mime="text/csv",
        help="Download a sample CSV file with the correct format and columns"
    )

    # Load dataset if uploaded
    df_students = None
    if uploaded_file is not None:
        try:
            df_students = pd.read_csv(uploaded_file)
            df_students = normalize_student_columns(df_students)

            # Check required columns
            required_cols = [
                "attendance_pct", "internal_marks", "assignment_score", "prev_gpa",
                "study_hours_daily", "backlogs", "participation_score", "lms_activity_score"
            ]
            missing_cols = [col for col in required_cols if col not in df_students.columns]
            if missing_cols:
                st.error(f"❌ Missing required columns: {', '.join(missing_cols)}")
                df_students = None
            else:
                st.success(f"✅ Dataset loaded: {len(df_students)} students")
                st.markdown(f"""
                    <div class="upload-status">
                        <strong>{len(df_students)} student records ready</strong><br>
                        Uploaded file: <em>{uploaded_file.name}</em><br>
                        Search by ID or name, then let the app auto-fill the academic data.
                    </div>
                """, unsafe_allow_html=True)

                # Add student identifier if available
                if "student_id" in df_students.columns:
                    df_students["student_identifier"] = df_students["student_id"].astype(str)
                elif "student_name" in df_students.columns:
                    df_students["student_identifier"] = df_students["student_name"]
                else:
                    df_students["student_identifier"] = [f"Student {i+1}" for i in range(len(df_students))]

        except Exception as e:
            st.error(f"❌ Error loading dataset: {e}")
            df_students = None
    else:
        st.info("💡 Upload a CSV file to enable student search and auto-fill functionality.")

    st.markdown("---")

    # Student Search Section
    st.markdown("""
    <div class="student-search">
        <h4 style="margin:0; color:white;">🔍 Student Search</h4>
        <p style="margin:5px 0 0 0; opacity:0.9;">Enter Student ID or Name</p>
    </div>
    """, unsafe_allow_html=True)

    # Student search input
    student_search = st.text_input(
        "Search Student:",
        placeholder="Enter student ID or name...",
        help="Type student ID (e.g., CS21B001) or name (e.g., Rahul Sharma) to auto-fill all fields",
        key="student_search"
    )

    # Auto-find and populate student data
    student_found = None
    if df_students is not None and student_search.strip():
        student_found = find_student_by_id_or_name(df_students, student_search)

        if student_found is not None:
            st.success(f"🎯 Found: **{student_found.get('student_name', student_found['student_identifier'])}** ({student_found.get('student_id', 'N/A')})")
            st.markdown('<div class="fade-in-up">', unsafe_allow_html=True)

            # Populate session state from search result
            st.session_state['student_name'] = str(student_found.get('student_name', "")) if 'student_name' in student_found else ""
            st.session_state['student_id'] = str(student_found.get('student_id', "")) if 'student_id' in student_found else ""
            st.session_state['attendance_pct'] = int(student_found['attendance_pct']) if not pd.isna(student_found['attendance_pct']) else 75
            st.session_state['internal_marks'] = int(student_found['internal_marks']) if not pd.isna(student_found['internal_marks']) else 28
            st.session_state['assignment_score'] = int(student_found['assignment_score']) if not pd.isna(student_found['assignment_score']) else 60
            st.session_state['prev_gpa'] = float(student_found['prev_gpa']) if not pd.isna(student_found['prev_gpa']) else 6.0
            st.session_state['study_hours_daily'] = float(student_found['study_hours_daily']) if not pd.isna(student_found['study_hours_daily']) else 3.0
            st.session_state['backlogs'] = int(student_found['backlogs']) if not pd.isna(student_found['backlogs']) else 0
            st.session_state['participation_score'] = float(student_found['participation_score']) if not pd.isna(student_found['participation_score']) else 6.0
            st.session_state['lms_activity_score'] = int(student_found['lms_activity_score']) if not pd.isna(student_found['lms_activity_score']) else 55
            st.session_state['auto_predict'] = True
        else:
            st.warning("⚠️ No student found. Please check the ID/name and try again.")

    st.markdown("---")

    st.markdown("### 👤 Quick Student Selection")

    if df_students is not None and len(df_students) > 0:

        has_id = "student_id" in df_students.columns
        has_name = "student_name" in df_students.columns

        if has_id and has_name:
            valid_students = df_students.dropna(subset=["student_id", "student_name"])
            student_options = ["Select a student..."] + [f"{row['student_id']}___{row['student_name']}" for _, row in valid_students.iterrows()]
        elif has_id:
            valid_students = df_students.dropna(subset=["student_id"])
            student_options = ["Select a student..."] + [str(row['student_id']) for _, row in valid_students.iterrows()]
        elif has_name:
            valid_students = df_students.dropna(subset=["student_name"])
            student_options = ["Select a student..."] + [str(row['student_name']) for _, row in valid_students.iterrows()]
        else:
            valid_students = pd.DataFrame()
            student_options = []

        if len(valid_students) > 0:
            selected_student = st.selectbox("Choose a student to auto-fill and analyze:", student_options, key="selected_student")

            if selected_student != "Select a student...":
                if has_id and has_name:
                    student_id, student_name = selected_student.split("___", 1)
                    student_data = valid_students[(valid_students['student_id'] == student_id) & (valid_students['student_name'] == student_name)].iloc[0]
                elif has_id:
                    student_id = selected_student
                    student_name = ""
                    student_data = valid_students[valid_students['student_id'] == student_id].iloc[0]
                else:
                    student_name = selected_student
                    student_id = ""
                    student_data = valid_students[valid_students['student_name'] == student_name].iloc[0]

                # Set session state
                st.session_state['student_name'] = student_name
                st.session_state['student_id'] = student_id
                st.session_state['attendance_pct'] = int(student_data['attendance_pct']) if not pd.isna(student_data['attendance_pct']) else 75
                st.session_state['internal_marks'] = int(student_data['internal_marks']) if not pd.isna(student_data['internal_marks']) else 28
                st.session_state['assignment_score'] = int(student_data['assignment_score']) if not pd.isna(student_data['assignment_score']) else 60
                st.session_state['prev_gpa'] = float(student_data['prev_gpa']) if not pd.isna(student_data['prev_gpa']) else 6.0
                st.session_state['study_hours_daily'] = float(student_data['study_hours_daily']) if not pd.isna(student_data['study_hours_daily']) else 3.0
                st.session_state['backlogs'] = int(student_data['backlogs']) if not pd.isna(student_data['backlogs']) else 0
                st.session_state['participation_score'] = float(student_data['participation_score']) if not pd.isna(student_data['participation_score']) else 6.0
                st.session_state['lms_activity_score'] = int(student_data['lms_activity_score']) if not pd.isna(student_data['lms_activity_score']) else 55
                st.session_state['auto_predict'] = True

    # Allow manual editing toggle
    allow_edit = st.checkbox("✏️ Allow Manual Editing", value=False, help="Enable to modify auto-filled values") if student_found is not None else False
    fields_disabled = not allow_edit if student_found is not None else False

    st.markdown("---")
    st.markdown("## 🧑‍🎓 Student Details")

    col1, col2 = st.columns(2)
    with col1:
        student_name = st.text_input("Student Name", value=st.session_state.get('student_name', ""), placeholder="Auto-filled", disabled=fields_disabled)
    with col2:
        student_id = st.text_input("Student ID", value=st.session_state.get('student_id', ""), placeholder="Auto-filled", disabled=fields_disabled)

    st.markdown("### 📊 Academic Metrics")

    col1, col2 = st.columns(2)
    with col1:
        attendance_pct = st.slider(
            "📅 Attendance (%)", min_value=0, max_value=100, value=int(st.session_state.get('attendance_pct', 75)), step=1,
            help="Percentage of classes attended this semester",
            disabled=fields_disabled
        )
        internal_marks = st.slider(
            "📝 Internal Marks (0-50)", min_value=0, max_value=50, value=int(st.session_state.get('internal_marks', 28)),
            help="Sum of internal exam and quiz scores",
            disabled=fields_disabled
        )
    with col2:
        assignment_score = st.slider(
            "✏️ Assignment Score (0-100)", min_value=0, max_value=100, value=int(st.session_state.get('assignment_score', 60)),
            help="Average assignment/project submission score",
            disabled=fields_disabled
        )
        prev_gpa = st.number_input(
            "🎓 Previous GPA (0-10)", min_value=0.0, max_value=10.0, value=float(st.session_state.get('prev_gpa', 6.0)), step=0.1,
            help="CGPA or GPA from last semester",
            disabled=fields_disabled
        )

    st.markdown("### 📅 Engagement Metrics")

    col1, col2 = st.columns(2)
    with col1:
        study_hours_daily = st.slider(
            "⏰ Daily Study Hours", min_value=0.0, max_value=10.0, value=float(st.session_state.get('study_hours_daily', 3.0)), step=0.5,
            help="Average hours of self-study per day",
            disabled=fields_disabled
        )
        backlogs = st.number_input(
            "⚠️ Active Backlogs", min_value=0, max_value=10, value=int(st.session_state.get('backlogs', 0)), step=1,
            help="Courses with failing/pending grades",
            disabled=fields_disabled
        )
    with col2:
        participation_score = st.slider(
            "🙋 Participation Score (0-10)", min_value=0.0, max_value=10.0, value=float(st.session_state.get('participation_score', 6.0)), step=0.5,
            help="Score given by instructor for in-class participation",
            disabled=fields_disabled
        )
        lms_activity_score = st.slider(
            "💻 LMS Activity Score (0-100)", min_value=0, max_value=100, value=int(st.session_state.get('lms_activity_score', 55)),
            help="Score based on logins, resource downloads, quiz attempts on the LMS",
            disabled=fields_disabled
        )

    if student_found is not None:
        st.markdown('</div>', unsafe_allow_html=True)  # Close fade-in-up div

    st.markdown("---")

    # Enhanced predict button
    predict_btn = st.button(
        "🔍 Analyze Academic Risk",
        use_container_width=True,
        type="primary",
        help="Click to generate risk prediction and personalized recommendations"
    )

# ─────────────────────────────────────────────────────────────────────────────
# MAIN PANEL — RESULTS
# ─────────────────────────────────────────────────────────────────────────────

col_left, col_right = st.columns([1.8, 1])

with col_left:
    # Dataset overview if uploaded
    if uploaded_file is not None and df_students is not None:
        st.markdown("### 📊 Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("👥 Total Students", len(df_students))
        with col2:
            avg_risk = df_students[required_cols].mean().mean()
            st.metric("📈 Avg Risk Score", f"{avg_risk:.2f}")
        with col3:
            high_risk_count = len(df_students[df_students["backlogs"] > 0])
            st.metric("🚨 High Risk", high_risk_count)
        with col4:
            avg_gpa = df_students["prev_gpa"].mean()
            st.metric("🎓 Avg GPA", f"{avg_gpa:.1f}")

        # Category filtering with better UI
        if len(df_students.columns) > len(required_cols):
            extra_cols = [col for col in df_students.columns if col not in required_cols + ["student_identifier"]]
            if extra_cols:
                st.markdown("### 🔍 Filter by Category")
                filter_col = st.selectbox("🎯 Select category to filter by:", ["None"] + extra_cols)
                if filter_col != "None":
                    unique_vals = df_students[filter_col].dropna().unique()
                    selected_category = st.selectbox(f"📂 Select {filter_col}:", ["All"] + sorted(unique_vals.tolist()))
                    if selected_category != "All":
                        df_students = df_students[df_students[filter_col] == selected_category]
                        st.info(f"📋 Filtered to {len(df_students)} students in **{filter_col}**: **{selected_category}**")

        # Show sample of dataset with better styling
        with st.expander("📋 View Dataset Preview", expanded=False):
            st.markdown("**First 10 students from your dataset:**")
            st.dataframe(df_students.head(10), use_container_width=True)

        st.markdown("---")

    prediction_triggered = predict_btn or st.session_state.get('auto_predict', False)

    if not prediction_triggered:
        # Show instructions when no prediction yet
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; border-radius: 16px; margin: 20px 0; text-align: center;">
            <h3 style="margin: 0 0 10px 0;">🚀 Welcome to Academic Risk Prediction</h3>
            <p style="margin: 0; opacity: 0.9; font-size: 1.1em;">Upload your student dataset and get instant AI-powered risk assessments</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        ## 🎯 How It Works

        ### 1️⃣ Upload Dataset
        Upload a CSV file containing your student records with academic metrics.

        ### 2️⃣ Search Student
        Simply type a student ID or name in the search box - all fields auto-fill instantly!

        ### 3️⃣ Get Analysis
        Click **"Analyze Academic Risk"** for comprehensive risk assessment and personalized recommendations.

        ### 📋 Required CSV Columns:
        - `attendance_pct`, `internal_marks`, `assignment_score`, `prev_gpa`
        - `study_hours_daily`, `backlogs`, `participation_score`, `lms_activity_score`
        - Optional: `student_id`, `student_name`, and category columns

        ### 🎨 Features:
        - **Auto-Fill**: Type student ID/name → all criteria populate automatically
        - **Batch Analysis**: Analyze entire student cohorts at once
        - **Category Filtering**: Filter by department, course, or custom categories
        - **Interactive UI**: Hover effects, animations, and visual feedback
        - **Export Results**: Download comprehensive analysis reports

        ### 📊 Risk Categories:
        - 🟢 **Low Risk** — Student is on track. Minimal intervention needed.
        - 🟡 **Medium Risk** — Some concern areas. Targeted support recommended.
        - 🔴 **High Risk** — Immediate academic intervention required.
        """)

        st.info("💡 **Pro Tip**: Download the sample dataset to see the correct format, then upload your own student data for analysis.")

    else:
        # Display student info
        if st.session_state.get('student_name') or st.session_state.get('student_id'):
            student_display_name = st.session_state.get('student_name', "")
            student_display_id = st.session_state.get('student_id', "")
            profile_title = "Selected Student"
            profile_name_text = f"Name: {student_display_name}" if student_display_name else "Name: Unknown"
            profile_id_text = f"ID: {student_display_id}" if student_display_id else "ID: N/A"
            profile_source = "Uploaded dataset" if uploaded_file is not None and df_students is not None else "Manual entry"
            profile_mode = "Auto-filled" if uploaded_file is not None and (student_display_name or student_display_id) else "Manual"

            st.markdown(f"""
            <div class="student-profile-card fade-in-up">
                <h2>🎓 {profile_title}</h2>
                <div class="student-profile-meta">
                    <div class="student-profile-chip">{profile_name_text}</div>
                    <div class="student-profile-chip">{profile_id_text}</div>
                    <div class="student-profile-chip">Prediction Mode: {profile_mode}</div>
                    <div class="student-profile-chip">Source: {profile_source}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── PREDICTION ──────────────────────────────────────────────────
        raw_inputs = {
            "attendance_pct":       float(attendance_pct),
            "internal_marks":       float(internal_marks),
            "assignment_score":     float(assignment_score),
            "prev_gpa":             float(prev_gpa),
            "study_hours_daily":    float(study_hours_daily),
            "backlogs":             int(backlogs),
            "participation_score":  float(participation_score),
            "lms_activity_score":   float(lms_activity_score),
        }

        try:
            full_inputs = compute_derived_features(raw_inputs)
            label, proba = predict_risk(full_inputs)
            risk_level = get_risk_level(proba)
        except Exception as e:
            st.error(f"Prediction error: {e}")
            st.exception(e)

        # ── RISK CARD ───────────────────────────────────────────────
        if student_name or student_id:
            if student_name and student_id:
                name_display = f" — {student_name} (ID: {student_id})"
            elif student_name:
                name_display = f" — {student_name}"
            else:
                name_display = f" — ID: {student_id}"
        else:
            name_display = ""

        card_class   = f"risk-{risk_level.lower()}"
        icon_map     = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}
        icon         = icon_map[risk_level]

        st.markdown(f"""
        <div class="risk-card {card_class} fade-in-up">
            <h2 style="margin:0; font-size:2.5em;">{icon}</h2>
            <h2 style="margin:8px 0 4px 0;">{risk_level} Academic Risk{name_display}</h2>
            <p style="margin:0; font-size:1.15em; opacity:0.9;">
                Risk Probability: <strong>{proba*100:.1f}%</strong>
            </p>
            <div style="margin-top: 15px; font-size: 0.9em; opacity: 0.8;">
                🎯 Confidence Level: {'Very High' if proba > 0.8 else 'High' if proba > 0.6 else 'Moderate' if proba > 0.4 else 'Low'}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── DERIVED METRICS ──────────────────────────────────────────
        st.markdown("### 📐 Computed Academic Indices")
        m1, m2, m3 = st.columns(3)
        m1.markdown(f"""
            <div class="metric-box">
                <div class="metric-label">Academic Performance Index</div>
                <div class="metric-value">{full_inputs['academic_performance_index']:.3f}</div>
            </div>""", unsafe_allow_html=True)
        m2.markdown(f"""
            <div class="metric-box">
                <div class="metric-label">Engagement Score</div>
                <div class="metric-value">{full_inputs['engagement_score']:.3f}</div>
            </div>""", unsafe_allow_html=True)
        m3.markdown(f"""
            <div class="metric-box">
                <div class="metric-label">Study Efficiency</div>
                <div class="metric-value">{full_inputs['study_efficiency']:.1f}</div>
            </div>""", unsafe_allow_html=True)

        # ── IMPROVEMENT SUGGESTIONS ──────────────────────────────────
        st.markdown("### 💡 Personalized Improvement Suggestions")
        suggestions = generate_suggestions(raw_inputs, risk_level)
        for icon_s, color, text in suggestions:
            st.markdown(f"""
                <div class="suggestion-card" style="border-color:{color};">
                    <span style="font-size:1.2em;">{icon_s}</span>
                    <span style="margin-left:10px;">{text}</span>
                </div>""", unsafe_allow_html=True)

        # ── INPUT SUMMARY TABLE ───────────────────────────────────────
        st.markdown("### 📋 Input Summary")
        summary_df = pd.DataFrame({
                "Feature": [
                    "Attendance (%)", "Internal Marks", "Assignment Score",
                    "Previous GPA", "Study Hours/Day", "Backlogs",
                    "Participation Score", "LMS Activity Score"
                ],
                "Value": [
                    f"{attendance_pct}%", f"{internal_marks}/50", f"{assignment_score}/100",
                    f"{prev_gpa:.1f}/10", f"{study_hours_daily:.1f} hrs", str(backlogs),
                    f"{participation_score:.1f}/10", f"{lms_activity_score}/100"
                ],
                "Status": [
                    "✅" if attendance_pct >= 75 else "⚠️",
                    "✅" if internal_marks >= 25 else "⚠️",
                    "✅" if assignment_score >= 60 else "⚠️",
                    "✅" if prev_gpa >= 5.0 else "⚠️",
                    "✅" if study_hours_daily >= 2 else "⚠️",
                    "✅" if backlogs == 0 else "❌",
                    "✅" if participation_score >= 5 else "⚠️",
                    "✅" if lms_activity_score >= 40 else "⚠️",
                ]
            })
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # Batch prediction for uploaded dataset
    if uploaded_file is not None and df_students is not None and len(df_students) > 1:
        st.markdown("---")
        st.markdown("""
        <div style="background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%); padding: 20px; border-radius: 12px; margin: 20px 0; text-align: center;">
            <h3 style="margin: 0; color: #2D2D2D;">📈 Cohort Analysis</h3>
            <p style="margin: 5px 0 0 0; opacity: 0.8;">Analyze risk patterns across all students</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🔍 Analyze All Students in Dataset", use_container_width=True, type="secondary"):
            with st.spinner("🔬 Analyzing all students... This may take a moment."):
                try:
                    # Prepare data for batch prediction
                    batch_data = []
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    for i, (idx, row) in enumerate(df_students.iterrows()):
                        status_text.text(f"Processing student {i+1}/{len(df_students)}: {row.get('student_name', row['student_identifier'])}")
                        progress_bar.progress((i + 1) / len(df_students))

                        raw_inputs = {
                            "attendance_pct": float(row["attendance_pct"]),
                            "internal_marks": float(row["internal_marks"]),
                            "assignment_score": float(row["assignment_score"]),
                            "prev_gpa": float(row["prev_gpa"]),
                            "study_hours_daily": float(row["study_hours_daily"]),
                            "backlogs": int(row["backlogs"]),
                            "participation_score": float(row["participation_score"]),
                            "lms_activity_score": float(row["lms_activity_score"]),
                        }
                        full_inputs = compute_derived_features(raw_inputs)
                        label, proba = predict_risk(full_inputs)
                        risk_level = get_risk_level(proba)

                        batch_data.append({
                            "👤 Student": row["student_identifier"],
                            "🎯 Risk Level": risk_level,
                            "📊 Risk Probability": f"{proba*100:.1f}%",
                            "📅 Attendance": f"{row['attendance_pct']:.0f}%",
                            "🎓 GPA": f"{row['prev_gpa']:.1f}",
                            "⚠️ Backlogs": int(row["backlogs"])
                        })

                    progress_bar.empty()
                    status_text.empty()

                    batch_df = pd.DataFrame(batch_data)

                    # Enhanced summary statistics with better visuals
                    st.markdown("### 📊 Risk Distribution Summary")
                    risk_counts = batch_df["🎯 Risk Level"].value_counts()

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        high_count = risk_counts.get("High", 0)
                        st.metric("🔴 High Risk", high_count, f"{high_count/len(batch_df)*100:.1f}%")
                    with col2:
                        med_count = risk_counts.get("Medium", 0)
                        st.metric("🟡 Medium Risk", med_count, f"{med_count/len(batch_df)*100:.1f}%")
                    with col3:
                        low_count = risk_counts.get("Low", 0)
                        st.metric("🟢 Low Risk", low_count, f"{low_count/len(batch_df)*100:.1f}%")

                    # Risk distribution chart
                    fig, ax = plt.subplots(figsize=(8, 4))
                    colors = ['#E74C3C', '#F39C12', '#27AE60']
                    risk_counts.plot(kind='bar', ax=ax, color=colors, edgecolor='white', width=0.6)
                    ax.set_title('Risk Distribution Across All Students', fontsize=14, fontweight='bold')
                    ax.set_xlabel('Risk Level', fontsize=12)
                    ax.set_ylabel('Number of Students', fontsize=12)
                    ax.grid(axis='y', alpha=0.3)
                    for i, v in enumerate(risk_counts):
                        ax.text(i, v + 0.5, str(v), ha='center', fontweight='bold')
                    st.pyplot(fig)
                    plt.close()

                    # Show results table
                    st.markdown("### 📋 Individual Student Results")
                    st.dataframe(
                        batch_df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "👤 Student": st.column_config.TextColumn("Student", width="medium"),
                            "🎯 Risk Level": st.column_config.TextColumn("Risk Level", width="small"),
                            "📊 Risk Probability": st.column_config.TextColumn("Risk Probability", width="small"),
                            "📅 Attendance": st.column_config.TextColumn("Attendance", width="small"),
                            "🎓 GPA": st.column_config.TextColumn("GPA", width="small"),
                            "⚠️ Backlogs": st.column_config.NumberColumn("Backlogs", width="small")
                        }
                    )

                    # Download results with better formatting
                    csv_data = batch_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Complete Analysis Report",
                        data=csv_data,
                        file_name=f"student_risk_analysis_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        use_container_width=True,
                        type="primary"
                    )

                    # Key insights
                    st.markdown("### 💡 Key Insights")
                    high_risk_students = batch_df[batch_df["🎯 Risk Level"] == "High"]
                    if not high_risk_students.empty:
                        st.warning(f"🚨 **{len(high_risk_students)} students** require immediate attention (High Risk)")
                        st.markdown("**Priority students:** " + ", ".join(high_risk_students["👤 Student"].head(5).tolist()) + ("..." if len(high_risk_students) > 5 else ""))

                    avg_gpa = df_students["prev_gpa"].mean()
                    st.info(f"📊 **Average GPA**: {avg_gpa:.2f} | **Students with backlogs**: {len(df_students[df_students['backlogs'] > 0])}")

                except Exception as e:
                    st.error(f"❌ Batch analysis error: {e}")
                    st.exception(e)

# ─────────────────────────────────────────────────────────────────────────────
# RIGHT COLUMN — GAUGE + ABOUT
# ─────────────────────────────────────────────────────────────────────────────

with col_right:
    if prediction_triggered:
        try:
            st.markdown("### 📊 Risk Gauge")
            fig_gauge = plot_risk_gauge(proba, risk_level)
            st.pyplot(fig_gauge, use_container_width=True)
            plt.close()

            # Probability breakdown
            safe_proba = 1 - proba
            st.markdown("### 🎯 Probability Breakdown")
            st.metric("At-Risk Probability",    f"{proba*100:.1f}%",   delta=None)
            st.metric("Safe Probability",        f"{safe_proba*100:.1f}%", delta=None)
            st.progress(int(proba * 100))

        except Exception:
            pass

    if prediction_triggered:
        st.session_state['auto_predict'] = False

    st.markdown("---")
    st.markdown("### ℹ️ About This System")
    st.markdown("""
    **Model**: Ensemble ML (Random Forest / XGBoost)

    **Features Used**: 8 raw + 4 engineered = 12 total

    **Training Data**: 1,500 synthetic student records

    **Accuracy**: ~88-94% on test set

    **Methodology**:
    - SMOTE for class balancing
    - GridSearchCV for hyperparameter tuning
    - SHAP for explainability
    """)
    st.markdown("---")
    st.caption("⚖️ This tool is for academic advisory purposes only. Human counselor judgment should complement AI predictions.")


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<center><small>🎓 Academic Risk Prediction System | B.Tech Major Project | Built with Python & Streamlit</small></center>",
    unsafe_allow_html=True
)
