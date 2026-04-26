# 🎓 AI-Based Academic Risk Prediction System
### B.Tech 3rd Year Major Project | Industry-Grade ML System

---

## 📋 Table of Contents
1. [Problem Statement](#problem-statement)
2. [System Architecture](#system-architecture)
3. [Folder Structure](#folder-structure)
4. [Setup & Installation](#setup--installation)
5. [Running the Pipeline](#running-the-pipeline)
6. [Streamlit App](#streamlit-app)
7. [Deployment Guide](#deployment-guide)
8. [Technical Documentation](#technical-documentation)

---

## 🎯 Problem Statement

### Background
Higher educational institutions face a persistent challenge: identifying students who
are heading toward academic failure **before** they actually fail. Traditional methods —
end-of-semester grade reviews or faculty observations — are reactive, not proactive.

### Problem
A significant proportion of undergraduate students (estimated 15–30%) face academic
risk due to poor attendance, low assignment compliance, weak prior academic records,
and disengagement from learning platforms. These students often receive intervention
too late — after backlogs accumulate or after semester results are declared.

### Proposed Solution
An **AI-powered Early Warning System** that ingests multi-dimensional student data
and produces a probabilistic risk score in real time, enabling faculty advisors and
academic counselors to intervene proactively.

---

## 📌 Objectives

**Technical Objectives:**
- Build and compare 4 ML classification models (LR, RF, GB, XGBoost)
- Achieve F1-score ≥ 88% on hold-out test set
- Implement SHAP-based explainability for transparent predictions
- Deploy as an interactive Streamlit web application

**Practical Objectives:**
- Enable faculty to identify at-risk students 4–6 weeks into semester
- Generate personalized, actionable improvement recommendations
- Provide an institution-deployable, low-infrastructure solution

---

## 💡 Why ML Instead of Rule-Based System?

| Aspect | Rule-Based | Machine Learning |
|--------|-----------|-----------------|
| Feature interaction | Cannot model complex interactions | Captures non-linear feature relationships |
| Adaptability | Fixed rules, manual updates needed | Retrainable on new data |
| Accuracy | Lower (~70%) | Higher (~88-94%) |
| Explainability | Transparent but rigid | Explainable via SHAP |
| Generalization | Poor across institutions | Transferable with retraining |

---

## 🏗️ System Architecture

```
Raw Student Data
      ↓
┌─────────────────────────────────────┐
│  DATA PIPELINE                      │
│  ├── Missing value imputation        │
│  ├── Outlier capping (IQR)           │
│  ├── Feature engineering (4 new)     │
│  └── SMOTE class balancing           │
└─────────────────────────────────────┘
      ↓
┌─────────────────────────────────────┐
│  MODEL TRAINING                     │
│  ├── Logistic Regression            │
│  ├── Random Forest          ← Best  │
│  ├── Gradient Boosting              │
│  └── XGBoost                        │
└─────────────────────────────────────┘
      ↓
┌─────────────────────────────────────┐
│  OPTIMIZATION                       │
│  └── GridSearchCV (5-fold CV)       │
└─────────────────────────────────────┘
      ↓
┌─────────────────────────────────────┐
│  EXPLAINABILITY                     │
│  └── SHAP TreeExplainer             │
└─────────────────────────────────────┘
      ↓
┌─────────────────────────────────────┐
│  DEPLOYMENT                         │
│  └── Streamlit Web Application      │
└─────────────────────────────────────┘
```

---

## 📁 Folder Structure

```
academic_risk_project/
│
├── app.py                      # Streamlit web application (main entry)
├── train_pipeline.py           # Master training orchestrator
├── eda.py                      # Exploratory Data Analysis
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── data/
│   ├── generate_dataset.py     # Synthetic dataset generator (1,500 rows)
│   ├── preprocessing.py        # Full preprocessing pipeline module
│   └── academic_dataset.csv    # Generated dataset (auto-created)
│
├── model/
│   ├── train_models.py         # Model training, evaluation, HPO
│   ├── shap_analysis.py        # SHAP explainability module
│   ├── risk_model.pkl          # Saved optimized model (auto-created)
│   ├── scaler.pkl              # Saved StandardScaler (auto-created)
│   └── feature_names.pkl       # Feature column order (auto-created)
│
└── eda_plots/                  # All generated plots (auto-created)
    ├── 01_feature_distributions.png
    ├── 02_class_balance.png
    ├── 03_correlation_heatmap.png
    ├── 04_attendance_vs_risk.png
    ├── 05_gpa_vs_risk.png
    ├── 06_backlogs_studyhours_risk.png
    ├── 07_confusion_matrices.png
    ├── 08_roc_curves.png
    ├── 09_model_comparison.png
    ├── 10_shap_summary.png
    ├── 11_shap_feature_importance.png
    └── 12_shap_individual_student.png
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.9+ (3.10 recommended)
- pip or conda

### Step 1: Clone or Download Project
```bash
git clone https://github.com/yourusername/academic-risk-prediction.git
cd academic-risk-prediction
```

### Step 2: Create Virtual Environment
```bash
# Using venv
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# OR using conda
conda create -n academic_risk python=3.10
conda activate academic_risk
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Pipelinethis 

### Full Training Pipeline (Recommended: Run First)
```bash
python train_pipeline.py
```

This single command will:
1. Generate the synthetic academic dataset (1,500 rows)
2. Run the full preprocessing pipeline
3. Perform EDA and save 6 plots
4. Train and compare 4 ML models
5. Run GridSearchCV hyperparameter optimization
6. Generate 6 model evaluation plots
7. Run SHAP analysis and save 3 explainability plots
8. Save model artifacts to `model/` directory

**Expected runtime:** 3–8 minutes (depending on hardware)

### Run Individual Modules
```bash
# Just dataset generation
python data/generate_dataset.py

# Just EDA
python eda.py

# Just model training (requires dataset to exist)
python model/train_models.py
```

---

## 🌐 Streamlit App

### Launch the Web Application
```bash
streamlit run app.py
```

### Features

#### 🎨 Enhanced User Interface
- **Modern Design**: Beautiful gradients, animations, and hover effects
- **Interactive Elements**: Smooth transitions and visual feedback
- **Responsive Layout**: Optimized for different screen sizes
- **Intuitive Navigation**: Clear visual hierarchy and user flow

#### 🔍 Smart Student Search & Auto-Fill
- **Instant Search**: Type student ID or name to auto-populate all fields
- **Intelligent Matching**: Partial name/ID matching with case-insensitive search
- **Real-time Feedback**: Visual confirmation when student is found
- **Manual Override**: Option to edit auto-filled values if needed

#### 📁 Advanced Dataset Management
- **Upload CSV Files**: Import your own student datasets for analysis
- **Category Filtering**: Filter students by department, course, or custom categories
- **Batch Processing**: Analyze risk for entire student cohorts at once
- **Data Validation**: Automatic checking of required columns and data integrity

#### 📊 Comprehensive Risk Analysis
- **Individual Assessment**: Detailed risk prediction for single students
- **Cohort Insights**: Visual risk distribution charts and statistics
- **Personalized Recommendations**: Actionable improvement suggestions
- **Export Capabilities**: Download analysis results as timestamped CSV files

#### 🎯 Enhanced Analytics
- **Risk Distribution Charts**: Visual representation of cohort risk patterns
- **Progress Tracking**: Real-time analysis progress for batch processing
- **Key Insights**: Automated identification of at-risk students and trends
- **Confidence Indicators**: Risk probability with confidence level assessment

### CSV Format Requirements

Your student dataset CSV should include these **required columns**:
- `attendance_pct` (0-100)
- `internal_marks` (0-50)
- `assignment_score` (0-100)
- `prev_gpa` (0-10)
- `study_hours_daily` (0-10+)
- `backlogs` (0+)
- `participation_score` (0-10)
- `lms_activity_score` (0-100)

**Optional columns** for enhanced functionality:
- `student_id` - Unique student identifier
- `student_name` - Student full name
- Any category columns (department, course, semester, etc.)

### Sample Dataset

A sample CSV file (`sample_student_dataset.csv`) is included with 10 example students across different departments. Use this as a template for your data format.

### Usage Workflow

1. **Upload Dataset**: Use the file uploader in the sidebar to import your student CSV
2. **Search Student**: Simply type a student ID (e.g., `CS21B001`) or name (e.g., `Rahul`) in the search box
3. **Auto-Fill Magic**: All academic criteria automatically populate from the dataset! ✨
4. **Review & Edit**: Check the auto-filled data and enable manual editing if needed
5. **Analyze Risk**: Click **"Analyze Academic Risk"** for instant AI-powered assessment
6. **Batch Analysis**: Click **"Analyze All Students"** for comprehensive cohort insights
7. **Export Results**: Download detailed analysis reports with timestamps

---

## 🚢 Deployment Guide

### Option A: Streamlit Community Cloud (Free, Recommended for Demo)

**Step 1:** Push project to GitHub
```bash
git init
git add .
git commit -m "Initial commit: Academic Risk Prediction System"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/academic-risk-prediction.git
git push -u origin main
```

**Step 2:** Go to [share.streamlit.io](https://share.streamlit.io)
- Sign in with GitHub
- Click "New App"
- Select your repository
- Set **Main file path**: `app.py`
- Click **Deploy**

**Important:** The model artifacts (`model/*.pkl`) must be committed to the repository,
OR you must include a startup script that runs `train_pipeline.py` before `app.py`.

Add this to the top of `app.py` for auto-training if artifacts are missing:
```python
import subprocess, os
if not os.path.exists("model/risk_model.pkl"):
    subprocess.run(["python", "train_pipeline.py"], check=True)
```

---

### Option B: Render (Free Tier, Always-On)

**Step 1:** Create `render.yaml` in project root:
```yaml
services:
  - type: web
    name: academic-risk-predictor
    env: python
    buildCommand: pip install -r requirements.txt && python train_pipeline.py
    startCommand: streamlit run app.py --server.port $PORT --server.address 0.0.0.0
    plan: free
```

**Step 2:** Push to GitHub (same as above)

**Step 3:** Go to [render.com](https://render.com)
- New → Web Service
- Connect your GitHub repository
- Render auto-detects `render.yaml`
- Click **Create Web Service**

---

## 📐 Technical Documentation

### Dataset Features

| Feature | Type | Range | Description |
|---------|------|-------|-------------|
| attendance_pct | Float | 20–100 | % of classes attended |
| internal_marks | Float | 5–50 | Internal exam + quiz score |
| assignment_score | Float | 10–100 | Assignment submission score |
| prev_gpa | Float | 1.5–10 | Previous semester GPA |
| study_hours_daily | Float | 0.5–10 | Self-study hours per day |
| backlogs | Integer | 0–5 | Failed/pending courses |
| participation_score | Float | 0–10 | Faculty-assigned participation |
| lms_activity_score | Float | 0–100 | Digital learning engagement |

### Engineered Features

| Feature | Formula | Meaning |
|---------|---------|---------|
| academic_performance_index | 0.40×(GPA/10) + 0.35×(marks/50) + 0.25×(assign/100) | Weighted academic output |
| engagement_score | 0.45×(att/100) + 0.30×(part/10) + 0.25×(lms/100) | Student engagement level |
| study_efficiency | assignment_score / (study_hours + 0.1) | Output per study hour |
| risk_flag_backlogs | 1 if backlogs > 0 else 0 | Binary backlog indicator |

### Risk Label Engineering

```python
risk_score = (
  - 0.30 × normalized(attendance)
  - 0.20 × normalized(prev_gpa)
  - 0.15 × normalized(internal_marks)
  - 0.15 × normalized(assignment_score)
  - 0.10 × normalized(study_hours)
  + 0.15 × normalized(backlogs)       ← Risk factor
  - 0.10 × normalized(participation)
  - 0.05 × normalized(lms_activity)
)

# Percentile thresholds
Low    → risk_score < 33rd percentile
Medium → 33rd ≤ risk_score < 66th percentile
High   → risk_score ≥ 66th percentile
```

---

## 👥 Team & Contact

> **Project Type:** B.Tech 3rd Year Major Project
> **Domain:** Machine Learning, Educational Data Mining
> **Tech Stack:** Python, Scikit-learn, XGBoost, SHAP, Streamlit, Matplotlib

---

*This system is intended for academic advisory and research purposes.*
*Predictions should be used to support — not replace — human counselor judgment.*
