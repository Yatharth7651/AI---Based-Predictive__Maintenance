# 🔧 AI-Based Predictive Maintenance

<p align="center">
  <a href="https://colab.research.google.com/github/Yatharth7651/AI---Based-Predictive__Maintenance/blob/main/predictive__maintenance.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikit-learn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/XGBoost-Gradient%20Boosting-189AB4?style=flat-square" alt="XGBoost" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter Notebook" />
</p>

An end-to-end machine learning pipeline for **industrial predictive maintenance** that performs **dual prediction** from machine sensor data:

1. **Failure Classification (`Failure_Within_30_Days`)** — predicts whether a machine is likely to fail within the next 30 days.
2. **Remaining Useful Life Regression (`RUL_Hours`)** — estimates how many operating hours remain before failure.

The project includes **data cleaning & IQR outlier capping**, **exploratory data analysis**, **automated feature engineering**, **5-fold cross-validation**, **`GridSearchCV` hyperparameter tuning**, **feature importance analysis**, **risk-level classification (`LOW` → `CRITICAL`)**, and **serialized deployment artifacts** (`.pkl`).

---

## Table of Contents

- [Project Highlights](#project-highlights)
- [Pipeline Architecture](#pipeline-architecture)
- [Project Structure](#project-structure)
- [Dataset Overview](#dataset-overview)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Feature Engineering](#feature-engineering)
- [Model Performance & Results](#model-performance--results)
  - [Classification — Failure Within 30 Days](#classification--failure-within-30-days)
  - [Regression — Remaining Useful Life (RUL)](#regression--remaining-useful-life-rul)
  - [Hyperparameter Tuning](#hyperparameter-tuning)
  - [Feature Importance Analysis](#feature-importance-analysis)
- [Risk Assessment & Maintenance Recommendations](#risk-assessment--maintenance-recommendations)
- [Deployment Artifacts](#deployment-artifacts)
- [Getting Started](#getting-started)
- [Technical Notes & Future Improvements](#technical-notes--future-improvements)
- [Author](#author)

---

## Project Highlights

| Aspect | Summary |
|---|---|
| **Dataset** | 1,000 records across 50 machines (`Machine_ID` 1–50), 7 sensor readings, 2 targets |
| **Data Quality** | 0 missing values, 0 duplicates; 41 sensor outliers capped via 1.5×IQR |
| **Features Engineered** | 13 domain features added → **20 total model features** (scaled with `RobustScaler`) |
| **Best Classification (Holdout / CV)** | **Random Forest / Gradient Boosting / XGBoost** — **1.0000** test F1 & ROC-AUC (**Gradient Boosting** led 5-fold CV F1 at **0.9941 ± 0.0055**) |
| **Best Regression (Holdout / CV)** | **Random Forest Regressor** — **612.85 hrs** RMSE, **432.33 hrs** MAE, **0.5146** R² (**649.66 ± 65.70 hrs** 5-fold CV RMSE) |
| **Top Predictive Features** | `Tool_Wear_mm`, `Operating_Hours`, `Temperature_C`, `Vibration_mm_s`, `Machine_Hours_Rank` |

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Sensor Data<br/>(1,000 rows × 10 cols)"] --> B["Data Cleaning<br/>(IQR Outlier Capping)"]
    B --> C["EDA & Correlation<br/>Analysis"]
    C --> D["Feature Engineering<br/>(+13 Domain Features)"]
    D --> E["Stratified 80/20 Split<br/>& RobustScaler"]
    E --> F["Classification Models<br/>(Failure_Within_30_Days)"]
    E --> G["Regression Models<br/>(RUL_Hours)"]
    F --> H["GridSearchCV Tuning<br/>& Evaluation"]
    G --> H
    H --> I["Saved Artifacts<br/>(.pkl Models & Scaler)"]
    I --> J["predict_maintenance()<br/>Risk Tier & Action"]
```

---

## Project Structure

```text
AI---Based-Predictive__Maintenance/
├── predictive__maintenance.ipynb   # Main end-to-end ML notebook (EDA, training, tuning, inference)
├── README.md                       # Project documentation and result summary
└── images/                         # Result plots exported from the notebook
    ├── target_distribution.png     # Failure class split & RUL histogram
    ├── feature_distributions.png   # Sensor & target distributions
    ├── correlation_heatmap.png     # Feature correlation matrix
    ├── feature_by_failure.png      # Sensor boxplots by failure status
    ├── confusion_matrix.png        # Random Forest test-set confusion matrix
    ├── roc_curves.png              # ROC curves for all classification models
    ├── regression_results.png      # Actual vs. predicted RUL & residual distribution
    └── feature_importance.png      # Top 15 features for classification & RUL regression
```

---

## Dataset Overview

Source file used in the notebook: `predictive_maintenance_dataset.xlsx` (`1,000` records × `10` columns).

| Column | Type | Role | Min | Mean | Std | Max | Description |
|---|---|---|---|---|---|---|---|
| `Machine_ID` | `int64` | Identifier | 1 | 25.89 | 14.88 | 50 | Unique machine identifier (excluded from modeling) |
| `Temperature_C` | `float64` | Feature | 43.96 | 70.05 | 7.86 | 94.06 | Operating temperature (°C); 4 outliers capped (48.0–92.4) |
| `Vibration_mm_s` | `float64` | Feature | 0.32 | 2.19 | 0.61 | 4.45 | Vibration velocity (mm/s); 9 outliers capped (0.56–3.81) |
| `Pressure_bar` | `float64` | Feature | 2.13 | 5.17 | 0.89 | 8.27 | Operating pressure (bar); 13 outliers capped |
| `Acoustic_dB` | `float64` | Feature | 47.30 | 64.94 | 4.98 | 82.80 | Acoustic emission level (dB); 15 outliers capped |
| `Tool_Wear_mm` | `float64` | Feature | 0.00 | 0.91 | 0.53 | 1.80 | Cumulative tool wear (mm) |
| `Operating_Hours` | `int64` | Feature | 100 | 2,558.30 | 1,411.71 | 4,991 | Total operating hours |
| `Load_pct` | `float64` | Feature | 40.10 | 69.40 | 17.70 | 100.00 | Machine load percentage (%) |
| `Failure_Within_30_Days` | `int64` | Target (Clf) | 0 | 0.43 | 0.49 | 1 | Binary failure label (`0`: 574 / 57.4%, `1`: 426 / 42.6%) |
| `RUL_Hours` | `int64` | Target (Reg) | 11 | 992.05 | 941.15 | 2,993 | Remaining useful life (hours) |

### RUL Statistics by Failure Status

| `Failure_Within_30_Days` | Count | Mean (hrs) | Median (hrs) | Std (hrs) | Min (hrs) | Max (hrs) |
|---|---:|---:|---:|---:|---:|---:|
| `0` (No Failure) | 574 (57.4%) | 1,612.28 | 1,570.50 | 796.65 | 300 | 2,993 |
| `1` (Failure) | 426 (42.6%) | 156.33 | 157.50 | 82.25 | 11 | 299 |

---

## Exploratory Data Analysis

### Target Variable & RUL Distributions
![Target Distribution](images/target_distribution.png)

### Sensor Feature Distributions
![Feature Distributions](images/feature_distributions.png)

### Feature Correlation Heatmap
![Correlation Heatmap](images/correlation_heatmap.png)

**Correlations with `Failure_Within_30_Days`:**

| Feature | Correlation | Direction |
|---|---:|---|
| `Tool_Wear_mm` | `+0.580` | ↑ Strongest positive sensor predictor |
| `Operating_Hours` | `+0.308` | ↑ Moderate positive correlation |
| `Vibration_mm_s` | `+0.082` | ↑ Weak positive correlation |
| `Temperature_C` | `+0.056` | ↑ Weak positive correlation |
| `Pressure_bar` | `+0.039` | ↑ Weak positive correlation |
| `Load_pct` | `+0.030` | ↑ Weak positive correlation |
| `Acoustic_dB` | `-0.023` | ↓ Negligible negative correlation |
| `RUL_Hours` *(target)* | `-0.765` | ↓ Strong inverse relationship (excluded from inputs) |

### Sensor Comparison: Failure vs. Non-Failure
![Feature Comparison by Failure Status](images/feature_by_failure.png)

---

## Feature Engineering

From the 7 raw sensor features, **13 new features** were engineered to capture nonlinear degradation, operating stress, and machine-relative usage — yielding **20 input features** (`Machine_ID`, `Failure_Within_30_Days`, and `RUL_Hours` excluded):

| Category | Engineered Features | Description |
|---|---|---|
| **Interaction (3)** | `Temp_Load_Interaction`, `Vibration_Wear_Interaction`, `Operating_Intensity` | Combined thermal/load, mechanical wear, and cumulative load stress |
| **Ratio (2)** | `Temp_Pressure_Ratio`, `Wear_Rate` | Relative thermal-to-pressure ratio and wear per operating hour |
| **Polynomial (3)** | `Temperature_Squared`, `Vibration_Squared`, `Tool_Wear_Squared` | Captures accelerating nonlinear degradation |
| **Composite Risk (1)** | `Risk_Score` | Weighted normalized index: `0.3×Temp + 0.3×Vibration + 0.4×Tool_Wear` |
| **Binned (2)** | `Temp_Zone`, `Operating_Category` | Ordinal operating regime bins for temperature and hours |
| **Machine-Level (2)** | `Machine_Temp_Deviation`, `Machine_Hours_Rank` | Deviation from machine mean temperature and within-machine hours percentile |

**Preprocessing:** Stratified 80/20 train–test split (`800` train / `200` test, `random_state=42`, imbalance ratio `1:1.35`, balanced class weights `{0: 0.8715, 1: 1.1730}`) followed by `RobustScaler`.

---

## Model Performance & Results

### Classification — Failure Within 30 Days

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8550 | 0.8256 | 0.8353 | 0.8304 | 0.9419 | 0.8244 ± 0.0239 |
| **Random Forest** *(selected)* | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 0.9806 ± 0.0223 |
| Gradient Boosting | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | **0.9941 ± 0.0055** |
| XGBoost | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9837 ± 0.0152 |

#### Confusion Matrix (Random Forest — Test Set, n = 200)
`TN = 115`, `FP = 0`, `FN = 0`, `TP = 85` (100% precision, recall, and F1 on both classes).

![Confusion Matrix](images/confusion_matrix.png)

#### ROC Curves — Classification Models
![ROC Curves](images/roc_curves.png)

---

### Regression — Remaining Useful Life (RUL)

| Model | RMSE (hrs) | MAE (hrs) | R² Score | MAPE (%) | 5-Fold CV RMSE (hrs) |
|---|---:|---:|---:|---:|---:|
| Ridge Regression | 735.17 | 604.64 | 0.3015 | 274.16 | 788.53 ± 48.43 |
| Lasso Regression | 736.50 | 607.42 | 0.2989 | 275.89 | 789.01 ± 45.11 |
| **Random Forest** *(best)* | **612.85** | **432.33** | **0.5146** | **81.35** | **649.66 ± 65.70** |
| Gradient Boosting | 672.65 | 487.14 | 0.4152 | 94.32 | 711.72 ± 66.97 |
| XGBoost | 690.04 | 499.88 | 0.3846 | 103.28 | 699.01 ± 46.49 |

**Residual Analysis (Random Forest Regressor):**
- Mean Residual: **`-87.96` hrs**
- Residual Std Dev: **`608.03` hrs**
- 95% Prediction Interval: **`±1,191.74` hrs**

#### Actual vs. Predicted RUL & Residual Distribution
![Regression Results](images/regression_results.png)

---

### Hyperparameter Tuning

Performed with 5-fold `GridSearchCV` across 18 candidates (90 fits each) for XGBoost:

| Task | Model | Best Parameters | Best CV Score | Test Performance |
|---|---|---|---|---|
| **Classification** | `XGBClassifier` | `learning_rate=0.08`, `max_depth=5`, `n_estimators=150` | F1: **0.9837** | Acc/Prec/Rec/F1/AUC: **1.0000** |
| **Regression** | `XGBRegressor` | `learning_rate=0.1`, `max_depth=7`, `n_estimators=150` | RMSE: **693.93 hrs** | RMSE: **680.78 hrs** \| MAE: **482.61 hrs** \| R²: **0.4010** |

> **Takeaway:** While tuned XGBoost improved over its default regressor (`690.04` → `680.78` hrs RMSE), **Random Forest Regressor** remained the best RUL model overall (`612.85` hrs RMSE, `0.5146` R²).

---

### Feature Importance Analysis

Feature importances extracted from the tuned XGBoost classifier and regressor:

| Rank | Failure Classification | Importance | RUL Prediction | Importance |
|---:|---|---:|---|---:|
| 1 | `Tool_Wear_mm` | 0.4249 | `Tool_Wear_mm` | 0.2735 |
| 2 | `Operating_Hours` | 0.3278 | `Operating_Hours` | 0.2207 |
| 3 | `Temperature_C` | 0.1111 | `Machine_Hours_Rank` | 0.0624 |
| 4 | `Vibration_mm_s` | 0.1084 | `Vibration_mm_s` | 0.0494 |
| 5 | `Machine_Temp_Deviation` | 0.0064 | `Temp_Load_Interaction` | 0.0488 |

![Feature Importance](images/feature_importance.png)

---

## Risk Assessment & Maintenance Recommendations

The `predict_maintenance()` helper maps predicted failure probability and estimated RUL into actionable maintenance alerts:

| Risk Level | Failure Probability | Recommended Action |
|---|---|---|
| `CRITICAL` | `>= 0.70` | Immediate maintenance required — schedule within 24 hours |
| `HIGH` | `0.50 – 0.69` | Schedule maintenance within `min(RUL_days, 7)` days |
| `MEDIUM` | `0.30 – 0.49` | Plan maintenance within `min(RUL_days, 14)` days |
| `LOW` | `< 0.30` | Normal operation — next inspection in `min(RUL_days, 30)` days |

---

## Deployment Artifacts

Running the final notebook cell exports four reusable artifacts via `joblib`:

| File | Description |
|---|---|
| `failure_classifier.pkl` | Tuned XGBoost binary failure classifier |
| `rul_predictor.pkl` | Tuned XGBoost Remaining Useful Life regressor |
| `feature_scaler.pkl` | Fitted `RobustScaler` instance |
| `feature_columns.pkl` | Ordered list of the 20 engineered model features |

---

## Getting Started

### Option 1: Open Directly in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yatharth7651/AI---Based-Predictive__Maintenance/blob/main/predictive__maintenance.ipynb)

### Option 2: Run Locally

#### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib openpyxl
```

#### Steps

1. Clone this repository:
   ```bash
   git clone https://github.com/Yatharth7651/AI---Based-Predictive__Maintenance.git
   cd AI---Based-Predictive__Maintenance
   ```
2. Open `predictive__maintenance.ipynb` in **Jupyter Notebook** or **VS Code**.
3. Update the dataset path in the data loading cell to point to your copy of `predictive_maintenance_dataset.xlsx`:
   ```python
   df = pd.read_excel('predictive_maintenance_dataset.xlsx')
   ```
4. Run all cells sequentially to reproduce EDA plots, model metrics, and exported `.pkl` artifacts.

### Example Inference Usage

```python
import joblib
import pandas as pd

clf_model = joblib.load('failure_classifier.pkl')
reg_model = joblib.load('rul_predictor.pkl')
scaler = joblib.load('feature_scaler.pkl')
feature_columns = joblib.load('feature_columns.pkl')

sample_input = {
    'Machine_ID': 1,
    'Temperature_C': 75.5,
    'Vibration_mm_s': 2.8,
    'Pressure_bar': 5.2,
    'Acoustic_dB': 65.0,
    'Tool_Wear_mm': 1.5,
    'Operating_Hours': 3500,
    'Load_pct': 85.0
}

result = predict_maintenance(sample_input, scaler, clf_model, reg_model, feature_columns)
print(result)
```

---

## Technical Notes & Future Improvements

- **Understanding the 1.0000 Classification Score:** In this dataset, `Failure_Within_30_Days` aligns cleanly with `RUL_Hours < 300` (maximum RUL for `Failure=1` is `299` hrs; minimum RUL for `No Failure=0` is `300` hrs). The 200-sample holdout set showed perfect separation across all tree ensembles (with 5-fold CV F1 ranging `0.9806–0.9941`). Future evaluations should test on **larger, noisier real-world datasets** (e.g., NASA C-MAPSS or AI4I 2020).
- **Preventing Subtle Data Leakage:** Normalization bounds in `Risk_Score` and machine-level aggregations (`Machine_Temp_Deviation`, `Machine_Hours_Rank`) were computed before splitting, and splitting was stratified by class rather than grouped by `Machine_ID`. Moving these transformations into a `sklearn.pipeline.Pipeline` fit strictly on training folds with `GroupKFold` / `StratifiedGroupKFold` is recommended for production.
- **Saving the Best Regressor:** The tuned XGBoost regressor (`R² = 0.4010`) is currently exported in `rul_predictor.pkl`; tuning and exporting **Random Forest Regressor** (`R² = 0.5146`) or trying `LightGBM` / `CatBoost` and log-transformed targets should significantly tighten the RUL prediction interval.
- **Deployment Roadmap:** Build a lightweight **Streamlit** or **FastAPI** dashboard consuming the saved `.pkl` pipeline for live sensor monitoring, alert thresholds, and batch CSV scoring.

---

## Author

**Yatharth Tadvi** ([@Yatharth7651](https://github.com/Yatharth7651))  
Repository: [AI---Based-Predictive__Maintenance](https://github.com/Yatharth7651/AI---Based-Predictive__Maintenance)

---

*Built with Python, scikit-learn, XGBoost, Matplotlib, and Seaborn.*
