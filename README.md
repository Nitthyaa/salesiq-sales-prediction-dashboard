# SalesIQ – Sales Prediction Dashboard

An end-to-end **CodeAlpha** Data Science & Machine Learning project that forecasts product **Sales** from advertising expenditure across **TV**, **Radio**, and **Newspaper** channels, delivered through a modern SaaS-style **Streamlit** analytics dashboard.

**Live Demo:**  
https://salesiq-sales-prediction-dashboard-lt92e2vhxrmkulvhnyibmk.streamlit.app

**GitHub Repository:**  
https://github.com/Nitthyaa/salesiq-sales-prediction-dashboard

---

## Project Overview
**SalesIQ** combines data cleaning, Exploratory Data Analysis (EDA), regression modeling, and interactive business intelligence into a single reproducible workflow. Users can explore channel relationships, compare model performance, and generate real-time sales predictions from custom advertising budgets.

---

## Problem Statement
Marketing teams allocate budgets across multiple advertising channels without always knowing how each channel contributes to overall sales. The goal of this project is to build a reliable machine learning pipeline that predicts product sales from historical advertising spend and presents actionable insights in an accessible web application.

---

## Project Objectives
- Inspect and clean historical advertising data without altering raw records.
- Uncover relationships between advertising channels (`TV`, `Radio`, `Newspaper`) and `Sales` through EDA.
- Train, evaluate, and compare **Linear Regression** and **Random Forest Regressor** models.
- Persist the best-performing model (`models/best_sales_model.pkl`) for fast, on-demand inference.
- Deliver a clean, responsive, SaaS-style **Streamlit** dashboard ready for local use and **Streamlit Community Cloud** deployment.

---

## Dataset Source & Setup
- **Original Source:** [Advertising Dataset on Kaggle (`bumba5341/advertisingcsv`)](https://www.kaggle.com/datasets/bumba5341/advertisingcsv)
- **Records & Features:** `200` market observations with `TV`, `Radio`, `Newspaper` advertising budgets and `Sales` (in thousand units).
- **Redistribution Note:** Because the Kaggle dataset does not specify an open-source redistribution license (such as CC0 or MIT), the raw and cleaned CSV files (`dataset/*.csv`) are excluded from this public repository via `.gitignore`.

### How to Set Up the Dataset Locally (to re-run EDA or training)
1. Download `Advertising.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/bumba5341/advertisingcsv).
2. Place it at `dataset/Advertising.csv`.
3. Generate `dataset/Advertising_cleaned.csv` by removing the `Unnamed: 0` index column, then run `python src/eda.py` and `python src/train_model.py`.

*(Note: The pre-trained model `models/best_sales_model.pkl` and summary artifacts are included so the Streamlit dashboard runs immediately without needing the raw CSVs.)*

---

## Technologies Used
- **Python 3**
- **Pandas & NumPy** — Data cleaning, transformation, and numerical analysis
- **Matplotlib, Seaborn & Altair** — Static and interactive visualizations
- **Scikit-learn & Joblib** — Model training, evaluation, and serialization
- **Streamlit** — Interactive SaaS-style web dashboard

---

## Data Cleaning Process
1. Loaded `dataset/Advertising.csv` (`200` rows, `5` columns).
2. Removed the redundant `Unnamed: 0` export index column.
3. Verified `0` missing/null values, `0` duplicate rows, and `0` negative budget or sales values.
4. Confirmed all remaining columns (`TV`, `Radio`, `Newspaper`, `Sales`) are `float64`.
5. Saved the cleaned dataset locally as `dataset/Advertising_cleaned.csv`.

---

## EDA Findings
Pearson correlation with `Sales` across the 200 markets:

| Advertising Channel | Correlation with `Sales` | Interpretation |
| :--- | :---: | :--- |
| **TV** | **0.782** | Strong positive relationship |
| **Radio** | **0.576** | Moderate positive relationship |
| **Newspaper** | **0.228** | Weak positive relationship |

- **Distribution:** `Sales` ranges from `1.6` to `27.0` thousand units (mean `14.02`, median `12.90`).
- **Outliers:** `TV`, `Radio`, and `Sales` have `0` IQR outliers; `Newspaper` has `2` high-end outliers (`100.9` and `114.0`).
- *Disclaimer:* Correlation measures statistical association and does not prove causation.

---

## Model Comparison & Selection
Models were trained on an **80% training / 20% testing** split (`random_state=42`):

| Model | MAE | MSE | RMSE | R² Score |
| :--- | :---: | :---: | :---: | :---: |
| Linear Regression | 1.4608 | 3.1741 | 1.7816 | 0.8994 |
| **Random Forest Regressor** | **0.6203** | **0.5909** | **0.7687** | **0.9813** |

### Selected Model: **Random Forest Regressor**
- **MAE:** `0.6203`
- **MSE:** `0.5909`
- **RMSE:** `0.7687`
- **R² Score:** `0.9813` (`98.13%` variance explained)

Random Forest Regressor was selected because it reduced MAE and RMSE by more than half compared to Linear Regression and captured non-linear interactions across advertising channels.

---

## Dashboard Features (`SalesIQ`)
- **Sidebar Navigation:** Deep navy navigation bar with `Overview`, `Sales Prediction`, `Model Performance`, `Business Insights`, and `About Project`.
- **Overview:** KPI summary cards (`200` records, `Random Forest`, `98.13%` R², `0.6203` MAE), interactive channel correlation bar chart, and sales distribution.
- **Sales Prediction:** Clean input form for `TV`, `Radio`, and `Newspaper` budgets with instant prediction cards using `models/best_sales_model.pkl`.
- **Model Performance:** Side-by-side metrics table, interactive comparison chart, Actual vs Predicted plot, and Residual plot.
- **Business Insights:** Channel correlation KPIs, interactive scatter explorer, and marketing takeaways with correlation-vs-causation guidance.
- **About Project:** Architecture, technologies, dataset details, and ML workflow summary.

---

## Dashboard Screenshots

### 1. Overview Dashboard
![SalesIQ Overview](screenshots/overview.png)

### 2. Sales Prediction
![Sales Prediction](screenshots/sales-prediction.png)

### 3. Model Performance
![Model Performance](screenshots/model-performance.png)

### 4. Model Performance Details
![Model Performance Details](screenshots/model-performance-details.png)

### 5. Business Insights
![Business Insights](screenshots/business-insights.png)

### 6. About Project
![About Project](screenshots/about-project.png)

---

## Project Visualizations
Key generated plots included in `visualizations/`:
- `visualizations/advertising_vs_sales_scatter.png` — Advertising Channels vs Sales
- `visualizations/correlation_heatmap.png` — Feature Correlation Heatmap
- `visualizations/random_forest_actual_vs_predicted.png` — Random Forest Actual vs Predicted Sales
- `visualizations/best_model_residuals.png` — Random Forest Residual Plot

---

## Installation Instructions (Ubuntu)

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd "Sales Prediction Using Python"

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## How to Run Locally

```bash
source venv/bin/activate
streamlit run app.py
```

Open the local URL displayed in the terminal (typically `http://localhost:8501`).

---

## Deployment Instructions (Streamlit Community Cloud)
1. Push this repository (without `venv/` or `dataset/*.csv`) to GitHub.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Click **New app**, select your GitHub repository and `main` branch, and set **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit Cloud will install packages from `requirements.txt` and apply `.streamlit/config.toml` automatically.

---

## Future Improvements
- Add hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`) and cross-validation.
- Support batch CSV upload in the dashboard for multi-market forecasting.
- Incorporate seasonality or regional market features when richer datasets are available.
- Add automated unit tests in CI/CD via GitHub Actions.
