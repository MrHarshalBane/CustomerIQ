# CustomerIQ — End-to-End Customer Segmentation & Churn Prediction Platform

**CustomerIQ** is a full-stack, open-source Customer Intelligence Platform built with **Python**, **Streamlit**, **Scikit-learn**, **Plotly**, **Seaborn**, **Joblib**, and **SQLite**. It delivers automated data quality management, K-Means behavioral customer segmentation, multi-model churn prediction, transparent rule-based retention recommendations, and an interactive customer explorer.

---

## Key Capabilities

1. **Executive Dashboard Overview (`pages/1_Dashboard.py`)**
   - Dynamically computed KPIs: Total Customers, Churned Customers, Churn Rate (%), Active Customers, High-Risk Customers, and Active Customer Segments.
   - Interactive Plotly visualizations for segment distribution, tenure cohort churn trends, and monthly revenue distribution.
   - One-click end-to-end pipeline trigger.

2. **Data Management & Quality Studio (`pages/2_Data_Management.py`)**
   - Upload `.csv`, `.xlsx`, or `.xls` datasets with schema validation and clear error reporting.
   - Automated detection of hidden missing values (including blank strings in `TotalCharges`), duplicate rows, and numeric-like text columns.
   - Configurable cleaning pipeline (numeric type coercion, smart/median/drop/zero imputation, deduplication, target standardization) with SQLite persistence and CSV export.

3. **Customer Segmentation Studio (`pages/3_Customer_Segmentation.py`)**
   - Standardized K-Means clustering with selectable features and cluster counts ($k = 2 \dots 8$).
   - Elbow (Inertia) and Silhouette diagnostics rendered with Matplotlib/Seaborn.
   - Dynamic, metric-driven segment naming (**High Value Customers**, **Regular Customers**, **Low Engagement Customers**, **At-Risk Customers**) based on actual cluster profiles rather than arbitrary cluster IDs.
   - Interactive 2D PCA and feature scatter plots plus downloadable segmented customer records.

4. **Churn Prediction & Model Intelligence (`pages/4_Churn_Prediction.py`)**
   - Leakage-free supervised ML pipeline excluding customer identifiers and target-derived columns.
   - Stratified train/test split with class imbalance auditing and balanced class-weight support.
   - Trains and compares **Logistic Regression**, **Decision Tree**, and **Random Forest** using Accuracy, Precision, Recall, F1-Score, ROC-AUC, ROC Curves, Confusion Matrices, and Feature Drivers.
   - Persists reusable preprocessing + classifier pipelines via **Joblib** (`models/churn_bundle.joblib`) so page refreshes do not force retraining.
   - Includes batch customer risk scoring (`Low`, `Medium`, `High`), CSV export, and a **Single-Customer Churn Simulator**.

5. **Business Insights & Retention Strategy (`pages/5_Business_Insights.py`)**
   - Analyzes highest-churn segments, high-value customers at risk, segment revenue contribution, shallow/declining engagement cohorts, contract type associations, and monthly charge quartiles.
   - Produces transparent, rule-based recommendations while explicitly distinguishing statistical associations from proven causation.

6. **Customer Explorer (`pages/6_Customer_Explorer.py`)**
   - Searchable and filterable customer directory (by Customer ID, Segment, Churn Status, and Risk Category) with individual customer profile inspection.

---

## Technology Stack (100% Free & Open-Source)

- **Frontend / Web App:** Streamlit
- **Data Processing:** Pandas, NumPy, OpenPyXL
- **Machine Learning:** Scikit-learn, Joblib
- **Visualizations:** Plotly, Matplotlib, Seaborn
- **Local Storage:** SQLite (`data/customeriq.db`)

---

## Project Structure

```text
CustomerIQ/
│
├── app.py                          # Main application entry point & navigation
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git exclusion rules
├── README.md                       # Documentation & deployment guide
│
├── .streamlit/
│   └── config.toml                 # Streamlit theme & server defaults
│
├── pages/
│   ├── 1_Dashboard.py              # Module A: Executive Dashboard Overview
│   ├── 2_Data_Management.py        # Module B: Data Upload, Quality & Cleaning
│   ├── 3_Customer_Segmentation.py  # Module C: K-Means Customer Segmentation
│   ├── 4_Churn_Prediction.py       # Module D: Churn Prediction & Simulator
│   ├── 5_Business_Insights.py      # Module E: Business Insights & Playbooks
│   └── 6_Customer_Explorer.py      # Module F: Searchable Customer Directory
│
├── utils/
│   ├── __init__.py
│   ├── analytics.py                # Dynamic KPIs & rule-based insights engine
│   ├── database.py                 # SQLite persistence layer
│   ├── prediction.py               # Supervised churn pipelines & Joblib I/O
│   ├── preprocessing.py            # Validation, profiling & cleaning helpers
│   ├── sample_data.py              # Local Telco loader & synthetic demo generator
│   ├── segmentation.py             # K-Means pipeline & dynamic naming
│   ├── ui.py                       # SaaS UI components & Light/Dark themes
│   └── visualizations.py           # Theme-aware Plotly, Matplotlib & Seaborn charts
│
├── tests/
│   └── test_pipeline.py            # Automated end-to-end test suite
│
├── models/                         # Saved Joblib model bundles (gitignored)
│   └── .gitkeep
│
├── data/                           # Local CSVs & SQLite DB (gitignored)
│   └── .gitkeep
│
└── assets/
    ├── logo.png                    # CustomerIQ brand logo
    ├── charts.js                   # Modular Plotly.js chart component library (14 components)
    ├── dataframe.js                # Pandas-style DataFrame standardization & CSV cleaning engine
    ├── app.js                      # Static GitHub Pages dashboard controller
    ├── style.css                   # Light/Dark enterprise theme styles
    └── site-data.json              # Persisted static snapshot exported from SQLite & ML models
```

---

## GitHub Pages Static Showcase (Plotly Components & Pandas DataFrame Studio)

The live static site at `index.html` mirrors the Streamlit analytics stack using:

- **Modular Plotly Chart Components (`assets/charts.js`)**: Reusable, theme-aware chart specs (`SegmentDonutChart`, `TenureChurnTrendChart`, `RevenueOverlayHistogram`, `ClusterScatterChart`, `SegmentSizeBarChart`, `ModelComparisonBarChart`, `RocCurveComparisonChart`, `ConfusionMatrixHeatmap`, `FeatureDriversBarChart`, `SegmentRevenueChurnChart`, `ContractChurnBarChart`, `ChargeTierBarChart`, `DataQualityHealthChart`, `CleaningImpactChart`).
- **Pandas DataFrame Standardization Studio (`assets/dataframe.js`)**: Interactive `import pandas as pd` workflow in the browser supporting raw anomaly inspection, custom CSV upload, numeric coercion (`pd.to_numeric`), deduplication, canonical `Churn` standardization, `df.head()` / `df.info()` / `df.describe()` views, and clean CSV export.

---

## Dataset Setup (IBM Telco Customer Churn)

CustomerIQ is designed around the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn):

1. **Option A — Use the official CSV locally:** Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle and place it inside `CustomerIQ/data/`, or upload it directly inside **Data Management**.
2. **Option B — Instant Demonstration Mode:** If no local CSV is present, CustomerIQ automatically generates a 7,043-row synthetic demonstration dataset matching the exact Telco schema (including `TotalCharges` whitespace edge cases) and clearly labels it as **Synthetic Demonstration Data** across the interface.

---

## Local Setup & Execution

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/CustomerIQ.git
cd CustomerIQ

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run tests
pytest -v

# 5. Launch the Streamlit application
streamlit run app.py
```

---

## Free Deployment (GitHub + Streamlit Community Cloud)

1. Push the `CustomerIQ` directory to a public or private GitHub repository:
   ```bash
   git init
   git add .
   git commit -m "Initial release: CustomerIQ Customer Intelligence Platform"
   git branch -M main
   git remote add origin https://github.com/<your-username>/CustomerIQ.git
   git push -u origin main
   ```
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with your GitHub account.
3. Click **New app**, select your `CustomerIQ` repository, branch `main`, and set **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit Community Cloud will automatically install packages from `requirements.txt` and host your app for free.

---

## Sample Screenshots

> Add screenshots of your deployed dashboard after pushing to GitHub (for example, store images in `assets/screenshots/` and embed them below):
>
> - `![Executive Dashboard](assets/screenshots/dashboard.png)`
> - `![Customer Segmentation](assets/screenshots/segmentation.png)`
> - `![Churn Prediction](assets/screenshots/prediction.png)`
> - `![Business Insights](assets/screenshots/insights.png)`

---

## License

Open-source for educational, portfolio, and analytical demonstration purposes.
