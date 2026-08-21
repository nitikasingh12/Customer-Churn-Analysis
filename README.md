# Churn Analysis & Customer Intelligence

OTT-subscription churn pipeline: SQLite/Excel -> pandas cleaning -> feature
engineering -> KPIs -> matplotlib/seaborn visuals -> auto-generated insights.

## Project structure
```
churn_project/
├── churn_analysis.py     # the whole pipeline (VS Code Jupyter-cell format)
├── requirements.txt
├── data/
│   ├── customer_churn.db
│   └── customer_churn_data_raw.xlsx
└── outputs/               # generated when you run the script
    ├── exported_churn_data.csv
    ├── insights.md
    └── charts/*.png
```

## Setup in VS Code

1. Open this folder in VS Code (`File > Open Folder`).
2. Create a virtual environment (recommended):
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Install the **Python** and **Jupyter** extensions from the VS Code
   Extensions marketplace (if not already installed).
5. Open `churn_analysis.py`. Because each section starts with `# %%`, VS
   Code treats it like a notebook:
   - Click **"Run Cell"** above any block to execute just that section in an
     interactive window, with variables persisting between cells.
   - Or click **"Run All"** at the top to execute the whole pipeline at once.
6. Charts pop up in the interactive window and are also saved to
   `outputs/charts/`. The cleaned dataset and a Markdown insights summary are
   saved to `outputs/`.

## What the pipeline does
1. **Import** — loads the 3 relational tables (`db_customer`,
   `db_subscription`, `db_support`) from SQLite, falling back to the raw
   Excel file if the `.db` isn't readable.
2. **Clean** — renames/drops columns, fixes dtypes, standardizes gender
   labels, fills missing `country` from `state`, de-duplicates support
   records to one row per customer.
3. **Feature engineer** — `churn_flag`, `tenure_days`, `churn_risk` tier,
   customer `age`.
4. **Merge** — joins all three tables into one analysis-ready dataframe.
5. **KPIs** — churn/retention rate, ARPU, avg tenure, revenue at risk,
   escalation rate, avg complaints/user, escalation↔churn correlation, churn
   by plan/state/contract type (with revenue & customer counts), CLTV lost.
6. **Visualize** — monthly churn trend, churn by plan/state/contract type,
   correlation heatmap, pairplot, categorical plot.
7. **Insights** — prints and saves a short Markdown summary with action
   items, generated straight from the computed KPIs.

## Notes
- The dataset is small (21 customers) by design — it's meant to demonstrate
  the *pipeline*, not to be statistically robust. Treat correlations and
  state-level churn rates as illustrative rather than production-grade.
- To reproduce the `.db` from the Excel file, run `load_tables()` — it
  automatically falls back to Excel if the DB file is missing/unreadable.
