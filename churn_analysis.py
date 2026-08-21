# %% [markdown]
# # Churn Analysis & Customer Intelligence
# OTT subscription churn pipeline: SQL -> pandas -> cleaning -> feature engineering
# -> KPIs -> visualization -> insights.
#
# Run this file in VS Code with the Python extension: click "Run Cell" above any
# `# %%` block, or "Run All" to execute top to bottom. Each block behaves like a
# Jupyter notebook cell.

# %%
# ---------------------------------------------------------------------------
# 0. Imports & setup
# ---------------------------------------------------------------------------
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
CHART_DIR = OUT_DIR / "charts"
OUT_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "customer_churn.db"
XLSX_PATH = DATA_DIR / "customer_churn_data_raw.xlsx"

sns.set_style("whitegrid")


def save_fig(fig, name: str):
    """Save a matplotlib figure to outputs/charts and show it."""
    path = CHART_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved chart -> {path}")
    plt.show()


# %% [markdown]
# ## 1. Data Import
# Prefer the SQLite DB. If it's missing/corrupt, rebuild it from the raw Excel
# file so the rest of the pipeline never has to care which source was used.

# %%
def load_tables() -> dict[str, pd.DataFrame]:
    table_names = ["db_customer", "db_subscription", "db_support"]

    if DB_PATH.exists():
        try:
            conn = sqlite3.connect(DB_PATH)
            tables = {t: pd.read_sql(f"SELECT * FROM {t}", conn) for t in table_names}
            conn.close()
            print("Loaded tables from SQLite:", DB_PATH.name)
            return tables
        except Exception as e:
            print(f"Could not read {DB_PATH.name} ({e}); falling back to Excel.")

    # Fallback: rebuild from Excel (also handy if you want to re-create the .db)
    xl = pd.ExcelFile(XLSX_PATH)
    tables = {t: pd.read_excel(xl, t) for t in table_names}
    print("Loaded tables from Excel:", XLSX_PATH.name)
    return tables


raw = load_tables()
df_customer = raw["db_customer"].copy()
df_subscription = raw["db_subscription"].copy()
df_support = raw["db_support"].copy()

for name, df in [("customer", df_customer), ("subscription", df_subscription), ("support", df_support)]:
    print(f"{name}: {df.shape}")

# %% [markdown]
# ## 2. Data Cleaning
# ### 2.1 `db_customer`
# - rename `name` -> `customer_name`
# - drop empty/unused columns (`interests`, `pincode`)
# - cast `dob` to datetime
# - standardize `gender` (Men/Women -> Male/Female)
# - fill missing `country` using the state->country mapping from other rows

# %%
df_customer = df_customer.rename(columns={"name": "customer_name"})
df_customer = df_customer.drop(columns=["interests", "pincode"])
df_customer["dob"] = pd.to_datetime(df_customer["dob"])
df_customer["gender"] = df_customer["gender"].replace({"Men": "Male", "Women": "Female"})

state_to_country = (
    df_customer.dropna(subset=["country"])
    .drop_duplicates("state")
    .set_index("state")["country"]
    .to_dict()
)
df_customer["country"] = df_customer["country"].fillna(df_customer["state"].map(state_to_country))

assert df_customer["country"].isna().sum() == 0, "Unmapped country values remain"
df_customer.info()

# %% [markdown]
# ### 2.2 `db_subscription`
# Cast the three date columns; everything else is already clean.

# %%
date_cols = ["subscription_start_date", "renewal_date", "cancellation_date"]
df_subscription[date_cols] = df_subscription[date_cols].apply(pd.to_datetime)
df_subscription.info()

# %% [markdown]
# ### 2.3 `db_support`
# - drop empty columns (`col_1`, `comment` is free text, not needed for KPIs)
# - cast `complaint_date`
# - collapse to **one row per customer**: keep the total complaint count, but
#   only the most recent complaint's escalation/csat status (otherwise the
#   later merge would duplicate subscription rows for customers with >1 complaint).

# %%
df_support["complaint_date"] = pd.to_datetime(df_support["complaint_date"])

df_support["complaint_count"] = df_support.groupby("customerid")["customerid"].transform("count")
df_support = (
    df_support.sort_values("complaint_date")
    .drop_duplicates("customerid", keep="last")
    .drop(columns=["col_1", "comment"])
)
df_support.info()

# %% [markdown]
# ## 3. Feature Engineering

# %%
today = pd.Timestamp.today()

# Churn flag: churned if there's a cancellation date
df_subscription["churn_flag"] = np.where(df_subscription["cancellation_date"].notna(), 1, 0)

# Tenure in days: cancellation date if churned, else "still active" up to today
df_subscription["tenure_days"] = np.where(
    df_subscription["cancellation_date"].notna(),
    (df_subscription["cancellation_date"] - df_subscription["subscription_start_date"]).dt.days,
    (today - df_subscription["subscription_start_date"]).dt.days,
)

# Churn risk tier from churn_score
risk_conditions = [
    df_subscription["churn_score"] < 50,
    (df_subscription["churn_score"] >= 50) & (df_subscription["churn_score"] < 70),
    df_subscription["churn_score"] >= 70,
]
df_subscription["churn_risk"] = np.select(risk_conditions, ["low", "med", "high"], default="unknown")

# Customer age (completed the "homework" from the course template)
df_customer["age"] = ((today - df_customer["dob"]).dt.days // 365).astype(int)

# %% [markdown]
# ## 4. Merge into one analysis-ready table

# %%
df = (
    df_subscription.merge(df_customer, on="customerid", how="left")
    .merge(df_support, on="customerid", how="left")
)

df["complaint_count"] = df["complaint_count"].fillna(0).astype(int)
df["escalations"] = df["escalations"].fillna("N")

print("subscription rows:", df_subscription.shape[0])
print("merged rows:      ", df.shape[0])
df.head()

# %%
df.to_csv(OUT_DIR / "exported_churn_data.csv", index=False)
print("Saved merged dataset ->", OUT_DIR / "exported_churn_data.csv")

# %% [markdown]
# ## 5. KPIs
# Same KPI set as the project brief, including the three left as "homework":
# churn by state, churn by subscription type (with revenue & user count), and
# customer age.

# %%
kpis = {}

kpis["churn_rate_pct"] = round(df["churn_flag"].mean() * 100, 2)
kpis["retention_rate_pct"] = round(100 - kpis["churn_rate_pct"], 2)
kpis["arpu"] = round(df["monthly_charges"].mean(), 2)
kpis["avg_tenure_days"] = round(df["tenure_days"].mean(), 1)
kpis["revenue_at_risk"] = round(df.loc[df["churn_score"] > 70, "monthly_charges"].sum(), 2)
kpis["escalation_rate_pct"] = round((df["escalations"] == "Y").mean() * 100, 2)
kpis["avg_complaints_per_user"] = round(df["complaint_count"].sum() / df["customerid"].nunique(), 2)

df["escalation_flag"] = np.where(df["escalations"] == "Y", 1, 0)
kpis["corr_escalation_churn"] = round(df["escalation_flag"].corr(df["churn_flag"]), 2)

for k, v in kpis.items():
    print(f"{k:28s}: {v}")

# %%
churn_by_plan = (
    df.groupby("plan_type")["churn_flag"].mean().mul(100).round(2).reset_index(name="churn_rate_pct")
)
print("\nChurn rate by plan_type")
print(churn_by_plan)

# %%
# "Homework" #1: churn by state + revenue + user count
churn_by_state = df.groupby("state").agg(
    churn_rate_pct=("churn_flag", lambda x: round(x.mean() * 100, 2)),
    total_revenue=("monthly_charges", "sum"),
    customers=("customerid", "nunique"),
).sort_values("churn_rate_pct", ascending=False)
print("\nChurn rate by state")
print(churn_by_state)

# %%
# "Homework" #2: churn by contract_type (monthly vs annual) + revenue + user count
churn_by_contract = df.groupby("contract_type").agg(
    churn_rate_pct=("churn_flag", lambda x: round(x.mean() * 100, 2)),
    total_revenue=("monthly_charges", "sum"),
    customers=("customerid", "nunique"),
)
print("\nChurn rate by contract_type (monthly vs annual)")
print(churn_by_contract)

# %%
# CLTV lost to churned customers
cltv_lost = df.loc[df["churn_flag"] == 1, "cltv"].sum()
print(f"\nCLTV lost to churn: {cltv_lost}")

# %% [markdown]
# ## 6. Visualization (Matplotlib)

# %%
# 6.1 Monthly churn trend
df["cancellation_month"] = df["cancellation_date"].dt.to_period("M")
churn_trend = df[df["churn_flag"] == 1].groupby("cancellation_month").size()

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(churn_trend.index.astype(str), churn_trend.values, marker="o", color="crimson")
ax.set_title("Monthly Churn Trend")
ax.set_xlabel("Month")
ax.set_ylabel("Customers churned")
plt.xticks(rotation=45)
save_fig(fig, "01_monthly_churn_trend")

# %%
# 6.2 Churn rate by plan type
churn_plan = df.groupby("plan_type")["churn_flag"].mean()
colors = plt.cm.Set2(np.linspace(0, 1, len(churn_plan)))

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(churn_plan.index, churn_plan.values, color=colors)
ax.set_title("Churn Rate by Plan Type")
ax.set_ylabel("Churn rate")
save_fig(fig, "02_churn_by_plan_type")

# %%
# 6.3 Churn rate by state
churn_state = df.groupby("state")["churn_flag"].mean().sort_values(ascending=False)
colors = plt.cm.Set2(np.linspace(0, 1, len(churn_state)))

fig, ax = plt.subplots(figsize=(11, 4))
ax.bar(churn_state.index, churn_state.values, color=colors)
ax.set_title("Churn Rate by State")
ax.set_ylabel("Churn rate")
plt.xticks(rotation=45, ha="right")
save_fig(fig, "03_churn_by_state")

# %%
# 6.4 Churn rate: monthly vs annual contracts
churn_contract = df.groupby("contract_type")["churn_flag"].mean()

fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(churn_contract.index, churn_contract.values, color=["#e76f51", "#2a9d8f"])
ax.set_title("Churn Rate: Monthly vs Annual")
ax.set_ylabel("Churn rate")
save_fig(fig, "04_churn_by_contract_type")

# %% [markdown]
# ## 7. Visualization (Seaborn)

# %%
# Ordinal-encode categoricals so correlations reflect actual rank order
# (e.g. Basic < Standard < Premium), not arbitrary label order.
df_encoded = df[["plan_type", "contract_type", "churn_score", "churn_flag", "churn_risk", "escalation_flag"]].copy()

order_mappings = {
    "plan_type": ["Basic", "Standard", "Premium"],
    "contract_type": ["Monthly", "Annual"],
    "churn_risk": ["low", "med", "high"],
}
for col, order in order_mappings.items():
    df_encoded[col] = df_encoded[col].map({v: i for i, v in enumerate(order)})

fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(df_encoded.corr(), annot=True, cmap="coolwarm", ax=ax)
ax.set_title("Correlation Heatmap")
save_fig(fig, "05_correlation_heatmap")

# %%
g = sns.pairplot(df_encoded)
g.fig.suptitle("Pairwise Relationships", y=1.02)
g.savefig(CHART_DIR / "06_pairplot.png", dpi=150, bbox_inches="tight")
print(f"Saved chart -> {CHART_DIR / '06_pairplot.png'}")
plt.show()

# %%
g = sns.catplot(data=df, x="plan_type", y="monthly_charges", hue="gender", col="churn_risk", kind="strip")
g.fig.suptitle("Monthly Charges by Plan, Gender & Churn Risk", y=1.05)
g.savefig(CHART_DIR / "07_catplot_plan_gender_risk.png", dpi=150, bbox_inches="tight")
print(f"Saved chart -> {CHART_DIR / '07_catplot_plan_gender_risk.png'}")
plt.show()

# %% [markdown]
# ## 8. Pivot Tables

# %%
pivot_plan = pd.pivot_table(df, index="plan_type", values="churn_flag", aggfunc="mean")
print("Churn rate by plan_type (pivot)")
print(pivot_plan)

# %%
pivot_multi = pd.pivot_table(
    df,
    index="plan_type",
    values=["monthly_charges", "customerid", "churn_flag"],
    aggfunc={"monthly_charges": "sum", "customerid": "nunique", "churn_flag": "mean"},
)
print("\nRevenue, users & churn rate by plan_type (pivot)")
print(pivot_multi)

# %% [markdown]
# ## 9. Insights Summary
# Auto-generated from the KPIs above so the numbers can never drift out of
# sync with the code. Prints to console and saves to outputs/insights.md.

# %%
top_state = churn_by_state.index[0]
top_state_rate = churn_by_state.iloc[0]["churn_rate_pct"]
monthly_churn = churn_by_contract.loc["Monthly", "churn_rate_pct"]
annual_churn = churn_by_contract.loc["Annual", "churn_rate_pct"]

insights_md = f"""# Churn Analysis - Key Insights

- **Churn Rate:** {kpis['churn_rate_pct']}% | **Retention Rate:** {kpis['retention_rate_pct']}%
- **ARPU:** Rs {kpis['arpu']} | **Avg. tenure:** {kpis['avg_tenure_days']} days
- **Revenue at risk** (churn_score > 70): Rs {kpis['revenue_at_risk']}
- **CLTV lost to churned customers:** {cltv_lost}
- **Escalation rate:** {kpis['escalation_rate_pct']}% | **Avg complaints/user:** {kpis['avg_complaints_per_user']}
- **Correlation (escalation -> churn):** {kpis['corr_escalation_churn']}
- **Highest-churn state:** {top_state} ({top_state_rate}%)
- **Monthly vs Annual churn:** {monthly_churn}% vs {annual_churn}%
  (monthly-contract customers churn {round(monthly_churn / annual_churn, 1)}x more often)

## Action Items
- Investigate {top_state}: pricing changes, complaint volume, or service issues.
- Review recent Basic-plan pricing/policy changes around peak churn months.
- Prioritize outreach (email/SMS/call) to 'high' churn-risk customers, ranked by CLTV.
- Push monthly-contract subscribers toward annual plans to close the {round(monthly_churn - annual_churn, 1)}pt churn gap.
"""

(OUT_DIR / "insights.md").write_text(insights_md)
print(insights_md)
print(f"Saved -> {OUT_DIR / 'insights.md'}")

# %% [markdown]
# Project complete. Outputs:
# - `outputs/exported_churn_data.csv` - cleaned, merged, feature-engineered dataset
# - `outputs/insights.md` - auto-generated insights summary
# - `outputs/charts/*.png` - all charts
