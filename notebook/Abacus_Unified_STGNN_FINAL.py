#!/usr/bin/env python
# coding: utf-8

# # Project Abacus — Unified macroeconomic and fiscal-revenue forecasting
# 
# Read the already-materialized feature CSV into `master_features_df` and preview its first and last rows. This notebook does not materialize or revalidate the pipeline. Run the materialization/verification commands in the README separately. Data is provisional; qualification is pending and training is not approved.

# In[9]:


from pathlib import Path
import pandas as pd

FEATURES_CSV = Path('data/derived/master_features_model-v1-monthly-provisional-v1.csv')

def find_project_root(start):
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / FEATURES_CSV).is_file():
            return candidate
    raise FileNotFoundError('Feature CSV not found. Run the materialization command in the README, then open this notebook from that checkout.')


PROJECT_ROOT = find_project_root(Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd())


# In[10]:


features_path = PROJECT_ROOT / FEATURES_CSV
master_features_df = pd.read_csv(features_path, float_precision='round_trip')


# In[11]:


print(f'CSV: {features_path.name}')
print(f'Rows: {len(master_features_df):,}')
print(f'Columns: {len(master_features_df.columns):,}')


# In[12]:


master_features_df.head()


# In[13]:


master_features_df.tail()


# In[14]:


from statsmodels.tsa.stattools import adfuller, kpss

# Inspect CPI-related columns first
[c for c in master_features_df.columns if "CPIAUCSL" in c]


# In[15]:


series = (
    master_features_df["CPIAUCSL__mom__value"]
    .dropna()
    .astype(float)
)

adf_stat, adf_pvalue, *_ = adfuller(series, autolag="AIC")
kpss_stat, kpss_pvalue, *_ = kpss(series, regression="c", nlags="auto")

results = pd.Series({
    "observations": len(series),
    "ADF p-value": adf_pvalue,
    "KPSS p-value": kpss_pvalue,
    "ADF stationary": adf_pvalue <= 0.05,
    "KPSS stationary": kpss_pvalue > 0.05,
})

results


# CPI monthly fractional change is stationary under both ADF and KPSS at the 5% significance level.

# In[17]:


import matplotlib.pyplot as plt

plot_df = master_features_df[["origin", "CPIAUCSL__mom__value"]].copy()
plot_df["origin"] = pd.to_datetime(plot_df["origin"])
plot_df = plot_df.dropna().sort_values("origin")

plt.figure(figsize=(14, 5))
plt.plot(
    plot_df["origin"],
    plot_df["CPIAUCSL__mom__value"] * 100,
    linewidth=1,
)

plt.axhline(0, color="black", linewidth=0.8)
plt.title("CPI Monthly Fractional Change")
plt.xlabel("Month")
plt.ylabel("MoM change (%)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# In[ ]:




