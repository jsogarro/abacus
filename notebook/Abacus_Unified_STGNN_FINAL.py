#!/usr/bin/env python
# coding: utf-8

# # Project Abacus — Unified macroeconomic and fiscal-revenue forecasting
# 
# Read the already-materialized source-preview feature CSV into `master_features_df` and preview its first and last rows. This notebook does not materialize or revalidate the pipeline. The preview has 33 source channels: 29 retained Part C channels, CPIAUCNS history, and three Route A inputs. Run the materialization/verification commands in the README separately. Data is provisional; source qualification is pending and training is not approved.

# In[ ]:


from pathlib import Path
import pandas as pd

FEATURES_CSV = Path('data/derived-v5/master_features_source-preview-v5-monthly-native-level-v1.csv')

def find_project_root(start):
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / FEATURES_CSV).is_file():
            return candidate
    raise FileNotFoundError('Feature CSV not found. Run the source-preview materialization command in the README, then open this notebook from that checkout.')


PROJECT_ROOT = find_project_root(Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd())


# In[ ]:


features_path = PROJECT_ROOT / FEATURES_CSV
master_features_df = pd.read_csv(features_path, float_precision='round_trip')


# In[ ]:


print(f'CSV: {features_path.name}')
print(f'Rows: {len(master_features_df):,}')
print(f'Columns: {len(master_features_df.columns):,}')
level_value_columns = [column for column in master_features_df.columns if column.endswith('__level__value')]
level_missing_columns = [column for column in master_features_df.columns if column.endswith('__level__missing')]
print(f'Source level channels: {len(level_value_columns):,}')
missing_rows_by_channel = (
    master_features_df[level_missing_columns]
    .sum()
    .astype(int)
    .rename(lambda column: column.removesuffix('__level__missing'))
)
print('Missing rows by level channel:')
print(missing_rows_by_channel.to_string())


# In[ ]:


master_features_df.head()


# In[ ]:


master_features_df.tail()


# In[ ]:


from statsmodels.tsa.stattools import adfuller, kpss

# Inspect CPI-related columns first
[c for c in master_features_df.columns if "CPIAUCNS" in c]


# In[ ]:


series = (
    master_features_df["CPIAUCNS__level__value"]
    .dropna()
    .astype(float)
)

adf_stat, adf_pvalue, *_ = adfuller(series, autolag="AIC")
kpss_stat, kpss_pvalue, *_ = kpss(series, regression="c", nlags="auto")

results = pd.Series({
    "observations": len(series),
    "ADF p-value": adf_pvalue,
    "KPSS p-value": kpss_pvalue,
    "ADF rejects unit-root null at 5%": adf_pvalue <= 0.05,
    "KPSS rejects level-stationarity null at 5%": kpss_pvalue <= 0.05,
})

results


# The displayed ADF and KPSS statistics are descriptive diagnostics for the NSA CPI index-level series. The p-values and test-decision fields above show each test's 5% comparison; they do not establish a stationarity conclusion or select a transformation.

# In[ ]:


import matplotlib.pyplot as plt

plot_df = master_features_df[["origin", "CPIAUCNS__level__value"]].copy()
plot_df["origin"] = pd.to_datetime(plot_df["origin"])
plot_df = plot_df.dropna().sort_values("origin")

plt.figure(figsize=(14, 5))
plt.plot(
    plot_df["origin"],
    plot_df["CPIAUCNS__level__value"],
    linewidth=1,
)

plt.axhline(0, color="black", linewidth=0.8)
plt.title("CPIAUCNS NSA Index Level")
plt.xlabel("Month")
plt.ylabel("Index (1982-1984=100)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# In[ ]:




