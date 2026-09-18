#!/usr/bin/env python
# coding: utf-8

# # Project Abacus — Unified macroeconomic and fiscal-revenue forecasting
# 
# Read the already-materialized feature CSV into `master_features_df` and preview its first and last rows. This notebook does not materialize or revalidate the pipeline. Run the materialization/verification commands in the README separately. Data is provisional; qualification is pending and training is not approved.

# In[ ]:


from pathlib import Path
import pandas as pd

FEATURES_CSV = Path('data/derived/master_features_model-v1-monthly-provisional-v1.csv')

def find_project_root(start):
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / FEATURES_CSV).is_file():
            return candidate
    raise FileNotFoundError('Feature CSV not found. Run the materialization command in the README, then open this notebook from that checkout.')


PROJECT_ROOT = find_project_root(Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd())


# In[ ]:


features_path = PROJECT_ROOT / FEATURES_CSV
master_features_df = pd.read_csv(features_path, float_precision='round_trip')


# In[ ]:


print(f'CSV: {features_path.name}')
print(f'Rows: {len(master_features_df):,}')
print(f'Columns: {len(master_features_df.columns):,}')


# In[ ]:


master_features_df.head()


# In[ ]:


master_features_df.tail()

