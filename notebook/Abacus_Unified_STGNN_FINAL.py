#!/usr/bin/env python
# coding: utf-8

# # Abacus data-loading starter
# 
# Load the published `model_v1` ALFRED snapshot for Step 1.3 exploration. This notebook does not transform data, train models, or run forecasts.

# In[ ]:


from pathlib import Path
import re

import pandas as pd


def find_project_root(start):
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / 'data/alfred/model_v1/selection.csv').is_file():
            return candidate
    raise FileNotFoundError('Run this notebook from an Abacus checkout containing the published model_v1 snapshot')


PROJECT_ROOT = find_project_root(Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd())


# In[ ]:


selection = pd.read_csv(PROJECT_ROOT / 'data/alfred/model_v1/selection.csv')
if len(selection) != 1:
    raise ValueError('Expected exactly one selected model_v1 snapshot')

snapshot_id = str(selection.loc[0, 'snapshot_id'])
if re.fullmatch(r'[0-9a-f]{64}', snapshot_id) is None:
    raise ValueError('Invalid snapshot_id in selection.csv')

observations_path = PROJECT_ROOT / 'data/alfred/model_v1/snapshots' / snapshot_id / 'observations.csv'
observations = pd.read_csv(observations_path)


# In[ ]:


print(f'Snapshot: {snapshot_id}')
print(f'Rows: {len(observations):,}')
print(observations.head().to_string(index=False))

