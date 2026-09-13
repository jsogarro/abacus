#!/usr/bin/env python
# coding: utf-8

# # Load the published ALFRED snapshot
# 
# This notebook is a small read-only consumer example for the published `model_v1` snapshot. It loads the data through the typed `SnapshotStore` reader and `SnapshotExpectations` contract, so the snapshot, configuration, resource identities, and observation history are verified at load time.
# 
# No transformation, alignment, fit, or inference occurs in this notebook. Scientific qualification remains pending.
# 

# In[ ]:


from pathlib import Path
import sys

from IPython.display import display


def find_project_root(start: Path | None = None) -> Path:
    """Find the checkout that contains the published snapshot and config."""
    origin = (start or Path.cwd()).resolve()
    for candidate in (origin, *origin.parents):
        if (
            (candidate / "config" / "alfred_series.json").is_file()
            and (candidate / "data" / "alfred" / "model_v1" / "selection.csv").is_file()
            and (candidate / "src" / "abacus_core").is_dir()
        ):
            return candidate
    raise RuntimeError("Could not find an Abacus project root with the published model_v1 snapshot.")


PROJECT_ROOT = find_project_root()
DATA_ROOT = PROJECT_ROOT / "data"
sys.path.insert(0, str(PROJECT_ROOT / "src"))


# In[ ]:


from abacus_core.cache import Snapshot, SnapshotAbsent, SnapshotExpectations, SnapshotStore
from abacus_core.contracts import AcquisitionRequestV1
from abacus_core.delivery import FilePayload
from abacus_core.series import load_series_config, selected_series
from abacus_core.source_resources import SOURCE_RESOURCE_PATHS, SourceResourceSet


def load_published_model_v1(project_root: Path, data_root: Path) -> Snapshot:
    """Load and verify the committed model_v1 snapshot through the shared reader."""
    registry, contract = load_series_config(project_root)
    evidence_documents = {
        name: (project_root / relative_path).read_text(encoding="utf-8")
        for name, relative_path in registry["evidence_documents"].items()
    }
    declarations = selected_series(registry, contract, "model_v1")
    request = AcquisitionRequestV1(
        {
            "provider": "ALFRED",
            "purpose": "model_v1",
            "series_ids": [declaration["id"] for declaration in declarations],
            "observation_start": "1990-01-01",
            "observation_end": "2024-12-31",
            "realtime_start": "1776-07-04",
            "realtime_end": "9999-12-31",
            "options": {"timeout": 30.0, "retries": 2, "page_limit": 100000},
        }
    )
    resources = SourceResourceSet.from_files(
        tuple(
            FilePayload(path=path, content=(project_root / path).read_bytes())
            for path in SOURCE_RESOURCE_PATHS
        )
    )
    expectations = SnapshotExpectations(
        request=request,
        registry=registry,
        contract=contract,
        evidence_documents=evidence_documents,
        resource_sha256=resources.resource_sha256,
    )
    snapshot = SnapshotStore(data_root).read("model_v1", expectations=expectations)
    if isinstance(snapshot, SnapshotAbsent):
        raise FileNotFoundError("The published model_v1 snapshot is absent.")
    if not isinstance(snapshot, Snapshot):
        raise TypeError("SnapshotStore returned an unexpected model_v1 result.")
    return snapshot


# In[ ]:


SNAPSHOT = load_published_model_v1(PROJECT_ROOT, DATA_ROOT)
EVENTS = SNAPSHOT.events
EVENTS_WITH_STATE = SNAPSHOT.events_with_state()

print(f"snapshot_id: {SNAPSHOT.snapshot_id}")
print(f"validated event rows: {len(EVENTS)}")
display(EVENTS.head())

state_counts = (
    EVENTS_WITH_STATE.groupby(["series", "state"], sort=True)
    .size()
    .unstack(fill_value=0)
    .reindex(columns=["finite", "missing", "withdrawn"], fill_value=0)
    .astype("int64")
)
state_counts.index.name = "series"
display(state_counts)

