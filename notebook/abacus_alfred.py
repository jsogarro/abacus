"""Compatibility forwards to the canonical typed ALFRED client.

The notebook convention loads Colab userdata first, then the environment, only
when acquisition asks for a key. Pure functions and temporal rules are aliases;
the canonical package must be installed or supplied by the notebook bundle.
"""
from __future__ import annotations

import importlib
import os
import re
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Unpack

import pandas as pd

from abacus_core import alfred as _core
from abacus_core.alfred import (
    AlfredClient as AlfredClient,
    AcquisitionResult as AcquisitionResult,
    ResponseReceipt as ResponseReceipt,
    LegacyFetchKwargs, LegacyTransport,
    alfred_interval as alfred_interval,
    normalize_alfred_observations as normalize_alfred_observations,
    fred_get_json as fred_get_json,
)
from abacus_core.temporal import (
    EVENT_COLUMNS as EVENT_COLUMNS, validate_events as validate_events,
    events_asof as events_asof, first_disclosed as first_disclosed,
)
from abacus_core.types import SelectionPurpose

if TYPE_CHECKING:
    from abacus_core.cache import Snapshot, SnapshotExpectations, SnapshotStore
    from abacus_core.series import ResourceRoot, SeriesContract, SeriesDeclaration, SeriesRegistry

FRED_BASE_URL = _core.FRED_BASE_URL
FRED_REALTIME_START = _core.FRED_REALTIME_START
FRED_REALTIME_END = _core.FRED_REALTIME_END
FRED_OUTPUT_TYPE_ALL_VINTAGES = _core.FRED_OUTPUT_TYPE_ALL_VINTAGES
FRED_PAGE_LIMIT = _core.FRED_PAGE_LIMIT
FRED_TIMEOUT_SECONDS = _core.FRED_TIMEOUT_SECONDS
FRED_MAX_TIMEOUT_SECONDS = _core.FRED_MAX_TIMEOUT_SECONDS
FRED_RETRIES = _core.FRED_RETRIES
FRED_MAX_RETRIES = _core.FRED_MAX_RETRIES
RETRYABLE_HTTP_STATUSES = _core.RETRYABLE_HTTP_STATUSES
SUPPORTED_CADENCES = _core.SUPPORTED_CADENCES
OPEN_REALTIME_END = _core.OPEN_REALTIME_END


def _read_fred_key() -> str:
    """Return FRED key from Colab userdata first, then os.environ."""
    try:
        userdata = importlib.import_module("google.colab.userdata")
        lookup: object = getattr(userdata, "get")
        if callable(lookup):
            key: object = lookup("FRED_API_KEY")
            if key:
                return str(key)
    except Exception:
        pass
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY not found (Colab Secrets or env var).")
    return str(key)


def acquire_csv_if_absent(
    store: SnapshotStore,
    expectations: SnapshotExpectations,
    *,
    client_factory: Callable[[], AlfredClient],
    source_code_sha256: str,
    snapshot_id: str | None = None,
) -> Snapshot:
    """Explicitly acquire only after verified absence under an exclusive lease.

    The factory must remain inert until called here. Hits retain their historical
    provenance and detached data; invalid or missing pinned sources propagate
    without acquisition. Failed acquisition/publication retains writer state.
    """
    from abacus_core.cache import Snapshot, SnapshotExpectations, SnapshotStore

    if not isinstance(store, SnapshotStore):
        raise TypeError("store must be a SnapshotStore")
    if not isinstance(expectations, SnapshotExpectations):
        raise TypeError("expectations must be SnapshotExpectations")
    if not callable(client_factory):
        raise TypeError("client_factory must be callable")
    if type(source_code_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", source_code_sha256) is None:
        raise ValueError("source_code_sha256 must be a full lowercase SHA256")

    purpose = expectations.request.purpose
    source = store.read(purpose, expectations=expectations, snapshot_id=snapshot_id)
    if isinstance(source, Snapshot):
        return source

    from abacus_core.cache_writer import SnapshotWriter

    with SnapshotWriter(store.root, limits=store.limits).lease(purpose) as lease:
        source = lease.prepare(expectations=expectations, snapshot_id=snapshot_id)
        if isinstance(source, Snapshot):
            return source
        client = client_factory()
        acquired = client.acquire_request(expectations.request, declarations=expectations.declarations)
        return lease.publish(acquired, expectations=expectations, source_code_sha256=source_code_sha256)


def build_macro_frame(series_ids: Iterable[str], start: str, end: str, as_of: object = None, *,
                      declarations: Iterable[Mapping[str, object]] | None = None,
                      transport: LegacyTransport | None = None,
                      timeout: float = FRED_TIMEOUT_SECONDS,
                      retries: int = FRED_RETRIES,
                      page_limit: int = FRED_PAGE_LIMIT) -> pd.DataFrame:
    """Preserve the legacy frame API and notebook key-provider binding."""
    return _core.build_macro_frame(
        series_ids, start, end, as_of, declarations=declarations, transport=transport,
        timeout=timeout, retries=retries, page_limit=page_limit, key_provider=_read_fred_key)


def load_series_config(project_root: ResourceRoot | None = None) -> tuple[SeriesRegistry, SeriesContract]:
    """Preserve the legacy optional local resource root."""
    from abacus_series import load_series_config as load
    return load(project_root)


def selected_series(registry: SeriesRegistry, contract: SeriesContract,
                    purpose: SelectionPurpose = "model_v1") -> list[SeriesDeclaration]:
    from abacus_series import selected_series as select
    return select(registry, contract, purpose)


def build_macro_frame_from_config(project_root: ResourceRoot, start: str, end: str,
                                  purpose: SelectionPurpose = "model_v1",
                                  **kwargs: Unpack[LegacyFetchKwargs]) -> pd.DataFrame:
    """Fetch the central authority's typed selected declarations."""
    registry, contract = _core._configuration_call(lambda: load_series_config(project_root))
    declarations = _core._configuration_call(lambda: selected_series(registry, contract, purpose))
    return build_macro_frame([row["id"] for row in declarations], start, end,
                             declarations=declarations, **kwargs)
