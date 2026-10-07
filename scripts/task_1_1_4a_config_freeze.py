# %% [markdown]
# ## Phase 1 · Step 1.1 · Task 1.1.4a — Verify and freeze per-series configuration
# 1.1.4a-P1 events-file integrity guard.
# The working tree may carry CRLF. The integrity hash is SHA-256 after those
# CRLF pairs are replaced with LF, which is the hash stored in the events manifest
# and in `notebook/oneoff_checks_report.md`. The CSV is not rewritten.

# %%
# 1.1.4a-P1 events-file integrity guard
import hashlib
import json
from pathlib import Path

import pandas as pd

t114a_EVENT_COLUMNS = {
    "series",
    "period_start",
    "period_end",
    "known_at",
    "value",
    "version",
    "source",
    "units",
    "adjustment",
    "state",
}
EVENTS_RELATIVE = Path("data/derived-v5/master_events.csv")
REPORT_RELATIVE = Path("notebook/oneoff_checks_report.md")


def t114a_find_project_root(t114a_start: Path) -> Path:
    for candidate in (t114a_start.resolve(), *t114a_start.resolve().parents):
        if (candidate / EVENTS_RELATIVE).is_file() and (candidate / REPORT_RELATIVE).is_file():
            return candidate
    raise FileNotFoundError("master_events.csv or the one-off report was not found")


t114a_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
t114a_PROJECT_ROOT = t114a_find_project_root(t114a_start)
events_path = t114a_PROJECT_ROOT / EVENTS_RELATIVE
manifest = json.loads((t114a_PROJECT_ROOT / "data/derived-v5/master_events.manifest.json").read_text(encoding="utf-8"))
contract = json.loads((t114a_PROJECT_ROOT / "config/macro_data_contract.json").read_text(encoding="utf-8"))
recorded = None
for line in (t114a_PROJECT_ROOT / REPORT_RELATIVE).read_text(encoding="utf-8").splitlines():
    if line.startswith("events_sha256_lf: "):
        recorded = line.split(": ", 1)[1].strip()
        break

sha = hashlib.sha256(events_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
assert recorded is not None
assert sha == manifest["file_sha256"] == recorded

events = pd.read_csv(events_path, usecols=list(t114a_EVENT_COLUMNS), dtype={"series": "string"})
assert set(events.columns) == t114a_EVENT_COLUMNS
assert len(events) == manifest["row_count"]
assert len(events.columns) == manifest["column_count"] == 10
assert set(events["series"].unique()) == set(contract["selection"]["model_v1"])
assert len(contract["selection"]["model_v1"]) == 33
print(f"1.1.4a-P1 ok events_sha256_lf {sha} rows {len(events)}")

# %%
# 1.1.4a-A7 load the frozen core and assert the pinned hash.
# This cell does not write the core. FROZEN_CONFIG_SHA256 is the STOP-C2 pin.

FROZEN_CONFIG_SHA256 = "3bfeabbeb23d637527c2b30300892ad25a0426ada9382f93d64e2176097f76bf"
CORE_RELATIVE = Path("config/frozen_series_config_v1.json")


def canonical_config(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


core_path = t114a_find_project_root(t114a_start) / CORE_RELATIVE
core = json.loads(core_path.read_text(encoding="utf-8"))
core_sha = hashlib.sha256(canonical_config(core).encode("utf-8")).hexdigest()
assert core_sha == FROZEN_CONFIG_SHA256
assert core["schema"] == "abacus-frozen-series-config-v1"
_nodes = [core["node_set"]["target"], *core["node_set"]["predictors"]]
assert core["arm1_stationarity"] is not None
assert set(core["arm1_stationarity"]["series"]) == set(_nodes)
assert len(_nodes) == 30
assert all(row["decision"] in {"levels", "diff"} for row in core["arm1_stationarity"]["series"].values())
assert core["node_set"]["target"] == "CPIAUCNS"
assert len(core["node_set"]["predictors"]) == 29
assert len(core["invariant9"]["exceptions"]) == 106
print(f"1.1.4a-A7 ok FROZEN_CONFIG_SHA256 {core_sha}")

# %% [markdown]
# ## Phase 1 · Step 1.1 · Task 1.1.4a — Part B: frozen Arm 1 stationarity (A-6.2, PR-5.1, PR-5.2)
# 1.1.4a-B1 One stationarity determination per series, on the 1990–1999 sample as known at 1999-12-31, never on 2000 or later.
# The frozen JSON is the authority. This cell recomputes the flags and asserts they equal that JSON.
# It does not write the JSON.

# %% [defs]
# 1.1.4a-B1 arm1_determination
# Levels only when ADF rejects and KPSS does not. Every other combination is differenced.


def arm1_reason(adf_rej, kpss_rej):
    if adf_rej and not kpss_rej:
        return "levels", "adf_reject_kpss_accept"
    if adf_rej and kpss_rej:
        return "diff", "adf_kpss_disagree"
    if kpss_rej:
        return "diff", "both_nonstationary"
    return "diff", "adf_fail"


def arm1_determination(x: pd.Series) -> dict:
    series = pd.Series(x, dtype=float)
    label = series.name or "series"
    valid = series.notna()
    if valid.any():
        first = valid.idxmax()
        last = valid[::-1].idxmax()
        if bool(series.loc[first:last].isna().any()):
            raise RuntimeError(f"STOP-C1 {label}: interior gap")
    clean = series.dropna()
    n = int(len(clean))
    if n < 60:
        return {"n_obs": n, "decision": "diff", "reason": "short_history_default"}
    import warnings

    from statsmodels.tools.sm_exceptions import InterpolationWarning
    from statsmodels.tsa.stattools import adfuller, kpss

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        adf_stat, adf_p, adf_lag, _adf_nobs, *_ = adfuller(
            clean, regression="c", maxlag=12, autolag="AIC",
        )
        kpss_stat, kpss_p, kpss_lags, _ = kpss(clean, regression="c", nlags="auto")
    warnings_logged = []
    for item in caught:
        if issubclass(item.category, InterpolationWarning):
            warnings_logged.append(f"InterpolationWarning: {item.message}")
            continue
        raise RuntimeError(f"STOP-C1 {label}: {item.category.__name__}: {item.message}")
    if not np.isfinite(adf_p) or not np.isfinite(kpss_p):
        raise RuntimeError(f"STOP-C1 {label}: non-finite p-value")
    adf_rej = bool(adf_p < 0.05)
    kpss_rej = bool(kpss_p < 0.05)
    decision, reason = arm1_reason(adf_rej, kpss_rej)
    return {
        "n_obs": n,
        "adf_stat": float(adf_stat),
        "adf_p": float(adf_p),
        "adf_lag": int(adf_lag),
        "kpss_stat": float(kpss_stat),
        "kpss_p": float(kpss_p),
        "kpss_lags": int(kpss_lags),
        "adf_rej": adf_rej,
        "kpss_rej": kpss_rej,
        "decision": decision,
        "reason": reason,
        "warnings": warnings_logged,
    }

# %%
# 1.1.4a-B2 recompute Arm 1 flags and assert them against the hash-pinned JSON.
# This cell does not write the frozen file. The pin is FROZEN_CONFIG_SHA256.
import numpy as np
import statsmodels
from statsmodels.tsa.stattools import adfuller, kpss

_registry = json.loads((t114a_PROJECT_ROOT / "config/alfred_series.json").read_text(encoding="utf-8"))
_meta = json.loads((t114a_PROJECT_ROOT / "config/series_config_metadata_v1.json").read_text(encoding="utf-8"))
_by_id = {row["id"]: row for row in _registry["series"]}
_nodes = [core["node_set"]["target"], *core["node_set"]["predictors"]]
_policies = {}
for _series in _nodes:
    _row = _by_id[_series]
    _frozen = core["series"][_series]
    _policies[_series] = {
        "series": _series,
        "native_cadence": _row["native_cadence"],
        "mode": _row["aggregation"]["mode"],
        "period_policy": _row["period_policy"],
        "cross_month_week": _row["aggregation"]["cross_month_week"],
        "L_s": _frozen["publication_lag_months"],
        "arm1_class": _frozen["arm1_class"],
        "log_or_arcsinh": _frozen.get("log_or_arcsinh"),
        "vintage_class": _meta["series"][_series]["vintage_class"],
    }
_events = pd.read_csv(
    t114a_PROJECT_ROOT / "data/derived-v5/master_events.csv",
    usecols=["series", "period_start", "period_end", "known_at", "value", "version", "state"],
    dtype={"series": "string", "version": "string", "state": "string", "value": "float64"},
    parse_dates=["period_start", "period_end"],
)
_events = _events.loc[_events["series"].isin(_nodes) & (_events["state"] == "finite") & _events["value"].notna()]
_events["known_at"] = pd.to_datetime(_events["known_at"], utc=True).dt.tz_localize(None)
_events["version"] = _events["version"].astype(str)
_by_series = {
    _series: _frame.drop(columns=["state"]).reset_index(drop=True)
    for _series, _frame in _events.groupby("series", observed=True)
}
_asof = pd.Timestamp("1999-12-31")
_history, _flags = monthly_history_asof(
    _by_series, _asof,
    _policies,
    {series: _meta["series"][series]["first_vintage"] for series in _nodes},
    fallback=True,
)
_window_start = pd.Period("1990-01", freq="M")
_window_end = pd.Period("1999-12", freq="M")
_history = _history.loc[(_history.index >= _window_start) & (_history.index <= _window_end)]
_flags = _flags.loc[(_flags["ref_month"] >= _window_start) & (_flags["ref_month"] <= _window_end)]
assert _history.index.max() <= _window_end
_non_proxy = _flags.loc[~_flags["vintage_proxy"].astype(bool) & _flags["last_known_at"].notna()]
assert bool((_non_proxy["last_known_at"] <= _asof).all())
_levels = represent_levels(_history, _policies)
_recomputed = {}
for _series in _nodes:
    _column = _levels[_series].copy()
    _column.name = _series
    _result = arm1_determination(_column)
    _recomputed[_series] = {"decision": _result["decision"], "reason": _result["reason"]}
    print(f"{_series} {_result['decision']} {_result['reason']} n {_result['n_obs']}")
assert core["arm1_stationarity"]["series"] == _recomputed
assert core_sha == FROZEN_CONFIG_SHA256
_tampered = json.loads(canonical_config(core))
_flip = _tampered["arm1_stationarity"]["series"]["CPIAUCNS"]
_flip["decision"] = "diff" if _flip["decision"] == "levels" else "levels"
_tampered_sha = hashlib.sha256(canonical_config(_tampered).encode("utf-8")).hexdigest()
assert _tampered_sha != core_sha
print(f"statsmodels {statsmodels.__version__}")
print(f"1.1.4a-B2 ok recomputed flags match {core_sha}")
print(f"1.1.4a-B2 tamper hash {_tampered_sha}")
