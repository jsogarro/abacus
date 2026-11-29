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





# ## CPIAUCNS MoM stationarity check
# 
# This check derives the month-over-month fractional change from the monthly CPI level and applies ADF and KPSS diagnostics.

# In[ ]:


from statsmodels.tsa.stattools import adfuller, kpss

mom_series = (
    master_features_df["CPIAUCNS__level__value"]
    .astype(float)
    .pct_change(fill_method=None)
    .dropna()
)

adf_stat, adf_pvalue, *_ = adfuller(mom_series, autolag="AIC")
kpss_stat, kpss_pvalue, *_ = kpss(mom_series, regression="c", nlags="auto")

mom_stationarity_results = pd.Series({
    "transformation": "CPIAUCNS month-over-month fractional change",
    "observations": len(mom_series),
    "ADF statistic": adf_stat,
    "ADF p-value": adf_pvalue,
    "ADF rejects unit-root null at 5%": adf_pvalue <= 0.05,
    "KPSS statistic": kpss_stat,
    "KPSS p-value": kpss_pvalue,
    "KPSS rejects level-stationarity null at 5%": kpss_pvalue <= 0.05,
})

mom_stationarity_results


# In[ ]:


import matplotlib.pyplot as plt

mom_plot_df = master_features_df[["origin", "CPIAUCNS__level__value"]].copy()
mom_plot_df["origin"] = pd.to_datetime(mom_plot_df["origin"])
mom_plot_df["CPIAUCNS__mom"] = (
    mom_plot_df["CPIAUCNS__level__value"]
    .astype(float)
    .pct_change(fill_method=None)
)
mom_plot_df = mom_plot_df.dropna(subset=["CPIAUCNS__mom"]).sort_values("origin")

plt.figure(figsize=(14, 5))
plt.plot(
    mom_plot_df["origin"],
    mom_plot_df["CPIAUCNS__mom"] * 100,
    linewidth=1,
)

plt.axhline(0, color="black", linewidth=0.8)
plt.title("CPIAUCNS Month-over-Month Change")
plt.xlabel("Month")
plt.ylabel("MoM change (%)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ## Predictor, target, vintage, and missing-value analysis
# 
# This section summarizes the channels present in the loaded source-preview dataframe. Targets are reported only when target columns are actually included in the CSV.

# In[ ]:


target_series = {
    "Headline CPI (TARGET)": "CPIAUCNS",
    "Core CPI": "CPILFENS",
    "Food CPI": "CPIUFDNS",
    "Energy CPI": "CPIENGNS",
}
target_ids = list(target_series.values())

source_value_columns = [
    column for column in master_features_df.columns
    if column.endswith("__level__value")
]
source_ids = [column.removesuffix("__level__value") for column in source_value_columns]
present_target_ids = [series_id for series_id in target_ids if series_id in source_ids]
absent_target_ids = [series_id for series_id in target_ids if series_id not in source_ids]
predictor_ids = [series_id for series_id in source_ids if series_id not in target_ids]

origin_dates = pd.to_datetime(master_features_df["origin"], errors="coerce")
known_at_columns = [
    column for column in master_features_df.columns
    if column.endswith("__level__known_at")
]
known_at_dates = (
    master_features_df[known_at_columns]
    .apply(pd.to_datetime, errors="coerce")
    .stack()
    if known_at_columns
    else pd.Series(dtype="datetime64[ns]")
)

missing_by_series = pd.DataFrame({
    "series_id": source_ids,
    "role": ["target" if series_id in target_ids else "predictor" for series_id in source_ids],
    "missing_rows": [
        int(master_features_df[f"{series_id}__level__value"].isna().sum())
        for series_id in source_ids
    ],
})
missing_by_series["missing_fraction"] = (
    missing_by_series["missing_rows"] / len(master_features_df)
)

analysis_summary = pd.Series({
    "predictor_count": len(predictor_ids),
    "specified_target_count": len(target_ids),
    "materialized_target_count": len(present_target_ids),
    "absent_target_count": len(absent_target_ids),
    "row_count": len(master_features_df),
    "monthly_origin_start": origin_dates.min(),
    "monthly_origin_end": origin_dates.max(),
    "known_at_start": known_at_dates.min() if not known_at_dates.empty else pd.NaT,
    "known_at_end": known_at_dates.max() if not known_at_dates.empty else pd.NaT,
    "series_with_missing_values": int((missing_by_series["missing_rows"] > 0).sum()),
    "total_missing_values": int(missing_by_series["missing_rows"].sum()),
})

print("Summary:")
print(analysis_summary.to_string())
print("\nSpecified target series:")
print(pd.Series(target_series).to_string())
print("\nMaterialized target IDs:")
print(present_target_ids)
print("\nTarget IDs absent from this CSV:")
print(absent_target_ids if absent_target_ids else "None")
print("\nMissing values by series:")
print(
    missing_by_series.sort_values(
        ["role", "missing_rows", "series_id"], ascending=[True, False, True]
    ).to_string(index=False)
)


# ## Phase 1 · Step 1.1 · Task 1.1.4a — Verify and freeze per-series configuration
# 1.1.4a-P1 events-file integrity guard.
# The working tree may carry CRLF. The integrity hash is SHA-256 after those
# CRLF pairs are replaced with LF, which is the hash stored in the events manifest
# and in `notebook/oneoff_checks_report.md`. The CSV is not rewritten.
# 

# In[ ]:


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


# In[ ]:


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



# ## Phase 1 · Step 1.3 · Task 1.3.0 — Frequency alignment, as-of history, DU-001
# Notebook cells reimplement aggregation. They do not import `abacus_core.alignment`.
# Parity against `align_monthly` is checked outside the notebook.
# 

# In[ ]:


# 1.3.0-defs monthly aggregation
# 1.3.0-1 policy view is a plain dict:
# series, native_cadence, mode, period_policy, cross_month_week, L_s, arm1_class, log_or_arcsinh.
# Version ties follow the same order as events_asof: period_end, period_start, known_at, version.


def _as_timestamp(value):
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def load_events_by_series(path, series_ids):
    """master_events rows for `series_ids`, one frame per series.

    Missing and withdrawn versions are kept so that a later tombstone supersedes
    an earlier finite version in select_versions_asof, which drops them after
    selection.
    """
    events = pd.read_csv(
        path,
        usecols=["series", "period_start", "period_end", "known_at", "value", "version", "state"],
        dtype={"series": "string", "version": "string", "state": "string", "value": "float64"},
        parse_dates=["period_start", "period_end"],
    )
    events = events.loc[events["series"].isin(list(series_ids))].copy()
    events["known_at"] = pd.to_datetime(events["known_at"], utc=True).dt.tz_localize(None)
    events["version"] = events["version"].astype(str)
    return {series: frame.reset_index(drop=True) for series, frame in events.groupby("series", observed=True)}


def select_versions_asof(ev_s, asof, first_vintage, fallback=True):
    """One version per interval as known at `asof`.

    DU-001: if asof < first_vintage and fallback is on, keep only the oldest
    vintage (`known_at == min known_at`) and mark the series proxied.
    `proxy_vintage` is the operative first vintage FV_s.
    """
    asof = _as_timestamp(asof)
    first_vintage = _as_timestamp(first_vintage)
    frame = ev_s.sort_values(["period_end", "period_start", "known_at", "version"])
    proxied = bool(fallback) and asof < first_vintage
    if proxied:
        oldest = frame["known_at"].min()
        snap = frame.loc[frame["known_at"] == oldest].copy()
        snap["vintage_proxy"] = True
        snap["proxy_vintage"] = first_vintage
    else:
        snap = frame.loc[frame["known_at"] <= asof].copy()
        snap["vintage_proxy"] = False
        snap["proxy_vintage"] = pd.NaT
    snap = snap.drop_duplicates(["period_start", "period_end"], keep="last")
    if "state" in snap.columns:
        snap = snap.loc[snap["state"].eq("finite") & snap["value"].notna()]
    return snap


def _empty_months():
    return pd.DataFrame(
        columns=["ref_month", "value", "observed_count", "last_known_at", "vintage_proxy", "proxy_vintage"]
    )


def _reduce_months(block, mode):
    if block.empty:
        return _empty_months()
    if mode == "passthrough":
        sizes = block.groupby("ref", sort=False).size()
        if (sizes > 1).any():
            raise ValueError("Multiple monthly events match one reference month")
    if mode in {"passthrough", "last"}:
        chosen = block.sort_values(["period_end", "period_start", "known_at", "version"]).groupby("ref", sort=False).tail(1)
        return pd.DataFrame({
            "ref_month": pd.PeriodIndex(chosen["ref"]),
            "value": chosen["value"].to_numpy(dtype=float),
            "observed_count": np.ones(len(chosen), dtype=int),
            "last_known_at": pd.to_datetime(chosen["known_at"]),
            "vintage_proxy": chosen["vintage_proxy"].to_numpy(dtype=bool),
            "proxy_vintage": pd.to_datetime(chosen["proxy_vintage"]),
        })
    grouped = block.groupby("ref", sort=False)
    value = grouped["value"].mean() if mode == "mean" else grouped["value"].sum()
    return pd.DataFrame({
        "ref_month": pd.PeriodIndex(value.index),
        "value": value.to_numpy(dtype=float),
        "observed_count": grouped.size().to_numpy(dtype=int),
        "last_known_at": pd.to_datetime(grouped["known_at"].max().to_numpy()),
        "vintage_proxy": grouped["vintage_proxy"].any().to_numpy(dtype=bool),
        "proxy_vintage": pd.to_datetime(grouped["proxy_vintage"].first().to_numpy()),
    })


def monthly_aggregate(snap, policy):
    """Every completed reference month in `snap`. Does not fill gaps."""
    frame = snap
    if "vintage_proxy" not in frame.columns:
        frame = frame.copy()
        frame["vintage_proxy"] = False
        frame["proxy_vintage"] = pd.NaT
    if frame.empty:
        return _empty_months()
    cadence = policy["native_cadence"]
    mode = policy["mode"]
    cross = policy["cross_month_week"]
    if cadence == "M":
        start = frame["period_start"]
        end = frame["period_end"]
        same = start.dt.to_period("M") == end.dt.to_period("M")
        if policy["period_policy"] == "month_end_sample":
            mask = same & (start == end) & end.dt.is_month_end
        else:
            mask = same & start.dt.is_month_start & end.dt.is_month_end
        block = frame.loc[mask].copy()
        block["ref"] = end.loc[mask].dt.to_period("M")
        return _reduce_months(block, "passthrough")
    if cadence == "D":
        start_m = frame["period_start"].dt.to_period("M")
        end_m = frame["period_end"].dt.to_period("M")
        block = frame.loc[start_m == end_m].copy()
        block["ref"] = block["period_end"].dt.to_period("M")
        return _reduce_months(block, mode)
    if cadence == "W":
        if cross == "point_date":
            block = frame.loc[frame["period_start"] == frame["period_end"]].copy()
        elif cross == "end_date":
            block = frame.copy()
        elif cross == "exclude":
            start_m = frame["period_start"].dt.to_period("M")
            end_m = frame["period_end"].dt.to_period("M")
            block = frame.loc[start_m == end_m].copy()
        else:
            raise ValueError(f"unsupported cross_month_week {cross}")
        block["ref"] = block["period_end"].dt.to_period("M")
        return _reduce_months(block, mode)
    raise ValueError(f"unsupported cadence {cadence}")


def forward_fill_quarterly(snap, month_index):
    """1.3.0(a): a quarter enters at month(known_at), never backdated, then carries forward."""
    months = pd.PeriodIndex(month_index, freq="M")
    columns = ["ref_month", "value", "staleness_m", "new_info", "entry_month"]
    if snap.empty or len(months) == 0:
        return pd.DataFrame(columns=columns)
    work = snap.sort_values(["known_at", "period_end", "version"]).copy()
    work["entry"] = work["known_at"].dt.to_period("M")
    releases = list(work.itertuples(index=False))
    rows = []
    cursor = 0
    current = None
    for month in months:
        while cursor < len(releases) and releases[cursor].entry <= month:
            current = releases[cursor]
            cursor += 1
        if current is None:
            rows.append({"ref_month": month, "value": np.nan, "staleness_m": np.nan, "new_info": False, "entry_month": pd.NaT})
            continue
        staleness = int((month - current.entry).n)
        rows.append({
            "ref_month": month,
            "value": float(current.value),
            "staleness_m": staleness,
            "new_info": staleness == 0,
            "entry_month": current.entry,
        })
    return pd.DataFrame(rows, columns=columns)


def truncate_to_lag(monthly, asof, L_s):
    if monthly.empty:
        return monthly.copy()
    bound = _as_timestamp(asof).to_period("M") - int(L_s)
    return monthly.loc[monthly["ref_month"] <= bound].copy()


def positive_or_raise(values, series, mode):
    if mode == "log" and (pd.Series(values).dropna() <= 0).any():
        raise ValueError(f"{series}: non-positive monthly aggregate")


def level_representation(values, arm1_class, log_or_arcsinh):
    series = pd.Series(values, dtype=float)
    if arm1_class == "diff":
        return series
    if log_or_arcsinh == "log":
        return np.log(series)
    return np.arcsinh(series)


def represent_series(values, policy):
    """Level representation for one series. Log-class series are guarded first."""
    mode = policy.get("log_or_arcsinh")
    if policy["arm1_class"] != "diff" and mode == "log":
        positive_or_raise(values, policy["series"], "log")
    return level_representation(values, policy["arm1_class"], mode)


def represent_levels(history, policies):
    """Apply represent_series to every column. This is the call Section 10 and 3.1.1 use."""
    represented = {
        series: represent_series(history[series], policies[series])
        for series in history.columns
    }
    return pd.DataFrame(represented, index=history.index)


def _flags_for(series, monthly, policy, index):
    tag = "GREEN" if policy.get("vintage_class") == "GREEN" else ""
    if monthly.empty:
        return pd.DataFrame(columns=[
            "series", "ref_month", "vintage_proxy", "proxy_vintage", "observed_count", "last_known_at", "vintage_tag",
        ])
    start = monthly["ref_month"].min()
    end = monthly["ref_month"].max()
    span = pd.period_range(start, end, freq="M")
    known = monthly.drop_duplicates("ref_month").set_index("ref_month")
    known["vintage_proxy"] = known["vintage_proxy"].astype("boolean")
    known = known.reindex(span)
    proxied = bool(monthly["vintage_proxy"].any())
    proxy_vintage = monthly["proxy_vintage"].iloc[0]
    known["observed_count"] = known["observed_count"].fillna(0).astype(int)
    known["vintage_proxy"] = known["vintage_proxy"].fillna(proxied).astype(bool)
    known["proxy_vintage"] = known["proxy_vintage"].fillna(proxy_vintage)
    known["series"] = series
    known["ref_month"] = known.index
    known["vintage_tag"] = tag
    kept = known["ref_month"].isin(index) if len(index) else known["ref_month"].isin([])
    return known.loc[kept, [
        "series", "ref_month", "vintage_proxy", "proxy_vintage", "observed_count", "last_known_at", "vintage_tag",
    ]].reset_index(drop=True)


def monthly_history_asof(events_by_series, asof, policies, first_vintages, fallback=True):
    """Wide monthly history as known at one as-of date. Missing months stay NaN."""
    asof = _as_timestamp(asof)
    per_series = {}
    ends = []
    for series, events in events_by_series.items():
        policy = policies[series]
        snap = select_versions_asof(events, asof, first_vintages[series], fallback=fallback)
        snap = snap.loc[snap["period_end"] <= asof]
        monthly = truncate_to_lag(monthly_aggregate(snap, policy), asof, policy["L_s"])
        per_series[series] = monthly
        if not monthly.empty:
            ends.append(monthly["ref_month"].min())
            ends.append(monthly["ref_month"].max())
    index = pd.PeriodIndex([], freq="M") if not ends else pd.period_range(min(ends), max(ends), freq="M")
    wide = pd.DataFrame(index=index, columns=list(events_by_series), dtype=float)
    wide.index.name = "ref_month"
    flag_frames = []
    for series, monthly in per_series.items():
        if not monthly.empty:
            values = monthly.drop_duplicates("ref_month").set_index("ref_month")["value"]
            shared = values.index.intersection(index)
            wide.loc[shared, series] = values.reindex(shared).to_numpy()
        flag_frames.append(_flags_for(series, monthly, policies[series], index))
    flags = pd.concat(flag_frames, ignore_index=True) if flag_frames else pd.DataFrame(columns=[
        "series", "ref_month", "vintage_proxy", "proxy_vintage", "observed_count", "last_known_at", "vintage_tag",
    ])
    return wide, flags


# In[ ]:


# 1.3.0-2 DU-001 demos, frequency demos, positivity guard, quarterly synthetic
import json
from pathlib import Path

import numpy as np
import pandas as pd


def t130_find_project_root(t130_start):
    events_rel = Path("data/derived-v5/master_events.csv")
    for candidate in (t130_start.resolve(), *t130_start.resolve().parents):
        if (candidate / events_rel).is_file():
            return candidate
    raise FileNotFoundError("master_events.csv was not found")


t130_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
t130_PROJECT_ROOT = t130_find_project_root(t130_start)
registry = json.loads((t130_PROJECT_ROOT / "config/alfred_series.json").read_text(encoding="utf-8"))
core = json.loads((t130_PROJECT_ROOT / "config/frozen_series_config_v1.json").read_text(encoding="utf-8"))
meta = json.loads((t130_PROJECT_ROOT / "config/series_config_metadata_v1.json").read_text(encoding="utf-8"))
by_id = {row["id"]: row for row in registry["series"]}
DEMO_SERIES = ["IPB50001N", "CPIAUCNS", "DCOILWTICO", "GASREGW", "ICNSA", "NFCI"]
events_by_series = load_events_by_series(t130_PROJECT_ROOT / "data/derived-v5/master_events.csv", DEMO_SERIES)


def policy_for(series):
    row = by_id[series]
    frozen = core["series"][series]
    return {
        "series": series,
        "native_cadence": row["native_cadence"],
        "mode": row["aggregation"]["mode"],
        "period_policy": row["period_policy"],
        "cross_month_week": row["aggregation"]["cross_month_week"],
        "L_s": frozen["publication_lag_months"],
        "arm1_class": frozen["arm1_class"],
        "log_or_arcsinh": frozen.get("log_or_arcsinh"),
        "vintage_class": meta["series"][series]["vintage_class"],
    }


policies = {series: policy_for(series) for series in DEMO_SERIES}
first_vintages = {series: meta["series"][series]["first_vintage"] for series in DEMO_SERIES}
ASOF = pd.Timestamp("1999-12-31")

ipb_off, ipb_off_flags = monthly_history_asof(
    {"IPB50001N": events_by_series["IPB50001N"]}, ASOF, policies, first_vintages, fallback=False,
)
ipb_on, ipb_on_flags = monthly_history_asof(
    {"IPB50001N": events_by_series["IPB50001N"]}, ASOF, policies, first_vintages, fallback=True,
)
raw_ipb = monthly_aggregate(
    select_versions_asof(events_by_series["IPB50001N"], ASOF, first_vintages["IPB50001N"], fallback=True).loc[
        lambda frame: frame["period_end"] <= ASOF
    ],
    policies["IPB50001N"],
)
cpi, cpi_flags = monthly_history_asof(
    {"CPIAUCNS": events_by_series["CPIAUCNS"]}, ASOF, policies, first_vintages, fallback=True,
)

oil_asof = pd.Timestamp("2020-05-31")
oil_snap = select_versions_asof(
    events_by_series["DCOILWTICO"], oil_asof, first_vintages["DCOILWTICO"], fallback=False,
)
oil_snap = oil_snap.loc[oil_snap["period_end"] <= oil_asof]
april_days = oil_snap.loc[
    (oil_snap["period_start"] >= "2020-04-01") & (oil_snap["period_end"] <= "2020-04-30")
]
oil_hist, _oil_flags = monthly_history_asof(
    {"DCOILWTICO": events_by_series["DCOILWTICO"]}, oil_asof, policies, first_vintages, fallback=False,
)
april_mean = float(oil_hist.loc[pd.Period("2020-04", freq="M"), "DCOILWTICO"])
logged_month = represent_series(pd.Series([april_mean]), policies["DCOILWTICO"])

freq_asof = pd.Timestamp("2020-02-29")
freq_hist, freq_flags = monthly_history_asof(
    {series: events_by_series[series] for series in ("GASREGW", "ICNSA", "NFCI")},
    freq_asof, policies, first_vintages, fallback=False,
)
freq_month = pd.Period("2020-01", freq="M")

quarter = forward_fill_quarterly(pd.DataFrame({
    "period_start": [pd.Timestamp("2019-10-01"), pd.Timestamp("2020-01-01")],
    "period_end": [pd.Timestamp("2019-12-31"), pd.Timestamp("2020-03-31")],
    "known_at": [pd.Timestamp("2020-02-15"), pd.Timestamp("2020-05-10")],
    "value": [10.0, 20.0],
    "version": ["q1", "q2"],
}), pd.period_range("2019-12", "2020-06", freq="M"))

try:
    positive_or_raise(pd.Series([1.0, -0.1]), "SYNTH", "log")
    raised = False
except ValueError:
    raised = True
arcsinh_values = level_representation(pd.Series([1.0, -0.1, 0.0]), "dlog", "arcsinh")
chain_policy = {"SYNTH": {"series": "SYNTH", "arm1_class": "dlog", "log_or_arcsinh": "log"}}
try:
    represent_levels(pd.DataFrame({"SYNTH": [1.0, -0.1]}), chain_policy)
    chain_raised = False
    chain_message = ""
except ValueError as error:
    chain_raised = True
    chain_message = str(error)

admissible = int(ipb_on["IPB50001N"].notna().sum())
missing_ipb = [str(month) for month in ipb_on.index[ipb_on["IPB50001N"].isna()]]
print("ipb_fallback_false_rows", int(ipb_off["IPB50001N"].notna().sum()) if len(ipb_off.index) else 0)
print("ipb_missing_months", ",".join(missing_ipb) if missing_ipb else "none")
print("ipb_index_min", str(ipb_on.index.min()) if len(ipb_on.index) else "empty")
print("ipb_index_max", str(ipb_on.index.max()) if len(ipb_on.index) else "empty")
print("ipb_admissible_months", admissible)
print("ipb_proxy_rows", int(ipb_on_flags["vintage_proxy"].sum()) if len(ipb_on_flags) else 0)
print("ipb_proxy_all", bool(ipb_on_flags["vintage_proxy"].all()) if len(ipb_on_flags) else False)
print("ipb_untruncated_max", str(raw_ipb["ref_month"].max()) if len(raw_ipb) else "empty")
print("cpi_proxy_rows", int(cpi_flags["vintage_proxy"].sum()) if len(cpi_flags) else 0)
print("cpi_index_min", str(cpi.index.min()) if len(cpi.index) else "empty")
print("cpi_index_max", str(cpi.index.max()) if len(cpi.index) else "empty")
print("oil_april_daily_min", float(april_days["value"].min()))
print("oil_april_daily_n", int(len(april_days)))
print("oil_april_monthly_mean", april_mean)
print("oil_logged_monthly_finite", bool(np.isfinite(logged_month).all()))
for t130_series_id in ("GASREGW", "ICNSA", "NFCI"):
    count = freq_flags.loc[
        (freq_flags["series"] == t130_series_id) & (freq_flags["ref_month"] == freq_month), "observed_count",
    ]
    value = freq_hist.loc[freq_month, t130_series_id] if freq_month in freq_hist.index else np.nan
    print(f"{t130_series_id}_2020_01_value", float(value) if pd.notna(value) else "nan")
    print(f"{t130_series_id}_2020_01_observed_count", int(count.iloc[0]) if len(count) else 0)
print("quarter_dec2019_value", float(quarter.loc[quarter["ref_month"] == pd.Period("2019-12", freq="M"), "value"].iloc[0]))
print("quarter_feb_staleness", int(quarter.loc[quarter["ref_month"] == pd.Period("2020-02", freq="M"), "staleness_m"].iloc[0]))
print("quarter_mar_staleness", int(quarter.loc[quarter["ref_month"] == pd.Period("2020-03", freq="M"), "staleness_m"].iloc[0]))
print("quarter_apr_staleness", int(quarter.loc[quarter["ref_month"] == pd.Period("2020-04", freq="M"), "staleness_m"].iloc[0]))
print("quarter_may_new_info", bool(quarter.loc[quarter["ref_month"] == pd.Period("2020-05", freq="M"), "new_info"].iloc[0]))
print("log_guard_raised", raised)
print("chain_guard_raised", chain_raised)
print("chain_guard_message", chain_message)
print("arcsinh_finite", bool(np.isfinite(arcsinh_values).all()))
assert int(ipb_off["IPB50001N"].notna().sum()) == 0
assert ipb_on.index.min() == pd.Period("1990-01", freq="M")
assert ipb_on.index.max() == pd.Period("1999-10", freq="M")
assert bool(ipb_on_flags["vintage_proxy"].all())
assert raw_ipb["ref_month"].max() > pd.Period("1999-10", freq="M")
assert int((ipb_on_flags["ref_month"] > pd.Period("1999-10", freq="M")).sum()) == 0
assert int(cpi_flags["vintage_proxy"].sum()) == 0
assert april_mean > 0
assert float(april_days["value"].min()) < 0
assert len(logged_month) == 1
assert raised
assert chain_raised
assert chain_message == "SYNTH: non-positive monthly aggregate"
assert bool(np.isfinite(arcsinh_values).all())
assert int(quarter.loc[quarter["ref_month"] == pd.Period("2020-02", freq="M"), "staleness_m"].iloc[0]) == 0
assert int(quarter.loc[quarter["ref_month"] == pd.Period("2020-04", freq="M"), "staleness_m"].iloc[0]) == 2
assert pd.isna(quarter.loc[quarter["ref_month"] == pd.Period("2019-12", freq="M"), "value"].iloc[0])


# ## Phase 1 · Step 1.1 · Task 1.1.4a — Part B: frozen Arm 1 stationarity (A-6.2, PR-5.1, PR-5.2)
# 1.1.4a-B1 One stationarity determination per series, on the 1990–1999 sample as known at 1999-12-31, never on 2000 or later.
# The frozen JSON is the authority. This cell recomputes the flags and asserts they equal that JSON.
# It does not write the JSON.
# 

# In[ ]:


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


# In[ ]:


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
_by_series = load_events_by_series(t114a_PROJECT_ROOT / "data/derived-v5/master_events.csv", _nodes)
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


# In[ ]:


# 3.1.5-V7 recompute the Arm 2 d*/L_max determination and assert it against the hash-pinned JSON.
# Mirrors 1.1.4a-B2: it recomputes with the same module on the same pre-2000 history and does not write
# the frozen file. The pin covers the canonical JSON, exactly as FROZEN_CONFIG_SHA256 does for Arm 1.
import hashlib

from abacus_core.tuning.ffd import arm2_determination

ARM2_FFD_CONFIG_SHA256 = "beddfc9c1b3caef7939e1dac51297876abaa02c01a234c8ca27bc4e6d86a3fe4"

_arm2_text = (t114a_PROJECT_ROOT / "config/frozen_arm2_ffd_v1.json").read_text(encoding="utf-8")
ARM2_FFD_CONFIG = json.loads(_arm2_text)
_arm2_sha = hashlib.sha256(canonical_config(ARM2_FFD_CONFIG).encode("utf-8")).hexdigest()
assert _arm2_sha == ARM2_FFD_CONFIG_SHA256, f"Arm 2 FFD config hash {_arm2_sha} != {ARM2_FFD_CONFIG_SHA256}"
assert ARM2_FFD_CONFIG["statsmodels"] == "0.14.6"
assert ARM2_FFD_CONFIG["target"] == "CPIAUCNS"
assert ARM2_FFD_CONFIG["window"] == ["1990-01", "1999-12"]
_arm2_eligible = {_series: True for _series in _nodes}
assert sum(_arm2_eligible.values()) == 30
assert len(_nodes) == 30
_arm2_recomputed = arm2_determination(_levels, eligible=_arm2_eligible)
assert _arm2_recomputed["series"] == ARM2_FFD_CONFIG["series"]
assert _arm2_recomputed["l_max"] == ARM2_FFD_CONFIG["l_max"]
assert _arm2_recomputed["l_max"] == 92
assert _arm2_recomputed["tau"] == ARM2_FFD_CONFIG["tau"]
assert _arm2_recomputed["grid"] == ARM2_FFD_CONFIG["grid"]
_arm2_cpi_d = ARM2_FFD_CONFIG["series"][ARM2_FFD_CONFIG["target"]]["d"]
_arm2_tampered = json.loads(canonical_config(ARM2_FFD_CONFIG))
_arm2_tampered["series"]["PPIACO"]["d"] = 1.0 if _arm2_tampered["series"]["PPIACO"]["d"] < 1.0 else 0.8
assert hashlib.sha256(canonical_config(_arm2_tampered).encode("utf-8")).hexdigest() != ARM2_FFD_CONFIG_SHA256
print(f"3.1.5-V7 ok: {ARM2_FFD_CONFIG['headline_text']}")
print(f"3.1.5-V7 pin {ARM2_FFD_CONFIG_SHA256} l_max {ARM2_FFD_CONFIG['l_max']} CPI d*={_arm2_cpi_d}")


# ## Step 2.1 - Temporal slicing and leakage control

# In[ ]:


from abacus_core.timing import TimingPolicy, build_monthly_folds, RollingUnavailableError

month_ends = pd.DatetimeIndex(pd.to_datetime(master_features_df["origin"])).drop_duplicates()
month_ends = month_ends.sort_values()

CPI_HORIZONS = (1, 3, 6, 12)


def required_purge_and_embargo(horizon):
    """PR-3.4 purge = h months; PR-3.5 embargo = max(3, h-1) months."""
    return horizon, max(3, horizon - 1)


# PR-3.1 locks the blueprint's fold geometry to a single 120-month rolling
# window; the 5-year variant is kept for API coverage only, not blueprint
# conformance. rolling_status stays "pending" in both cases: the timing
# module docstring and RollingUnavailableError describe "verified" as the
# outcome of a fitted-consumer membership audit, and nothing in this repo
# performs or records one yet, so the notebook does not self-declare it.
rolling_window_years_options = (5, 10)

rolling_folds_by_horizon = {}
rolling_fold_rows = []
for horizon in CPI_HORIZONS:
    purge, embargo = required_purge_and_embargo(horizon)
    for window_years in rolling_window_years_options:
        label = f"{window_years}-year rolling"
        policy = TimingPolicy(
            mode="rolling",
            rolling_window_years=window_years,
            validation_months=0,
            test_months=12,
            embargo_months=embargo,
            purge_months=purge,
            stage_id="2.1.1",
            rolling_status="pending",
        )
        try:
            window_folds = build_monthly_folds(
                month_ends, policy, n_folds=None, min_train_months=1,
            )
        except RollingUnavailableError as error:
            rolling_fold_rows.append({
                "window": label,
                "horizon": horizon,
                "purge_months": purge,
                "embargo_months": embargo,
                "status": "pending",
                "folds": 0,
                "detail": str(error),
            })
            continue
        rolling_folds_by_horizon[(label, horizon)] = window_folds
        rolling_fold_rows.append({
            "window": label,
            "horizon": horizon,
            "purge_months": purge,
            "embargo_months": embargo,
            "status": "built",
            "folds": len(window_folds),
        })

rolling_summary = pd.DataFrame(rolling_fold_rows)
rolling_summary


# In[ ]:


expanding_folds_by_horizon = {}
expanding_fold_rows = []
for horizon in CPI_HORIZONS:
    purge, embargo = required_purge_and_embargo(horizon)
    expanding_policy = TimingPolicy(
        mode="expanding",
        validation_months=0,
        test_months=12,
        embargo_months=embargo,
        purge_months=purge,
        stage_id="2.1.3",
    )
    window_folds = build_monthly_folds(
        month_ends, expanding_policy, n_folds=4, min_train_months=60,
    )
    expanding_folds_by_horizon[horizon] = window_folds
    for fold in window_folds:
        boundary = fold.boundary_metadata
        expanding_fold_rows.append({
            "horizon": horizon,
            "fold": fold.fold_id,
            "train": f"{boundary['train_start']} to {boundary['train_end']}",
            "purge": f"{boundary['purge_start']} to {boundary['purge_end']}",
            "purge_rows": len(fold.purge_positions),
            "embargo": f"{boundary['embargo_start']} to {boundary['embargo_end']}",
            "test": f"{boundary['test_start']} to {boundary['test_end']}",
            "train_validation_overlap": bool(set(fold.train_positions) & set(fold.validation_positions)),
            "validation_test_overlap": bool(set(fold.validation_positions) & set(fold.test_positions)),
        })

fold_summary = pd.DataFrame(expanding_fold_rows)
fold_summary


# ## CPIAUCNS target structure
# 
# PR-2.1 defines the target as the annualized log-difference inflation rate over horizon `h`:
# 
# $$\pi^h_{t \to t+h} = \frac{1200}{h}\left[\ln P_{t+h} - \ln P_t\right], \quad P = \text{CPIAUCNS (NSA, per PR-2.2)}$$
# 
# `target_from_history` places a label by its interval and copies the supplied `value` unmodified; it does not log, difference, or annualize anything. So the h-month event history is pre-computed here from `first_disclosed` CPI levels, one row per label spanning reference months `t+1` through `t+h` (strictly after the origin), with `value = (1200/h)[ln P_{t+h} - ln P_t]`, then fed to the helper once per horizon. Per PR-2.3/2.5 this is a direct model per horizon, so horizons `{1, 3, 6, 12}` are each built separately; `monthly_targets` in `temporal.py` is the in-repo template this follows.

# In[ ]:


import numpy as np

from abacus_core.temporal import EVENT_COLUMNS, first_disclosed, target_from_history, validate_events

TARGET_EVENTS_CSV = PROJECT_ROOT / "data/derived-v5/master_events.csv"
target_events = pd.read_csv(TARGET_EVENTS_CSV)
target_event_columns = ["series", "period_start", "period_end", "known_at", "value", "version"]
for column in ("period_start", "period_end", "known_at"):
    target_events[column] = pd.to_datetime(target_events[column], utc=True).dt.tz_localize(None)

finite_target_events = target_events.loc[
    target_events["series"].eq("CPIAUCNS")
    & target_events["state"].eq("finite")
    & target_events["value"].notna(),
    target_event_columns,
].copy()
cpi_level_events = validate_events(finite_target_events)


def build_cpi_inflation_history(level_events, series, horizon):
    """pi^h event history: (1200/h)[ln P_(t+h) - ln P_t], spanning months t+1..t+h."""
    truth = first_disclosed(level_events)
    truth = truth.loc[truth["series"].eq(series)].set_index("period_end").sort_index()

    rows = []
    for period_end, row in truth.iterrows():
        prior_end = period_end - pd.offsets.MonthEnd(horizon)
        if prior_end not in truth.index:
            continue
        prior = truth.loc[prior_end]
        if row.value <= 0 or prior.value <= 0:
            continue
        rows.append({
            "series": series,
            "period_start": prior_end + pd.Timedelta(days=1),
            "period_end": period_end,
            "known_at": max(row.known_at, prior.known_at),
            "value": (1200.0 / horizon) * (np.log(row.value) - np.log(prior.value)),
            "version": f"{row.version}|{prior.version}",
        })
    return validate_events(pd.DataFrame(rows, columns=EVENT_COLUMNS))


cpi_pi_targets = {}
cpi_pi_target_frames = {}
for horizon in CPI_HORIZONS:
    history = build_cpi_inflation_history(cpi_level_events, "CPIAUCNS", horizon)
    # Sanity check: every label interval must span exactly `horizon` months.
    months_spanned = (
        (history["period_end"].dt.to_period("M") - history["period_start"].dt.to_period("M")).apply(lambda offset: offset.n) + 1
    )
    assert (months_spanned == horizon).all(), f"horizon {horizon}: interval width does not match lead"

    target_spec = target_from_history(
        history=history,
        origins=month_ends,
        series="CPIAUCNS",
        lead=horizon,
        frequency="monthly",
        units="annualized_log_percent",
    )
    frame = pd.DataFrame({
        "origin": month_ends,
        "target_value": target_spec["y"],
        "target_period_start": target_spec["period_start"],
        "target_period_end": target_spec["period_end"],
        "target_known_at": target_spec["known_at"],
        "target_version": target_spec["version"],
    })
    frame["target_available"] = frame["target_value"].notna()
    cpi_pi_targets[horizon] = target_spec
    cpi_pi_target_frames[horizon] = frame

# h=1 remains the primary target used by the earlier stationarity checks below.
cpi_target = cpi_pi_targets[1]
cpi_target_df = cpi_pi_target_frames[1]

pi_summary = pd.DataFrame([
    {
        "horizon_months": horizon,
        "target_lead": cpi_pi_targets[horizon]["lead"],
        "available_labels": int(cpi_pi_target_frames[horizon]["target_available"].sum()),
        "missing_labels": int((~cpi_pi_target_frames[horizon]["target_available"]).sum()),
    }
    for horizon in CPI_HORIZONS
])
print("pi^h = (1200/h)[ln P_(t+h) - ln P_t], P = CPIAUCNS (NSA)")
print(pi_summary.to_string(index=False))
cpi_target_df.head()


# ## Task 2.1.2 - CPIAUCNS purging audit
# 
# Purging removes training labels whose economic intervals overlap the validation or test target intervals. Target labels that were not yet released by the training cutoff are excluded separately as unavailable; they are not treated as purges. This label-interval check requires pairwise non-overlapping candidates (`eligible_label_positions` rejects overlap as a leakage guard), which only holds for the h=1 CPI target — the h=3/6/12 direct-horizon targets overlap by construction, so they are validated at the fold-position level in Task 2.1.3 instead.

# In[ ]:


from abacus_core.timing import eligible_label_positions


def audit_fold_purge(target_frame, fold):
    target = target_frame.reset_index(drop=True)
    evaluation_positions = list(fold.validation_positions) + list(fold.test_positions)
    evaluation = target.iloc[evaluation_positions].dropna(
        subset=["target_period_start", "target_period_end", "target_known_at"]
    )
    training = target.iloc[list(fold.train_positions)].copy()

    # Shared, tested eligibility semantics instead of a reimplemented boolean mask.
    available_training = training.loc[training["target_available"]]
    eligible_candidates = eligible_label_positions(
        candidate_positions=list(range(len(available_training))),
        label_period_starts=available_training["target_period_start"].tolist(),
        label_period_ends=available_training["target_period_end"].tolist(),
        known_at=available_training["target_known_at"].tolist(),
        origin=fold.train_start,
        release_cutoff=fold.training_cutoff,
    )
    eligible_index = available_training.index[list(eligible_candidates)]

    if evaluation.empty:
        purged_index = pd.Index([], dtype=training.index.dtype)
        evaluation_start = evaluation_end = pd.NaT
    else:
        evaluation_start = evaluation["target_period_start"].min()
        evaluation_end = evaluation["target_period_end"].max()
        overlaps = (
            (training["target_period_start"] <= evaluation_end)
            & (training["target_period_end"] >= evaluation_start)
        )
        purged_index = training.index[overlaps]

    retained_index = eligible_index.difference(purged_index)
    retained = training.loc[retained_index]

    retained_released = bool((
        (retained["target_period_end"] <= fold.training_cutoff)
        & (retained["target_known_at"] <= fold.training_cutoff)
    ).all())
    retained_no_overlap = evaluation.empty or not bool((
        (retained["target_period_start"] <= evaluation_end)
        & (retained["target_period_end"] >= evaluation_start)
    ).any())
    evaluation_not_leaked = evaluation.empty or bool(
        (evaluation["target_known_at"] > evaluation["origin"]).all()
    )
    passed = retained_released and retained_no_overlap and evaluation_not_leaked
    return {
        "training_rows": len(training),
        "unavailable_or_late_labels": len(available_training) - len(eligible_index),
        "purged_training_rows": len(purged_index),
        "purged_training_positions": purged_index.tolist(),
        "eligible_training_rows": len(retained_index),
        "retained_released": retained_released,
        "retained_no_overlap": retained_no_overlap,
        "evaluation_not_leaked": evaluation_not_leaked,
        "status": "passed" if passed else "failed",
    }


# Scoped to h=1: eligible_label_positions requires pairwise non-overlapping
# candidate intervals, which only the h=1 CPI target satisfies (h=3/6/12
# overlap by construction and are covered by the Task 2.1.3 contract check).
purge_rows = []
fold_sets_h1 = {"expanding": expanding_folds_by_horizon[1]}
fold_sets_h1.update({
    window_name: window_folds
    for (window_name, horizon), window_folds in rolling_folds_by_horizon.items()
    if horizon == 1
})
for window_name, window_folds in fold_sets_h1.items():
    for fold in window_folds:
        purge_rows.append({"window": window_name, "fold": fold.fold_id, **audit_fold_purge(cpi_target_df, fold)})

# Deliberate leak: back-date one evaluation label's known_at before its own origin.
# This must show "failed" to prove the verdict is falsifiable, not a constant.
leak_fold = expanding_folds_by_horizon[1][0]
leaked_target = cpi_target_df.copy()
leak_position = (list(leak_fold.validation_positions) + list(leak_fold.test_positions))[0]
leaked_target.loc[leak_position, "target_known_at"] = (
    leaked_target.loc[leak_position, "origin"] - pd.Timedelta(days=1)
)
purge_rows.append({
    "window": "deliberate_leak_demo",
    "fold": leak_fold.fold_id,
    **audit_fold_purge(leaked_target, leak_fold),
})

purge_audit = pd.DataFrame(purge_rows)
assert (purge_audit.loc[purge_audit["window"].eq("deliberate_leak_demo"), "status"] == "failed").all()
purge_audit


# ## Task 2.1.3 - Embargo and purge audit
# 
# `len(embargo_positions) == expanding_policy.embargo_months` only compared a fold to the policy that built it, so it passed by construction, and the fold geometry itself used a flat purge=0/embargo=5 regardless of horizon. Folds are now built per horizon in the two cells above with PR-3.4's purge = h and PR-3.5's embargo = max(3, h-1), so this cell instead calls `assert_embargo_sufficient` and `assert_purge_matches_horizon` from `abacus_core.experiment_contracts` across every horizon in `CPI_HORIZONS`, for every fold set that was actually built — expanding folds, plus any rolling window whose `rolling_status` has been verified (currently none: rolling stays `"pending"` until a real fitted-consumer audit exists, so `RollingUnavailableError` is raised and caught in the rolling-folds cell instead of being silently bypassed). A synthetic fold with a deliberately insufficient embargo is included to prove the check is falsifiable.

# In[ ]:


from abacus_core.experiment_contracts import (
    ContractViolation,
    assert_embargo_sufficient,
    assert_purge_matches_horizon,
    required_embargo_months,
)
from abacus_core.timing import FoldWindow

all_fold_sets = {
    ("expanding", horizon): window_folds
    for horizon, window_folds in expanding_folds_by_horizon.items()
}
all_fold_sets.update(rolling_folds_by_horizon)

embargo_rows = []
for (window_name, horizon), window_folds in all_fold_sets.items():
    for fold in window_folds:
        try:
            assert_embargo_sufficient(fold, horizon)
            embargo_status, embargo_failure = "passed", None
        except ContractViolation as error:
            embargo_status, embargo_failure = "failed", str(error)
        try:
            assert_purge_matches_horizon(fold, horizon)
            purge_status, purge_failure = "passed", None
        except ContractViolation as error:
            purge_status, purge_failure = "failed", str(error)
        embargo_rows.append({
            "window": window_name,
            "fold": fold.fold_id,
            "horizon": horizon,
            "embargo_months": len(fold.embargo_positions),
            "required_embargo_months": required_embargo_months(horizon),
            "embargo_status": embargo_status,
            "embargo_failure": embargo_failure,
            "purge_months": len(fold.purge_positions),
            "purge_status": purge_status,
            "purge_failure": purge_failure,
        })


def make_synthetic_fold(embargo_months, purge_months, fold_id=999):
    """A structurally valid FoldWindow with an explicitly sized embargo/purge, for a falsifiability check."""
    train_months, test_months = 36, 4
    gap = purge_months + embargo_months
    total = train_months + gap + test_months
    months = tuple(pd.date_range("2000-01-31", periods=total, freq="ME"))
    train = tuple(range(train_months))
    purge = tuple(range(train_months, train_months + purge_months))
    embargo = tuple(range(train_months + purge_months, train_months + gap))
    test = tuple(range(train_months + gap, total))
    dummy_policy = TimingPolicy(
        validation_months=0, test_months=test_months,
        embargo_months=embargo_months, purge_months=purge_months,
    )
    return FoldWindow(
        train_positions=train, validation_positions=(), test_positions=test,
        purge_positions=purge, embargo_positions=embargo,
        month_ends=months, policy_identity=dummy_policy.identity, fold_id=fold_id,
    )


# Deliberate violation: a flat 5-month embargo at h=12, where PR-3.5 requires
# 11. This must show "failed" to prove the check is falsifiable.
violation_fold = make_synthetic_fold(embargo_months=5, purge_months=12)
try:
    assert_embargo_sufficient(violation_fold, 12)
    violation_status = "passed"
except ContractViolation:
    violation_status = "failed"
embargo_rows.append({
    "window": "deliberate_violation_demo",
    "fold": violation_fold.fold_id,
    "horizon": 12,
    "embargo_months": len(violation_fold.embargo_positions),
    "required_embargo_months": required_embargo_months(12),
    "embargo_status": violation_status,
    "embargo_failure": None,
    "purge_months": len(violation_fold.purge_positions),
    "purge_status": None,
    "purge_failure": None,
})

embargo_audit = pd.DataFrame(embargo_rows)
assert (embargo_audit.loc[embargo_audit["window"].eq("deliberate_violation_demo"), "embargo_status"] == "failed").all()
print(embargo_audit["embargo_status"].value_counts().to_string())
print(embargo_audit["purge_status"].value_counts().to_string())
embargo_audit


# ## Step 2.1 outcomes
# 
# - **Rolling-origin generator:** both 5-year and 10-year policies now declare PR-3.4/PR-3.5's per-horizon purge (`h`) and embargo (`max(3, h-1)`) with no in-fold validation block (PR-3.8). `rolling_status` stays `"pending"` for both: no grantor in this repo has performed the fitted-consumer membership audit the `timing` module docstring requires, so `build_monthly_folds` raises `RollingUnavailableError` for every rolling policy above rather than the notebook self-declaring `"verified"`. `tests/shared/test_timing.py::test_rolling_folds_reproduce_blueprint_v5_label_counts` is the reference for what a verified 10-year policy produces (116/114/109/97 labels per fold at h=1/3/6/12, 104 folds, 40 validation and 64 test).
# - **Purging:** `CPIAUCNS` target intervals and release dates are constructed from `master_events.csv`. The label-interval purge audit (Task 2.1.2) is scoped to h=1, the one horizon whose targets don't overlap by construction; all 4 expanding folds pass with zero unavailable/late labels and zero overlapping training labels, and a deliberate leak is included to prove the verdict is falsifiable.
# - **Embargoing:** the fold-position contract audit (Task 2.1.3) now runs `assert_embargo_sufficient` and `assert_purge_matches_horizon` at every horizon in `CPI_HORIZONS`, against every fold set actually built (expanding folds here; rolling folds only once a policy is verified). A synthetic fold with a deliberately short embargo is included and correctly fails.
# 
# **Integration note:** the notebook computes `eligible_training_rows` and `purged_training_positions`. Model, scaler, graph, and diagnostic consumers must use those positions rather than the raw fold training positions.

# ## Phase 3 · Step 3.1 · Task 3.1.1 — Arm 1 conditional differencing
# 3.1.1-1 Apply the frozen Arm 1 flags. Flags are read, never estimated.
# The level panel is built with represent_levels. Differencing uses the continuous monthly index.
# 

# In[ ]:


# 3.1.1-1 frozen flags and the Arm 1 applicator

t311_FROZEN_CONFIG_SHA256 = "3bfeabbeb23d637527c2b30300892ad25a0426ada9382f93d64e2176097f76bf"


def t311_canonical_config(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def load_frozen_config(path, expected_sha256=t311_FROZEN_CONFIG_SHA256):
    t311_frozen = json.loads(Path(path).read_text(encoding="utf-8"))
    digest = hashlib.sha256(t311_canonical_config(t311_frozen).encode("utf-8")).hexdigest()
    if digest != expected_sha256:
        raise AssertionError(f"frozen config hash {digest} != {expected_sha256}")
    return t311_frozen


def arm1_flags(t311_frozen):
    return {t311_series: row["decision"] for t311_series, row in t311_frozen["arm1_stationarity"]["series"].items()}


def flags_digest(t311_flags):
    payload = t311_canonical_config(t311_flags)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def apply_arm1(levels_rep, t311_flags):
    """Difference on the continuous monthly index. Gaps stay NaN."""
    index = levels_rep.index
    if not isinstance(index, pd.PeriodIndex):
        raise AssertionError("index must be a monthly PeriodIndex")
    if index.freqstr not in {"M", "ME"}:
        raise AssertionError("index must be monthly")
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise AssertionError("index must be strictly increasing")
    if len(index):
        expected = pd.period_range(index[0], index[-1], freq=index.freq)
        if not index.equals(expected):
            raise AssertionError("index is not continuous")
    out = {}
    for t311_series, column in levels_rep.items():
        decision = t311_flags[t311_series]
        if decision == "levels":
            out[t311_series] = column
        elif decision == "diff":
            out[t311_series] = column.diff(1)
        else:
            raise AssertionError(f"{t311_series}: decision {decision}")
    return pd.DataFrame(out, index=index)


def assert_invariant_10(records):
    """The frozen transformation is identical across every fold and horizon."""
    digests = {
        (record["fold_id"], record["horizon"]): (record["frozen_config_sha256"], record["flags_digest"])
        for record in records
    }
    if len(set(digests.values())) != 1:
        raise AssertionError("Invariant 10 violated: " + str(sorted(set(digests.values()))))



# In[ ]:


# 3.1.1-2 demos, then the 104 as-of dates
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def t311_find_project_root(t311_start):
    events_rel = Path("data/derived-v5/master_events.csv")
    for candidate in (t311_start.resolve(), *t311_start.resolve().parents):
        if (candidate / events_rel).is_file():
            return candidate
    raise FileNotFoundError("master_events.csv was not found")


t311_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
t311_PROJECT_ROOT = t311_find_project_root(t311_start)

idx = pd.period_range("2000-01", periods=4, freq="M")
demo_levels = pd.DataFrame({"S": [1.0, 2.0, np.nan, 4.0]}, index=idx)
demo_flags = {"S": "diff"}
continuous = apply_arm1(demo_levels, demo_flags)
gappy_index = pd.PeriodIndex([idx[0], idx[1], idx[3]], freq="M")
wrong = demo_levels.loc[gappy_index, "S"].diff(1)
right = continuous.loc[gappy_index, "S"]
assert not wrong.equals(right)
assert continuous["S"].equals(demo_levels["S"].diff(1))

base_records = [
    {"fold_id": 1, "horizon": 1, "frozen_config_sha256": "abc", "flags_digest": "same"},
    {"fold_id": 1, "horizon": 3, "frozen_config_sha256": "abc", "flags_digest": "same"},
]
assert_invariant_10(base_records)
broken = list(base_records)
broken[1] = {"fold_id": 1, "horizon": 3, "frozen_config_sha256": "abc", "flags_digest": "other"}
try:
    assert_invariant_10(broken)
    invariant_raised = False
except AssertionError:
    invariant_raised = True
assert invariant_raised

t311_frozen = load_frozen_config(t311_PROJECT_ROOT / "config" / "frozen_series_config_v1.json")
t311_flags = arm1_flags(t311_frozen)
frozen_sha = hashlib.sha256(t311_canonical_config(t311_frozen).encode("utf-8")).hexdigest()
digest = flags_digest(t311_flags)
assert frozen_sha == t311_FROZEN_CONFIG_SHA256
nodes = [t311_frozen["node_set"]["target"], *t311_frozen["node_set"]["predictors"]]
assert set(t311_flags) == set(nodes)
assert len(nodes) == 30

t311_registry = json.loads((t311_PROJECT_ROOT / "config" / "alfred_series.json").read_text(encoding="utf-8"))
t311_meta = json.loads((t311_PROJECT_ROOT / "config" / "series_config_metadata_v1.json").read_text(encoding="utf-8"))
t311_by_id = {row["id"]: row for row in t311_registry["series"]}
t311_policies = {}
for t311_series in nodes:
    row = t311_by_id[t311_series]
    spec = t311_frozen["series"][t311_series]
    t311_policies[t311_series] = {
        "series": t311_series,
        "native_cadence": row["native_cadence"],
        "mode": row["aggregation"]["mode"],
        "period_policy": row["period_policy"],
        "cross_month_week": row["aggregation"]["cross_month_week"],
        "L_s": spec["publication_lag_months"],
        "arm1_class": spec["arm1_class"],
        "log_or_arcsinh": spec.get("log_or_arcsinh"),
        "vintage_class": t311_meta["series"][t311_series]["vintage_class"],
    }
t311_first_vintages = {t311_series: t311_meta["series"][t311_series]["first_vintage"] for t311_series in nodes}

t311_events_by_series = load_events_by_series(t311_PROJECT_ROOT / "data" / "derived-v5" / "master_events.csv", nodes)

t311_month_ends = set(pd.date_range("1990-01-31", "2025-12-31", freq="ME"))
assert len(t311_month_ends) == 432
FOLD_ASOF = [
    pd.Timestamp(f"{year}-{month:02d}-01") + pd.offsets.MonthEnd(0)
    for year in range(2000, 2026) for month in (1, 4, 7, 10)
]
assert len(FOLD_ASOF) == 104
assert all(day in t311_month_ends for day in FOLD_ASOF)

records = []
for t311_fold_id, t311_asof in enumerate(FOLD_ASOF, start=1):
    t311_history, fold_flags = monthly_history_asof(
        t311_events_by_series, t311_asof, t311_policies, t311_first_vintages, fallback=True,
    )
    t311_history = t311_history.loc[:t311_asof.to_period("M")]
    levels = represent_levels(t311_history, t311_policies)
    transformed = apply_arm1(levels, t311_flags)
    proxy_series = fold_flags.groupby("series")["vintage_proxy"].any()
    n_proxy = int(proxy_series.sum()) if len(proxy_series) else 0
    first_valid = {}
    for t311_series in nodes:
        first = transformed[t311_series].first_valid_index()
        first_valid[t311_series] = "" if first is None else str(first)
    for horizon in (1, 3, 6, 12):
        records.append({
            "fold_id": t311_fold_id,
            "horizon": horizon,
            "asof": t311_asof,
            "frozen_config_sha256": frozen_sha,
            "flags_digest": digest,
            "n_proxy_series": n_proxy,
            "first_valid_month_by_series": first_valid,
        })
    print(f"fold {t311_fold_id} {t311_asof.date()} n_proxy {n_proxy}")

assert_invariant_10(records)
assert len({record["flags_digest"] for record in records}) == 1
assert len(records) == len(FOLD_ASOF) * 4

first_fold = records[0]
leading = {}
panel = None
t311_history, _fold_flags = monthly_history_asof(
    t311_events_by_series, FOLD_ASOF[0], t311_policies, t311_first_vintages, fallback=True,
)
t311_history = t311_history.loc[:FOLD_ASOF[0].to_period("M")]
panel = apply_arm1(represent_levels(t311_history, t311_policies), t311_flags)
for t311_series in nodes:
    column = panel[t311_series]
    first = column.first_valid_index()
    if first is None:
        leading[t311_series] = int(len(column))
    else:
        leading[t311_series] = int(column.index.get_loc(first))
print("lookback_loss_fold1")
for t311_series in nodes:
    print(f"{t311_series} leading_nan {leading[t311_series]} decision {t311_flags[t311_series]}")
print("prewindow_lookback_months_unavailable 31")
print("invariant_10 pass")
print("folds", len(FOLD_ASOF), "records", len(records))


# ## Phase 3 · Step 3.1 · Task 3.1.2 — Pairwise Granger HAC-robust Wald tests (Arm 1)
# 
# Rolling folds and pairwise Granger tests for Arm 1. The primary p-value is a restricted wild bootstrap of the HC3 Wald statistic at h = 1 and fixed-b HAC at h = 3, 6 and 12 (N2).
# 

# In[ ]:


# 3.1.2-defs rolling folds and Granger HAC-Wald
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from abacus_core.model.graph_parallel import KeyRecorder, parallel_map
from abacus_core.model.wild_bootstrap import by_floor_limited, wild_hc3_pvalue
from abacus_core.timing import FoldWindow, TimingPolicy, scoreable_validation_origins
from abacus_core.experiment_contracts import (
    assert_embargo_sufficient,
    assert_purge_matches_horizon,
    last_label_eligible_origin,
)

GRANGER_P = 6
FOURIER_K = 2
BH_Q = 0.05
HORIZONS = (1, 3, 6, 12)
MIN_DF_RESID = 30
ROLLING_SPAN_MONTHS = 120
TEST_MONTHS = 3
ORIGIN_STEP_MONTHS = 1
FIXEDB_DRAWS = 200_000
FIXEDB_CHUNK = 10_000
FIXEDB_SEED_BASE = 2026
FIXEDB_PINNED_QUANTILES = {
    (114, 4): (17.592515749366, 25.166326929897, 36.588476576280),
    (109, 5): (19.105011249876, 27.733580507255, 40.625601271717),
    (97, 11): (31.851306166507, 48.862231599097, 76.320121390254),
}
_CAUSE_COLS = (7, 8, 9, 10, 11, 12)


def nw_bandwidth(h):
    return max(h - 1, 4)


def primary_reference(h):
    if h <= ORIGIN_STEP_MONTHS:
        return "wild_hc3"
    return "fixedb"


def fixedb_reference(n, L):
    rng = np.random.default_rng(FIXEDB_SEED_BASE + 1000 * L + n)
    chunks = []
    for _ in range(FIXEDB_DRAWS // FIXEDB_CHUNK):
        draws = rng.standard_normal((FIXEDB_CHUNK, n, GRANGER_P))
        centered = draws - draws.mean(axis=1, keepdims=True)
        meat = np.einsum("rti,rtj->rij", centered, centered)
        for lag in range(1, L + 1):
            gamma = np.einsum("rti,rtj->rij", centered[:, lag:], centered[:, :-lag])
            weight = 1.0 - lag / (L + 1.0)
            meat = meat + weight * (gamma + np.transpose(gamma, (0, 2, 1)))
        omega = meat / n
        z = np.sqrt(n) * draws.mean(axis=1)
        solved = np.linalg.solve(omega, z[..., None])[..., 0]
        chunks.append(np.einsum("ri,ri->r", z, solved))
    return np.sort(np.concatenate(chunks))


def fixedb_pvalue(W, n, L, ref_cache):
    key = (n, L)
    if key not in ref_cache:
        ref_cache[key] = fixedb_reference(n, L)
    ref = ref_cache[key]
    return (len(ref) - np.searchsorted(ref, W, side="left") + 1) / (len(ref) + 1)


def phase3_policy(h):
    return TimingPolicy(
        mode="rolling",
        rolling_window_years=10,
        validation_months=0,
        test_months=TEST_MONTHS,
        embargo_months=max(3, h - 1),
        purge_months=h,
        stage_id="3.1.2",
        rolling_status="pending",
    )


def rolling_folds_for_horizon(month_ends, h):
    embargo_months = max(3, h - 1)
    gap = h + embargo_months
    window = ROLLING_SPAN_MONTHS - gap
    identity = phase3_policy(h).identity
    stamps = tuple(pd.Timestamp(value) for value in month_ends)
    folds = []
    fold_id = 0
    while True:
        train_end = window + TEST_MONTHS * fold_id
        purge_end = train_end + h
        embargo_end = train_end + gap
        test_end = embargo_end + TEST_MONTHS
        if test_end > len(stamps):
            break
        folds.append(
            FoldWindow(
                train_positions=tuple(range(train_end - window, train_end)),
                validation_positions=(),
                test_positions=tuple(range(embargo_end, test_end)),
                purge_positions=tuple(range(train_end, purge_end)),
                embargo_positions=tuple(range(purge_end, embargo_end)),
                month_ends=stamps,
                policy_identity=identity,
                fold_id=fold_id,
            )
        )
        fold_id += 1
    return tuple(folds)


def fourier2(periods):
    index = pd.PeriodIndex(periods, freq="M")
    month = np.asarray(index.month, dtype=float)
    columns = []
    for harmonic in range(1, FOURIER_K + 1):
        angle = 2.0 * np.pi * harmonic * month / 12.0
        columns.append(np.sin(angle))
        columns.append(np.cos(angle))
    return np.column_stack(columns)


def one_month_change(rep):
    return rep.diff(1)


def horizon_dependent(d_y, h, scale=1.0):
    leads = [d_y.shift(-step) for step in range(1, h + 1)]
    return pd.concat(leads, axis=1).mean(axis=1, skipna=False) * scale


def candidate_pairs(nodes, overlap_pairs):
    blocked = {frozenset(pair) for pair in overlap_pairs}
    admissible = []
    excluded = []
    for cause in sorted(nodes):
        for effect in sorted(nodes):
            if cause == effect:
                continue
            pair = (cause, effect)
            if frozenset(pair) in blocked:
                excluded.append(pair)
            else:
                admissible.append(pair)
    return admissible, excluded


def pair_design(d_y, z_x, h, rows, scale):
    index = pd.PeriodIndex(rows, freq="M")
    y = horizon_dependent(d_y, h, scale).reindex(index).to_numpy(dtype=float)
    own = [d_y.shift(lag).reindex(index).to_numpy(dtype=float) for lag in range(GRANGER_P)]
    cause = [z_x.shift(lag).reindex(index).to_numpy(dtype=float) for lag in range(GRANGER_P)]
    design = np.column_stack([np.ones(len(index)), *own, *cause, fourier2(index)])
    if design.shape[1] != 1 + 2 * GRANGER_P + 2 * FOURIER_K:
        raise AssertionError("design width is not 17")
    if tuple(range(7, 13)) != _CAUSE_COLS:
        raise AssertionError("cause columns are not 7..12")
    finite = np.isfinite(y) & np.isfinite(design).all(axis=1)
    return y[finite], design[finite], index[finite]


def _restriction(n_cols, cause_cols):
    restriction = np.zeros((len(cause_cols), n_cols))
    for row, col in enumerate(cause_cols):
        restriction[row, col] = 1.0
    return restriction


def hac_wald_statsmodels(y, X, cause_cols, L):
    if len(cause_cols) != GRANGER_P:
        raise AssertionError("cause restriction is not length 6")
    fitted = sm.OLS(y, X).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": L, "kernel": "bartlett", "use_correction": True},
    )
    contrast = fitted.wald_test(_restriction(X.shape[1], cause_cols), use_f=True, scalar=True)
    stat = float(np.asarray(contrast.statistic).reshape(-1)[0])
    return {
        "stat": stat,
        "wald": GRANGER_P * stat,
        "p_F": float(np.asarray(contrast.pvalue).reshape(-1)[0]),
        "df_resid": int(fitted.df_resid),
        "n_obs": int(fitted.nobs),
    }


def hac_wald_numpy(y, X, cause_cols, L):
    if len(cause_cols) != GRANGER_P:
        raise AssertionError("cause restriction is not length 6")
    n_obs, n_cols = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    residual = y - X @ beta
    scores = X * residual[:, None]
    meat = scores.T @ scores
    for lag in range(1, L + 1):
        gamma = scores[lag:].T @ scores[:-lag]
        weight = 1.0 - lag / (L + 1.0)
        meat = meat + weight * (gamma + gamma.T)
    meat = meat * (n_obs / (n_obs - n_cols))
    inverse = np.linalg.inv(X.T @ X)
    covariance = inverse @ meat @ inverse
    cause = np.asarray(cause_cols)
    middle = covariance[np.ix_(cause, cause)]
    wald = float(beta[cause] @ np.linalg.solve(middle, beta[cause]))
    df_resid = n_obs - n_cols
    stat = wald / GRANGER_P
    return {
        "stat": stat,
        "wald": wald,
        "p_F": float(stats.f.sf(stat, GRANGER_P, df_resid)),
        "df_resid": int(df_resid),
        "n_obs": int(n_obs),
    }


def ols_f_test(y, X, cause_cols):
    if len(cause_cols) != GRANGER_P:
        raise AssertionError("cause restriction is not length 6")
    fitted = sm.OLS(y, X).fit()
    contrast = fitted.f_test(_restriction(X.shape[1], cause_cols))
    return {
        "stat_ols": float(np.asarray(contrast.fvalue).reshape(-1)[0]),
        "p_ols": float(np.asarray(contrast.pvalue).reshape(-1)[0]),
        "df_resid": int(fitted.df_resid),
        "n_obs": int(fitted.nobs),
    }


def granger_rows(fold, h):
    bound = last_label_eligible_origin(fold, h)
    kept = []
    for position in fold.train_positions:
        stamp = pd.Timestamp(fold.month_ends[position])
        if stamp <= bound:
            kept.append(stamp.to_period("M"))
    return pd.PeriodIndex(kept, freq="M")


def _blank_row(fold_id, h, cause, effect, status):
    return {
        "fold_id": fold_id,
        "h": h,
        "cause": cause,
        "effect": effect,
        "status": status,
        "n_obs": np.nan,
        "df_resid": np.nan,
        "reference": primary_reference(h),
        "stat_primary": np.nan,
        "p_raw": np.nan,
        "stat": np.nan,
        "wald": np.nan,
        "p_F": np.nan,
        "stat_ols": np.nan,
        "p_ols": np.nan,
    }


def run_granger_family(d, z, fold, h, nodes, overlap_pairs, ref_cache, cpi_id="CPIAUCNS"):
    rows = granger_rows(fold, h)
    bound = last_label_eligible_origin(fold, h).to_period("M")
    assert rows[-1] <= bound
    admissible, excluded = candidate_pairs(nodes, overlap_pairs)
    records = []
    for cause, effect in excluded:
        records.append(_blank_row(fold.fold_id, h, cause, effect, "overlap"))
    bandwidth = nw_bandwidth(h)
    reference = primary_reference(h)
    for cause, effect in admissible:
        scale = 1200.0 if cpi_id is not None and effect == cpi_id else 1.0
        y, design, _kept = pair_design(d[effect], z[cause], h, rows, scale)
        n_obs, n_cols = design.shape
        df_resid = n_obs - n_cols
        if df_resid < MIN_DF_RESID:
            row = _blank_row(fold.fold_id, h, cause, effect, "insufficient_df")
            row["n_obs"] = n_obs
            row["df_resid"] = df_resid
            records.append(row)
            continue
        if np.linalg.matrix_rank(design) < n_cols:
            row = _blank_row(fold.fold_id, h, cause, effect, "rank_deficient")
            row["n_obs"] = n_obs
            row["df_resid"] = df_resid
            records.append(row)
            continue
        hac = hac_wald_statsmodels(y, design, _CAUSE_COLS, bandwidth)
        ols = ols_f_test(y, design, _CAUSE_COLS)
        if reference == "wild_hc3":
            stat_primary, p_raw = wild_hc3_pvalue(y, design, _CAUSE_COLS, f"{fold.fold_id}|{h}|{cause}|{effect}")
        else:
            stat_primary = hac["stat"]
            p_raw = fixedb_pvalue(hac["wald"], hac["n_obs"], bandwidth, ref_cache)
        records.append({
            "fold_id": fold.fold_id,
            "h": h,
            "cause": cause,
            "effect": effect,
            "status": "tested",
            "n_obs": hac["n_obs"],
            "df_resid": hac["df_resid"],
            "reference": reference,
            "stat_primary": stat_primary,
            "p_raw": p_raw,
            "stat": hac["stat"],
            "wald": hac["wald"],
            "p_F": hac["p_F"],
            "stat_ols": ols["stat_ols"],
            "p_ols": ols["p_ols"],
        })
    table = pd.DataFrame.from_records(records)
    return table.sort_values(["cause", "effect"], kind="mergesort").reset_index(drop=True)


def assert_fixedb_pins(refs):
    for (n, L), pins in FIXEDB_PINNED_QUANTILES.items():
        ref = refs[(n, L)]
        for q, pinned in zip((0.95, 0.99, 0.999), pins):
            got = float(ref[int(np.ceil(q * FIXEDB_DRAWS)) - 1])
            if abs(got - pinned) > 1e-9:
                raise AssertionError(f"STOP-312-FIXEDB {(n, L)} q {q}: {got} != {pinned}")


def t312_cpi_point(levels, period):
    if period not in levels.index:
        return np.nan
    value = levels.loc[period]
    if isinstance(value, pd.Series):
        value = value.iloc[0]
    return float(value)


def t312_cpi_formula(levels, origin, h):
    start = t312_cpi_point(levels, origin)
    end = t312_cpi_point(levels, origin + h)
    if not (np.isfinite(start) and np.isfinite(end) and start > 0.0 and end > 0.0):
        return np.nan
    return (1200.0 / h) * (np.log(end) - np.log(start))


def t312_fold_inputs(fold_id):
    asof = t312_folds[1][fold_id].test_start
    assert all(t312_folds[h][fold_id].test_start == asof for h in HORIZONS)
    hist, flags = monthly_history_asof(
        t311_events_by_series, asof, t311_policies, t311_first_vintages, fallback=True,
    )
    hist = hist.loc[:asof.to_period("M")]
    rep = represent_levels(hist, t311_policies)
    z = apply_arm1(rep, t311_flags)
    d = one_month_change(rep)
    asof_level = hist["CPIAUCNS"].astype(float)
    proxy_flag = flags.groupby("series")["vintage_proxy"].any()
    proxy = set(proxy_flag.index[proxy_flag.astype(bool)])
    lines = []
    compared_by_h = {}
    for h in HORIZONS:
        cpi = horizon_dependent(d["CPIAUCNS"], h, 1200.0)
        for origin, dep in cpi.dropna().items():
            formula = t312_cpi_formula(asof_level, origin, h)
            if not np.isfinite(formula) or abs(formula - float(dep)) > 1e-9:
                raise AssertionError(
                    f"STOP-312-CPI as-of formula fold {fold_id} h {h} origin {origin} "
                    f"dependent {float(dep)} formula {formula}"
                )
        frame = cpi_pi_target_frames[h]
        target = pd.Series(
            frame["target_value"].to_numpy(dtype=float),
            index=pd.PeriodIndex(pd.to_datetime(frame["origin"]), freq="M"),
        )
        both = pd.concat([cpi.rename("dep"), target.rename("target")], axis=1).dropna()
        compared = exact = explained = unexplained = 0
        for origin, pair in both.iterrows():
            compared += 1
            observed = float(pair["dep"]) - float(pair["target"])
            window = pd.period_range(origin, origin + h, freq="M")
            identical = True
            for month in window:
                a = t312_cpi_point(asof_level, month)
                b = t312_cpi_point(t312_fd_level, month)
                if not (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= 1e-9):
                    identical = False
                    break
            if abs(observed) <= 1e-9:
                exact += 1
            elif identical:
                unexplained += 1
            else:
                gap = t312_cpi_formula(asof_level, origin, h) - t312_cpi_formula(t312_fd_level, origin, h)
                if np.isfinite(gap) and abs(gap - observed) <= 1e-9:
                    explained += 1
                else:
                    unexplained += 1
            if unexplained:
                raise AssertionError(
                    f"STOP-312-CPI unexplained fold {fold_id} h {h} origin {origin} diff {observed}"
                )
        compared_by_h[h] = compared
        lines.append(
            f"t312_cpi fold {fold_id} h {h} compared {compared} "
            f"exact_match {exact} explained_revision {explained} unexplained {unexplained}"
        )
    return z, d, proxy, lines, compared_by_h, rep


def t312_family(key, ref_cache=None):
    fold_id, h = key
    return run_granger_family(
        t312_d_by_fold[fold_id], t312_z_by_fold[fold_id], t312_folds[h][fold_id], h,
        t312_nodes, t312_overlap, FIXEDB_REF if ref_cache is None else ref_cache,
    )


def t312_family_keys(key):
    recorder = KeyRecorder()
    if primary_reference(key[1]) == "fixedb":   # the h = 1 wild bootstrap reads no fixed-b key
        t312_family(key, recorder)
    return recorder.keys


# In[ ]:


# 3.1.2-exec fold checks, demos, then the real Granger families
import types

from abacus_core.experiment_contracts import ContractViolation
from abacus_core.model.invariants import CONSTRUCTION_OVERLAP_PAIRS
import time

from threadpoolctl import threadpool_limits

from abacus_core.model.graph_parallel import (
    assert_single_thread, build_fixedb_refs, graph_wall, graph_workers, parallel_map,
)

# D-082: the graph build forks workers. One BLAS/OpenMP thread everywhere, process-wide; the workers
# inherit it. It is lifted again at the end of 3.4.1.
t312_threads = threadpool_limits(1)
assert_single_thread()
GRAPH_WORKERS = graph_workers()
print("graph_workers", GRAPH_WORKERS)
t312_clock = time.perf_counter()

t312_nodes = list(nodes)
assert len(t312_nodes) == 30
assert t312_nodes[0] == "CPIAUCNS"
t312_overlap = [tuple(pair) for pair in t311_frozen["construction_overlap_pairs"]]
assert tuple(t312_overlap) == CONSTRUCTION_OVERLAP_PAIRS
assert t311_flags is not None
assert t311_policies is not None
assert t311_first_vintages is not None
assert t311_events_by_series is not None
assert len(FOLD_ASOF) == 104
assert len(month_ends) == 432
assert set(cpi_pi_target_frames) >= set(HORIZONS)

t312_folds = {h: rolling_folds_for_horizon(month_ends, h) for h in HORIZONS}
t312_train_counts = {1: 116, 3: 114, 6: 109, 12: 97}
for t312_h, t312_fold_list in t312_folds.items():
    assert len(t312_fold_list) == 104
    for t312_fold in t312_fold_list:
        assert len(t312_fold.train_positions) == t312_train_counts[t312_h]
        assert t312_fold.test_start == FOLD_ASOF[t312_fold.fold_id]
        assert_purge_matches_horizon(t312_fold, t312_h)
        assert_embargo_sufficient(t312_fold, t312_h)
    assert t312_fold_list[103].test_end == pd.Timestamp("2025-12-31")

# ---- PR-3.14: the validation/test boundary trim, ruled on #199 and #201, 2026-10-30
# A validation forecast at h is scored only if its label is realised on or before
# 2009-12, trimmed to whole quarters so that no quarter is ever partly scored. The fold
# geometry is untouched: this records which validation forecasts tuning may score. Task
# 6a.1.1 does the scoring and PR-18.5's reduced matrix is sized from these counts.
t312_trim = {t312_h: scoreable_validation_origins(t312_folds[t312_h], t312_h) for t312_h in HORIZONS}
assert {h: len(t.positions) for h, t in t312_trim.items()} == {1: 117, 3: 117, 6: 114, 12: 108}
assert {h: len(t.fold_ids) for h, t in t312_trim.items()} == {1: 39, 3: 39, 6: 38, 12: 36}
assert {h: str(t.last_scored_quarter) for h, t in t312_trim.items()} == {
    1: "2009Q3", 3: "2009Q3", 6: "2009Q2", 12: "2008Q4"}
assert {h: str(t.last_label) for h, t in t312_trim.items()} == {
    1: "2009-10", 3: "2009-12", 6: "2009-12", 12: "2009-12"}
for t312_h, t312_t in t312_trim.items():
    assert t312_t.fold_ids == tuple(range(len(t312_t.fold_ids)))        # the stop is a fold boundary
    assert max(t312_t.origins) < pd.Timestamp("2010-01-01")             # no label comes from test
print("t312_pr314_trim_ok", {h: (len(t.positions), len(t.fold_ids)) for h, t in t312_trim.items()})

t312_bad_h = 6
t312_bad_purge = t312_bad_h - 1
t312_bad_embargo = max(3, t312_bad_h - 1)
t312_bad_end = 150
t312_bad_gap = t312_bad_purge + t312_bad_embargo
t312_bad_fold = FoldWindow(
    train_positions=tuple(range(t312_bad_end - 80, t312_bad_end)),
    validation_positions=(),
    test_positions=tuple(range(t312_bad_end + t312_bad_gap, t312_bad_end + t312_bad_gap + TEST_MONTHS)),
    purge_positions=tuple(range(t312_bad_end, t312_bad_end + t312_bad_purge)),
    embargo_positions=tuple(range(t312_bad_end + t312_bad_purge, t312_bad_end + t312_bad_gap)),
    month_ends=tuple(pd.Timestamp(value) for value in month_ends),
    policy_identity=phase3_policy(t312_bad_h).identity,
    fold_id=0,
)
t312_purge_raised = False
try:
    assert_purge_matches_horizon(t312_bad_fold, t312_bad_h)
except ContractViolation:
    t312_purge_raised = True
assert t312_purge_raised
print("t312_folds_ok")

FIXEDB_REF = {key: fixedb_reference(*key) for key in FIXEDB_PINNED_QUANTILES}
assert_fixedb_pins(FIXEDB_REF)
print("t312_fixedb_pins_ok", sorted(FIXEDB_REF))

assert [nw_bandwidth(t312_h) for t312_h in HORIZONS] == [4, 4, 5, 11]
assert primary_reference(1) == "wild_hc3"
assert [primary_reference(t312_h) for t312_h in (3, 6, 12)] == ["fixedb", "fixedb", "fixedb"]
assert primary_reference.__code__.co_argcount == 1
t312_rule_globals = {"ORIGIN_STEP_MONTHS": 3}
t312_rule = types.FunctionType(primary_reference.__code__, t312_rule_globals, "primary_reference")
assert t312_rule(1) == "wild_hc3"
assert t312_rule(3) == "wild_hc3"
assert t312_rule(6) == "fixedb"

t312_fourier = fourier2(pd.period_range("1990-01", periods=36, freq="M"))
assert t312_fourier.shape == (36, 4)
assert np.allclose(t312_fourier[0], t312_fourier[12])
assert np.allclose(t312_fourier[5], t312_fourier[17])

t312_demo_index = pd.PeriodIndex(pd.DatetimeIndex(month_ends), freq="M")
t312_rng = np.random.default_rng(0)
t312_shock = t312_rng.normal(size=len(t312_demo_index))
t312_x = np.empty(len(t312_demo_index))
t312_x[0] = t312_shock[0]
for t312_t in range(1, len(t312_x)):
    t312_x[t312_t] = 0.5 * t312_x[t312_t - 1] + t312_shock[t312_t]
t312_noise = t312_rng.normal(size=len(t312_demo_index))
t312_y = np.empty(len(t312_demo_index))
t312_y[0] = t312_noise[0]
for t312_t in range(1, len(t312_y)):
    t312_y[t312_t] = 0.6 * t312_x[t312_t - 1] + t312_noise[t312_t]
t312_demo = pd.DataFrame({"x": t312_x, "y": t312_y}, index=t312_demo_index)
t312_planted = run_granger_family(
    t312_demo, t312_demo, t312_folds[1][0], 1, ["x", "y"], [], {}, cpi_id=None,
)
t312_forward = t312_planted.loc[(t312_planted["cause"] == "x") & (t312_planted["effect"] == "y")].iloc[0]
t312_reverse = t312_planted.loc[(t312_planted["cause"] == "y") & (t312_planted["effect"] == "x")].iloc[0]
assert t312_forward["p_raw"] < 0.01
assert t312_reverse["p_raw"] > t312_forward["p_raw"]
assert t312_forward["reference"] == "wild_hc3"
assert t312_forward["p_raw"] != t312_forward["p_ols"]
t312_planted_again = run_granger_family(
    t312_demo, t312_demo, t312_folds[1][0], 1, ["x", "y"], [], {}, cpi_id=None,
)
assert t312_planted.equals(t312_planted_again)

t312_h6 = run_granger_family(
    t312_demo, t312_demo, t312_folds[6][0], 6, ["x", "y"], [], FIXEDB_REF, cpi_id=None,
)
t312_h6_forward = t312_h6.loc[(t312_h6["cause"] == "x") & (t312_h6["effect"] == "y")].iloc[0]
print(
    "t312_h6_planted",
    float(t312_h6_forward["p_raw"]),
    float(t312_h6_forward["p_F"]),
    float(t312_h6_forward["p_ols"]),
    float(t312_forward["p_ols"]),
    float(t312_forward["p_F"]),
)
assert t312_h6_forward["reference"] == "fixedb"
assert t312_h6_forward["p_raw"] == fixedb_pvalue(
    float(t312_h6_forward["wald"]), int(t312_h6_forward["n_obs"]), nw_bandwidth(6), FIXEDB_REF,
)


def t312_rss_f(y, design, cause_cols):
    n_obs, n_cols = design.shape
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    rss_u = float(np.sum((y - design @ beta) ** 2))
    kept_cols = [col for col in range(n_cols) if col not in set(cause_cols)]
    restricted = design[:, kept_cols]
    beta_r = np.linalg.lstsq(restricted, y, rcond=None)[0]
    rss_r = float(np.sum((y - restricted @ beta_r) ** 2))
    q = len(cause_cols)
    df_resid = n_obs - n_cols
    stat = ((rss_r - rss_u) / q) / (rss_u / df_resid)
    return stat, float(stats.f.sf(stat, q, df_resid))


for t312_seed, t312_h in ((10, 1), (11, 6), (12, 12)):
    t312_case_rng = np.random.default_rng(t312_seed)
    t312_case_index = pd.period_range("1990-01", periods=140, freq="M")
    t312_case_y = pd.Series(t312_case_rng.normal(size=140), index=t312_case_index)
    t312_case_x = pd.Series(t312_case_rng.normal(size=140), index=t312_case_index)
    t312_case_rows = t312_case_index[8:140 - t312_h]
    t312_yy, t312_xx, _t312_kept = pair_design(t312_case_y, t312_case_x, t312_h, t312_case_rows, 1.0)
    t312_sm = hac_wald_statsmodels(t312_yy, t312_xx, _CAUSE_COLS, nw_bandwidth(t312_h))
    t312_np = hac_wald_numpy(t312_yy, t312_xx, _CAUSE_COLS, nw_bandwidth(t312_h))
    if not np.isclose(t312_sm["stat"], t312_np["stat"], rtol=1e-8, atol=0.0):
        raise AssertionError(f"STOP-312-HAC stat h {t312_h}: {t312_sm['stat']} {t312_np['stat']}")
    if not np.isclose(t312_sm["p_F"], t312_np["p_F"], rtol=1e-8, atol=0.0):
        raise AssertionError(f"STOP-312-HAC p_F h {t312_h}: {t312_sm['p_F']} {t312_np['p_F']}")
    t312_ols = ols_f_test(t312_yy, t312_xx, _CAUSE_COLS)
    t312_rss_stat, t312_rss_p = t312_rss_f(t312_yy, t312_xx, _CAUSE_COLS)
    if not np.isclose(t312_ols["stat_ols"], t312_rss_stat, rtol=1e-8, atol=0.0):
        raise AssertionError(f"STOP-312-HAC ols stat h {t312_h}: {t312_ols['stat_ols']} {t312_rss_stat}")
    if not np.isclose(t312_ols["p_ols"], t312_rss_p, rtol=1e-8, atol=0.0):
        raise AssertionError(f"STOP-312-HAC ols p h {t312_h}: {t312_ols['p_ols']} {t312_rss_p}")

t312_yy, t312_xx, t312_kept = pair_design(
    t312_demo["y"], t312_demo["x"], 1, t312_demo.index[10:80], 1.0,
)
for t312_lag in range(GRANGER_P):
    t312_expected = t312_demo["x"].shift(t312_lag).reindex(t312_kept).to_numpy()
    assert np.allclose(t312_xx[:, 7 + t312_lag], t312_expected)

t312_adm, t312_exc = candidate_pairs(t312_nodes, t312_overlap)
assert len(t312_adm) == 860
assert len(t312_exc) == 10
t312_blocked = {frozenset(pair) for pair in t312_overlap}
assert all(frozenset(pair) not in t312_blocked for pair in t312_adm)
assert all(frozenset(pair) in t312_blocked for pair in t312_exc)

t312_ref_109 = fixedb_reference(109, 5)
assert np.array_equal(FIXEDB_REF[(109, 5)], t312_ref_109)
t312_q95 = float(t312_ref_109[int(np.ceil(0.95 * FIXEDB_DRAWS)) - 1])
assert abs(fixedb_pvalue(t312_q95, 109, 5, FIXEDB_REF) - 0.05) < 1e-4
t312_p_at = [fixedb_pvalue(level, 109, 5, FIXEDB_REF) for level in (1.0, 10.0, 40.0, 100.0)]
assert all(left >= right for left, right in zip(t312_p_at, t312_p_at[1:]))
assert fixedb_pvalue(float(t312_ref_109[-1] + 1.0), 109, 5, FIXEDB_REF) == 1 / (FIXEDB_DRAWS + 1)
t312_fresh = {}
fixedb_pvalue(1.0, 40, 4, t312_fresh)
fixedb_pvalue(5.0, 40, 4, t312_fresh)
assert list(t312_fresh) == [(40, 4)]

t312_flat_index = t312_demo_index
t312_flat = pd.DataFrame(
    {"A": np.ones(len(t312_flat_index)), "B": np.linspace(0.0, 1.0, len(t312_flat_index))},
    index=t312_flat_index,
)
t312_rank_table = run_granger_family(
    t312_flat, t312_flat, t312_folds[1][0], 1, ["A", "B"], [], {}, cpi_id=None,
)
t312_ba = t312_rank_table.loc[
    (t312_rank_table["cause"] == "B") & (t312_rank_table["effect"] == "A")
].iloc[0]
assert t312_ba["status"] == "rank_deficient"
t312_sparse = pd.DataFrame(np.nan, index=t312_flat_index, columns=["A", "B"])
t312_sparse.iloc[:25] = 1.0
t312_low_table = run_granger_family(
    t312_sparse, t312_sparse, t312_folds[1][0], 1, ["A", "B"], [], {}, cpi_id=None,
)
assert set(t312_low_table["status"]) == {"insufficient_df"}

t312_short_rows = granger_rows(t312_bad_fold, t312_bad_h)
t312_short_bound = last_label_eligible_origin(t312_bad_fold, t312_bad_h).to_period("M")
assert t312_short_rows[-1] == t312_short_bound
assert t312_short_rows[-1] + t312_bad_h <= t312_bad_fold.train_end.to_period("M")
t312_saved_rows = granger_rows


def t312_rows_past_bound(fold, h):
    base = t312_saved_rows(fold, h)
    return base.append(pd.PeriodIndex([base[-1] + 1], freq="M"))


granger_rows = t312_rows_past_bound
t312_tamper_raised = False
try:
    run_granger_family(t312_demo, t312_demo, t312_folds[1][0], 1, ["x", "y"], [], {}, cpi_id=None)
except AssertionError:
    t312_tamper_raised = True
finally:
    granger_rows = t312_saved_rows
assert t312_tamper_raised
print("t312_demos_ok")

t312_z_by_fold = {}
t312_d_by_fold = {}
t312_proxy_by_fold = {}
t312_rep_by_fold = {}
t312_cpi_compared = {}
t312_fd_cpi = first_disclosed(cpi_level_events)
t312_fd_cpi = t312_fd_cpi.loc[t312_fd_cpi["series"].eq("CPIAUCNS")].set_index("period_end").sort_index()
t312_fd_level = t312_fd_cpi["value"].astype(float)
t312_fd_level.index = pd.PeriodIndex(t312_fd_level.index, freq="M")

for t312_fold_id, t312_item in enumerate(parallel_map(t312_fold_inputs, range(len(FOLD_ASOF)), GRAPH_WORKERS)):
    t312_z_by_fold[t312_fold_id], t312_d_by_fold[t312_fold_id], t312_proxy_by_fold[t312_fold_id] = t312_item[:3]
    t312_rep_by_fold[t312_fold_id] = t312_item[5]
    for t312_line in t312_item[3]:
        print(t312_line)
    for t312_h, t312_n in t312_item[4].items():
        t312_cpi_compared[(t312_fold_id, t312_h)] = t312_n
t312_clock = graph_wall("asof", t312_clock)

print(
    "t312_cpi_disclosure 12 revised NSA CPI reference months: "
    "2000-01 through 2000-08 and 2016-05 through 2016-08. "
    "Their differences induce the explained target mismatches."
)

# t312-real-families
t312_family_order = [(t312_fold_id, t312_h) for t312_fold_id in range(len(FOLD_ASOF)) for t312_h in HORIZONS]
t312_found = parallel_map(t312_family_keys, t312_family_order, GRAPH_WORKERS)
t312_clock = graph_wall("discovery", t312_clock)
FIXEDB_REF = build_fixedb_refs(
    set().union(*t312_found), fixedb_reference, GRAPH_WORKERS, FIXEDB_REF, verify=FIXEDB_PINNED_QUANTILES,
)
assert_fixedb_pins(FIXEDB_REF)
t312_clock = graph_wall("fixedb", t312_clock)
GRANGER_RESULTS = dict(
    zip(t312_family_order, parallel_map(t312_family, t312_family_order, GRAPH_WORKERS), strict=True)
)
t312_clock = graph_wall("families", t312_clock)

assert len(GRANGER_RESULTS) == 416
for (t312_fold_id, t312_h), t312_table in GRANGER_RESULTS.items():
    assert len(t312_table) == 870
    assert int((t312_table["status"] == "overlap").sum()) == 10
    t312_tested = t312_table.loc[t312_table["status"] == "tested"]
    assert (t312_tested["df_resid"] >= MIN_DF_RESID).all()
    assert np.isfinite(t312_tested[["stat", "stat_ols", "stat_primary"]].to_numpy()).all()
    for t312_col in ("p_raw", "p_F", "p_ols"):
        t312_p = t312_tested[t312_col].to_numpy()
        assert np.isfinite(t312_p).all()
        assert ((t312_p > 0.0) & (t312_p <= 1.0)).all()
    assert (t312_table["reference"] == primary_reference(t312_h)).all()

print("t312_summary")
t312_total_tested = 0
for t312_fold_id, t312_h in sorted(GRANGER_RESULTS):
    t312_table = GRANGER_RESULTS[(t312_fold_id, t312_h)]
    t312_counts = t312_table["status"].value_counts()
    t312_tested = t312_table.loc[t312_table["status"] == "tested"]
    t312_total_tested += int(len(t312_tested))
    if len(t312_tested):
        t312_df_min = f"{float(t312_tested['df_resid'].min()):.0f}"
        t312_df_max = f"{float(t312_tested['df_resid'].max()):.0f}"
        t312_raw = int((t312_tested["p_raw"] < 0.05).sum())
        t312_pf = int((t312_tested["p_F"] < 0.05).sum())
    else:
        t312_df_min = t312_df_max = "na"
        t312_raw = t312_pf = 0
    print(
        f"fold {t312_fold_id} h {t312_h} ref {t312_table['reference'].iloc[0]} "
        f"tested {int(t312_counts.get('tested', 0))} "
        f"overlap {int(t312_counts.get('overlap', 0))} "
        f"insufficient_df {int(t312_counts.get('insufficient_df', 0))} "
        f"rank_deficient {int(t312_counts.get('rank_deficient', 0))} "
        f"df {t312_df_min} {t312_df_max} "
        f"p_raw<0.05 {t312_raw} p_F<0.05 {t312_pf} "
        f"cpi_n {t312_cpi_compared[(t312_fold_id, t312_h)]}"
    )
print("tested_total", t312_total_tested)
print("fixedb_keys", sorted((int(n), int(L)) for n, L in FIXEDB_REF))
print("t312_real_ok")


# ## Phase 3 · Step 3.1 · Task 3.1.3 — Benjamini–Hochberg FDR control and Arm 1 EdgeSets
# 
# BH at q = 0.05 on the primary p-value. BY is a diagnostic count. Empty survivor sets stay empty.
# 

# In[ ]:


# 3.1.3-defs BH, BY, raw EdgeSets and the Arm 1 estimator
import numpy as np
import pandas as pd
from abacus_core.experiment_contracts import EdgeSet, last_label_eligible_origin


def bh_select(p, q=BH_Q):
    values = np.asarray(p, dtype=float)
    if values.ndim != 1:
        raise ValueError("p must be one-dimensional")
    if np.isnan(values).any():
        raise ValueError("p contains NaN")
    m = values.size
    reject = np.zeros(m, dtype=bool)
    adjusted = np.ones(m, dtype=float)
    if m == 0:
        return reject, adjusted
    order = np.argsort(values)
    ranked = values[order]
    ranks = np.arange(1, m + 1, dtype=float)
    below = ranked <= (ranks / m) * q
    reject_sorted = np.zeros(m, dtype=bool)
    if below.any():
        reject_sorted[: int(np.max(np.nonzero(below)[0])) + 1] = True
    raw = ranked * m / ranks
    adjusted_sorted = np.minimum.accumulate(raw[::-1])[::-1]
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    reject[order] = reject_sorted
    adjusted[order] = adjusted_sorted
    return reject, adjusted


def by_select(p, q=BH_Q):
    values = np.asarray(p, dtype=float)
    if values.ndim != 1:
        raise ValueError("p must be one-dimensional")
    if np.isnan(values).any():
        raise ValueError("p contains NaN")
    m = values.size
    reject = np.zeros(m, dtype=bool)
    if m == 0:
        return reject
    order = np.argsort(values)
    ranked = values[order]
    ranks = np.arange(1, m + 1, dtype=float)
    penalty = np.sum(1.0 / ranks)
    below = ranked <= (ranks / m) * q / penalty
    if below.any():
        reject_sorted = np.zeros(m, dtype=bool)
        reject_sorted[: int(np.max(np.nonzero(below)[0])) + 1] = True
        reject[order] = reject_sorted
    return reject


def raw_arm1_edgeset(results, fold, h, nodes, overlap_pairs):
    tested = results.loc[results["status"] == "tested"].sort_values(
        ["cause", "effect"], kind="mergesort",
    )
    p_raw = tested["p_raw"].to_numpy(dtype=float)
    reject, adjusted = bh_select(p_raw, BH_Q)
    by_reject = by_select(p_raw, BH_Q)
    f_reject, _f_adjusted = bh_select(tested["p_F"].to_numpy(dtype=float), BH_Q)
    edges = []
    statistic = {}
    p_value = {}
    q_bh = {}
    weight = {}
    binary = {}
    for row, keep, q_value in zip(tested.itertuples(index=False), reject, adjusted):
        if not keep:
            continue
        pair = (row.cause, row.effect)
        edges.append(pair)
        statistic[pair] = float(row.stat_primary)
        p_value[pair] = float(row.p_raw)
        q_bh[pair] = float(q_value)
        weight[pair] = float(-np.log10(q_value))
        binary[pair] = 1
    if len(results):
        reference = str(results["reference"].iloc[0])
    else:
        reference = primary_reference(h)
    record = {
        "node_set": tuple(nodes),
        "N": len(nodes),
        "arm_label": "arm1",
        "reference": reference,
        "m_tested": int(len(tested)),
        "n_bh": int(reject.sum()),
        "n_by": int(by_reject.sum()),
        "n_bh_F": int(f_reject.sum()),
        "q_bh": q_bh,
        "weight": weight,
        "binary": binary,
        "fallback": False,
    }
    edgeset = EdgeSet(
        fold=fold,
        edges=edges,
        estimator="granger",
        arm="arm1",
        lag_order=GRANGER_P,
        estimation_start=fold.train_start,
        estimation_end=last_label_eligible_origin(fold, h),
        horizon=h,
        statistic=statistic,
        p_value=p_value,
        excluded_pairs=frozenset(tuple(pair) for pair in overlap_pairs),
    )
    return edgeset, record


class GrangerArm1Estimator:
    name = "granger-bh-arm1"
    arm = "arm1"

    def __init__(self, horizon, ref_cache=None, overlap_pairs=()):
        self.horizon = horizon
        self.ref_cache = {} if ref_cache is None else ref_cache
        self.overlap_pairs = overlap_pairs

    def estimate(self, fold, series_ids, data):
        ids = sorted(series_ids)
        frame = pd.DataFrame(
            {series_id: data[series_id] for series_id in ids},
            index=pd.DatetimeIndex(fold.month_ends).to_period("M"),
        )
        results = run_granger_family(
            frame, frame, fold, self.horizon, ids, self.overlap_pairs, self.ref_cache, cpi_id=None,
        )
        return raw_arm1_edgeset(results, fold, self.horizon, ids, self.overlap_pairs)[0]


# In[ ]:


# 3.1.3-exec demos, then BH over every fold and horizon
from statsmodels.stats.multitest import multipletests
from abacus_core.experiment_contracts import ContractViolation

t313_rng = np.random.default_rng(0)
t313_samples = (
    t313_rng.random(40),
    np.array([0.01, 0.01, 0.04, 0.2, 0.2, 0.8]),
    np.full(15, 0.5),
)
for t313_p in t313_samples:
    t313_rej, t313_q = bh_select(t313_p)
    t313_sm_rej, t313_sm_q, _, _ = multipletests(t313_p, alpha=BH_Q, method="fdr_bh")
    if not np.array_equal(t313_rej, t313_sm_rej) or np.max(np.abs(t313_q - t313_sm_q)) > 1e-12:
        raise AssertionError("STOP-313-BH bh_select disagrees with statsmodels")
    t313_by = by_select(t313_p)
    t313_sm_by, _, _, _ = multipletests(t313_p, alpha=BH_Q, method="fdr_by")
    if not np.array_equal(t313_by, t313_sm_by):
        raise AssertionError("STOP-313-BH by_select disagrees with statsmodels")

t313_demo_ends = pd.date_range("1990-01-31", periods=240, freq="ME")
t313_demo_fold = rolling_folds_for_horizon(t313_demo_ends, 1)[0]
t313_zero_results = pd.DataFrame({
    "cause": ["a", "b"],
    "effect": ["b", "a"],
    "status": ["tested", "tested"],
    "p_raw": [0.5, 0.5],
    "p_F": [0.5, 0.5],
    "stat_primary": [1.0, 1.0],
    "reference": ["wild_hc3", "wild_hc3"],
})
t313_zero_es, t313_zero_rec = raw_arm1_edgeset(
    t313_zero_results, t313_demo_fold, 1, ["a", "b"], [],
)
assert t313_zero_es.edges == ()
assert t313_zero_rec["n_bh"] == 0

t313_dir_rng = np.random.default_rng(2)
t313_x = np.empty(240)
t313_shock = t313_dir_rng.normal(size=240)
t313_x[0] = t313_shock[0]
for t313_i in range(1, 240):
    t313_x[t313_i] = 0.5 * t313_x[t313_i - 1] + t313_shock[t313_i]
t313_noise = t313_dir_rng.normal(size=240) * 0.3
t313_y = np.empty(240)
t313_y[0] = t313_noise[0]
for t313_i in range(1, 240):
    t313_y[t313_i] = 0.9 * t313_x[t313_i - 1] + t313_noise[t313_i]
t313_dir = pd.DataFrame(
    {"x": t313_x, "y": t313_y},
    index=pd.PeriodIndex(t313_demo_ends, freq="M"),
)
t313_dir_table = run_granger_family(
    t313_dir, t313_dir, t313_demo_fold, 1, ["x", "y"], [], {}, cpi_id=None,
)
t313_dir_es, _t313_dir_rec = raw_arm1_edgeset(
    t313_dir_table, t313_demo_fold, 1, ["x", "y"], [],
)
assert ("x", "y") in t313_dir_es.edges
assert ("y", "x") not in t313_dir_es.edges

t313_overlap_raised = False
try:
    EdgeSet(
        fold=t313_demo_fold,
        edges=[("A", "B")],
        estimator="granger",
        arm="arm1",
        lag_order=GRANGER_P,
        estimation_start=t313_demo_fold.train_start,
        estimation_end=last_label_eligible_origin(t313_demo_fold, 1),
        horizon=1,
        statistic={("A", "B"): 1.0},
        p_value={("A", "B"): 0.01},
        excluded_pairs=frozenset({("A", "B")}),
    )
except ContractViolation:
    t313_overlap_raised = True
assert t313_overlap_raised

t313_est_rng = np.random.default_rng(3)
t313_ids = [f"s{i}" for i in range(6)]
t313_values = {t313_name: t313_est_rng.normal(size=240) for t313_name in t313_ids}
for t313_h in (1, 6):
    t313_fold = rolling_folds_for_horizon(t313_demo_ends, t313_h)[0]
    t313_cache = {}
    t313_est = GrangerArm1Estimator(t313_h, ref_cache=t313_cache)
    t313_got = t313_est.estimate(t313_fold, t313_ids, t313_values)
    assert t313_got.horizon == t313_h
    assert t313_got.arm == "arm1"
    assert t313_est.name == "granger-bh-arm1"
    assert callable(t313_est.estimate)
    t313_direct_frame = pd.DataFrame(
        t313_values,
        index=pd.DatetimeIndex(t313_fold.month_ends).to_period("M"),
    )
    t313_direct_table = run_granger_family(
        t313_direct_frame, t313_direct_frame, t313_fold, t313_h,
        sorted(t313_ids), (), t313_cache, cpi_id=None,
    )
    t313_direct, _t313_direct_rec = raw_arm1_edgeset(
        t313_direct_table, t313_fold, t313_h, sorted(t313_ids), (),
    )
    assert t313_got.edges == t313_direct.edges
    assert dict(t313_got.statistic) == dict(t313_direct.statistic)
    assert dict(t313_got.p_value) == dict(t313_direct.p_value)
print("t313_demos_ok")

# t313-real
RAW_EDGES = {}
t313_zero_bh = []
for t313_fold_id, t313_h in sorted(GRANGER_RESULTS):
    t313_es, t313_rec = raw_arm1_edgeset(
        GRANGER_RESULTS[(t313_fold_id, t313_h)],
        t312_folds[t313_h][t313_fold_id],
        t313_h,
        t312_nodes,
        t312_overlap,
    )
    RAW_EDGES[(t313_fold_id, t313_h)] = (t313_es, t313_rec)
    if t313_rec["n_bh"] == 0:
        t313_zero_bh.append((t313_fold_id, t313_h))
    print(
        f"t313 fold {t313_fold_id} h {t313_h} ref {t313_rec['reference']} "
        f"m_tested {t313_rec['m_tested']} n_bh {t313_rec['n_bh']} "
        f"n_by {t313_rec['n_by']} n_bh_F {t313_rec['n_bh_F']}"
    )
print("t313_zero_bh", t313_zero_bh)
t313_wild = [rec for _es, rec in RAW_EDGES.values() if rec["reference"] == "wild_hc3"]
t313_by_limited = [rec for rec in t313_wild if by_floor_limited(rec["m_tested"], BH_Q)]
print(
    "t313_by_floor_limited", len(t313_by_limited), "of", len(t313_wild),
    "wild-bootstrap families: BY's first step is below the 1/20,000 p-value floor, so n_by there",
    "is 0 unless enough pairs reach the floor (DU-003)",
)
assert len(RAW_EDGES) == 416
print("t313_real_ok")


# ## Phase 3 · Step 3.4 · Task 3.4.2 — Empty-graph fallback and fold-wise graph diagnostics (Arm 1)
# 
# An empty BH graph is replaced by one lead-lag Spearman in-edge per node. A non-empty BH graph is unchanged. Diagnostics are reported, not gated.
# 

# In[ ]:


# 3.4.2-defs lead-lag Spearman, fallback, final graph and diagnostics
import numpy as np
import pandas as pd
from scipy import stats
from abacus_core.experiment_contracts import EdgeSet, last_label_eligible_origin


SPEARMAN_LAG = 1
MIN_CORR_OBS = 30
SA_EXCEPTION_SERIES = ("MEDCPIM158SFRBCLE", "TRMMEANCPIM158SFRBCLE", "CORESTICKM159SFRBATL")


def _period_series(values):
    series = pd.Series(values, dtype=float)
    if isinstance(series.index, pd.DatetimeIndex):
        series = series.copy()
        series.index = series.index.to_period("M")
    return series


def _lexical_pair(left, right):
    return (left, right) if left <= right else (right, left)


def _pair_set(edges):
    values = edges.edges if isinstance(edges, EdgeSet) else edges
    return {tuple(edge) for edge in values}


def lead_lag_spearman(z_x, z_y, rows, lag=SPEARMAN_LAG):
    origins = pd.PeriodIndex(rows, freq="M")
    cause = _period_series(z_x).reindex(origins - lag)
    effect = _period_series(z_y).reindex(origins)
    paired = pd.DataFrame({"cause": cause.to_numpy(dtype=float), "effect": effect.to_numpy(dtype=float)}).dropna()
    n_obs = int(len(paired))
    if n_obs < MIN_CORR_OBS or paired["cause"].nunique() < 2 or paired["effect"].nunique() < 2:
        return float("nan"), float("nan"), n_obs
    rho, p_value = stats.spearmanr(paired["cause"], paired["effect"])
    return float(rho), float(p_value), n_obs


def fallback_edgeset(z, fold, h, nodes, overlap_pairs):
    rows = granger_rows(fold, h)
    blocked = {_lexical_pair(left, right) for left, right in overlap_pairs}
    edges = []
    statistic = {}
    p_value = {}
    weight = {}
    for effect in nodes:
        best = None
        for cause in sorted(nodes):
            if cause == effect or _lexical_pair(cause, effect) in blocked:
                continue
            rho, p_raw, _n_obs = lead_lag_spearman(z[cause], z[effect], rows)
            if not np.isfinite(rho):
                continue
            magnitude = abs(rho)
            if best is None or magnitude > best[0]:
                best = (magnitude, cause, rho, p_raw)
        if best is None:
            continue
        pair = (best[1], effect)
        edges.append(pair)
        statistic[pair] = float(best[2])
        p_value[pair] = float(best[3])
        weight[pair] = float(best[0])
    record = {
        "node_set": tuple(nodes),
        "N": len(tuple(nodes)),
        "arm_label": "arm1",
        "reference": "spearman",
        "m_tested": 0,
        "n_bh": 0,
        "n_by": 0,
        "n_bh_F": 0,
        "q_bh": {},
        "weight": weight,
        "binary": {pair: 1 for pair in edges},
        "fallback": True,
    }
    edgeset = EdgeSet(
        fold=fold,
        edges=edges,
        estimator="correlation",
        arm="arm1",
        lag_order=SPEARMAN_LAG,
        estimation_start=fold.train_start,
        estimation_end=last_label_eligible_origin(fold, h),
        horizon=h,
        statistic=statistic,
        p_value=p_value,
        excluded_pairs=frozenset(tuple(pair) for pair in overlap_pairs),
    )
    return edgeset, record


def final_arm1_graph(raw, raw_record, z, fold, h, nodes, overlap_pairs):
    if len(raw.edges) >= 1:
        return raw, raw_record
    edgeset, record = fallback_edgeset(z, fold, h, nodes, overlap_pairs)
    record["n_bh"] = int(raw_record["n_bh"])
    record["n_by"] = int(raw_record["n_by"])
    record["n_bh_F"] = int(raw_record["n_bh_F"])
    record["m_tested"] = int(raw_record["m_tested"])
    record["reference"] = raw_record["reference"]
    record["node_set"] = tuple(raw_record["node_set"])
    record["N"] = int(raw_record["N"])
    return edgeset, record


def edge_jaccard(a, b):
    left = _pair_set(a)
    right = _pair_set(b)
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


def fold_diagnostics(results, final_es, final_record, prev_final_es, nodes, proxy_series):
    tested = results.loc[results["status"] == "tested"]
    present = set(tested["cause"]).union(set(tested["effect"]))
    incoming = {node: 0 for node in nodes}
    outgoing = {node: 0 for node in nodes}
    for cause, effect in final_es.edges:
        outgoing[cause] = outgoing.get(cause, 0) + 1
        incoming[effect] = incoming.get(effect, 0) + 1
    n_nodes = len(tuple(nodes))
    n_isolate = sum(1 for node in nodes if incoming[node] == 0 and outgoing[node] == 0)
    sa_nodes = set(SA_EXCEPTION_SERIES)
    n_sa = sum(1 for cause, effect in final_es.edges if cause in sa_nodes or effect in sa_nodes)
    if prev_final_es is None:
        jaccard = float("nan")
    else:
        jaccard = edge_jaccard(final_es, prev_final_es)
    return {
        "fold_id": int(final_es.fold.fold_id),
        "h": int(final_es.horizon),
        "candidate_tests": int((results["status"] == "tested").sum()),
        "n_bh": int(final_record["n_bh"]),
        "n_by": int(final_record["n_by"]),
        "in_degree": tuple(incoming[node] for node in nodes),
        "out_degree": tuple(outgoing[node] for node in nodes),
        "n_isolate": int(n_isolate),
        "isolate_fraction": float(n_isolate / n_nodes) if n_nodes else float("nan"),
        "jaccard": float(jaccard),
        "fallback": bool(final_record["fallback"]),
        "n_present": int(len(present)),
        "n_sa_exception": int(n_sa),
        "n_proxy": int(len(proxy_series)),
        "n_bh_F": int(final_record["n_bh_F"]),
    }


def diagnostics_table(rows):
    columns = (
        "fold_id", "h", "candidate_tests", "n_bh", "n_by",
        "in_degree", "out_degree", "n_isolate", "isolate_fraction",
        "jaccard", "fallback", "n_present", "n_sa_exception", "n_proxy", "n_bh_F",
    )
    return pd.DataFrame(list(rows), columns=columns)


def expectation_findings(table):
    columns = ("h", "n_folds", "fallback_rate", "fallback_finding", "folds_outside_isolate_band", "isolate_finding")
    if table.empty:
        return pd.DataFrame(columns=columns)
    found = []
    for horizon, group in table.groupby("h", sort=True):
        rate = float(group["fallback"].mean())
        outside = int(((group["isolate_fraction"] < 0.30) | (group["isolate_fraction"] > 0.60)).sum())
        if rate < 0.10:
            fallback_text = "fallback rate is below 10% of folds"
        else:
            fallback_text = "fallback rate is 10% of folds or higher"
        isolate_text = f"{outside} of {len(group)} folds have an isolate fraction outside 30–60%"
        found.append({
            "h": int(horizon),
            "n_folds": int(len(group)),
            "fallback_rate": rate,
            "fallback_finding": fallback_text,
            "folds_outside_isolate_band": outside,
            "isolate_finding": isolate_text,
        })
    return pd.DataFrame(found, columns=columns)


# In[ ]:


# 3.4.2-exec demos, final graphs, diagnostics table

t342_demo_ends = pd.date_range("1990-01-31", periods=200, freq="ME")
t342_demo_fold = rolling_folds_for_horizon(t342_demo_ends, 1)[0]
t342_demo_index = pd.period_range("1990-01", periods=200, freq="M")
t342_n = len(t342_demo_index)
t342_a = np.empty(t342_n)
t342_b = np.empty(t342_n)
t342_a[0] = 1.0
t342_b[0] = 2.0
for t342_i in range(1, t342_n):
    t342_b[t342_i] = t342_a[t342_i - 1]
    t342_a[t342_i] = t342_b[t342_i - 1]
t342_c = np.empty(t342_n)
t342_c[0] = t342_a[0]
t342_c[1:] = t342_a[:-1]
t342_z = pd.DataFrame({"A": t342_a, "B": t342_b, "C": t342_c}, index=t342_demo_index)
t342_chain, t342_chain_rec = fallback_edgeset(t342_z, t342_demo_fold, 1, ("A", "B", "C"), ())
t342_chain_into = {effect: cause for cause, effect in t342_chain.edges}
assert t342_chain_into == {"A": "B", "B": "A", "C": "A"}
assert len(t342_chain.edges) == 3
assert t342_chain_rec["fallback"] is True
assert t342_chain.estimator == "correlation"

t342_tie = pd.DataFrame(index=t342_demo_index)
t342_tie["B"] = np.arange(t342_n, dtype=float)
t342_tie["C"] = t342_tie["B"].to_numpy()
t342_tie["Y"] = t342_tie["B"].shift(1)
t342_tie_es, _t342_tie_rec = fallback_edgeset(t342_tie, t342_demo_fold, 1, ("B", "C", "Y"), ())
t342_tie_into = {effect: cause for cause, effect in t342_tie_es.edges}
assert t342_tie_into["Y"] == "B"

t342_overlap_z = pd.DataFrame(index=t342_demo_index)
t342_overlap_z["A"] = np.arange(t342_n, dtype=float)
t342_overlap_z["C"] = t342_overlap_z["A"].to_numpy()
t342_overlap_z["B"] = t342_overlap_z["A"].shift(1)
t342_overlap_es, _t342_overlap_rec = fallback_edgeset(
    t342_overlap_z, t342_demo_fold, 1, ("A", "B", "C"), (("A", "B"),),
)
t342_overlap_into = {effect: cause for cause, effect in t342_overlap_es.edges}
assert t342_overlap_into["B"] == "C"
assert all(tuple(sorted(edge)) != ("A", "B") for edge in t342_overlap_es.edges)

t342_mut = t342_z.copy()
t342_after = pd.Timestamp(t342_demo_fold.train_end).to_period("M")
t342_mut.loc[t342_mut.index > t342_after, :] = 99.0
t342_same, _t342_same_rec = fallback_edgeset(t342_mut, t342_demo_fold, 1, ("A", "B", "C"), ())
assert list(t342_same.edges) == list(t342_chain.edges)
assert dict(t342_same.statistic) == dict(t342_chain.statistic)

assert edge_jaccard([], []) == 1.0
assert edge_jaccard([("A", "B")], [("A", "B")]) == 1.0
assert edge_jaccard([("A", "B")], [("C", "D")]) == 0.0
t342_between = edge_jaccard([("A", "B"), ("B", "C")], [("A", "B")])
assert 0.0 < t342_between < 1.0

t342_raw = EdgeSet(
    fold=t342_demo_fold,
    edges=[("A", "B")],
    estimator="granger",
    arm="arm1",
    lag_order=GRANGER_P,
    estimation_start=t342_demo_fold.train_start,
    estimation_end=last_label_eligible_origin(t342_demo_fold, 1),
    horizon=1,
    statistic={("A", "B"): 4.0},
    p_value={("A", "B"): 0.01},
    excluded_pairs=frozenset(),
)
t342_raw_record = {
    "node_set": ("A", "B", "C"),
    "N": 3,
    "arm_label": "arm1",
    "reference": "wild_hc3",
    "m_tested": 6,
    "n_bh": 1,
    "n_by": 1,
    "n_bh_F": 1,
    "q_bh": {("A", "B"): 0.01},
    "weight": {("A", "B"): 2.0},
    "binary": {("A", "B"): 1},
    "fallback": False,
}
t342_passed, t342_passed_rec = final_arm1_graph(
    t342_raw, t342_raw_record, t342_z, t342_demo_fold, 1, ("A", "B", "C"), (),
)
assert t342_passed is t342_raw
assert t342_passed_rec is t342_raw_record
print("t342_demos_ok")

# t342-real
FINAL_EDGES = {}
for t342_fold_id, t342_h in sorted(RAW_EDGES):
    t342_raw_es, t342_raw_rec = RAW_EDGES[(t342_fold_id, t342_h)]
    FINAL_EDGES[(t342_fold_id, t342_h)] = final_arm1_graph(
        t342_raw_es,
        t342_raw_rec,
        t312_z_by_fold[t342_fold_id],
        t342_raw_es.fold,
        t342_h,
        t342_raw_rec["node_set"],
        t342_raw_es.excluded_pairs,
    )

t342_rows = []
for t342_fold_id, t342_h in sorted(FINAL_EDGES):
    t342_es, t342_rec = FINAL_EDGES[(t342_fold_id, t342_h)]
    if t342_fold_id == 0:
        t342_prev = None
    else:
        t342_prev = FINAL_EDGES[(t342_fold_id - 1, t342_h)][0]
    t342_rows.append(fold_diagnostics(
        GRANGER_RESULTS[(t342_fold_id, t342_h)],
        t342_es,
        t342_rec,
        t342_prev,
        t342_rec["node_set"],
        t312_proxy_by_fold[t342_fold_id],
    ))
t342_diagnostics = diagnostics_table(t342_rows)
t342_findings = expectation_findings(t342_diagnostics)
assert len(FINAL_EDGES) == 416
assert len(t342_diagnostics) == 416
assert t342_diagnostics.loc[t342_diagnostics["fold_id"].eq(0), "jaccard"].isna().all()
print(t342_diagnostics.to_string(index=False))
print(t342_findings.to_string(index=False))
print("t342_real_ok")


# ## Phase 3 · Step 3.4 · Task 3.4.1 — Edge validation, leakage, determinism and handoff
# 
# Synthetic checks use the primary p-value. The edge cache is rebuilt in memory on each run.
# 

# In[ ]:


# 3.4.1-defs synthetic validation, edge leakage, digest and edge cache
import contextlib
import hashlib
import json

import numpy as np
import pandas as pd
from scipy import stats
from abacus_core.experiment_contracts import ContractViolation
from abacus_core.model.graph_parallel import KeyRecorder, parallel_map, tables_digest
from abacus_core.model.invariants import assert_no_overlap_anywhere


SYNTHETIC_GATES = {
    "a": {1: {"xy_min": 0.95, "yx_max": 0.15}, 6: {"xy_min": 0.50, "yx_max": 0.15}},
    "b": {1: 0.10, 3: 0.10, 6: 0.10, 12: 0.05},
    "c": 0.08,
    "d": 0.90,
    "alpha": 0.05,
}
_CAUSE = tuple(range(7, 13))


def ar1(rng, n, phi, burn=200):
    shock = rng.normal(0.0, 1.0, n + burn)
    series = np.empty(n + burn)
    series[0] = shock[0]
    for index in range(1, n + burn):
        series[index] = phi * series[index - 1] + shock[index]
    return series[burn:]


def _synthetic_frame(values):
    index = pd.period_range("1990-01", periods=len(values), freq="M")
    return pd.Series(np.asarray(values, dtype=float), index=index)


def synthetic_pair_pvalues(y, x, h, ref_cache):
    effect = _synthetic_frame(y)
    cause = _synthetic_frame(x)
    rows = effect.index[GRANGER_P - 1: len(effect) - h]
    dependent, design, _kept = pair_design(effect, cause, h, rows, 1.0)
    hac = hac_wald_statsmodels(dependent, design, _CAUSE, nw_bandwidth(h))
    if primary_reference(h) == "wild_hc3":
        key = hashlib.sha256(np.ascontiguousarray(dependent).tobytes() + design.tobytes()).hexdigest()
        p_raw = wild_hc3_pvalue(dependent, design, _CAUSE, f"{key}|{h}")[1]
    else:
        p_raw = fixedb_pvalue(hac["wald"], int(hac["n_obs"]), nw_bandwidth(h), ref_cache)
    return float(p_raw), float(hac["p_F"])


def recovery_trial(seed, h, ref_cache, b=0.8):
    rng = np.random.default_rng(seed)
    x_full = ar1(rng, 122, 0.5)
    shock = ar1(rng, 120, 0.5)
    outcome = b * x_full[:-2] + shock
    cause = x_full[2:]
    forward = synthetic_pair_pvalues(outcome, cause, h, ref_cache)
    reverse = synthetic_pair_pvalues(cause, outcome, h, ref_cache)
    return forward[0], reverse[0], forward[1], reverse[1]


def null_size_trial(seed, h, ref_cache, phi=0.7):
    rng = np.random.default_rng(seed)
    cause = ar1(rng, 120, phi)
    effect = ar1(rng, 120, phi)
    p_raw, p_f = synthetic_pair_pvalues(effect, cause, h, ref_cache)
    return p_raw < SYNTHETIC_GATES["alpha"], p_f < SYNTHETIC_GATES["alpha"]


def bh_fdp_trial(seed, m=900, m1=50):
    rng = np.random.default_rng(seed)
    null_count = m - m1
    nulls = rng.uniform(size=null_count)
    signals = stats.norm.sf(rng.normal(3.0, 1.0, m1))
    p_values = np.concatenate([nulls, signals])
    reject, _adjusted = bh_select(p_values, BH_Q)
    discoveries = int(reject.sum())
    false_discoveries = int(reject[:null_count].sum())
    return false_discoveries / max(discoveries, 1)


def synthetic_economy(seed, n=120):
    rng = np.random.default_rng(seed)
    series_a = ar1(rng, n + 2, 0.5)
    series_c = ar1(rng, n + 2, 0.5)
    series_e = ar1(rng, n, 0.5)
    shock_b = ar1(rng, n, 0.5)
    shock_d = ar1(rng, n, 0.5)
    data = {
        "A": series_a[2:],
        "B": 0.8 * series_a[1:-1] + shock_b,
        "C": series_c[2:],
        "D": 0.8 * series_c[:-2] + shock_d,
        "E": series_e,
    }
    return data, {("A", "B"), ("C", "D")}


def economy_trial(seed, h, ref_cache):
    data, planted = synthetic_economy(seed)
    names = sorted(data)
    pairs = [(cause, effect) for cause in names for effect in names if cause != effect]
    p_values = np.array([
        synthetic_pair_pvalues(data[effect], data[cause], h, ref_cache)[0]
        for cause, effect in pairs
    ])
    reject, _adjusted = bh_select(p_values, BH_Q)
    edges = {pair for pair, keep in zip(pairs, reject) if keep}
    reverse = {(effect, cause) for cause, effect in planted}
    return planted <= edges and not (edges & reverse)


def _bound_period(month):
    if isinstance(month, pd.Period):
        return month
    return pd.Timestamp(month).to_period("M")


def perturb_history_after(hist, month, seed):
    rng = np.random.default_rng(seed)
    out = hist.copy()
    bound = _bound_period(month)
    if isinstance(out.index, pd.PeriodIndex):
        mask = out.index > bound
    else:
        mask = pd.PeriodIndex(pd.DatetimeIndex(out.index), freq="M") > bound
    n_rows = int(np.sum(mask))
    if n_rows:
        noise = np.exp(rng.normal(size=(n_rows, out.shape[1])))
        if not np.isfinite(noise).all() or not (noise > 0).all():
            raise AssertionError("history replacement is not finite and strictly positive")
        out.loc[mask, :] = noise
    return out


def perturb_events_after(events_by_series, asof, exclude, seed):
    rng = np.random.default_rng(seed)
    asof_stamp = pd.Timestamp(asof)
    if asof_stamp.tzinfo is not None:
        asof_stamp = asof_stamp.tz_convert("UTC").tz_localize(None)
    excluded = set(exclude)
    out = {}
    for series_id, frame in events_by_series.items():
        copy = frame.copy()
        if series_id not in excluded and "known_at" in copy.columns and "value" in copy.columns:
            known = pd.to_datetime(copy["known_at"])
            if getattr(known.dt, "tz", None) is not None:
                known = known.dt.tz_convert("UTC").dt.tz_localize(None)
            mask = known > asof_stamp
            n_rows = int(mask.sum())
            if n_rows:
                noise = np.exp(rng.normal(size=n_rows))
                if not np.isfinite(noise).all() or not (noise > 0).all():
                    raise AssertionError("event replacement is not finite and strictly positive")
                copy.loc[mask, "value"] = noise
        out[series_id] = copy
    return out


def t341_same_columns(left, right):
    keys = ["cause", "effect"]
    a = left.sort_values(keys, kind="mergesort").reset_index(drop=True)
    b = right.sort_values(keys, kind="mergesort").reset_index(drop=True)
    if not a[keys].equals(b[keys]):
        return False
    for column in ("stat", "p_raw", "p_F"):
        if not np.array_equal(
            a[column].to_numpy(dtype=float),
            b[column].to_numpy(dtype=float),
            equal_nan=True,
        ):
            return False
    return True


def fold_families(events_by_series, fold_id, folds_by_h):
    asof = folds_by_h[1][fold_id].test_start
    hist, flags = monthly_history_asof(
        events_by_series, asof, t311_policies, t311_first_vintages, fallback=True,
    )
    hist = hist.loc[:asof.to_period("M")]
    rep = represent_levels(hist, t311_policies)
    z = apply_arm1(rep, t311_flags)
    d = one_month_change(rep)
    proxy_flag = flags.groupby("series")["vintage_proxy"].any()
    proxy = set(proxy_flag.index[proxy_flag.astype(bool)])
    results_by_h = {
        h: run_granger_family(d, z, folds_by_h[h][fold_id], h, t312_nodes, t312_overlap, FIXEDB_REF)
        for h in HORIZONS
    }
    return results_by_h, z, proxy


def fold_graphs(families, fold_id, folds_by_h):
    results_by_h, z, proxy = families
    graphs = {}
    for h in HORIZONS:
        fold = folds_by_h[h][fold_id]
        results = results_by_h[h]
        raw, raw_record = raw_arm1_edgeset(results, fold, h, t312_nodes, t312_overlap)
        edgeset, record = final_arm1_graph(raw, raw_record, z, fold, h, t312_nodes, t312_overlap)
        graphs[h] = {
            "results": results,
            "edgeset": edgeset,
            "record": record,
            "z": z,
            "proxy": proxy,
        }
    return graphs


def build_fold_graphs(events_by_series, fold_id, folds_by_h):
    return fold_graphs(fold_families(events_by_series, fold_id, folds_by_h), fold_id, folds_by_h)


@contextlib.contextmanager
def stop_on_fixedb_miss(stop, where):
    try:
        yield
    except KeyError as exc:
        text = str(exc.args[0]) if exc.args else ""
        if not text.startswith("fixed-b key"):
            raise
        raise AssertionError(f"{stop} {where}: {text}") from None


def t341_leak_fold(fold_id):
    asof = t312_folds[1][fold_id].test_start
    hist, _flags = monthly_history_asof(
        t311_events_by_series, asof, t311_policies, t311_first_vintages, fallback=True,
    )
    hist = hist.loc[:asof.to_period("M")]
    # The base is the first build; t341-determinism checks that a rebuild reproduces it.
    base = {
        h: {"results": GRANGER_RESULTS[(fold_id, h)], "record": FINAL_EDGES[(fold_id, h)][1],
            "edgeset": FINAL_EDGES[(fold_id, h)][0]}
        for h in HORIZONS
    }
    proxy = t312_proxy_by_fold[fold_id]
    for h in HORIZONS:
        bound = t312_folds[h][fold_id].train_end + pd.offsets.MonthEnd(h)
        hist_a = perturb_history_after(hist, bound, 341000 + fold_id * 10 + h)
        rep_a = represent_levels(hist_a, t311_policies)
        z_a = apply_arm1(rep_a, t311_flags)
        d_a = one_month_change(rep_a)
        fold = t312_folds[h][fold_id]
        with stop_on_fixedb_miss("STOP-341-LEAK", f"history fold {fold_id} h {h}"):
            results_a = run_granger_family(d_a, z_a, fold, h, t312_nodes, t312_overlap, FIXEDB_REF)
        raw_a, raw_rec_a = raw_arm1_edgeset(results_a, fold, h, t312_nodes, t312_overlap)
        final_a, rec_a = final_arm1_graph(raw_a, raw_rec_a, z_a, fold, h, t312_nodes, t312_overlap)
        base_item = base[h]
        if not t341_same_columns(base_item["results"], results_a):
            raise AssertionError(f"STOP-341-LEAK history fold {fold_id} h {h}")
        if sorted(final_a.edges) != sorted(base_item["edgeset"].edges):
            raise AssertionError(f"STOP-341-LEAK history edges fold {fold_id} h {h}")
        if bool(rec_a["fallback"]) != bool(base_item["record"]["fallback"]):
            raise AssertionError(f"STOP-341-LEAK history fallback fold {fold_id} h {h}")
    events_b = perturb_events_after(t311_events_by_series, asof, proxy, 441000 + fold_id)
    with stop_on_fixedb_miss("STOP-341-LEAK", f"events fold {fold_id}"):
        rebuilt_b = build_fold_graphs(events_b, fold_id, t312_folds)
    for h in HORIZONS:
        if not t341_same_columns(base[h]["results"], rebuilt_b[h]["results"]):
            raise AssertionError(f"STOP-341-LEAK events fold {fold_id} h {h}")
        if sorted(rebuilt_b[h]["edgeset"].edges) != sorted(base[h]["edgeset"].edges):
            raise AssertionError(f"STOP-341-LEAK events edges fold {fold_id} h {h}")
        if bool(rebuilt_b[h]["record"]["fallback"]) != bool(base[h]["record"]["fallback"]):
            raise AssertionError(f"STOP-341-LEAK events fallback fold {fold_id} h {h}")
    return sorted(proxy)


def t341_second_build(fold_ids, workers):
    def families(fold_id):
        return fold_families(t311_events_by_series, fold_id, t312_folds)

    with stop_on_fixedb_miss("STOP-341-DET", "second build"):
        built = parallel_map(families, fold_ids, workers)
    edges = {}
    tables = {}
    for fold_id, family in zip(fold_ids, built, strict=True):
        for h, item in fold_graphs(family, fold_id, t312_folds).items():
            edges[(fold_id, h)] = (item["edgeset"], item["record"])
            tables[(fold_id, h)] = item["results"]
    return edges, tables


def t341_assert_same_build(edges_1, tables_1, edges_2, tables_2):
    digest_1, digest_2 = edges_digest(edges_1), edges_digest(edges_2)
    print("t341_digest", digest_1)
    print("t341_second_digest", digest_2)
    if digest_1 != digest_2:
        raise AssertionError("STOP-341-DET digests differ")
    tables_1_digest, tables_2_digest = tables_digest(tables_1), tables_digest(tables_2)
    print("t341_tables_digest", tables_1_digest)
    print("t341_second_tables_digest", tables_2_digest)
    if tables_1_digest != tables_2_digest:
        raise AssertionError("STOP-341-DET tables_digest differs")


def t341_serial_control(results, fold_ids):
    keys = [(fold_id, h) for fold_id in fold_ids for h in HORIZONS]
    redone = dict(zip(keys, parallel_map(t312_family, keys, 1), strict=True))
    if tables_digest(redone) != tables_digest({key: results[key] for key in keys}):
        raise AssertionError(f"STOP-341-DET in-process rebuild of folds {list(fold_ids)} differs from the workers'")


def synthetic_keys():
    recorder = KeyRecorder()
    for h in (1, 6):
        recovery_trial(0, h, recorder)
    for h in HORIZONS:
        null_size_trial(0, h, recorder)
    economy_trial(0, 1, recorder)
    return recorder.keys


def synthetic_tasks(chunk=100):
    tasks = [("recovery", h, lo, lo + chunk) for h in (1, 6) for lo in range(0, 100, chunk)]
    tasks += [("null", h, lo, lo + chunk) for h in HORIZONS for lo in range(0, 2000, chunk)]
    tasks += [("fdp", 0, lo, lo + chunk) for lo in range(0, 200, chunk)]
    tasks += [("economy", 1, lo, lo + chunk) for lo in range(0, 100, chunk)]
    return tasks


def synthetic_chunk(task):
    kind, h, lo, hi = task
    seeds = range(lo, hi)
    if kind == "recovery":
        return [recovery_trial(seed, h, FIXEDB_REF) for seed in seeds]
    if kind == "null":
        return [null_size_trial(seed, h, FIXEDB_REF) for seed in seeds]
    if kind == "economy":
        return [economy_trial(seed, h, FIXEDB_REF) for seed in seeds]
    if kind == "fdp":
        return [bh_fdp_trial(seed) for seed in seeds]
    raise ValueError(f"unknown synthetic task kind {kind!r}")


def synthetic_trials(tasks, outputs):
    trials = {}
    for (kind, h, _lo, _hi), output in zip(tasks, outputs, strict=True):
        trials.setdefault((kind, h), []).extend(output)
    return trials


def edges_canonical(final_edges):
    rows = []
    for fold_id, h in sorted(final_edges):
        edgeset, record = final_edges[(fold_id, h)]
        edges = sorted((str(cause), str(effect)) for cause, effect in edgeset.edges)
        rows.append({
            "edges": edges,
            "fallback": bool(record["fallback"]),
            "fold_id": int(fold_id),
            "h": int(h),
        })
    return json.dumps(rows, sort_keys=True, separators=(",", ":"))


def edges_digest(final_edges):
    return hashlib.sha256(edges_canonical(final_edges).encode("utf-8")).hexdigest()


def build_edge_cache(folds_by_h, final_edges, granger_results, overlap_pairs, nodes):
    cache = {}
    for fold_id, h in final_edges:
        edgeset, record = final_edges[(fold_id, h)]
        family, _excluded = candidate_pairs(nodes, overlap_pairs)
        cache[(fold_id, h)] = {
            "fold": folds_by_h[h][fold_id],
            "edgeset": edgeset,
            "record": record,
            "family": family,
            "results": granger_results[(fold_id, h)],
        }
    return cache


def edge_cache_get(cache, fold_id, h):
    return cache[(fold_id, h)]


def edge_cache_family(cache, fold_id, h):
    return edge_cache_get(cache, fold_id, h)["family"]


def edge_cache_coverage(cache):
    rows = []
    for fold_id, h in sorted(cache):
        record = cache[(fold_id, h)]["record"]
        rows.append({
            "fold_id": int(fold_id),
            "h": int(h),
            "N": int(record["N"]),
            "arm": "arm1",
        })
    return pd.DataFrame(rows)


# In[ ]:


# 3.4.1-exec synthetic acceptance, invariants, leakage, determinism, cache
import multiprocessing
import time

from abacus_core.model.graph_parallel import (
    build_fixedb_refs, environment_record, fixedb_digest, graph_wall, parallel_map, pass2_plan, tables_digest,
)

t341_clock = time.perf_counter()

t341_staging_a = {1: (1.00, 0.07), 6: (0.74, 0.05)}
t341_staging_b = {1: 0.056, 3: 0.0725, 6: 0.054, 12: 0.035}
t341_staging_c = 0.0495
t341_staging_d = 0.97


# t341-synthetic
FIXEDB_REF = build_fixedb_refs(synthetic_keys(), fixedb_reference, GRAPH_WORKERS, FIXEDB_REF)
t341_tasks = synthetic_tasks()
with stop_on_fixedb_miss("STOP-341-SYN", "synthetic stage"):
    t341_trials_by = synthetic_trials(t341_tasks, parallel_map(synthetic_chunk, t341_tasks, GRAPH_WORKERS))
t341_clock = graph_wall("synthetic", t341_clock)
for t341_h in (1, 6):
    t341_trials = t341_trials_by[("recovery", t341_h)]
    t341_xy = float(np.mean([trial[0] < SYNTHETIC_GATES["alpha"] for trial in t341_trials]))
    t341_yx = float(np.mean([trial[1] < SYNTHETIC_GATES["alpha"] for trial in t341_trials]))
    t341_f_xy = float(np.mean([trial[2] < SYNTHETIC_GATES["alpha"] for trial in t341_trials]))
    t341_f_yx = float(np.mean([trial[3] < SYNTHETIC_GATES["alpha"] for trial in t341_trials]))
    t341_gate = SYNTHETIC_GATES["a"][t341_h]
    t341_stage = t341_staging_a[t341_h]
    print(
        f"t341_a h {t341_h} primary {t341_xy:.2f} {t341_yx:.2f} "
        f"hacF {t341_f_xy:.2f} {t341_f_yx:.2f} staging {t341_stage[0]:.2f} {t341_stage[1]:.2f} "
        f"match {round(t341_xy, 2) == t341_stage[0] and round(t341_yx, 2) == t341_stage[1]}"
    )
    if not (t341_xy >= t341_gate["xy_min"] and t341_yx <= t341_gate["yx_max"]):
        raise AssertionError("STOP-341-SYN recovery gate failed")

t341_b_rates = {}
for t341_h in HORIZONS:
    t341_nulls = t341_trials_by[("null", t341_h)]
    t341_primary = float(np.mean([trial[0] for trial in t341_nulls]))
    t341_hac = float(np.mean([trial[1] for trial in t341_nulls]))
    t341_b_rates[t341_h] = (t341_primary, t341_hac)
    t341_stage = t341_staging_b[t341_h]
    print(
        f"t341_b h {t341_h} primary {t341_primary:.4f} hacF {t341_hac:.4f} "
        f"staging {t341_stage:.4f} match {round(t341_primary, 4) == t341_stage}"
    )
    if not (t341_primary <= SYNTHETIC_GATES["b"][t341_h] and t341_primary < t341_hac):
        raise AssertionError("STOP-341-SYN size gate failed")

t341_fdp = float(np.mean(t341_trials_by[("fdp", 0)]))
print(
    f"t341_c fdp {t341_fdp:.4f} staging {t341_staging_c:.4f} "
    f"match {round(t341_fdp, 4) == t341_staging_c}"
)
if t341_fdp > SYNTHETIC_GATES["c"]:
    raise AssertionError("STOP-341-SYN BH gate failed")

t341_success = float(np.mean(t341_trials_by[("economy", 1)]))
print(
    f"t341_d success {t341_success:.2f} staging {t341_staging_d:.2f} "
    f"match {round(t341_success, 2) == t341_staging_d}"
)
if t341_success < SYNTHETIC_GATES["d"]:
    raise AssertionError("STOP-341-SYN economy gate failed")
print("t341_synthetic_ok")

# t341-invariants
assert_invariant_10(records)
t341_flags_digest = flags_digest(t311_flags)
assert {t341_record["flags_digest"] for t341_record in records} == {t341_flags_digest}
print("t341_flags_digest", t341_flags_digest)

t341_overlap_cache = build_edge_cache(
    t312_folds, FINAL_EDGES, GRANGER_RESULTS, t312_overlap, t312_nodes,
)
assert_no_overlap_anywhere(t341_overlap_cache, t312_overlap)
t341_bad_key = (0, 1)
t341_bad_results = GRANGER_RESULTS[t341_bad_key].copy()
t341_overlap_cause, t341_overlap_effect = t312_overlap[0]
t341_tested_index = t341_bad_results.index[t341_bad_results["status"] == "tested"][0]
t341_bad_results.loc[t341_tested_index, "cause"] = t341_overlap_cause
t341_bad_results.loc[t341_tested_index, "effect"] = t341_overlap_effect
t341_bad_cache = dict(t341_overlap_cache)
t341_bad_entry = dict(t341_overlap_cache[t341_bad_key])
t341_bad_entry["results"] = t341_bad_results
t341_bad_cache[t341_bad_key] = t341_bad_entry
t341_overlap_raised = False
try:
    assert_no_overlap_anywhere(t341_bad_cache, t312_overlap)
except ContractViolation:
    t341_overlap_raised = True
assert t341_overlap_raised
print("t341_invariants_ok")

# t341-leak
for t341_fold_id, t341_proxy in enumerate(parallel_map(t341_leak_fold, range(len(FOLD_ASOF)), GRAPH_WORKERS)):
    print("t341_proxy", t341_fold_id, t341_proxy)
t341_clock = graph_wall("leak", t341_clock)
print("t341_leak_ok")

# t341-determinism
t341_pass2_ids, t341_pass2_workers = pass2_plan(len(FOLD_ASOF), GRAPH_WORKERS)
print(f"t341_pass2 order=reversed workers={t341_pass2_workers}")
t341_second, t341_second_tables = t341_second_build(t341_pass2_ids, t341_pass2_workers)
t341_assert_same_build(FINAL_EDGES, GRANGER_RESULTS, t341_second, t341_second_tables)
t341_digest = edges_digest(FINAL_EDGES)
t341_second_digest = edges_digest(t341_second)
t341_clock = graph_wall("pass2", t341_clock)
t341_serial_control(GRANGER_RESULTS, (0, len(FOLD_ASOF) // 2, len(FOLD_ASOF) - 1))
EDGES_DIGEST = "ad3da7a483c2738af48bbbed962195c94a774434db8116bbf19ac43c7013c353"
assert edges_digest(FINAL_EDGES) == EDGES_DIGEST
for t341_h in HORIZONS:
    t341_counts = [len(FINAL_EDGES[(t341_fold_id, t341_h)][0].edges) for t341_fold_id in range(len(FOLD_ASOF))]
    t341_fallbacks = sum(bool(FINAL_EDGES[(t341_fold_id, t341_h)][1]["fallback"]) for t341_fold_id in range(len(FOLD_ASOF)))
    print(
        f"t341_summary h {t341_h} edges {min(t341_counts)} {max(t341_counts)} "
        f"fallbacks {t341_fallbacks}"
    )
t341_tampered = dict(t341_second)
t341_tamper_es, t341_tamper_rec = t341_tampered[(0, 1)]
t341_tamper_edges = list(t341_tamper_es.edges)
if t341_tamper_edges:
    t341_tamper_edges = t341_tamper_edges[:-1]
else:
    t341_tamper_edges = [("CPIAUCNS", "FEDFUNDS")]
t341_tampered[(0, 1)] = (
    EdgeSet(
        fold=t341_tamper_es.fold,
        edges=t341_tamper_edges,
        estimator=t341_tamper_es.estimator,
        arm=t341_tamper_es.arm,
        lag_order=t341_tamper_es.lag_order,
        estimation_start=t341_tamper_es.estimation_start,
        estimation_end=t341_tamper_es.estimation_end,
        horizon=t341_tamper_es.horizon,
        statistic={pair: t341_tamper_es.statistic[pair] for pair in t341_tamper_edges if pair in t341_tamper_es.statistic},
        p_value={pair: t341_tamper_es.p_value[pair] for pair in t341_tamper_edges if pair in t341_tamper_es.p_value},
        excluded_pairs=t341_tamper_es.excluded_pairs,
    ),
    t341_tamper_rec,
)
print("t341_tamper_differs", edges_digest(t341_tampered) != t341_second_digest)
assert edges_digest(t341_tampered) != t341_second_digest
print("t341_determinism_ok")

# t341-cache
EDGE_CACHE = build_edge_cache(t312_folds, FINAL_EDGES, GRANGER_RESULTS, t312_overlap, t312_nodes)
t341_coverage = edge_cache_coverage(EDGE_CACHE)
print(t341_coverage.to_string(index=False))
assert len(t341_coverage) == 416
assert set(t341_coverage["N"]) == {30}
assert set(t341_coverage["arm"]) == {"arm1"}
assert set(t341_coverage["h"]) == set(HORIZONS)
t341_cache_raised = False
try:
    edge_cache_get(EDGE_CACHE, len(FOLD_ASOF), 6)
except KeyError:
    t341_cache_raised = True
assert t341_cache_raised
print("t341_cache_ok")

# D-082 diagnostics: printed beside the pinned EDGES_DIGEST, never pinned themselves
FIXEDB_DIGEST = fixedb_digest(FIXEDB_REF)
TABLES_DIGEST = tables_digest(GRANGER_RESULTS)
print("FIXEDB_DIGEST", FIXEDB_DIGEST)
print("TABLES_DIGEST", TABLES_DIGEST)
print("environment_record", json.dumps(environment_record(), sort_keys=True))
assert not multiprocessing.active_children()
t312_threads.restore_original_limits()


# In[ ]:


# inv911-defs one origin's publication-lag check, the task body inv911-run fans out
from abacus_core.model.invariants import assert_publication_lags


def inv911_check(inv911_origin):
    """The exceptions observed at one origin; reads inv911_lags and inv911_exceptions set by inv911-run."""
    inv911_history, _ = monthly_history_asof(
        t311_events_by_series, inv911_origin, t311_policies, t311_first_vintages, fallback=True,
    )
    assert set(inv911_lags) <= set(inv911_history.columns)
    return assert_publication_lags(inv911_history, inv911_origin, inv911_lags, inv911_exceptions)


# In[ ]:


# inv911-run publication lags and construction overlap, checked before any model is built
import time

from abacus_core.model.graph_parallel import graph_wall, parallel_map

inv911_nodes = {t311_frozen["node_set"]["target"], *t311_frozen["node_set"]["predictors"]}
inv911_lags = {
    inv911_series: int(inv911_spec["publication_lag_months"])
    for inv911_series, inv911_spec in t311_frozen["series"].items()
}
assert len(inv911_nodes) == 30
assert set(inv911_lags) == set(t312_nodes) == inv911_nodes

inv911_frozen = t311_frozen["invariant9"]
inv911_records = inv911_frozen["exceptions"]
assert len(inv911_records) == inv911_frozen["exception_count"] == 106
inv911_exceptions = {
    (inv911_rec["series"], inv911_rec["origin"]): (inv911_rec["last_ref"], inv911_rec["expected"])
    for inv911_rec in inv911_records
}
assert len(inv911_exceptions) == len(inv911_records)

assert_no_overlap_anywhere(EDGE_CACHE, t312_overlap)

inv911_clock = time.perf_counter()
inv911_origins = [pd.Timestamp(month_ends[inv911_pos]) for inv911_fold in t312_folds[1] for inv911_pos in inv911_fold.test_positions]
inv911_used = set().union(*parallel_map(inv911_check, inv911_origins, GRAPH_WORKERS))
graph_wall("inv911", inv911_clock)

assert pd.DatetimeIndex(inv911_origins).equals(pd.date_range("2000-01-31", "2025-12-31", freq="ME"))
inv911_stamps = {inv911_o.strftime("%Y-%m-%d") for inv911_o in inv911_origins}
inv911_expected = {inv911_key for inv911_key in inv911_exceptions if inv911_key[1] in inv911_stamps}
assert inv911_used == inv911_expected
print("inv911_ok", len(inv911_origins), len(inv911_used))


# ## Phase 4 · Step 4.1 · Task 4.1.3 — Phase 3 adjacency as edge_index (arm × h × fold × N)
# 
# Every graph in the Phase 3 edge cache becomes one `EdgeIndex`: `edge_index` of
# shape `[2, E]` with row 0 the source (cause) and row 1 the target (effect), so
# messages flow from predictor to predicted (D-027, D-041). The store is keyed by
# arm × h × fold × N. The Phase 3 cache is keyed by fold and horizon and holds
# one arm, so a later arm's graphs arrive in a cache of their own: build its
# store with the same function and merge the two, which the arm in the key allows.

# In[ ]:


# 4.1.3-defs edge_index store keyed by arm x h x fold x N
import hashlib
import json

import torch

from abacus_core.model.edges import EdgeKey, build_edge_index


def build_edge_index_store(cache, nodes):
    """One EdgeIndex per cached graph. Reads only through edge_cache_get (D-033)."""
    store = {}
    for fold_id, h in sorted(cache):
        entry = edge_cache_get(cache, fold_id, h)
        record = entry["record"]
        if tuple(record["node_set"]) != tuple(nodes):
            raise AssertionError(f"fold {fold_id} h={h}: node set differs from the frozen order")
        built = build_edge_index(entry["edgeset"], nodes, weights=record["weight"])
        if built.key != EdgeKey(entry["edgeset"].arm, h, fold_id, len(nodes)):
            raise AssertionError(f"fold {fold_id} h={h}: key {built.key} does not match the cache key")
        if built.key in store:
            raise AssertionError(f"duplicate edge_index key {built.key}")
        store[built.key] = built
    return store


def edge_index_digest(store):
    """SHA-256 over every tensor and the node order, so any difference shows."""
    payload = [
        [list(key), list(built.node_ids), built.edge_index.tolist(), built.edge_type.tolist(),
         [float(weight).hex() for weight in built.edge_weight.tolist()]]
        for key, built in sorted(store.items())
    ]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


# In[ ]:


# 4.1.3-run build and check every cached graph
EDGE_INDEX = build_edge_index_store(EDGE_CACHE, t312_nodes)
assert len(EDGE_INDEX) == len(EDGE_CACHE)
assert sum(key.arm == "arm1" for key in EDGE_INDEX) == 416            # Arm 1: 104 folds x 4 horizons
assert len(t312_overlap) == 5

t413_overlap = {tuple(sorted(pair)) for pair in t312_overlap}
t413_rows = []
for (t413_fold_id, t413_h), t413_entry in sorted(EDGE_CACHE.items()):
    t413_built = EDGE_INDEX[EdgeKey(t413_entry["edgeset"].arm, t413_h, t413_fold_id, len(t312_nodes))]
    t413_edges = t413_entry["edgeset"].edges
    t413_weight = t413_entry["record"]["weight"]
    t413_pairs = [(t312_nodes[s], t312_nodes[t]) for s, t in t413_built.edge_index.t().tolist()]
    assert sorted(t413_pairs) == sorted(t413_edges)                    # same edges, source -> target (D-027)
    assert not any(tuple(sorted(pair)) in t413_overlap for pair in t413_pairs)   # Invariant 11 survives
    assert bool(torch.isfinite(t413_built.edge_weight).all()) and bool((t413_built.edge_weight >= 0).all())
    assert t413_built.edge_weight.tolist() == [                        # each weight stayed with its edge
        float(torch.tensor(t413_weight[pair], dtype=torch.float32)) for pair in t413_pairs
    ]
    assert set(t413_built.edge_type.tolist()) <= {0}                   # macro -> macro only in V1
    t413_rows.append({
        "fold_id": t413_fold_id, "h": t413_h, "E": len(t413_edges),
        "fallback": bool(t413_entry["record"]["fallback"]),
    })

# Determinism (Invariant 6): a second build gives the same tensors, weights included.
assert edge_index_digest(EDGE_INDEX) == edge_index_digest(build_edge_index_store(EDGE_CACHE, t312_nodes))
t413_table = pd.DataFrame(t413_rows)
print(t413_table.groupby("h")["E"].describe()[["min", "50%", "max"]].to_string())
print("fallback graphs", int(t413_table["fallback"].sum()), "of", len(t413_table))
print("edge_index graphs", len(EDGE_INDEX), "digest", edge_index_digest(EDGE_INDEX))


# ## Phase 4 · Step 4.2 · Task 4.2.3 — Real-data dry run (one fold, h = 6)
# 
# Real macro data through one real fold and the causal TCN with a pass-through
# decoder. It confirms the tensors satisfy the Panel and Fold contracts and that
# Invariants 1–3 hold on real data. It does not fit a model and says nothing about
# forecast quality: no R-GAT, no edges, no baselines (Build Plan v10.3, Section 4).
# 
# Every origin, training and test alike, reads the panel built from the history
# as known at that origin (PR-3.3, PR-19.12, D-044), so a training window carries
# the same ragged publication-lag edge a test window does. One exception is
# deliberate and counted below: under DU-001 a series whose first archived
# vintage is later than the origin uses its oldest-vintage proxy, so those values
# carry a later publication date, in some cases years after the fold's test quarter.
# PR-19.12 exempts exactly those values, logged `vintage_proxy=True`, so Invariant
# 12 holds as written and is asserted for every other series.

# In[ ]:


# 4.2.3-run real-data dry run: one real fold, h = 6, causal TCN with a pass-through decoder
import torch
from torch.utils.data import DataLoader

from abacus_core.experiment_contracts import (
    assert_embargo_sufficient, assert_purge_matches_horizon, last_label_eligible_origin,
)
from abacus_core.model.dataset import WindowDataset
from abacus_core.model.invariants import assert_no_future_dependence
from abacus_core.model.tcn import HIDDEN_WIDTH, CausalTCN
from abacus_core.model.tensors import FEATURE_NAMES, OBSERVED, build_panel_tensor, fit_node_scaler
from abacus_core.model.tensors import fourier2 as t423_model_fourier2

T423_H = 6
T423_FOLD_ID = 0
T423_SEED = 0
# Pre-registration Part C.2, "Fourier as node feature?" = No. Every other node,
# CPI included, carries Fourier-2 node features (PR-6.3, D-042).
T423_NON_SEASONAL = frozenset({
    "MEDCPIM158SFRBCLE", "TRMMEANCPIM158SFRBCLE", "CORESTICKM159SFRBATL",
    "DCOILWTICO", "FEDFUNDS", "GS10", "MICH", "NFCI",
})
assert T423_NON_SEASONAL <= set(t312_nodes)
t423_seasonal = frozenset(t312_nodes) - T423_NON_SEASONAL
assert len(t423_seasonal) == 22
assert t312_nodes[0] == "CPIAUCNS"

t423_fold = t312_folds[T423_H][T423_FOLD_ID]
t423_grid = pd.PeriodIndex(t423_fold.month_ends, freq="M")
assert np.array_equal(t423_model_fourier2(t423_grid), fourier2(t423_grid))   # one Fourier definition

# ---- Invariant 3 (PR-19.3) on the real fold
assert_embargo_sufficient(t423_fold, T423_H)
assert_purge_matches_horizon(t423_fold, T423_H)
t423_last_origin = last_label_eligible_origin(t423_fold, T423_H)
t423_train = [p for p in t423_fold.train_positions if t423_fold.month_ends[p] <= t423_last_origin]
t423_test = list(t423_fold.test_positions)
assert len(t423_train) == 109                                          # PR-3.6 at h = 6
assert t423_train == list(t423_fold.train_positions)                   # nothing was filtered away to get there
assert not set(t423_train) & (set(t423_fold.purge_positions) | set(t423_fold.embargo_positions) | set(t423_test))
assert max(t423_train) + T423_H < min(t423_fold.embargo_positions)     # no label window reaches the embargo
assert max(t423_fold.embargo_positions) < min(t423_test)               # the embargo sits wholly before the test block
print("invariant_3 pass: train origins", len(t423_train), "test origins", len(t423_test))


# ---- real panels: every origin reads the history as known at that origin
def t423_frame(asof, transform=None):
    """Transformed history as known at ``asof``, and the series DU-001 proxied to build it.

    ``transform`` defaults to Arm 1's applicator; Arm 2 passes its own, so one frame
    builder serves both arms and neither transform is applied twice.
    """
    history, flags = monthly_history_asof(
        t311_events_by_series, asof, t311_policies, t311_first_vintages, fallback=True,
    )
    history = history.loc[:asof.to_period("M")]
    levels = represent_levels(history, t311_policies)
    transformed = apply_arm1(levels, t311_flags) if transform is None else transform(levels)
    proxied = flags.groupby("series")["vintage_proxy"].any() if len(flags) else pd.Series(dtype=bool)
    return transformed.reindex(t423_grid)[t312_nodes], sorted(proxied.index[proxied.to_numpy(dtype=bool)])


# The scaler is part of the fold's fit: training rows of the history as known
# at the fold's first test origin (D-022), which every test origin may see.
t423_scaler = fit_node_scaler(t423_frame(t423_fold.test_start)[0], t312_nodes, t423_fold.train_positions)
t423_panels = {}
t423_proxied = {}
for t423_p in t423_train + t423_test:
    t423_origin_frame, t423_proxied[t423_p] = t423_frame(t423_fold.month_ends[t423_p])
    t423_panels[t423_p] = build_panel_tensor(t423_origin_frame, t312_nodes, t423_seasonal, t423_scaler)
for t423_p, t423_panel in t423_panels.items():
    assert not bool(t423_panel.features[t423_p + 1:, :, OBSERVED].any())   # no month after the origin
for t423_p in t423_test:
    assert bool(t423_panels[t423_p].features[:, :, OBSERVED].any())        # and it is not empty
# The panels really differ by origin: a later origin has seen more months.
assert (int(t423_panels[t423_test[-1]].features[:, :, OBSERVED].sum())
        > int(t423_panels[t423_train[0]].features[:, :, OBSERVED].sum()))
print("panels", len(t423_panels), "one per origin; no panel observes a month after its own origin")
# Invariant 12 scope. select_versions_asof keeps known_at <= origin for every series
# that has a vintage by then; DU-001 proxies the rest from their oldest vintage, which
# is dated later. That is a recorded design update, so it is counted here, not hidden.
t423_proxy_counts = [len(t423_proxied[p]) for p in t423_train + t423_test]
print("du001 proxied series per origin: min", min(t423_proxy_counts), "max", max(t423_proxy_counts),
      "of 30; at the first test origin:", len(t423_proxied[t423_test[0]]))

t423_target_frame = cpi_pi_target_frames[T423_H]
assert list(pd.DatetimeIndex(t423_target_frame["origin"])) == list(t423_fold.month_ends)
t423_y = t423_target_frame["target_value"].to_numpy(dtype=float)
t423_targets = torch.tensor(t423_y)
assert np.isfinite(t423_y[t423_train]).all() and np.isfinite(t423_y[t423_test]).all()
t423_known_at = pd.DatetimeIndex(t423_target_frame["target_known_at"])
# Every training label was published before the fold's first test origin.
assert bool((t423_known_at[t423_train] <= t423_fold.test_start).all())

torch.manual_seed(T423_SEED)
t423_encoder = CausalTCN(in_features=len(FEATURE_NAMES), horizon=T423_H)
t423_lookback = t423_encoder.receptive_field                           # 31 months, the PR-3.7 maximum
t423_train_set = WindowDataset([(t423_panels[p], p) for p in t423_train], t423_targets, t423_lookback)
t423_test_set = WindowDataset([(t423_panels[p], p) for p in t423_test], t423_targets, t423_lookback)
t423_train_batch = next(iter(DataLoader(t423_train_set, batch_size=len(t423_train_set), shuffle=False)))
t423_test_batch = next(iter(DataLoader(t423_test_set, batch_size=len(t423_test_set), shuffle=False)))
assert tuple(t423_train_batch.x.shape) == (109, 31, 30, len(FEATURE_NAMES))
assert tuple(t423_test_batch.x.shape) == (TEST_MONTHS, 31, 30, len(FEATURE_NAMES))
assert bool(t423_train_batch.y_mask.all()) and bool(t423_test_batch.y_mask.all())
assert bool(torch.isfinite(t423_train_batch.x).all()) and bool(torch.isfinite(t423_test_batch.x).all())
assert bool(t423_test_batch.node_present.any(dim=1).all())
print("panel/fold contracts pass: train", tuple(t423_train_batch.x.shape), "test", tuple(t423_test_batch.x.shape))
# PR-4.4 node presence. Early training origins sit at the start of the 1990 grid,
# so their windows are mostly left padding and few nodes have any history yet.
t423_present = t423_train_batch.node_present.sum(dim=1)
print("nodes present per training window: min", int(t423_present.min()), "median", int(t423_present.median()),
      "max", int(t423_present.max()), "of 30; windows with all 30 present",
      int((t423_present == 30).sum()), "of", len(t423_train))
print("nodes present per test window: min", int(t423_test_batch.node_present.sum(dim=1).min()), "of 30")

# ---- Invariant 2 (PR-19.2) on real tensors, with the same assertion CI runs
assert_no_future_dependence(t423_encoder, t423_train_batch.x)
assert_no_future_dependence(t423_encoder, t423_test_batch.x)
print("invariant_2 pass: encoder output is bit-identical under future perturbation")

# ---- pass-through decoder: the CPI node's encoding at the origin, through one linear layer
t423_readout = torch.nn.Linear(HIDDEN_WIDTH, 1)


def t423_forward(batch):
    return t423_readout(t423_encoder(batch.x)[:, -1, 0]).squeeze(-1)


t423_loss = ((t423_forward(t423_train_batch) - t423_train_batch.y) ** 2)[t423_train_batch.y_mask].mean()
t423_loss.backward()
assert bool(torch.isfinite(t423_loss))
assert all(
    parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
    for parameter in t423_encoder.parameters()
)
with torch.no_grad():
    t423_test_prediction = t423_forward(t423_test_batch)
assert tuple(t423_test_prediction.shape) == (TEST_MONTHS,) and bool(torch.isfinite(t423_test_prediction).all())
print("end-to-end pass: one forward and one backward pass, loss", round(t423_loss.item(), 4))

# ---- Invariant 1 (PR-19.1, Amendment 3 item 12): the scorer returns 1.000 in sample
# Item 12 replaced Amendment 2's 0.8 to 1.3 band, which measured the economy and not the
# code: the median out-of-sample ratio on validation folds at h = 6 is 1.97 under
# quarterly re-estimation. The row reads (a) the MASE scorer, applied to the
# matched-horizon random walk over each fold's own training window, returns 1.000 to
# floating-point tolerance on every fold and every horizon; (b) on synthetic data without
# regime change the out-of-sample MASE averages 1.000 within a simulated tolerance;
# (c) real-data out-of-sample MASE is reported per fold and not asserted. (a) now calls
# Task 6b.1.1's own `abacus_core.evaluation` scorer directly instead of a one-off copy of
# the same arithmetic, on this cell's one real fold and horizon; the "every fold and every
# horizon" half of (a) is verified separately, on synthetic data, by
# `tests/shared/test_evaluation.py` (416 fold/horizon combinations), since this dry run's
# own panels and tensors stay deliberately scoped to one fold (D-047). (b)'s synthetic
# Monte Carlo tolerance band is `Pr191bMonteCarloToleranceTests` in the same file (D-091);
# this cell reports (c). The walk repeats the latest h-month change already PUBLISHED at the
# origin, by its actual publication date, not by a nominal lag (D-043). A nominal one-month
# lag is wrong when a release slips: December 1995 CPI came out on 1996-02-02.
from abacus_core.evaluation import mase_denominator, mase_score


def t423_rw_source(position):
    """Latest origin q <= position - h whose label was published by this origin."""
    origin = t423_fold.month_ends[position]
    for q in range(position - T423_H, -1, -1):
        if np.isfinite(t423_y[q]) and t423_known_at[q] <= origin:
            return q
    return None


t423_rw_frame = pd.DataFrame({
    "fold_id": t423_fold.fold_id,
    "h": T423_H,
    "origin": t423_fold.month_ends,
    "target_value": t423_y,
    "target_known_at": t423_known_at,
    "rw_forecast": [
        t423_y[source] if (source := t423_rw_source(p)) is not None else np.nan
        for p in range(len(t423_fold.month_ends))
    ],
})
t423_train_used = [(p, q) for p in t423_train if (q := t423_rw_source(p)) is not None]
t423_test_used = [(p, q) for p in t423_test if (q := t423_rw_source(p)) is not None]
assert all(t423_known_at[q] <= t423_fold.month_ends[p] for p, q in t423_train_used + t423_test_used)   # nothing unpublished
assert len(t423_test_used) == len(t423_test) and len(t423_train_used) >= 90
# (a) PR-15.1's in-sample-per-fold denominator, scored against the walk that defines it, via
# Task 6b.1.1's own scorer (`tests/shared/test_evaluation.py` pins its arithmetic directly)
# rather than a second, one-off copy of the same identity.
t423_rw_scale = mase_denominator(t423_rw_frame, t423_fold, T423_H, forecast_column="rw_forecast")
t423_denominators = {(t423_fold.fold_id, T423_H): t423_rw_scale}   # Task 6b.1.1: keyed by (fold_id, h), not fold_id alone
t423_invariant_1 = mase_score(
    t423_rw_frame.iloc[t423_train], t423_denominators, forecast_column="rw_forecast",
).mean
assert abs(t423_invariant_1 - 1.0) <= 1e-12, t423_invariant_1
# (c) reported, never asserted: the ratio is a property of the economy, not of the code.
t423_oos_ratio = mase_score(
    t423_rw_frame.iloc[t423_test], t423_denominators, forecast_column="rw_forecast",
).mean
t423_slipped = sum(p - q > T423_H + 1 for p, q in t423_train_used + t423_test_used)
print("invariant_1 (a) in-sample MASE", format(t423_invariant_1, ".12f"),
      "; (c) out-of-sample ratio", round(t423_oos_ratio, 4), "reported, not asserted;",
      "training origins scored", len(t423_train_used), "of", len(t423_train),
      "; origins where a late release pushed the walk back", t423_slipped)
print("4.2.3 real-data dry run: PASS (Invariants 1, 2 and 3 on fold", T423_FOLD_ID, "at h =", T423_H,
      "; Invariant 12 holds with PR-19.12's proxy carve-out, see the proxy count above)")


# ## Phase 4 · Step 4.2 · Task 4.2.4 — R-GAT on the real macro→macro graph
# 
# Two relation-specific graph-attention layers on the causal encoder's output, using
# fold 0's h = 6 Granger graph from the adjacency store. Edges are binary (D-050),
# attention is normalised within each relation (D-051), and the graph runs on every
# time step, so it mixes nodes but never months (D-052). This checks shapes,
# finiteness and Invariant 2 on real tensors. Nothing is fitted.

# In[ ]:


# 4.2.4-run R-GAT stack on fold 0's real h = 6 Granger graph
from abacus_core.model.rgat import RGAT_LAYERS, RGATStack, node_present_by_step

t424_graph = EDGE_INDEX[EdgeKey("arm1", T423_H, T423_FOLD_ID, len(t312_nodes))]
torch.manual_seed(T423_SEED)
t424_rgat = RGATStack(hidden=HIDDEN_WIDTH)
with torch.no_grad():
    t424_h0 = t423_encoder(t423_train_batch.x)
    t424_present = node_present_by_step(t423_train_batch.x[..., OBSERVED])   # [B, T, N], D-052
    t424_out = t424_rgat(t424_h0, t424_graph.edge_index, t424_graph.edge_type, t424_present)
assert torch.equal(t424_present[:, -1], t423_train_batch.node_present)       # D-038 at the origin
assert t424_out.h.shape == t424_h0.shape
assert len(t424_out.attention) == RGAT_LAYERS
assert bool(torch.isfinite(t424_out.h).all())
assert all(bool(torch.isfinite(a).all()) for a in t424_out.attention)


class T424Composed(torch.nn.Module):
    """Encoder then R-GAT on the fold's fixed graph, checked as one module; the mask comes from x."""

    def __init__(self):
        super().__init__()
        self.encoder, self.rgat = t423_encoder, t424_rgat

    def forward(self, x):
        present = node_present_by_step(x[..., OBSERVED])
        return self.rgat(self.encoder(x), t424_graph.edge_index, t424_graph.edge_type, present).h


assert_no_future_dependence(T424Composed(), t423_train_batch.x)
t424_cpi_in = int((t424_graph.edge_index[1] == 0).sum())
print("4.2.4 R-GAT on fold", T423_FOLD_ID, "at h =", T423_H, ": edges", t424_graph.edge_index.shape[1],
      "; edges into CPI", t424_cpi_in, "; Invariant 2 PASS on encoder -> R-GAT")


# ## Phase 4 · Step 4.2 · Task 4.2.4a — AR/skip head (OLS initialisation, lower weight decay, own-history skip)
# 
# Option C writes one forecast as an explicit AR term plus a network residual:
# 
# $$\widehat y_t^{(h)} = a_h(x_{AR,t}) + g\!\left([h^0_{CPI,t}\,\Vert\,h^2_{CPI,t}]\right)$$
# 
# The AR term is fitted by unregularised least squares on **complete-history training origins
# only** and copied into a trainable linear layer whose intercept is the bias. Its weight decays
# at `0.1 ×` the residual branch's and its intercept not at all (EX-05). The skip concatenates
# the CPI node's encoder and R-GAT embeddings, `h0` first.
# 
# Missing required CPI history raises rather than becoming a zero contribution. BLS did not
# publish October 2025 CPI, so every origin whose required history contains that month is
# excluded from scoring for **every** model — not only this head — and the comparison set stays
# identical across models. The residual network `g` (Task 4.2.5), the Core/Food/Energy head
# (Task 4.2.5a) and the production training loop (Task 4.3.x) are not built here: the linear
# stub in this section exists only to exercise the interface, and no loss from it is scored,
# tuned, selected or reported.
# 

# In[ ]:


# 4.2.4a-defs AR/skip integration
from abacus_core.model.ar_skip import (
    CPI_NODE, ArOrigin, ArSkipError, ar_feature_names, ar_parameter_groups, build_ar_design,
    build_ar_features, build_ar_matrix, compose_prediction, cpi_position, fit_ar_head,
    skip_features,
)

T424A_H = T423_H
T424A_FOLD_ID = T423_FOLD_ID
T424A_SEED = 1          # separate from T423_SEED so this section cannot move earlier RNG checks
T424A_LAG = int(t311_policies[CPI_NODE]["L_s"])
T424A_CPI_ONLY = {CPI_NODE: t311_events_by_series[CPI_NODE]}
t424a_fold = t312_folds[T424A_H][T424A_FOLD_ID]


def t424a_branch_name():
    """The checked-out branch, for the provenance line. "unknown" in an exported copy."""
    marker = PROJECT_ROOT / ".git"
    git_dir = marker
    if marker.is_file():
        for line in marker.read_text(encoding="utf-8").splitlines():
            if line.startswith("gitdir:"):
                git_dir = (marker.parent / line.split(":", 1)[1].strip()).resolve()
    head = git_dir / "HEAD"
    if not head.is_file():
        return "unknown"
    return head.read_text(encoding="utf-8").strip().removeprefix("ref: refs/heads/")


def t424a_cpi_history(asof, events_by_series=None):
    """The raw NSA CPI levels known at ``asof``, and each level's actual publication date.

    The AR builder is pure and cannot see vintages, so the caller selects the history
    (D-044, EX-02) and keeps the publication evidence beside it.
    """
    wide, flags = monthly_history_asof(
        t311_events_by_series if events_by_series is None else events_by_series,
        asof, t311_policies, t311_first_vintages, fallback=True,
    )
    wide = wide.loc[:asof.to_period("M")]
    published = flags.loc[flags["series"].eq(CPI_NODE)]
    return wide[CPI_NODE], published.set_index("ref_month")["last_known_at"]


def t424a_published_evidence(vector, origin, last_known_at):
    """Every level a row reads was published at or before that row's own origin."""
    unpublished = [
        str(month) for month in vector.months
        if pd.isna(last_known_at.get(month, pd.NaT)) or pd.Timestamp(last_known_at[month]) > origin
    ]
    assert not unpublished, f"{origin.date()}: levels not published at the origin: {unpublished}"
    return vector


def t424a_row(histories, dates, fold, position, horizon):
    """One AR row for a fold position, from that origin's own history, evidence checked."""
    origin = fold.month_ends[position]
    vector = build_ar_features(
        histories[position], origin=origin, horizon=horizon, lag_months=T424A_LAG,
    )
    return t424a_published_evidence(vector, origin, dates[position])


# In[ ]:


# 4.2.4a-demo synthetic acceptance
t424a_demo_months = pd.period_range("1990-01", periods=96, freq="M")
t424a_demo_ends = pd.date_range("1990-01-31", periods=len(t424a_demo_months), freq="ME")
t424a_demo_levels = pd.Series(100.0 + 0.6 * np.arange(96), index=t424a_demo_months, name=CPI_NODE)
# A hand-built fold with the registered geometry: 60 training months, purge h, embargo max(3, h-1).
t424a_demo_fold = FoldWindow(
    train_positions=tuple(range(60)),
    validation_positions=(),
    test_positions=tuple(range(71, 83)),
    purge_positions=tuple(range(60, 60 + T424A_H)),
    embargo_positions=tuple(range(60 + T424A_H, 60 + T424A_H + max(3, T424A_H - 1))),
    month_ends=tuple(pd.Timestamp(value) for value in t424a_demo_ends),
    policy_identity=phase3_policy(T424A_H).identity,
    fold_id=0,
)
t424a_demo_histories = {
    t424a_demo_p: t424a_demo_levels.loc[:t424a_demo_months[t424a_demo_p]]
    for t424a_demo_p in t424a_demo_fold.train_positions
}
t424a_demo_design = build_ar_design(
    t424a_demo_histories,
    fold=t424a_demo_fold,
    horizon=T424A_H,
    labels=np.linspace(-2.0, 2.0, len(t424a_demo_months)),
    label_known_at=[pd.Timestamp("1990-01-01")] * len(t424a_demo_months),
    lag_months=T424A_LAG,
)
t424a_demo_head, t424a_demo_report = fit_ar_head(t424a_demo_design)

# The skip and the additive composition, with h0 as [B, T, N, H] and batches of every size.
t424a_demo_nodes = [CPI_NODE] + [f"demo_node_{index}" for index in range(3)]
torch.manual_seed(T424A_SEED)
t424a_demo_h0 = torch.randn(4, 5, len(t424a_demo_nodes), HIDDEN_WIDTH)
t424a_demo_h2 = torch.randn(4, 5, len(t424a_demo_nodes), HIDDEN_WIDTH)
t424a_demo_step = t424a_demo_h0.shape[1] - 1          # the origin is the last step of a window
t424a_demo_skip = skip_features(
    t424a_demo_h0, t424a_demo_h2, node_ids=t424a_demo_nodes, origin=t424a_demo_step,
)
assert tuple(t424a_demo_skip.shape) == (4, 2 * HIDDEN_WIDTH)
assert tuple(skip_features(t424a_demo_h0[:1], t424a_demo_h2[:1], node_ids=t424a_demo_nodes).shape) == (
    1, 5, 2 * HIDDEN_WIDTH,
)
t424a_demo_cpi = cpi_position(t424a_demo_nodes)
assert torch.equal(t424a_demo_skip[..., :HIDDEN_WIDTH], t424a_demo_h0[:, t424a_demo_step, t424a_demo_cpi, :])

# Zeroing h2 must leave the h0 half of the skip exactly as it was.
t424a_demo_zero_h2 = skip_features(
    t424a_demo_h0, torch.zeros_like(t424a_demo_h2), node_ids=t424a_demo_nodes, origin=t424a_demo_step,
)
assert torch.equal(t424a_demo_zero_h2[..., :HIDDEN_WIDTH], t424a_demo_skip[..., :HIDDEN_WIDTH])
assert torch.equal(t424a_demo_zero_h2[..., HIDDEN_WIDTH:], torch.zeros(4, HIDDEN_WIDTH))
assert torch.equal(
    skip_features(t424a_demo_h0, t424a_demo_h2, node_ids=t424a_demo_nodes)[:, t424a_demo_step, :],
    t424a_demo_skip,
)

# A zero residual must reproduce the OLS-initialised AR prediction exactly.
t424a_demo_features = torch.from_numpy(t424a_demo_design.matrix).to(torch.float32)
t424a_demo_ar = t424a_demo_head(t424a_demo_features)
torch.testing.assert_close(
    compose_prediction(torch.zeros_like(t424a_demo_ar), t424a_demo_ar), t424a_demo_ar,
)
try:
    compose_prediction(torch.zeros(4, 1), t424a_demo_ar)
except ArSkipError as t424a_demo_error:
    t424a_demo_broadcast = str(t424a_demo_error)
else:
    raise AssertionError("a [B] + [B, 1] pair must not broadcast")
try:
    skip_features(t424a_demo_h0, t424a_demo_h2[:2], node_ids=t424a_demo_nodes)
except ArSkipError as t424a_demo_shape_error:
    t424a_demo_shape = str(t424a_demo_shape_error)
else:
    raise AssertionError("mismatched h0/h2 shapes must not be concatenated")

# Parameter groups: AR weight 0.1 x residual, AR bias 0 (EX-05).
t424a_demo_groups = ar_parameter_groups(t424a_demo_head, residual_weight_decay=0.1)
assert [group.name for group in t424a_demo_groups] == ["ar_weight", "ar_bias", "residual"]
assert np.allclose(
    [group.weight_decay for group in t424a_demo_groups], [0.1 * 0.1, 0.0, 0.1],
), [group.weight_decay for group in t424a_demo_groups]
print("4.2.4a synthetic acceptance:", t424a_demo_design.summary())
print("   ", t424a_demo_report.summary())
print("    skip", tuple(t424a_demo_skip.shape), "| h0 half intact under zero h2 | zero residual reproduces AR")
print("    refused:", t424a_demo_broadcast, "|", t424a_demo_shape)
print("    parameter groups:",
      ", ".join(f"{group.name} weight_decay={group.weight_decay}" for group in t424a_demo_groups))


# In[ ]:


# 4.2.4a-run real fold AR/skip check

# ---- one as-of history per origin: a training row sees what a test row at its origin sees (D-044)
t424a_train_positions = list(t424a_fold.train_positions)
t424a_test_positions = list(t424a_fold.test_positions)
t424a_histories, t424a_last_known_at = {}, {}
for t424a_p in t424a_train_positions + t424a_test_positions:
    t424a_histories[t424a_p], t424a_last_known_at[t424a_p] = t424a_cpi_history(t424a_fold.month_ends[t424a_p])

# ---- fit rows: complete-history training origins only, each from its own history (EX-03)
t424a_design = build_ar_design(
    t424a_histories, fold=t424a_fold, horizon=T424A_H, labels=t423_y,
    label_known_at=t423_known_at, lag_months=T424A_LAG,
)
for t424a_fit_row in t424a_design.rows:
    t424a_vector = t424a_row(
        t424a_histories, t424a_last_known_at, t424a_fold, t424a_fit_row.position, T424A_H,
    )
    assert np.array_equal(t424a_vector.values, t424a_fit_row.features)   # that origin's own history
t424a_barred = set(t424a_fold.purge_positions) | set(t424a_fold.embargo_positions) | set(t424a_fold.test_positions)
assert not set(t424a_design.positions) & t424a_barred
assert len(t424a_design.rows) + len(t424a_design.exclusions) == len(t424a_train_positions)
t424a_head, t424a_report = fit_ar_head(t424a_design)

# ---- the neural side: the same TCN and R-GAT APIs on the fold's fixed graph (D-050 to D-052)
torch.manual_seed(T424A_SEED)
t424a_encoder = CausalTCN(in_features=len(FEATURE_NAMES), horizon=T424A_H)
t424a_rgat = RGATStack(hidden=HIDDEN_WIDTH)
t424a_graph = EDGE_INDEX[EdgeKey("arm1", T424A_H, T424A_FOLD_ID, len(t312_nodes))]
t424a_train_batch = next(iter(DataLoader(t423_train_set, batch_size=len(t423_train_set), shuffle=False)))
t424a_test_batch = next(iter(DataLoader(t423_test_set, batch_size=len(t423_test_set), shuffle=False)))
t424a_nodes = list(t312_nodes)
t424a_cpi = cpi_position(t424a_nodes)
assert t424a_encoder is not t423_encoder and t424a_rgat is not t424_rgat
assert torch.equal(t424_h0, t423_encoder(t423_train_batch.x))     # the 4.2.4 objects are untouched
assert len(t424_out.attention) == RGAT_LAYERS and bool(torch.isfinite(t424_out.h).all())

# ---- align the AR rows with the neural samples by ORIGIN ID, never by filtered array position
t424a_train_origins = [int(origin) for origin in t424a_train_batch.origin]
t424a_ar_by_origin = {row.position: row.features for row in t424a_design.rows}
t424a_eligible = [index for index, origin in enumerate(t424a_train_origins) if origin in t424a_ar_by_origin]
assert [t424a_train_origins[index] for index in t424a_eligible] == list(t424a_design.positions)
t424a_ar_train = torch.from_numpy(
    np.stack([t424a_ar_by_origin[t424a_train_origins[index]] for index in t424a_eligible])
).to(torch.float32)
assert t423_train_batch.y_mask[t424a_eligible].all()


# ---- labelled demonstration stub for g: Task 4.2.5 owns the real network, and no loss is scored here
class T424aResidualStub(torch.nn.Module):
    """Demonstration-only stand-in for Task 4.2.5's ``g``: ``[B, 2H]`` to ``[B]``."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2 * HIDDEN_WIDTH, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)


torch.manual_seed(T424A_SEED)
t424a_stub = T424aResidualStub()
# The whole model trains on the same eligible origins as the AR fit (EX-09), so the
# neural rows are sliced by the same index list, not by an independently built batch.
t424a_eligible_x = t424a_train_batch.x[t424a_eligible]
t424a_eligible_y = t423_train_batch.y[t424a_eligible]
t424a_origin_step = t424a_eligible_x.shape[1] - 1
t424a_h0_train = t424a_encoder(t424a_eligible_x)
t424a_out_train = t424a_rgat(
    t424a_h0_train, t424a_graph.edge_index, t424a_graph.edge_type,
    node_present_by_step(t424a_eligible_x[..., OBSERVED]),
)
t424a_h2_train = t424a_out_train.h
assert t424a_h2_train.shape == t424a_h0_train.shape
assert len(t424a_out_train.attention) == RGAT_LAYERS
t424a_skip_train = skip_features(t424a_h0_train, t424a_h2_train, node_ids=t424a_nodes, origin=t424a_origin_step)
t424a_prediction_train = compose_prediction(t424a_stub(t424a_skip_train), t424a_head(t424a_ar_train))
t424a_loss = ((t424a_prediction_train - t424a_eligible_y) ** 2).mean()
t424a_loss.backward()
for t424a_name, t424a_parameter in list(t424a_head.named_parameters()) + list(t424a_stub.named_parameters()):
    assert t424a_parameter.grad is not None and bool(torch.isfinite(t424a_parameter.grad).all()), t424a_name
assert all(
    parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
    for parameter in t424a_encoder.parameters()
)
# D-051: V1 wires only relation 0, so the other relation slots keep a zero gradient
# slice rather than a missing one. This asserts the R-GAT structure is untouched.
t424a_relation_grad = [layer.weight.grad for layer in t424a_rgat.layers]
assert all(gradient is not None for gradient in t424a_relation_grad)
t424a_inactive_relations = sorted({
    index for gradient in t424a_relation_grad for index in range(gradient.shape[0])
    if float(gradient[index].abs().sum()) == 0.0
})
assert t424a_inactive_relations == [1, 2], t424a_inactive_relations

# ---- test origins: features or an error, then finite outputs only. Nothing is scored.
t424a_ar_test = build_ar_matrix(
    [ArOrigin(position=t424a_p, origin=t424a_fold.month_ends[t424a_p], history=t424a_histories[t424a_p])
     for t424a_p in t424a_test_positions],
    horizon=T424A_H, lag_months=T424A_LAG,
)
assert t424a_ar_test.positions == tuple(t424a_test_positions)
for t424a_offset, t424a_p in enumerate(t424a_test_positions):
    t424a_vector = t424a_row(t424a_histories, t424a_last_known_at, t424a_fold, t424a_p, T424A_H)
    assert np.array_equal(t424a_vector.values, t424a_ar_test.values[t424a_offset])
with torch.no_grad():
    t424a_h0_test = t424a_encoder(t424a_test_batch.x)
    t424a_h2_test = t424a_rgat(
        t424a_h0_test, t424a_graph.edge_index, t424a_graph.edge_type,
        node_present_by_step(t424a_test_batch.x[..., OBSERVED]),
    ).h
    t424a_skip_test = skip_features(t424a_h0_test, t424a_h2_test, node_ids=t424a_nodes, origin=t424a_origin_step)
    t424a_features_test = torch.from_numpy(t424a_ar_test.values).to(torch.float32)
    t424a_ar_only = t424a_head(t424a_features_test)
    t424a_prediction_test = compose_prediction(t424a_stub(t424a_skip_test), t424a_ar_only)
    t424a_skip_zero_h2 = skip_features(
        t424a_h0_test, torch.zeros_like(t424a_h2_test), node_ids=t424a_nodes, origin=t424a_origin_step,
    )
assert tuple(t424a_prediction_test.shape) == (len(t424a_test_positions),)
assert bool(torch.isfinite(t424a_prediction_test).all())
assert torch.equal(
    t424a_skip_zero_h2[..., :HIDDEN_WIDTH], t424a_skip_test[..., :HIDDEN_WIDTH],
)
assert torch.equal(
    skip_features(t424a_h0_test, t424a_h2_test, node_ids=t424a_nodes)[:, t424a_origin_step, :],
    t424a_skip_test,
)
torch.testing.assert_close(
    compose_prediction(torch.zeros_like(t424a_prediction_test), t424a_ar_only), t424a_ar_only,
)

t424a_groups = ar_parameter_groups(t424a_head, t424a_stub.parameters(), residual_weight_decay=0.1)
assert [group.name for group in t424a_groups] == ["ar_weight", "ar_bias", "residual"]
assert np.allclose(
    [group.weight_decay for group in t424a_groups], [0.1 * 0.1, 0.0, 0.1],
), [group.weight_decay for group in t424a_groups]

print("4.2.4a branch", t424a_branch_name(), "| seed", T424A_SEED, "| fold", T424A_FOLD_ID, "| h", T424A_H,
      "| lag", T424A_LAG, "months | units annualised log percent (1200 x log change)")
print("   columns", ar_feature_names(T424A_H))
print("   anchors", t424a_ar_test.anchors[0], "to", t424a_ar_test.anchors[-1],
      "| fit origin rows", t424a_report.n_rows, "| exclusions", t424a_design.exclusion_reasons(),
      "| design columns", len(t424a_report.names), "| rank", t424a_report.rank,
      "| AR parameters", t424a_report.n_parameters)
print("   skip shapes: full", tuple(skip_features(t424a_h0_train, t424a_h2_train, node_ids=t424a_nodes).shape),
      "| origin slice", tuple(t424a_skip_test.shape), "| inactive R-GAT relation slots",
      t424a_inactive_relations, "of", t424a_rgat.layers[0].weight.shape[0])
print("   parameter groups:",
      ", ".join(f"{group.name} weight_decay={group.weight_decay}" for group in t424a_groups))
print("   excluded training origins:", ", ".join(str(item.month) for item in t424a_design.exclusions))
print("   test origins complete and forecastable:", len(t424a_test_positions), "of", len(t424a_test_positions))

# ---- late-history rejection and the prospective common scoring set, reported separately.
# An eligibility audit, not a forecast run: no model is fitted or scored here, and the
# December 2025 rejection is the owner-approved October 2025 deviation (EX-06, EX-07, DU-004).
t424a_history_cache, t424a_audit, t424a_rejections = {}, [], []
for t424a_h in HORIZONS:
    t424a_targets = cpi_pi_target_frames[t424a_h]["target_value"].to_numpy(dtype=float)
    t424a_total = t424a_history_excluded = t424a_label_excluded = t424a_both = 0
    for t424a_h_fold in t312_folds[t424a_h]:
        for t424a_p in t424a_h_fold.test_positions:
            t424a_origin = t424a_h_fold.month_ends[t424a_p]
            t424a_total += 1
            if t424a_origin not in t424a_history_cache:
                t424a_history_cache[t424a_origin] = t424a_cpi_history(t424a_origin, T424A_CPI_ONLY)[0]
            try:
                build_ar_features(
                    t424a_history_cache[t424a_origin], origin=t424a_origin, horizon=t424a_h,
                    lag_months=T424A_LAG,
                )
                t424a_history_bad = False
            except ArSkipError as t424a_rejection:
                t424a_history_bad = True
                t424a_rejections.append((str(t424a_origin.date()), t424a_h, str(t424a_rejection)))
            t424a_label_bad = not np.isfinite(t424a_targets[t424a_p])
            t424a_history_excluded += int(t424a_history_bad)
            t424a_label_excluded += int(t424a_label_bad)
            t424a_both += int(t424a_history_bad and t424a_label_bad)
    t424a_union = t424a_history_excluded + t424a_label_excluded - t424a_both
    t424a_audit.append({
        "h": t424a_h, "scheduled": t424a_total, "history_excluded": t424a_history_excluded,
        "label_excluded": t424a_label_excluded, "union_excluded": t424a_union,
        "scoreable": t424a_total - t424a_union,
    })
t424a_audit_frame = pd.DataFrame(t424a_audit)
t424a_rejected_origins = sorted({month for month, _, _ in t424a_rejections})
# Recomputing these counts is the point; the Stage 2 preflight's prospective values are asserted,
# never subtracted from the pre-registration's nominal label counts.
assert t424a_audit_frame["scoreable"].tolist() == [309, 308, 305, 299], (
    "the prospective common scoring set changed; recompute it for every model and record the "
    "change in the decision log rather than adjusting this line"
)
assert t424a_rejected_origins == ["2025-12-31"], t424a_rejected_origins
assert [horizon for _, horizon, _ in t424a_rejections] == list(HORIZONS)
print("\nprospective common scoring eligibility (metadata and handoff only, NOT a forecast run):")
print(t424a_audit_frame.to_string(index=False))
print("   late-history rejections:", len(t424a_rejections), "| origins", t424a_rejected_origins)
print("   December 2025:", t424a_rejections[0][2])
print("   the same origin set is owed to every model; Task 6b implements and enforces it")


# ### Tasks 4.2.5–4.3.2 on fold 0 at h = 6: full stack, real loss, one backward pass
# 
# The decoder g reads [h⁰ ‖ h²] for CPI at the origin and starts at zero, so the forecast starts at
# the training-window mean (D-061). The loss is the masked multi-output loss (D-062). Here K = 1,
# the CPI-only case, because auxiliary labels are not yet defined (D-063). Every CPI label is present
# on this fold, so Invariant 4 is checked by switching off every seventh label in a copy of the mask.
# No model is fitted (D-047); fitting starts at 6a with D-064's defaults. This cell checks the
# plumbing without `linear_terms`, so this prediction carries no meaning; the heads are attached in
# 4.2.5a's section and their fit rows are audited in 4.2.5b's.

# In[ ]:


# 4.2.5-run: encoder -> R-GAT -> skip concat -> g -> masked loss; Invariant 4 on real data.
from abacus_core.model.decoder import MLPDecoder, STGNN
from abacus_core.model.loss import fit_target_scale, label_mask, supervised_loss

t425_cpi = t312_nodes.index("CPIAUCNS")
t425_scale = fit_target_scale(t423_targets, list(t423_train))          # purged training labels only
torch.manual_seed(T423_SEED)
t425_model = STGNN(t423_encoder, t424_rgat, MLPDecoder(HIDDEN_WIDTH), (t425_cpi,), t425_scale)
t425_model.zero_grad(set_to_none=True)                                  # drop 4.2.3's leftover gradients
t425_out = t425_model(t423_train_batch.x, t424_graph.edge_index, t424_graph.edge_type)
t425_y = t423_train_batch.y.reshape(-1, 1)
t425_mask = label_mask(t423_train_batch.y_mask.reshape(-1, 1), t423_train_batch.node_present, (t425_cpi,))
assert t425_out.attention[0].shape[-1] == t424_graph.edge_index.shape[1]  # PR-10.6 retrievable
assert len(t425_out.embeddings) == RGAT_LAYERS
torch.testing.assert_close(t425_out.pred[:, 0], t425_scale.mean.expand(len(t425_y)))  # g = 0 at init

# Invariant 4 (PR-19.4) needs masked labels to check; every CPI label is present, so mask some.
t425_probe = t425_mask.clone()
t425_probe[::7] = False
t425_pred = t425_out.pred.detach().requires_grad_(True)
t425_loss = supervised_loss(t425_pred, t425_y, t425_probe, t425_scale, lam=0.2, n_aux=0)
t425_loss.backward()
assert int((~t425_probe).sum()) > 0
assert bool(torch.isfinite(t425_loss))
assert bool((t425_pred.grad[~t425_probe] == 0).all()) and bool((t425_pred.grad[t425_probe] != 0).all())

# One backward pass through the whole stack with the real mask; no optimiser step (D-047).
supervised_loss(t425_out.pred, t425_y, t425_mask, t425_scale, lam=0.2, n_aux=0).backward()
assert t425_model.decoder.out.weight.grad is not None and bool(t425_model.decoder.out.weight.grad.abs().sum() > 0)
assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in t425_model.parameters())
print("4.2.5-4.3.2 on fold", T423_FOLD_ID, "at h =", T423_H, ": CPI labels", int(t425_mask.sum()),
      "; masked for the probe", int((~t425_probe).sum()), "; loss", round(float(t425_loss), 4),
      "; Invariant 4 PASS")


# ## Phase 4 · Step 4.2 · Task 4.2.5a — CPI decomposition head (Food and Energy spreads on Core)
# 
# Two more columns on the linear part of the forecast: the trailing W-month change of Energy
# minus Core and of Food minus Core, with W = 1, 3, 6, 12 at h = 1, 3, 6, 12, matching a term the
# AR head already carries (DU-006). Both heads are fitted in one OLS with a single intercept,
# which the AR head owns, so at step 0 the forecast is exactly the uncentred joint OLS fit and
# g = 0 still nests the linear benchmark (D-061).
# 
# The fit is given the fold's target mean, the same mean the decoder adds back to every
# prediction, so the two cancel at step 0. Passing 0.0 instead fits the raw labels, which is
# `ar_skip.fit_ar_head`'s convention; the choice moves the intercept and leaves every slope
# (D-068).
# 
# The three components are Route A inputs rather than nodes, so they carry no frozen
# publication lag. L_s = 1 is taken from CPIAUCNS and the release-date equality it rests on is
# asserted below (D-068). Core and Energy have no ALFRED vintage before 1996-12-12, so origins
# before it read DU-001's oldest-vintage proxy; Food is contemporaneous throughout. The proxy
# and the early exclusions both stop inside the development sample, which the audit at the end
# of this section measures. This section checks the joint OLS initialisation, one backward pass
# and the report-only recombination diagnostic. No model is fitted and nothing is scored.
# 

# In[ ]:


# 4.2.5a-defs decomposition head integration
from abacus_core.model.decomposition import (
    COMPONENT_NODES, CORE_NODE, ENERGY_NODE, FOOD_NODE,
    DecompHead, DecompositionError, build_joint_design, build_joint_test_rows, build_spread_features,
    build_spread_matrix, fit_fold_heads, fit_joint_heads, linear_terms, matching_ar_term,
    recombination_diagnostic, spread_feature_names, spread_window, SpreadOrigin,
)

T425A_H = T424A_H
T425A_FOLD_ID = T424A_FOLD_ID
T425A_SEED = 2          # separate from T424A_SEED so this section cannot move earlier RNG checks
T425A_WINDOW = spread_window(T425A_H)

# ---- L_s for the three components, measured against CPIAUCNS rather than assumed (D-068).
# They are route_a_not_nodes, so frozen_series_config_v1.json carries no row for them.
T425A_LAG = T424A_LAG
assert T425A_LAG == int(t311_frozen["series"][CPI_NODE]["publication_lag_months"])
assert all(series not in t311_frozen["series"] for series in COMPONENT_NODES)
assert list(t311_frozen["node_set"]["route_a_not_nodes"]) == list(COMPONENT_NODES)

t425a_events_by_series = load_events_by_series(
    t311_PROJECT_ROOT / "data" / "derived-v5" / "master_events.csv", [CPI_NODE, *COMPONENT_NODES],
)


def t425a_first_release(series):
    """The earliest finite known_at per reference month, for the lag measurement."""
    rows = t425a_events_by_series[series]
    rows = rows.loc[rows["state"].eq("finite")]
    months = pd.PeriodIndex(pd.DatetimeIndex(rows["period_end"]), freq="M")
    return pd.Series(rows["known_at"].to_numpy(), index=months).groupby(level=0).min()


# Every component month that was released on its own date carries CPIAUCNS's release date,
# so CPIAUCNS's frozen lag is the components' lag. The back-filled block is excluded: Core and
# Energy reach 1990-01 to 1996-10 only through the 1996-12-13 vintage.
T425A_PROXY_LAST_MONTH = pd.Period("1996-10", "M")
t425a_headline_release = t425a_first_release(CPI_NODE)
t425a_release_audit = {}
for t425a_series in COMPONENT_NODES:
    t425a_releases = t425a_first_release(t425a_series)
    t425a_live = t425a_releases.loc[t425a_releases.index > T425A_PROXY_LAST_MONTH]
    t425a_shared = t425a_live.index.intersection(t425a_headline_release.index)
    assert len(t425a_shared) == len(t425a_live), t425a_series
    assert (t425a_live.loc[t425a_shared] == t425a_headline_release.loc[t425a_shared]).all(), t425a_series
    t425a_backfilled = t425a_releases.loc[t425a_releases.index <= T425A_PROXY_LAST_MONTH]
    t425a_release_audit[t425a_series] = {
        "contemporaneous": int(len(t425a_live)),
        "back_filled": int((t425a_backfilled == t425a_backfilled.max()).sum())
        if t425a_series != FOOD_NODE else 0,
        "first_vintage": str(t311_meta["series"][t425a_series]["first_vintage"]),
    }
assert all(entry["contemporaneous"] == 349 for entry in t425a_release_audit.values())
assert t425a_release_audit[FOOD_NODE]["back_filled"] == 0
assert t425a_release_audit[CORE_NODE]["back_filled"] == 82
assert t425a_release_audit[ENERGY_NODE]["back_filled"] == 82

t425a_policies = {
    t425a_series: {
        "series": t425a_series,
        "native_cadence": t311_by_id[t425a_series]["native_cadence"],
        "mode": t311_by_id[t425a_series]["aggregation"]["mode"],
        "period_policy": t311_by_id[t425a_series]["period_policy"],
        "cross_month_week": t311_by_id[t425a_series]["aggregation"]["cross_month_week"],
        "L_s": T425A_LAG,
        "vintage_class": t311_meta["series"][t425a_series]["vintage_class"],
    }
    for t425a_series in COMPONENT_NODES
}
t425a_first_vintages = {
    t425a_series: t311_meta["series"][t425a_series]["first_vintage"]
    for t425a_series in COMPONENT_NODES
}


def t425a_component_history(asof):
    """Core, Food and Energy levels known at ``asof``, with DU-001's proxy flag per series.

    The spread builder is pure and cannot see vintages, so the caller selects the history
    (D-044, EX-02). ``fallback=True`` is DU-001: before a series' first ALFRED vintage the
    oldest vintage stands in, restricted to reference months at or before month(asof) - L_s,
    and the row is tagged rather than masked. Core and Energy take that path before
    1996-12-13; Food never does.
    """
    wide, flags = monthly_history_asof(
        {series: t425a_events_by_series[series] for series in COMPONENT_NODES},
        asof, t425a_policies, t425a_first_vintages, fallback=True,
    )
    wide = wide.loc[:asof.to_period("M")]
    proxied = {
        series: bool(flags.loc[flags["series"].eq(series), "vintage_proxy"].any())
        for series in COMPONENT_NODES
    }
    return {series: wide[series] for series in COMPONENT_NODES}, proxied


def t425a_published_evidence(vector, origin, proxied):
    """What each month a spread row reads is entitled to, per series.

    A series that is not proxied must have published the month at or before the
    origin. A proxied series has not: DU-001 stands the oldest vintage in before
    the series' first vintage and tags the row rather than masking it, so the
    evidence owed is different. For it, the origin must genuinely precede the
    registered first vintage and every month read must come from that oldest
    vintage. Both cases must stay within the registered lag bound.
    """
    bound = origin.to_period("M") - T425A_LAG
    for series in COMPONENT_NODES:
        rows = t425a_events_by_series[series]
        rows = rows.loc[rows["state"].eq("finite")]
        reference = pd.PeriodIndex(pd.DatetimeIndex(rows["period_end"]), freq="M")
        oldest = rows["known_at"].min()
        for month in vector.months:
            assert month <= bound, f"{origin.date()}: {series} {month} is past the lag bound {bound}"
            released = rows.loc[reference == month, "known_at"]
            assert len(released), f"{origin.date()}: {series} has no event for {month}"
            if proxied[series]:
                assert origin < pd.Timestamp(t425a_first_vintages[series]), (
                    f"{origin.date()}: {series} is tagged proxied at or after its first vintage"
                )
                assert released.min() == oldest, (
                    f"{origin.date()}: {series} {month} is not from the oldest vintage"
                )
            else:
                assert bool((released <= origin).any()), (
                    f"{origin.date()}: {series} {month} was not published by the origin"
                )
    return vector


# In[ ]:


# 4.2.5a-demo synthetic acceptance
# Three components with exact, distinct constant growth, so every spread is hand-checkable.
t425a_demo_months = pd.period_range("1990-01", periods=96, freq="M")
t425a_demo_ends = pd.date_range("1990-01-31", periods=len(t425a_demo_months), freq="ME")
T425A_DEMO_RATES = {CORE_NODE: 0.004, FOOD_NODE: 0.006, ENERGY_NODE: 0.001}
t425a_demo_levels = {
    t425a_series: pd.Series(
        100.0 * (1.0 + t425a_rate) ** np.arange(96), index=t425a_demo_months, name=t425a_series
    )
    for t425a_series, t425a_rate in T425A_DEMO_RATES.items()
}
t425a_demo_window = spread_window(T425A_H)
t425a_demo_vector = build_spread_features(
    t425a_demo_levels, origin=pd.Timestamp("1994-06-30"), horizon=T425A_H, lag_months=T425A_LAG,
)
t425a_demo_expected = np.array([
    1200.0 * np.log1p(T425A_DEMO_RATES[ENERGY_NODE]) - 1200.0 * np.log1p(T425A_DEMO_RATES[CORE_NODE]),
    1200.0 * np.log1p(T425A_DEMO_RATES[FOOD_NODE]) - 1200.0 * np.log1p(T425A_DEMO_RATES[CORE_NODE]),
])
np.testing.assert_allclose(t425a_demo_vector.values, t425a_demo_expected, atol=1e-9)
assert t425a_demo_vector.names == spread_feature_names(T425A_H)
assert len(t425a_demo_vector.months) == t425a_demo_window + 1      # no volatility term: W + 1 levels
assert t425a_demo_vector.anchor == pd.Period("1994-05", "M")

# Constant growth makes the spreads constant, which is what the unit check above needs
# and exactly what a fit must not see: two constant columns beside an intercept are
# collinear. The joint-fit demo therefore uses components that move, and asserts full
# rank, so a degenerate demo fails here instead of printing offsetting coefficients.
t425a_demo_rng = np.random.default_rng(T425A_SEED)        # local, so no global RNG moves
t425a_demo_steps = {
    CORE_NODE: 0.0024 + 0.0015 * t425a_demo_rng.standard_normal(96),
    FOOD_NODE: 0.0030 + 0.0030 * t425a_demo_rng.standard_normal(96),
    ENERGY_NODE: 0.0015 + 0.0090 * t425a_demo_rng.standard_normal(96),
}
t425a_demo_moving = {
    t425a_series: pd.Series(
        100.0 * np.exp(np.cumsum(t425a_steps)), index=t425a_demo_months, name=t425a_series
    )
    for t425a_series, t425a_steps in t425a_demo_steps.items()
}
# Headline is the blend A-4 assumes, so the recombination diagnostic has something to find.
t425a_demo_cpi = pd.Series(
    127.0 * np.exp(np.cumsum(
        0.80 * t425a_demo_steps[CORE_NODE]
        + 0.13 * t425a_demo_steps[FOOD_NODE]
        + 0.07 * t425a_demo_steps[ENERGY_NODE]
    )),
    index=t425a_demo_months, name=CPI_NODE,
)
# The same fold geometry the AR demo uses, so the two halves intersect cleanly.
t425a_demo_fold = FoldWindow(
    train_positions=tuple(range(60)),
    validation_positions=(),
    test_positions=tuple(range(71, 83)),
    purge_positions=tuple(range(60, 60 + T425A_H)),
    embargo_positions=tuple(range(60 + T425A_H, 60 + T425A_H + max(3, T425A_H - 1))),
    month_ends=tuple(pd.Timestamp(value) for value in t425a_demo_ends),
    policy_identity=phase3_policy(T425A_H).identity,
    fold_id=0,
)
t425a_demo_ar = build_ar_design(
    {p: t425a_demo_cpi.loc[:t425a_demo_months[p]] for p in t425a_demo_fold.train_positions},
    fold=t425a_demo_fold, horizon=T425A_H,
    labels=t425a_demo_rng.standard_normal(len(t425a_demo_months)),
    label_known_at=[pd.Timestamp("1990-01-01")] * len(t425a_demo_months),
    lag_months=T425A_LAG,
)
t425a_demo_design = build_joint_design(
    t425a_demo_ar,
    {p: {s: v.loc[:t425a_demo_months[p]] for s, v in t425a_demo_moving.items()}
     for p in t425a_demo_fold.train_positions},
    lag_months=T425A_LAG,
)
t425a_demo_ar_head, t425a_demo_head, t425a_demo_report = fit_joint_heads(
    t425a_demo_design, target_mean=0.0
)
# One intercept, and the decomposition head does not own it.
assert t425a_demo_head.linear.bias is None
assert [name for name, _ in t425a_demo_head.named_parameters()] == ["linear.weight"]
assert not t425a_demo_report.rank_deficient, t425a_demo_report.summary()
assert t425a_demo_design.ar_rows_dropped == 0
# The joint fit is the hand-built least squares on the concatenated design.
t425a_demo_augmented = np.column_stack([
    np.ones(len(t425a_demo_design.rows)), t425a_demo_design.matrix,
])
t425a_demo_solution = np.linalg.lstsq(
    t425a_demo_augmented, t425a_demo_design.labels, rcond=None
)[0]
np.testing.assert_allclose(
    np.concatenate([[t425a_demo_report.intercept], t425a_demo_report.coefficients]),
    t425a_demo_solution, atol=1e-10,
)
# Dropping either spread column changes the fit, so neither is inert.
t425a_demo_ar_only = np.linalg.lstsq(
    np.column_stack([np.ones(len(t425a_demo_design.rows)), t425a_demo_design.ar_matrix]),
    t425a_demo_design.labels, rcond=None,
)[0]
assert not np.allclose(
    t425a_demo_solution[:len(t425a_demo_ar_only)], t425a_demo_ar_only, rtol=1e-6, atol=1e-6
)
print("4.2.5a synthetic acceptance:", t425a_demo_design.summary())
print("   ", t425a_demo_report.summary())


# In[ ]:


# 4.2.5a-run real fold joint head, step-0 OLS check, one backward pass, DU-001 audit

# ---- one as-of component history per origin, on the same fold the AR head used
t425a_fold = t424a_fold
t425a_positions = list(t425a_fold.train_positions) + list(t425a_fold.test_positions)
t425a_histories, t425a_proxied = {}, {}
for t425a_p in t425a_positions:
    t425a_histories[t425a_p], t425a_proxied[t425a_p] = t425a_component_history(
        t425a_fold.month_ends[t425a_p]
    )

t425a_design = build_joint_design(t424a_design, t425a_histories, lag_months=T425A_LAG)
for t425a_fit_row in t425a_design.rows:
    t425a_published_evidence(
        build_spread_features(
            t425a_histories[t425a_fit_row.position],
            origin=t425a_fold.month_ends[t425a_fit_row.position],
            horizon=T425A_H, lag_months=T425A_LAG,
        ),
        t425a_fold.month_ends[t425a_fit_row.position],
        t425a_proxied[t425a_fit_row.position],
    )
t425a_barred = set(t425a_fold.purge_positions) | set(t425a_fold.embargo_positions) | set(t425a_fold.test_positions)
assert not set(t425a_design.positions) & t425a_barred
assert t425a_design.ar_rows == len(t424a_design.rows)
# Every row carries the AR row's label and anchor, so the two halves describe the same months.
t425a_by_position = {row.position: row for row in t424a_design.rows}
for t425a_fit_row in t425a_design.rows:
    assert t425a_fit_row.label == t425a_by_position[t425a_fit_row.position].label
    assert t425a_fit_row.anchor == t425a_by_position[t425a_fit_row.position].anchor

# Fit membership: the target scale and both heads on the joint rows and D-052's mask (D-060, D-061).
t425a_fit_mask = torch.zeros_like(t423_targets, dtype=torch.bool)
t425a_fit_mask[t424a_train_origins] = label_mask(
    t424a_train_batch.y_mask.reshape(-1, 1), t424a_train_batch.node_present, (t424a_cpi,)
)[:, 0]
t425a_ar_head, t425a_head, t425a_report, t425a_scale = fit_fold_heads(
    t425a_design, t423_targets, t425a_fit_mask
)
assert t425a_report.positions == t425a_design.positions
torch.manual_seed(T425A_SEED)
t425a_model = STGNN(
    CausalTCN(in_features=len(FEATURE_NAMES), horizon=T425A_H),
    RGATStack(hidden=HIDDEN_WIDTH),
    MLPDecoder(HIDDEN_WIDTH),
    (t424a_cpi,),
    t425a_scale,
)
t425a_graph = EDGE_INDEX[EdgeKey("arm1", T425A_H, T425A_FOLD_ID, len(t312_nodes))]
t425a_eligible = [
    index for index, origin in enumerate(t424a_train_origins)
    if origin in set(t425a_design.positions)
]
assert [t424a_train_origins[index] for index in t425a_eligible] == list(t425a_design.positions)
t425a_x_ar = torch.from_numpy(t425a_design.ar_matrix).to(torch.float32)
t425a_x_spread = torch.from_numpy(t425a_design.spread_matrix).to(torch.float32)
t425a_out = t425a_model(
    t424a_train_batch.x[t425a_eligible], t425a_graph.edge_index, t425a_graph.edge_type,
    linear_terms=linear_terms(t425a_ar_head, t425a_head, t425a_x_ar, t425a_x_spread),
)
# At step zero the real decoder is zero, so the forecast equals the uncentred joint OLS fit.
t425a_augmented = np.column_stack([np.ones(len(t425a_design.rows)), t425a_design.matrix])
t425a_ols = t425a_augmented @ np.linalg.lstsq(
    t425a_augmented, t425a_design.labels, rcond=None
)[0]
torch.testing.assert_close(
    t425a_out.pred[:, 0], torch.tensor(t425a_ols, dtype=torch.float32), rtol=2e-4, atol=2e-4
)
# Dropping the spread term moves that prediction, so the second head is doing work.
assert not torch.allclose(
    t425a_ar_head(t425a_x_ar),
    linear_terms(t425a_ar_head, t425a_head, t425a_x_ar, t425a_x_spread),
    rtol=1e-4, atol=1e-4,
)

# One backward pass, no optimiser step (D-047).
t425a_loss = ((t425a_out.pred[:, 0] - t424a_train_batch.y[t425a_eligible]) ** 2).mean()
t425a_loss.backward()
assert all(
    p.grad is not None and bool(torch.isfinite(p.grad).all())
    for head in (t425a_ar_head, t425a_head) for p in head.parameters()
)
assert bool(t425a_head.weight.grad.abs().sum() > 0)
assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in t425a_model.parameters())

# The two heads' optimizer grouping is covered in tests/shared/test_model_decomposition.py:
# the notebook does not import make_optimizer from model.training, so it is checked there, where
# both heads land in the linear-head group and only the AR intercept escapes decay.

# Test origins take the forecast-facing matrix, which raises rather than dropping a row.
t425a_spread_test = build_spread_matrix(
    [SpreadOrigin(position=p, origin=t425a_fold.month_ends[p], histories=t425a_histories[p])
     for p in t425a_fold.test_positions],
    horizon=T425A_H, lag_months=T425A_LAG,
)
assert t425a_spread_test.positions == tuple(t425a_fold.test_positions)
with torch.no_grad():
    t425a_test_prediction = t425a_model(
        t424a_test_batch.x, t425a_graph.edge_index, t425a_graph.edge_type,
        linear_terms=linear_terms(
            t425a_ar_head, t425a_head,
            torch.from_numpy(t424a_ar_test.values).to(torch.float32),
            torch.from_numpy(t425a_spread_test.values).to(torch.float32),
        ),
    ).pred[:, 0]
assert bool(torch.isfinite(t425a_test_prediction).all())
print("4.2.5a actual STGNN integration:", t425a_report.summary())

# ---- report-only recombination diagnostic (D-069, PR-3.12). Registered before it runs.
t425a_cpi_levels = {
    p: t424a_cpi_history(t425a_fold.month_ends[p], T424A_CPI_ONLY)[0]
    for p in t425a_design.positions
}


def t425a_window_change(levels, anchor, window):
    """The registered W-month annualised log change at one anchor."""
    return float((1200.0 / window) * (np.log(levels.loc[anchor]) - np.log(levels.loc[anchor - window])))


t425a_component_changes = np.array([
    [t425a_window_change(t425a_histories[row.position][series], row.anchor, T425A_WINDOW)
     for series in COMPONENT_NODES]
    for row in t425a_design.rows
])
t425a_headline_changes = np.array([
    t425a_window_change(t425a_cpi_levels[row.position], row.anchor, T425A_WINDOW)
    for row in t425a_design.rows
])
t425a_match = list(t425a_design.ar_names).index(matching_ar_term(T425A_H))
t425a_diagnostic = recombination_diagnostic(
    t425a_component_changes, t425a_headline_changes, horizon=T425A_H,
    headline_coefficient=t425a_report.ar_coefficients[t425a_match],
    food_coefficient=t425a_report.spread_coefficients[1],
    energy_coefficient=t425a_report.spread_coefficients[0],
)
print("   ", t425a_diagnostic.summary())
print("    report only: nothing selects on this, and no locked parameter moves with it")

# ---- DU-001 proxy and exclusion audit across the whole grid (decision 1 of the 4.2.5a brief).
t425a_grid_cache = {}
t425a_audit = []
for t425a_h in HORIZONS:
    t425a_failures, t425a_proxy_rows = [], []
    for t425a_origin in t312_folds[t425a_h][0].month_ends:
        if t425a_origin not in t425a_grid_cache:
            t425a_grid_cache[t425a_origin] = t425a_component_history(t425a_origin)
        t425a_known, t425a_flags = t425a_grid_cache[t425a_origin]
        try:
            build_spread_features(
                t425a_known, origin=t425a_origin, horizon=t425a_h, lag_months=T425A_LAG
            )
        except DecompositionError:
            t425a_failures.append(t425a_origin)
            continue
        if any(t425a_flags.values()):
            t425a_proxy_rows.append(t425a_origin)
    t425a_audit.append({
        "h": t425a_h,
        "W": spread_window(t425a_h),
        "no_window": len(t425a_failures),
        "first_failure": str(t425a_failures[0].date()) if t425a_failures else "none",
        "last_failure": str(t425a_failures[-1].date()) if t425a_failures else "none",
        "test_period_failures": sum(
            1 for origin in t425a_failures if origin >= pd.Timestamp("2010-01-31")
        ),
        "proxied_rows": len(t425a_proxy_rows),
        "last_proxied": str(t425a_proxy_rows[-1].date()) if t425a_proxy_rows else "none",
    })
t425a_audit_frame = pd.DataFrame(t425a_audit)
# The only test-period origin without a spread row is 2025-12-31, and the AR head rejects it too:
# reference month 2025-10 is absent for all four series (the recorded invariant-9 exception).
assert t425a_audit_frame["test_period_failures"].tolist() == [1, 1, 1, 1]
assert t425a_audit_frame["last_failure"].tolist() == ["2025-12-31"] * 4
assert t425a_audit_frame["no_window"].tolist() == [3, 5, 8, 14]   # W + 1 levels: 13 at h = 12
assert t425a_audit_frame["last_proxied"].tolist() == ["1996-11-30"] * 4
assert t424a_rejected_origins == ["2025-12-31"]        # the AR head's own rejection, from 4.2.4a
print("\nDU-001 proxy and spread-window audit (metadata only, NOT a forecast run):")
print(t425a_audit_frame.to_string(index=False))
print("   every proxied row and every early exclusion falls inside the development sample")
print("   the spread half costs the AR fit no rows at fold 0 at any horizon:",
      "both halves need 13 levels at h = 12, and the AR head already excludes those origins")
print("   validation origins 2000-01 to 2009-12: no exclusion at any horizon")

# ---- what the spread half costs the AR fit, per horizon, on fold 0 (D-068).
t425a_cpi_cache = {}
t425a_cost = []
for t425a_h in HORIZONS:
    t425a_h_fold = t312_folds[t425a_h][0]
    t425a_frame = cpi_pi_target_frames[t425a_h]
    t425a_h_cpi, t425a_h_components = {}, {}
    for t425a_p in t425a_h_fold.train_positions:
        t425a_origin = t425a_h_fold.month_ends[t425a_p]
        if t425a_origin not in t425a_cpi_cache:
            t425a_cpi_cache[t425a_origin] = t424a_cpi_history(t425a_origin, T424A_CPI_ONLY)[0]
        if t425a_origin not in t425a_grid_cache:
            t425a_grid_cache[t425a_origin] = t425a_component_history(t425a_origin)
        t425a_h_cpi[t425a_p] = t425a_cpi_cache[t425a_origin]
        t425a_h_components[t425a_p] = t425a_grid_cache[t425a_origin][0]
    t425a_h_ar = build_ar_design(
        t425a_h_cpi, fold=t425a_h_fold, horizon=t425a_h,
        labels=t425a_frame["target_value"].to_numpy(dtype=float),
        label_known_at=pd.DatetimeIndex(t425a_frame["target_known_at"]),
        lag_months=T425A_LAG,
    )
    t425a_h_joint = build_joint_design(t425a_h_ar, t425a_h_components, lag_months=T425A_LAG)
    t425a_cost.append({
        "h": t425a_h,
        "ar_rows": t425a_h_joint.ar_rows,
        "joint_rows": len(t425a_h_joint.rows),
        "ar_rows_dropped": t425a_h_joint.ar_rows_dropped,
        "reasons": str(dict(t425a_h_joint.exclusion_reasons())),
    })
t425a_cost_frame = pd.DataFrame(t425a_cost)
# The h = 6 row is rebuilt from the cached histories, so it has to reproduce the design the
# fit above used; if it does not, the two paths disagree about what an origin could see.
t425a_h6 = t425a_cost_frame.loc[t425a_cost_frame["h"].eq(T425A_H)]
assert int(t425a_h6["ar_rows_dropped"].iloc[0]) == t425a_design.ar_rows_dropped
assert int(t425a_h6["ar_rows"].iloc[0]) == len(t424a_design.rows)
print("\nwhat the spread half costs the AR fit on fold 0 (metadata only, NOT a forecast run):")
print(t425a_cost_frame.to_string(index=False))


# ## Phase 4 · Step 4.2 · Task 4.2.5b — Fit membership and EX-09 on every fold and horizon
# 
# The whole model trains on the origins where both linear heads are complete: the target scale and
# the joint OLS read those rows and D-052's mask, and the loss runs over them (D-060, D-061, D-071).
# The node scaler and the Granger edges stay on the fold's training positions, and the fold itself
# is not modified. A test origin with no complete row raises if it has a finite label; with no label
# either it is recorded and not forecast (D-072). `STGNN` reads its skip from `ar_skip.skip_concat`,
# of which `skip_features` is the CPI slice (D-073).
# 
# This section audits row counts and exclusions on every fold. It fits the joint OLS, which has no
# seed, on validation folds only: a test fold's training rows include months after 2009, so its head
# and target scale are not fit. Nothing is scored. CPI's presence for D-052's mask is read from its
# as-of levels here, since
# a panel for every origin is 6a's cost; the real mask is used on fold 0 in 4.2.5a's section.
# 

# In[ ]:


# 4.2.5b-run fit membership and EX-09 on every fold and horizon: row counts on every fold,
# the joint OLS on validation folds only, nothing scored
from abacus_core.model.ar_skip import EXCLUSION_INCOMPLETE_HISTORY, LEVELS_REQUIRED
from abacus_core.model.tcn import DILATIONS_BY_HORIZON, KERNEL_SIZE, receptive_field
from abacus_core.tuning.protocol import FIRST_TEST_FOLD_ID

# An origin is dropped exactly when its thirteen levels would start before the grid does.
T425B_FIRST_COMPLETE = LEVELS_REQUIRED - 1 + T425A_LAG
assert T425B_FIRST_COMPLETE == 13

# ---- one as-of history per grid position, built once (D-044)
t425b_grid = t312_folds[T423_H][0].month_ends
t425b_cpi, t425b_components = {}, {}
for t425b_p, t425b_origin in enumerate(t425b_grid):
    if t425b_origin not in t425a_cpi_cache:
        t425a_cpi_cache[t425b_origin] = t424a_cpi_history(t425b_origin, T424A_CPI_ONLY)[0]
    if t425b_origin not in t425a_grid_cache:
        t425a_grid_cache[t425b_origin] = t425a_component_history(t425b_origin)
    t425b_cpi[t425b_p] = t425a_cpi_cache[t425b_origin]
    t425b_components[t425b_p] = t425a_grid_cache[t425b_origin][0]

t425b_months = pd.PeriodIndex(t425b_grid, freq="M")
t425b_affected, t425b_recorded, t425b_ranks, t425b_fits = [], [], {}, 0
for t425b_h in HORIZONS:
    t425b_frame = cpi_pi_target_frames[t425b_h]
    t425b_labels = t425b_frame["target_value"].to_numpy(dtype=float)
    t425b_targets = torch.tensor(t425b_labels)
    t425b_lookback = receptive_field(KERNEL_SIZE, DILATIONS_BY_HORIZON[t425b_h])
    t425b_mask = torch.tensor([
        bool(t425b_cpi[p].loc[t425b_months[p] - t425b_lookback + 1:t425b_months[p]].notna().any())
        for p in range(len(t425b_grid))
    ]) & torch.isfinite(t425b_targets)
    for t425b_fold in t312_folds[t425b_h]:
        t425b_ar = build_ar_design(
            t425b_cpi, fold=t425b_fold, horizon=t425b_h, labels=t425b_labels,
            label_known_at=pd.DatetimeIndex(t425b_frame["target_known_at"]), lag_months=T425A_LAG,
        )
        t425b_joint = build_joint_design(t425b_ar, t425b_components, lag_months=T425A_LAG)
        t425b_train = list(t425b_fold.train_positions)
        assert t425b_joint.exclusions == ()                        # the spread half costs no row
        assert {e.reason for e in t425b_ar.exclusions} <= {EXCLUSION_INCOMPLETE_HISTORY}
        assert set(t425b_train) - set(t425b_joint.positions) == {
            p for p in t425b_train if p < T425B_FIRST_COMPLETE
        }
        # Folds 0-39 only. A later fold's training rows include months after 2009.
        if t425b_fold.fold_id < FIRST_TEST_FOLD_ID:
            _, _, t425b_report, t425b_scale = fit_fold_heads(t425b_joint, t425b_targets, t425b_mask)
            t425b_fits += 1
            t425b_ranks.setdefault(t425b_h, set()).add((t425b_report.rank, t425b_report.n_parameters))
            if len(t425b_joint.positions) < len(t425b_train):
                t425b_affected.append({
                    "h": t425b_h,
                    "fold": t425b_fold.fold_id,
                    "train_positions": len(t425b_train),
                    "fit_rows": len(t425b_joint.positions),
                    "excluded": t425b_ar.exclusion_reasons()[EXCLUSION_INCOMPLETE_HISTORY],
                    "target_mean": round(float(t425b_scale.mean[0]), 3),
                    "target_sd": round(float(t425b_scale.scale[0]), 3),
                })
        t425b_test = build_joint_test_rows(
            t425b_joint, t425b_cpi, t425b_components,
            fold=t425b_fold, labels=t425b_labels,
        )
        assert sorted((*t425b_test.positions, *(e.position for e in t425b_test.exclusions))) == list(
            t425b_fold.test_positions
        )
        for t425b_exclusion in t425b_test.exclusions:
            assert not np.isfinite(t425b_labels[t425b_exclusion.position])
            t425b_recorded.append((t425b_h, t425b_fold.fold_id, str(t425b_exclusion.month), t425b_exclusion.reason))

# DU-004: the only test origin not forecast is 2025-12, once per horizon, in the last fold.
assert [(h, month, reason) for h, _, month, reason in t425b_recorded] == [
    (h, "2025-12", EXCLUSION_INCOMPLETE_HISTORY) for h in HORIZONS
]
assert all(fold == t312_folds[h][-1].fold_id for h, fold, _, _ in t425b_recorded)
assert t425b_affected and all(row["excluded"] > 0 for row in t425b_affected)
print("4.2.5b fit membership on", t425b_fits, "fold and horizon pairs: dropped exactly when position <",
      T425B_FIRST_COMPLETE)
print(pd.DataFrame(t425b_affected).to_string(index=False))
print("rank, parameters per horizon:", {h: sorted(values) for h, values in t425b_ranks.items()})
print("test origins recorded and not forecast:", t425b_recorded)
print("row counts on every fold; the joint OLS and its training statistics on validation folds only; nothing is scored")


# Benchmark Baselines

# In[ ]:


# 5.1.1 Atkeson–Ohanian benchmark

def published_trailing_forecast(target_frames, origins, window_m):
    """Repeat the latest published window_m-month inflation label.

    Uses calendar months and publication dates, following D-043.
    """
    history = target_frames[window_m].copy()
    history["origin"] = pd.to_datetime(history["origin"])
    history["target_known_at"] = pd.to_datetime(
        history["target_known_at"]
    )
    history = history.sort_values("origin")

    if history["origin"].duplicated().any():
        raise ValueError("Duplicate origins in CPI target history")

    values = history["target_value"].to_numpy(dtype=float)
    history_months = history["origin"].dt.to_period("M")
    rows = []

    for origin in pd.DatetimeIndex(origins):
        eligible = (
            np.isfinite(values)
            & (history_months <= origin.to_period("M") - window_m)
            & (history["target_known_at"] <= origin)
        )

        available = history.loc[eligible]
        if available.empty:
            rows.append((np.nan, pd.NaT, pd.NaT))
        else:
            source = available.iloc[-1]
            rows.append((
                float(source["target_value"]),
                source["origin"],
                source["target_known_at"],
            ))

    return pd.DataFrame(
        rows,
        columns=["forecast", "source_origin", "source_known_at"],
    )


ao_frames = {}

for horizon_m in (1, 3, 6, 12):
    frame = cpi_pi_target_frames[horizon_m].copy()

    # AO always uses a trailing 12-month window, at every horizon.
    prediction = published_trailing_forecast(
        cpi_pi_target_frames,
        frame["origin"],
        window_m=12,
    )

    # Assign positionally to preserve the target frame's index.
    frame["ao_forecast"] = prediction["forecast"].to_numpy()
    frame["ao_source_origin"] = prediction["source_origin"].to_numpy()
    frame["ao_source_known_at"] = (
        prediction["source_known_at"].to_numpy()
    )

    published = frame["ao_forecast"].notna()
    assert (
        frame.loc[published, "ao_source_known_at"]
        <= pd.to_datetime(frame.loc[published, "origin"])
    ).all()

    pd.testing.assert_series_equal(
        frame["target_value"],
        cpi_pi_target_frames[horizon_m]["target_value"],
    )

    ao_frames[horizon_m] = frame

ao_df = ao_frames[12].rename(columns={
    "target_value": "ao_target_h12",
    "ao_forecast": "ao_forecast_h12",
})

print("Atkeson–Ohanian benchmark: all four horizons")
print("Origins retained:", len(ao_df))
print("Available h=12 forecasts:",
      ao_df["ao_forecast_h12"].notna().sum())

ao_df.head()


# In[ ]:


# 5.1.2 Seasonal-naive benchmark

def seasonal_naive_forecasts(target_frame, ao_anchor, horizon_m):
    """Repeat the prior-year calendar window when published.

    At h=1, 3 and 6, use the target label at origin o-12.
    At h=12, use AO's published trailing twelve-month window.
    """
    if horizon_m not in (1, 3, 6, 12):
        raise ValueError("Unsupported seasonal forecast horizon")

    history = target_frame.copy()
    history["origin"] = pd.to_datetime(history["origin"])
    history["target_known_at"] = pd.to_datetime(
        history["target_known_at"]
    )
    history["source_month"] = history["origin"].dt.to_period("M")

    if history["source_month"].duplicated().any():
        raise ValueError("Duplicate source months in target frame")

    history = history.set_index("source_month")

    anchor = ao_anchor.copy()
    anchor["origin"] = pd.to_datetime(anchor["origin"])

    if anchor["origin"].duplicated().any():
        raise ValueError("Duplicate AO anchor origins")

    anchor = anchor.set_index("origin")
    rows = []

    for origin in pd.DatetimeIndex(target_frame["origin"]):
        forecast = np.nan
        source_origin = pd.NaT
        source_known_at = pd.NaT

        if horizon_m < 12:
            source_month = origin.to_period("M") - 12
        else:
            source_date = anchor.loc[origin, "ao_source_origin"]
            source_month = (
                pd.Timestamp(source_date).to_period("M")
                if pd.notna(source_date)
                else None
            )

        if source_month is not None and source_month in history.index:
            source = history.loc[source_month]

            if (
                np.isfinite(float(source["target_value"]))
                and pd.notna(source["target_known_at"])
                and source["target_known_at"] <= origin
            ):
                forecast = float(source["target_value"])
                source_origin = source["origin"]
                source_known_at = source["target_known_at"]

        rows.append((forecast, source_origin, source_known_at))

    return pd.DataFrame(
        rows,
        columns=["forecast", "source_origin", "source_known_at"],
    )


seasonal_frames = {}

for horizon_m in (1, 3, 6, 12):
    frame = cpi_pi_target_frames[horizon_m].copy()
    prediction = seasonal_naive_forecasts(
        frame, ao_frames[12], horizon_m
    )

    frame["seasonal_forecast"] = prediction["forecast"].to_numpy()
    frame["seasonal_source_origin"] = (
        prediction["source_origin"].to_numpy()
    )
    frame["seasonal_source_known_at"] = (
        prediction["source_known_at"].to_numpy()
    )

    published = frame["seasonal_forecast"].notna()
    assert published.any(), f"No seasonal forecasts at h={horizon_m}"

    assert (
        pd.to_datetime(
            frame.loc[published, "seasonal_source_known_at"]
        )
        <= pd.to_datetime(frame.loc[published, "origin"])
    ).all()

    if horizon_m < 12:
        actual_months = pd.DatetimeIndex(
            frame.loc[published, "seasonal_source_origin"]
        ).to_period("M")
        expected_months = (
            pd.DatetimeIndex(
                frame.loc[published, "origin"]
            ).to_period("M")
            - 12
        )
        assert actual_months.equals(expected_months)

    pd.testing.assert_series_equal(
        frame["target_value"],
        cpi_pi_target_frames[horizon_m]["target_value"],
    )

    seasonal_frames[horizon_m] = frame


# Known-answer checks: distinguish the correct calendar window
# from the earlier AO-anchored window at shorter horizons.
for check_h, expected_value in ((1, 2.4), (3, 4.8), (6, 7.2)):
    check_frame = pd.DataFrame({
        "origin": pd.to_datetime([
            "1999-02-28", "1999-03-31", "2000-03-31"
        ]),
        "target_value": [99.0, expected_value, np.nan],
        "target_known_at": pd.to_datetime([
            "1999-12-01", "1999-12-01", None
        ]),
    })
    check_anchor = pd.DataFrame({
        "origin": check_frame["origin"],
        "ao_source_origin": pd.to_datetime([
            None, None, "1999-02-28"
        ]),
    })

    check_prediction = seasonal_naive_forecasts(
        check_frame, check_anchor, check_h
    )

    assert check_prediction.loc[2, "forecast"] == expected_value
    assert (
        check_prediction.loc[2, "source_origin"]
        == pd.Timestamp("1999-03-31")
    )

    # An unpublished historical label must remain unavailable.
    unpublished = check_frame.copy()
    unpublished.loc[1, "target_known_at"] = pd.Timestamp("2000-04-01")
    unavailable_prediction = seasonal_naive_forecasts(
        unpublished, check_anchor, check_h
    )
    assert pd.isna(unavailable_prediction.loc[2, "forecast"])


np.testing.assert_allclose(
    seasonal_frames[12]["seasonal_forecast"].to_numpy(),
    ao_frames[12]["ao_forecast"].to_numpy(),
    equal_nan=True,
)

seasonal_df = seasonal_frames[12].rename(columns={
    "target_value": "seasonal_target_h12",
    "seasonal_forecast": "seasonal_forecast_h12",
})

print("Seasonal-naive: prior-year calendar windows below h=12")
for horizon_m, frame in seasonal_frames.items():
    print(
        f"h={horizon_m}: "
        f"{frame['seasonal_forecast'].notna().sum()} forecasts"
    )

print("PASS: shorter-horizon known-answer and publication checks")
print("PASS: h=12 matches AO, including missingness")


# In[ ]:


# 6a-root: with ABACUS_6A_ROOT set, claim the run's output root before the first benchmark freezes and resolve
# the code commit. A root that already exists is refused, so a rerun goes to a new root. The benchmark freeze
# (5.1.1, 5.1.3, 5.2.1), the benchmark panels and tables (6a.2.4) and 6a.EXE's fits and panel all go under it.
import os
from pathlib import Path

from abacus_core.run_manifest import resolve_code_commit

T6A_ROOT, T6A_COMMIT = None, None
if "ABACUS_6A_ROOT" in os.environ:
    T6A_COMMIT = resolve_code_commit(cwd=PROJECT_ROOT)                # a record with no commit is not a record
    T6A_ROOT = Path(os.environ["ABACUS_6A_ROOT"])
    T6A_ROOT.mkdir(parents=True, exist_ok=False)

# PR-3.12: the test period is fit and scored only by a full run from a verified freeze, the authority 6a.EXE's
# test matrix already needs. Without it the benchmark cells fit and score the validation folds only, so a run
# that builds the bundle or searches validation neither fits the test folds nor prints a test score (Heera, #232).
from abacus_core.tuning.oos import load_authority

T6A_TEST_PERIOD = False
if os.environ.get("ABACUS_6A_FULL") == "1" and os.environ.get("ABACUS_6A_PERIOD", "test") == "test":
    if "ABACUS_6A_FREEZE" not in os.environ or "ABACUS_6A_EXPECT" not in os.environ:
        raise RuntimeError("the test period needs a verified freeze: set ABACUS_6A_FREEZE and ABACUS_6A_EXPECT")
    load_authority(os.environ["ABACUS_6A_FREEZE"], os.environ["ABACUS_6A_EXPECT"])   # raises unless require_frozen accepts it
    T6A_TEST_PERIOD = True


# In[ ]:


# 5.1.3 Gasoline-oil bridge regression (DU-009: B1-B6 tuning registry via abacus_core.benchmarks.tuning,
# fit with abacus_core.benchmarks.bridge_baseline). Each candidate is fit on the PR-3.14-trimmed
# validation folds only; the winner per horizon is selected there, then a separate OOS rerun fits
# only the frozen winner on the remaining test folds -- the losing candidates never touch test data.

from abacus_core.benchmarks.bridge_baseline import bridge_benchmark
from abacus_core.model.artefacts import persist_benchmark_freeze
from abacus_core.benchmarks.tuning import (
    BRIDGE_CANDIDATES, freeze_selection, select_candidate, validation_required_mask, verify_freeze,
)

# Partitioned by actual trim membership, not by position: trim.fold_ids is not always the
# first len(fold_ids) folds by index, so a length-based slice can leak a validation fold
# into "test" (or the reverse) when it is not (HTM3 review of PR #217).
T513_TRIM_FOLD_IDS = {t513_h: frozenset(t312_trim[t513_h].fold_ids) for t513_h in HORIZONS}
T513_VALIDATION_FOLDS = {
    t513_h: tuple(w for w in t312_folds[t513_h] if w.fold_id in T513_TRIM_FOLD_IDS[t513_h])
    for t513_h in HORIZONS
}
T513_TEST_FOLDS = {
    t513_h: tuple(w for w in t312_folds[t513_h] if w.fold_id not in T513_TRIM_FOLD_IDS[t513_h])
    for t513_h in HORIZONS
}


def t513_harness_frame(t513_raw_frames_by_h):
    """Adapt bridge_benchmark's own per-horizon output into the harness's (fold_id, h, origin,
    target_value, forecast) row shape."""
    t513_combined = pd.concat(t513_raw_frames_by_h.values(), ignore_index=True).rename(
        columns={"horizon_m": "h", "bridge_forecast": "forecast"},
    )[["fold_id", "h", "origin", "target_value", "forecast"]].copy()
    t513_combined["fold_id"] = t513_combined["fold_id"].astype(int)
    t513_combined["h"] = t513_combined["h"].astype(int)
    return t513_combined


BRIDGE_CANDIDATE_VALIDATION_RAW = {}
BRIDGE_CANDIDATE_VALIDATION_HARNESS = {}
for t513_candidate in BRIDGE_CANDIDATES:
    t513_raw = bridge_benchmark(
        cpi_pi_target_frames,
        T513_VALIDATION_FOLDS,
        events_by_series=t311_events_by_series,
        policies=t311_policies,
        first_vintages=t311_first_vintages,
        monthly_history_asof=monthly_history_asof,
        ar_lags=t513_candidate.ar_lags,
        market_lag_count=t513_candidate.market_lag_count,
    )
    BRIDGE_CANDIDATE_VALIDATION_RAW[t513_candidate.candidate_id] = t513_raw
    BRIDGE_CANDIDATE_VALIDATION_HARNESS[t513_candidate.candidate_id] = t513_harness_frame(t513_raw)

BRIDGE_SELECTIONS = {}
BRIDGE_FROZEN = {}
for t513_h in HORIZONS:
    t513_required = validation_required_mask(T513_VALIDATION_FOLDS[t513_h], t513_h, t312_trim[t513_h])
    t513_result = select_candidate("bridge", t513_h, t513_required, BRIDGE_CANDIDATE_VALIDATION_HARNESS)
    BRIDGE_SELECTIONS[t513_h] = t513_result
    t513_winner = next(c for c in BRIDGE_CANDIDATES if c.candidate_id == t513_result.selected_candidate_id)
    BRIDGE_FROZEN[t513_h] = freeze_selection(
        t513_result,
        candidate_params={"ar_lags": list(t513_winner.ar_lags), "market_lag_count": t513_winner.market_lag_count},
    )

if T6A_ROOT is not None:                                             # the OOS rerun verifies the freeze read back from disk
    BRIDGE_FROZEN = persist_benchmark_freeze(T6A_ROOT, BRIDGE_FROZEN)

print("Gasoline-oil bridge: per-horizon tuned selection (B1-B6, DU-009)")
for t513_h, t513_result in BRIDGE_SELECTIONS.items():
    print(f"  h={t513_h}: winner={t513_result.selected_candidate_id} pooled_mse={t513_result.pooled_mse:.6f}")
    for t513_row in t513_result.trace:
        print(f"    {t513_row.candidate_id}: eligible={t513_row.eligible} reason={t513_row.reason!r} "
              f"n_scored={t513_row.n_scored}/{t513_row.n_required} pooled_mse={t513_row.pooled_mse}")

# OOS rerun: only the frozen winner is fit on the test folds, and only with T6A_TEST_PERIOD (6a-root); its
# validation-fold forecasts are already computed above and are reused rather than refit.
bridge_frames = {}
for t513_h in HORIZONS:
    t513_winner_id = BRIDGE_SELECTIONS[t513_h].selected_candidate_id
    t513_winner = next(c for c in BRIDGE_CANDIDATES if c.candidate_id == t513_winner_id)
    verify_freeze(
        BRIDGE_FROZEN[t513_h], candidate_id=t513_winner_id,
        candidate_params={"ar_lags": list(t513_winner.ar_lags), "market_lag_count": t513_winner.market_lag_count},
    )
    t513_validation_raw = BRIDGE_CANDIDATE_VALIDATION_RAW[t513_winner_id][t513_h]
    if T6A_TEST_PERIOD and T513_TEST_FOLDS[t513_h]:
        t513_test_raw = bridge_benchmark(
            cpi_pi_target_frames,
            {t513_h: T513_TEST_FOLDS[t513_h]},
            events_by_series=t311_events_by_series,
            policies=t311_policies,
            first_vintages=t311_first_vintages,
            monthly_history_asof=monthly_history_asof,
            ar_lags=t513_winner.ar_lags,
            market_lag_count=t513_winner.market_lag_count,
        )[t513_h]
        bridge_frames[t513_h] = pd.concat([t513_validation_raw, t513_test_raw], ignore_index=True)
    else:
        bridge_frames[t513_h] = t513_validation_raw

bridge_summary = pd.DataFrame([
    {
        "horizon_m": horizon_m,
        "test_origins": len(frame),
        "forecasts": int(frame["bridge_forecast"].notna().sum()),
        "scoreable": int((frame["bridge_forecast"].notna() & frame["target_value"].notna()).sum()),
        "missing_predictors": int(frame["status"].eq("missing_predictors").sum()),
        "training_failures": int(frame["status"].isin(["insufficient_training", "rank_deficient_training"]).sum()),
    }
    for horizon_m, frame in bridge_frames.items()
])

print("\nGasoline-oil bridge: tuned specification per horizon (validation, and OOS test with T6A_TEST_PERIOD)")
print(bridge_summary.to_string(index=False))

print("\nFold 0 training rows:")
for horizon_m, frame in bridge_frames.items():
    counts = frame.loc[frame["fold_id"] == 0, "training_rows"].unique()
    print(f"h={horizon_m}: {counts.tolist()}")

bridge_frames[12].head()


# In[ ]:


# 5.1.4 Matched-horizon random walk and MASE denominator
# #226: the scale is `evaluation.mase_denominator` itself, not a second copy of
# the same arithmetic -- `mase_training_sample_size` shares its eligibility mask,
# so the notebook's "102 eligible errors" known-answer check stays meaningful.
from abacus_core.evaluation import mase_denominator, mase_training_sample_size

rw_frames = {}
mase_rows = []

for horizon_m in (1, 3, 6, 12):
    frame = cpi_pi_target_frames[horizon_m].copy()
    frame["h"] = horizon_m   # evaluation.mase_denominator requires an h column (#226)

    prediction = published_trailing_forecast(
        cpi_pi_target_frames,
        frame["origin"],
        window_m=horizon_m,
    )

    frame["rw_forecast"] = (
        prediction["forecast"].to_numpy()
    )
    frame["rw_source_origin"] = (
        prediction["source_origin"].to_numpy()
    )
    frame["rw_source_known_at"] = (
        prediction["source_known_at"].to_numpy()
    )

    published = frame["rw_forecast"].notna()
    assert published.any(), (
        f"No RW forecasts at h={horizon_m}"
    )
    assert (
        pd.to_datetime(
            frame.loc[published, "rw_source_known_at"]
        )
        <= pd.to_datetime(
            frame.loc[published, "origin"]
        )
    ).all()

    pd.testing.assert_series_equal(
        frame["target_value"],
        cpi_pi_target_frames[horizon_m]["target_value"],
    )

    rw_frames[horizon_m] = frame

    for fold in t312_folds[horizon_m]:
        scale = mase_denominator(
            frame, fold, horizon_m, forecast_column="rw_forecast"
        )
        count = mase_training_sample_size(
            frame, fold, horizon_m, forecast_column="rw_forecast"
        )

        # Held-out outcomes must not affect the training scale.
        perturbed = frame.copy()
        test_origins = pd.DatetimeIndex(
            fold.month_ends
        )[list(fold.test_positions)]

        held_out = pd.DatetimeIndex(
            frame["origin"]
        ).isin(test_origins)

        perturbed.loc[
            held_out, "target_value"
        ] = 1_000_000.0

        changed_scale = mase_denominator(
            perturbed, fold, horizon_m, forecast_column="rw_forecast"
        )
        changed_count = mase_training_sample_size(
            perturbed, fold, horizon_m, forecast_column="rw_forecast"
        )

        assert changed_scale == scale
        assert changed_count == count

        mase_rows.append({
            "fold_id": fold.fold_id,
            "horizon_m": horizon_m,
            "mase_denominator": scale,
            "training_errors": count,
        })


# AO and matched RW must agree at h=12, including missingness.
np.testing.assert_allclose(
    rw_frames[12]["rw_forecast"].to_numpy(),
    ao_frames[12]["ao_forecast"].to_numpy(),
    equal_nan=True,
)

mase_denominators = pd.DataFrame(mase_rows)

# Known-answer check for the data snapshot reviewed by the team.
fold0_h6 = mase_denominators.loc[
    (mase_denominators["fold_id"] == 0)
    & (mase_denominators["horizon_m"] == 6)
]

assert len(fold0_h6) == 1

assert int(
    fold0_h6["training_errors"].iloc[0]
) == 102, (
    "Expected 102 eligible RW errors for fold 0 at h=6. "
    "Check for double purging or a changed data snapshot."
)

# In the reviewed historical dataset, AO and RW must differ
# below h=12. Compare by origin rather than row position.
for check_h in (1, 3, 6):
    ao_check = ao_frames[check_h][
        ["origin", "ao_forecast"]
    ].copy()
    rw_check = rw_frames[check_h][
        ["origin", "rw_forecast"]
    ].copy()

    ao_check["origin"] = pd.to_datetime(
        ao_check["origin"]
    )
    rw_check["origin"] = pd.to_datetime(
        rw_check["origin"]
    )

    comparison = ao_check.merge(
        rw_check,
        on="origin",
        how="inner",
        validate="one_to_one",
    )

    ao_values = comparison[
        "ao_forecast"
    ].to_numpy(dtype=float)
    rw_values = comparison[
        "rw_forecast"
    ].to_numpy(dtype=float)

    common = (
        np.isfinite(ao_values)
        & np.isfinite(rw_values)
    )

    assert common.any(), (
        f"No common AO/RW forecasts at h={check_h}"
    )
    assert not np.allclose(
        ao_values[common],
        rw_values[common],
    ), (
        f"AO and RW unexpectedly coincide at h={check_h}"
    )


rw_df = rw_frames[12].rename(columns={
    "target_value": "rw_target_h12",
    "rw_forecast": "rw_forecast_h12",
})

print("Matched-horizon RW: all four horizons")
print(
    "Fold-specific MASE denominators:",
    len(mase_denominators),
)

print("\nFold 0 denominators:")
print(
    mase_denominators.loc[
        mase_denominators["fold_id"] == 0
    ].to_string(index=False)
)

print("\nPASS: held-out targets do not change MASE scales")
print("PASS: fold 0 at h=6 has 102 eligible training errors")
print("PASS: h=12 RW matches AO, including missingness")
print("PASS: AO and RW differ below h=12")

mase_denominators.head()


# ### Task 6a.0.1 — The run matrix on this notebook's folds
# 
# One fit per (case, arm, horizon, fold, seed); the CPI-only case is λ = 0 and the forecast-all case
# λ > 0 (PR-12.1), on the same folds and seeds, so the H2 contrast is paired. The cell below only counts:
# it enumerates the test matrix from each horizon's own folds and the unreduced validation candidates
# from PR-3.14's trim (`t312_trim`), then prints PR-18.2's ledger. Nothing is fitted. D-079 records a
# measured per-fit time for planning; the ledger below is unchanged by it.

# In[ ]:


# 6a.0.1-run: the run matrix on this notebook's folds and the pre-registered compute ledger (PR-18.1, PR-18.2)
from abacus_core.model.run_specs import CASES, VALIDATION_SEEDS, budget_hours, enumerate_runs, test_fold_ids
from abacus_core.seeding import SEEDS

t6a_test_ids = {h: test_fold_ids(t312_folds[h]) for h in HORIZONS}    # original ids, 2010-01..2025-12 blocks only
T6A_FOLDS = len(t6a_test_ids[HORIZONS[0]])
assert all(len(ids) == T6A_FOLDS for ids in t6a_test_ids.values())    # one test fold count on the whole ladder
t6a_matrix = tuple(sorted(spec for h in HORIZONS for spec in enumerate_runs(horizons=(h,), fold_ids=t6a_test_ids[h])))
assert len(t6a_matrix) == len(CASES) * len(HORIZONS) * len(SEEDS) * T6A_FOLDS   # 2 cases x 4 h x Arm 1 x 5 seeds x folds
t6a_validation_matrix = tuple(sorted(                                # PR-3.14's trim, built once in 3.1.2 as t312_trim
    spec for h in HORIZONS for spec in enumerate_runs(horizons=(h,), fold_ids=t312_trim[h].fold_ids, seeds=VALIDATION_SEEDS)
))                                                                    # DU-007: validation fits seeds 0/1/2, the test matrix all five
assert (T6A_FOLDS, len(t6a_matrix), len(t6a_validation_matrix)) == (64, 2_560, 912)
T6A_PR_18_1_FITS = 14_080                                             # 12,800 core + 1,280 N sensitivity
print("test matrix on this notebook's", T6A_FOLDS, "test folds (2 cases x 4 h x Arm 1 x 5 seeds):", len(t6a_matrix), "fits")
print("6a.EXE runs both cases,", len(t6a_matrix), "fits")
print("validation matrix (unreduced, Arm 1, default configuration, seeds 0/1/2):", len(t6a_validation_matrix), "fits")
print("PR-18.2 ledger for", T6A_PR_18_1_FITS, "fits, hours at 20/30/60/120 s per fit:",
      [round(budget_hours(T6A_PR_18_1_FITS, s), 1) for s in (20, 30, 60, 120)])


# ## Phase 6a · Step 6a.0/6a.2 · Tasks 6a.0.1, 6a.2.1, 6a.2.2, 6a.2.6 — run matrix and the OOS execution loop (fold 0 smoke)
# 
# One fit per (case, arm, horizon, fold, seed). The CPI-only case is λ = 0 and the forecast-all case
# λ > 0 (PR-12.1), run on the same folds, graphs and seeds, so the H2 contrast is paired by
# construction. Every fit builds a fresh model, trains for the fixed 20 epochs with no validation
# input (PR-3.8, D-066) and keeps attention and embeddings at the origin step (D-061). The seed
# ensemble averages the five seeds' forecasts per origin and reports their dispersion (PR-15.4);
# scoring is 6b's.
# 
# The first cell counts the matrix on this notebook's folds and prints PR-18.2's ledger. The second
# fits fold 0 at h = 6 for both cases and all five seeds with the joint heads attached: the AR and
# decomposition heads start from one joint OLS fit on the fold's complete-history rows and train with
# the network under the head groups (D-064). The rows, the test rows and their exclusions are built for
# one fold and one horizon by `build_joint_fold_inputs_from_histories`, and forecasts are counted from
# the retained test positions. It is a plumbing check, not a result. The targets are CPI and the 29
# auxiliary nodes, all first release (D-089): the levels are built once here, on the 432-month grid, and
# 6a.EXE reuses them, and each fold cuts its labels at its first forecast origin. Five cells the oldest
# vintage does not hold are left empty and printed. The full matrix is run by 6a.EXE, not here.

# In[ ]:


# 6a.2-run: fold 0 at h = 6, both cases x five seeds, fitted and seed-ensembled; a plumbing check, not a result.
from abacus_core.model.aux_labels import build_auxiliary_labels, first_release_levels
from abacus_core.model.walkforward import build_joint_fold_inputs_from_histories, ensemble, fit_one, run_matrix
from abacus_core.timing import VALIDATION_LABEL_BOUND

# D-089: the 29 auxiliary levels are first release, like the CPI target. Built once; 6a.EXE reuses t6a_aux.
T6A_AUX_NODES = tuple(core["node_set"]["predictors"])
if not ((CPI_NODE, *T6A_AUX_NODES) == tuple(t312_nodes) and len(T6A_AUX_NODES) == 29):
    raise ValueError("the notebook's nodes are not the CPI node plus the 29 auxiliary predictors")
t6a_grid = pd.PeriodIndex(month_ends, freq="M")
t6a_aux = first_release_levels(
    {series: frame.loc[frame["state"].eq("finite")].drop(columns=["state"]) for series, frame in t311_events_by_series.items()},
    t6a_grid, nodes=t312_nodes, first_vintages=t311_first_vintages,
    aggregate=lambda series, events: monthly_aggregate(events, t311_policies[series]),
    represent=lambda wide: represent_levels(wide, t311_policies),
)
print("auxiliary levels:", t6a_aux.levels.shape, "- cells emptied for lacking an oldest vintage:", t6a_aux.nulled_cells)
T6A_NULLED_CELLS = 5                                                  # D-089: five cells on this snapshot; a change is a data change to look at
if len(t6a_aux.nulled_cells) != T6A_NULLED_CELLS:
    raise ValueError(f"expected {T6A_NULLED_CELLS} emptied auxiliary cells, found {len(t6a_aux.nulled_cells)}: {t6a_aux.nulled_cells}")
t6a_aux_frames = (t6a_aux.levels, t6a_aux.endpoint_known_at, t6a_aux.oldest_levels)
if not all(frame.index.equals(t6a_grid) for frame in t6a_aux_frames):
    raise ValueError("an auxiliary frame is not on the month grid")
for h, t6a_frame in cpi_pi_target_frames.items():                   # column 0 is the frozen first-release CPI target
    t6a_cpi_label = build_auxiliary_labels(
        t6a_aux.levels, horizon=h, target_node=CPI_NODE, auxiliary_nodes=T6A_AUX_NODES, label_bound=t6a_grid[-1],
    ).labels[:, 0].double().numpy()
    t6a_cpi_target = t6a_frame["target_value"].to_numpy(dtype=float)
    t6a_cpi_known = np.isfinite(t6a_cpi_target)
    if not np.isfinite(t6a_cpi_label[t6a_cpi_known]).all():
        raise ValueError("the CPI label is not finite where the CPI target is known")
    if not np.allclose(t6a_cpi_label[t6a_cpi_known], t6a_cpi_target[t6a_cpi_known], rtol=1e-6):
        raise ValueError(f"the CPI label differs from the frozen CPI target at h = {h}")
t6a_target_nodes = tuple(t312_nodes.index(n) for n in (CPI_NODE, *T6A_AUX_NODES))
if not t6a_target_nodes[0] == t425_cpi:
    raise ValueError("the CPI node is not column 0 of the target nodes")

t6a_deterministic, t6a_threads = torch.are_deterministic_algorithms_enabled(), torch.get_num_threads()
torch.use_deterministic_algorithms(True)                              # PR-19.6: refits are bit-identical
torch.set_num_threads(1)
t6a_inputs = build_joint_fold_inputs_from_histories(
    t423_fold, T423_H, t423_panels, cpi_pi_target_frames, t6a_target_nodes, t424_graph.edge_index, t424_graph.edge_type,
    cpi_histories=t425b_cpi, component_histories=t425b_components, lag_months=T425A_LAG,
    auxiliary=build_auxiliary_labels(
        t6a_aux.levels, horizon=T423_H, target_node=CPI_NODE, auxiliary_nodes=T6A_AUX_NODES,
        label_bound=VALIDATION_LABEL_BOUND, endpoint_known_at=t6a_aux.endpoint_known_at,
        label_known_by=t423_fold.test_start, proxy_nodes=tuple(t312_nodes), proxy_first_vintage=t311_first_vintages,
        proxy_oldest_levels=t6a_aux.oldest_levels,
    ),
)
# The selected rows are a subset of the fold's origins; their features are the unfiltered batches' rows.
t6a_train_pos = [int(p) for p in t6a_inputs.train.origin]
t6a_test_pos = [int(p) for p in t6a_inputs.test.origin]
if not t6a_train_pos == [p for p in t423_train if p in set(t6a_train_pos)]:
    raise ValueError("the joint inputs' training origins are not a subset of 4.2.3's, in order")
if not torch.equal(t6a_inputs.train.x, t423_train_batch.x[[t423_train.index(p) for p in t6a_train_pos]]):
    raise ValueError("the joint training features are not 4.2.3's rows")
if not torch.equal(t6a_inputs.test.x, t423_test_batch.x[[t423_test.index(p) for p in t6a_test_pos]]):
    raise ValueError("the joint test features are not 4.2.3's rows")
t6a_train_pick, t6a_test_pick = [t423_train.index(p) for p in t6a_train_pos], [t423_test.index(p) for p in t6a_test_pos]
if not torch.equal(t6a_inputs.train.y[:, 0], t423_train_batch.y[t6a_train_pick]):     # the helper's labels are 4.2.3's
    raise ValueError("the joint training labels are not 4.2.3's")
if not torch.equal(t6a_inputs.test.y[:, 0], t423_test_batch.y[t6a_test_pick]):
    raise ValueError("the joint test labels are not 4.2.3's")
if not torch.equal(t6a_inputs.test.y_mask[:, 0], t423_test_batch.y_mask[t6a_test_pick]):
    raise ValueError("the joint test label mask is not 4.2.3's")
if not (len(t6a_test_pos) + len(t6a_inputs.test_exclusions) == len(t423_test) and t6a_test_pos):
    raise ValueError("the retained and excluded test origins do not account for 4.2.3's test rows")
t6a_specs = enumerate_runs(horizons=(T423_H,), fold_ids=(T423_FOLD_ID,))
t6a_results = run_matrix(t6a_specs, {(T423_H, T423_FOLD_ID, "arm1"): t6a_inputs}.__getitem__)
t6a_refit = fit_one(t6a_specs[0], t6a_inputs)
torch.use_deterministic_algorithms(t6a_deterministic)
torch.set_num_threads(t6a_threads)

if not len(t6a_results) == len(CASES) * 5:
    raise RuntimeError(f"{len(t6a_results)} fits returned, not {len(CASES) * 5}")
if not all(len(r.forecasts) == len(t6a_test_pos) and np.isfinite(r.losses).all() for r in t6a_results):
    raise RuntimeError("a fit returned the wrong number of forecasts or a non-finite loss")
if not t6a_refit.losses == t6a_results[0].losses:
    raise RuntimeError("the seed-0 refit's losses are not bit-identical")
if not [f.value for f in t6a_refit.forecasts] == [f.value for f in t6a_results[0].forecasts]:
    raise RuntimeError("the seed-0 refit's forecasts are not bit-identical")
t6a_by_case = {case: [r for r in t6a_results if r.spec.case == case] for case in CASES}
# K = 30: λ now weights the auxiliary labels (D-062)
if not any(a.losses != b.losses for a, b in zip(*t6a_by_case.values())):
    raise RuntimeError("the two cases produced identical losses at K = 30")
t6a_ensemble = ensemble(t6a_results)
if not len(t6a_ensemble) == len(CASES) * len(t6a_test_pos):
    raise RuntimeError(f"the ensemble holds {len(t6a_ensemble)} forecasts, not {len(CASES) * len(t6a_test_pos)}")
t6a_seconds = float(np.mean([r.wall_seconds for r in t6a_results]))
t6a_report = t6a_inputs.head_report
print("joint OLS start: rank", t6a_report.rank, "of", t6a_report.n_parameters, "parameters on", t6a_report.n_rows, "rows")
for t6a_fit in (*t6a_results, t6a_refit):                             # D-058: a rank-deficient start is reported, not hidden
    if t6a_fit.head_report.rank < t6a_fit.head_report.n_parameters:
        print("RANK-DEFICIENT joint OLS start:", t6a_fit.spec.case, "seed", t6a_fit.spec.seed, t6a_fit.head_report)
print("fold", T423_FOLD_ID, "at h =", T423_H, ":", len(t6a_results), "fits on", len(t6a_train_pos), "rows,",
      len(t6a_test_pos), "forecasts per fit,", round(t6a_seconds, 2),
      "s per fit; seed-0 refit bit-identical; the two cases differ at K = 30")
print("CPU-hours at the measured rate: this notebook's matrix", round(budget_hours(len(t6a_matrix), t6a_seconds), 2),
      "; PR-18.1's", T6A_PR_18_1_FITS, "fits", round(budget_hours(T6A_PR_18_1_FITS, t6a_seconds), 2))
for t6a_case in CASES:
    t6a_sd = [e.sd for e in t6a_ensemble if e.case == t6a_case]
    print(t6a_case, ": seed SD of the forecast per origin, min", round(min(t6a_sd), 4), "max", round(max(t6a_sd), 4))


# ### Task 6a.2.5 — artefacts for interpretability and run identity
# 
# Each fit gets one directory under a caller-supplied root: its forecasts and losses, the encoder
# output, attention and embeddings at the origin step with the graph they refer to, and a run
# manifest whose identity covers the code commit, the configuration, the pre-registration and the
# seed (Invariant 7). 7.2 reads these, so interpretability needs no rerun. Here fold 0's ten fits, the
# results of the execution loop above, are written to a temporary root, read back and compared, and the
# root is deleted; nothing is written under the checkout. A fit's forecasts are the retained test origins
# and its declared exclusions are recorded beside them, so the stored rows and counts are checked against
# the retained positions. The fold's seed ensemble is also written as a scored panel (targets, forecasts,
# the scoring mask and a MASE reference, each with a digest) and read back. This smoke round trip is not
# the full per-fit persistence of the #83 run. It records a placeholder commit because its manifests are
# discarded, and a placeholder MASE scale of 1, because the MASE reference is 6b's; 6a.EXE, with `ABACUS_6A_ROOT`
# set, streams every fit to that root and writes the scored `stgnn` panel with the notebook's
# RW-denominator MASE reference.
# 

# In[ ]:


# 6a.2.5-run: fold 0's fits written to a temporary root and read back; encoder output, attention, forecasts, origins and exclusions compared; root deleted.
import shutil
import tempfile

from abacus_core.model.artefacts import (artefact_dir, iter_fits, panel_from_ensemble, prereg_digest, read_fit, read_panel,
                                         write_fit, write_panel)
from abacus_core.run_manifest import config_digest

T6A_PREREG_HASH = prereg_digest(PROJECT_ROOT)                         # the digest ExperimentRun admits (PR-19.7)
T6A_SMOKE_COMMIT = "0" * 40                                           # 6a.EXE records the real commit
t6a_root = Path(tempfile.mkdtemp())
try:
    for t6a_result in t6a_results:
        write_fit(t6a_result, t6a_root, code_commit=T6A_SMOKE_COMMIT, prereg_hash=T6A_PREREG_HASH,
                  freeze_digest=None)   # the smoke fit runs outside any tuning freeze
    t6a_paths = list(iter_fits(t6a_root))
    if len(t6a_paths) != len(t6a_results):
        raise RuntimeError(f"{len(t6a_paths)} fits on disk, not {len(t6a_results)}")
    if {*t6a_paths} != {artefact_dir(t6a_root, r.spec) for r in t6a_results}:
        raise RuntimeError("the fits on disk are not the fits written")
    for t6a_result in t6a_results:
        t6a_stored = read_fit(artefact_dir(t6a_root, t6a_result.spec), freeze_digest=None)
        if (t6a_stored.manifest.seed, t6a_stored.manifest.arm) != (t6a_result.spec.seed, t6a_result.spec.arm):
            raise RuntimeError("a stored fit's seed or arm differs from the spec")
        if not np.array_equal(t6a_stored.arrays["h0"], t6a_result.h0.numpy()):
            raise RuntimeError("a stored encoder output differs from the fit's")
        if not all(np.array_equal(t6a_stored.arrays[f"attention_{i}"], a.numpy())
                   for i, a in enumerate(t6a_result.attention)):
            raise RuntimeError("a stored attention array differs from the fit's")
        if [f["value"] for f in t6a_stored.record["forecasts"]] != [f.value for f in t6a_result.forecasts]:
            raise RuntimeError("a stored forecast differs from the fit's")
        if [f["origin"] for f in t6a_stored.record["forecasts"]] != [month_ends[p].isoformat() for p in t6a_test_pos]:
            raise RuntimeError("a stored forecast origin differs from the retained origins")
        if [(e["position"], e["month"], e["reason"], e["detail"]) for e in t6a_stored.record["exclusions"]] != [
                (e.position, str(e.month), e.reason, e.detail) for e in t6a_inputs.test_exclusions]:
            raise RuntimeError("a stored exclusion differs from the declared one")
    t6a_bytes = sum(p.stat().st_size for p in t6a_root.rglob("*") if p.is_file())   # the fits only
    t6a_panel = pd.concat([panel_from_ensemble(
        [e for e in t6a_ensemble if e.case == t6a_case], cpi_pi_target_frames, model_id="stgnn",
        config_id=config_digest(next(r.spec.hyperparameters for r in t6a_results if r.spec.case == t6a_case)),
    ) for t6a_case in CASES], ignore_index=True)
    t6a_mase = t6a_panel[["fold_id", "h"]].drop_duplicates().assign(scale=1.0)   # placeholder: MASE scaling is 6b's
    t6a_stored_panel = read_panel(write_panel(t6a_panel, t6a_mase, t6a_root, name="smoke", period="smoke",
                                              code_commit=T6A_SMOKE_COMMIT, freeze_digest=None), freeze_digest=None)
    pd.testing.assert_frame_equal(t6a_stored_panel.panel, t6a_panel.sort_values(
        ["model_id", "case", "arm", "fold_id", "h", "origin"], kind="mergesort").reset_index(drop=True))
    if len(t6a_stored_panel.panel) != len(t6a_ensemble) or not t6a_stored_panel.panel["scored"].any():
        raise RuntimeError("the stored panel is short or scores no row")
finally:
    shutil.rmtree(t6a_root)
print("6a.2.5:", len(t6a_paths), "fits written and read back with equal encoder output, attention, forecasts, origins and",
      "exclusions, and a scored panel of", len(t6a_stored_panel.panel), "rows with its digests;",
      len(t6a_test_pos), "retained origins and", len(t6a_inputs.test_exclusions), "declared exclusions each;",
      round(t6a_bytes / len(t6a_paths) / 1024, 1), "KiB per fit, about",
      round(t6a_bytes / len(t6a_paths) * len(t6a_matrix) / 2**20), "MiB for this notebook's matrix")


# ### Task 6a.EXE — the full base matrix, timed (#83)
# 
# Off by default: CI's runner ceiling (#149) leaves no room for the full matrix, so this runs only
# with `ABACUS_6A_FULL=1`. `ABACUS_6A_PERIOD` picks the folds: `test` (default) is the test
# matrix, and it runs only from a verified tuning freeze: `ABACUS_6A_FREEZE` names the freeze and
# `ABACUS_6A_EXPECT` the expected context `check-freeze --expect` reads, `require_frozen` must accept
# both before any frame is built (PR-3.12), every spec carries its cell's frozen settings, and nothing
# runs without them; `validation` needs the quarterly validation matrix from #201, raises while it is
# unavailable, and runs only an approved selection of its specs, read from the JSON list of
# run specs at `ABACUS_6A_APPROVED_SELECTION`; the candidate matrix alone is not approval, and
# an empty, duplicated, out-of-matrix or seed-incomplete selection (checked for each case a fold holds),
# raises before any fit, and any other period raises. Validation fits seeds 0, 1 and 2 and the test
# period all five (DU-007); the validation matrix holds the default configuration only, and tuned
# candidates reach it once the tuning freeze is wired in. Both cases run (`T6A_CASES`) and a selection may hold either or both:
# the CPI and 29 auxiliary labels are built for every selected fold, before any worker starts, and passed to the inputs (D-089); `cpi_only` has λ = 0, so they do not enter its loss, and `forecast_all` weights them. It fits every selected (horizon, fold, seed) on Arm 1 in
# `ABACUS_6A_WORKERS` worker processes (default: 6, the fastest on an M1 Pro, fewer when the CPU limit or the available RAM allows fewer; the cap is printed), one thread each, so the forecasts
# are bit-identical to a serial run (PR-19.6). The as-of frames depend on the origin only, so
# only the selected folds' are built, each once, in parallel, and shared. Every fit has the joint
# heads attached and forecasts the fold's retained test positions. It prints wall time
# per stage; with `ABACUS_6A_ROOT` set it also streams every fit there as it finishes
# (`write_fit`) and writes `timing.json`, `ensemble.csv` and one scored `stgnn` panel (`write_panel`,
# one `config_id` per horizon and case), then reads the panel and one fit back, never under the
# checkout. The panel's period is the run's: the test period is scored only from the verified
# freeze (D-087), and a validation run's panel carries no freeze digest. The timings are
# a planning figure; the panel is what 6b scores.
# 
# `ABACUS_6A_DEVICE` defaults to `cuda`: the workers are then spawned, not forked, and each fits on the GPU, with cuBLAS, TF32 and cuDNN
# set for deterministic refits; this cell builds every fit's inputs and the workers only fit (D-083). Before any other work it runs one real kernel in two spawned workers and raises if CUDA is unavailable or cannot run one, and
# unless every fit ran on the GPU, in one device class, and recorded positive device memory. The registered run is CUDA-only; CPU and CUDA forecasts are not compared (D-080, DU-008).
# `timing.json` records the device class and `gpu_hours`, the stage's wall clock for one GPU; `fit_hours` sums the fits' own seconds and counts workers that share a GPU once each.

# ## Phase 6a · pregate 2 · Task 6a.EXE-PREGATE2 — the canonical validation-input bundle (D-092)
# 
# The registered validation run must read the same folds, frames, histories, labels and
# graphs the settings were selected on, and it must be possible to prove it afterwards.
# This cell assembles those inputs from the objects the notebook already holds and writes
# them as one manifest-checked artefact; `run-validation --inputs <path>` reads it back and
# refuses a bundle whose bytes do not match its manifest.
# 
# Two things are new here. The graphs are built at all three df floors — `EDGE_INDEX` holds
# floor 30 only, because that is the floor the notebook's own model uses — and the floor-30
# graph this cell builds is asserted edge for edge against `FINAL_EDGES`, so the registered
# engine cannot run on a graph the notebook did not build. The bundle carries every one of
# the 40 validation folds at every horizon, because the engine applies PR-3.14's trim itself
# and refuses a bundle that omits a fold id its rounds ask for; a trimmed bundle was
# the wrong artefact for that reason.
# 
# It writes nothing unless `ABACUS_6A_BUNDLE` names an output path, and it records the tree
# it was built from in `ABACUS_6A_COMMIT`. The payload is derived data and is not committed.

# In[ ]:


# 6a.PREGATE2-run: the canonical validation-input bundle (D-092); only when ABACUS_6A_BUNDLE names an output path.
import os

from abacus_core.model.graph_parallel import build_fixedb_refs, environment_record, parallel_map
from abacus_core.model.run_specs import DF_FLOOR
from abacus_core.model.walkforward import map_forked
from abacus_core.tuning.bundle import fold_graph_from_record, load_bundle, write_bundle
from abacus_core.tuning.graph import (
    PairFamilyInputs, build_graphs_for_floors, fixedb_keys_for, load_graph_definitions, same_edges,
)
from abacus_core.tuning.protocol import FIRST_TEST_FOLD_ID
from abacus_core.tuning.providers import CanonicalInputs
from abacus_core.tuning.registry import DF_FLOORS

t6p_out = os.environ.get("ABACUS_6A_BUNDLE")
if t6p_out:
    t6p_commit = os.environ.get("ABACUS_6A_COMMIT")            # the bundle records the tree it was built from
    if not t6p_commit:
        raise RuntimeError("the bundle records its code commit: set ABACUS_6A_COMMIT")
    t6p_definitions = load_graph_definitions()                  # the notebook's own Granger definitions, not a copy
    # Every validation fold, not PR-3.14's trimmed subset: the engine applies the trim itself
    # (search.scoring_membership) and refuses a bundle that omits an id its rounds ask for.
    t6p_folds = {h: tuple(t312_folds[h][i] for i in range(FIRST_TEST_FOLD_ID)) for h in HORIZONS}
    t6p_kept = {h: len(v) for h, v in t6p_folds.items()}   # 160 fold-horizon pairs: the 40 validation folds, every horizon
    assert t6p_kept == {h: FIRST_TEST_FOLD_ID for h in HORIZONS}, t6p_kept
    t6p_keys = [(h, fold.fold_id) for h in HORIZONS for fold in t6p_folds[h]]
    t6p_pairs = {
        (h, fold_id): PairFamilyInputs(
            changes=t312_d_by_fold[fold_id], standardized=t312_z_by_fold[fold_id],
            fold=t312_folds[h][fold_id], horizon=h, nodes=tuple(t312_nodes),
            overlap_pairs=tuple(t312_overlap), cpi_id=CPI_NODE,
        )
        for h, fold_id in t6p_keys
    }
    t6p_clock = time.perf_counter()
    # FIXEDB_REF was discovered at floor 30. The build tests at floor 15, which reads smaller
    # samples, so those keys are discovered and added before the read-only cache is used.
    t6p_found = parallel_map(
        lambda key: fixedb_keys_for(t6p_pairs[key], t6p_definitions),
        t6p_keys, GRAPH_WORKERS,
    )
    t6p_refs = build_fixedb_refs(set().union(*t6p_found), fixedb_reference, GRAPH_WORKERS, FIXEDB_REF)
    t6p_built = parallel_map(                                  # one worker per (horizon, fold): three floors share one raw-pair cache
        lambda key: build_graphs_for_floors(t6p_pairs[key], t6p_definitions, ref_cache=t6p_refs),
        t6p_keys, GRAPH_WORKERS,
    )
    t6p_records = tuple(record for group in t6p_built for record in group)
    assert len(t6p_records) == len(DF_FLOORS) * len(t6p_keys)
    t6p_graphs = {(r.horizon, r.fold_id, r.floor): fold_graph_from_record(r, t312_nodes) for r in t6p_records}
    assert len(t6p_graphs) == len(t6p_records)
    print("6a.PREGATE2 graphs:", len(t6p_graphs), "in", round(time.perf_counter() - t6p_clock), "s", flush=True)

    # Floor 30 is the graph the notebook already built, so it has to agree edge for edge (D-087).
    t6p_by_key = {(r.horizon, r.fold_id, r.floor): r for r in t6p_records}
    for t6p_fold_id, t6p_h in sorted(FINAL_EDGES):
        if (t6p_h, t6p_fold_id) not in t6p_pairs:
            continue
        assert same_edges(
            FINAL_EDGES[(t6p_fold_id, t6p_h)][0].edges,
            t6p_by_key[(t6p_h, t6p_fold_id, DF_FLOOR)].final_edges,
        ), (t6p_h, t6p_fold_id)
    print("6a.PREGATE2 floor", DF_FLOOR, "parity against FINAL_EDGES holds on", len(t6p_pairs), "folds")

    t6p_needed = sorted({
        p for h, fold_id in t6p_keys
        for p in (*t312_folds[h][fold_id].train_positions, *t312_folds[h][fold_id].test_positions)
    })
    t6p_frames = dict(zip(
        t6p_needed, map_forked(lambda p: t423_frame(month_ends[p])[0], t6p_needed, GRAPH_WORKERS),
    ))
    t6p_inputs = CanonicalInputs(
        folds=t6p_folds,
        asof_frames=t6p_frames,
        cpi_histories={p: t425b_cpi[p] for p in t6p_needed},
        component_histories={p: t425b_components[p] for p in t6p_needed},
        levels=t6a_aux.levels,
        node_ids=tuple(t312_nodes),
        seasonal_nodes=tuple(node for node in t312_nodes if node in t423_seasonal),   # a frozenset has no order
        target_nodes=tuple(t6a_target_nodes),
        lag_months=T425A_LAG,
        label_known_at=tuple(pd.Timestamp(value) for value in t6a_aux.endpoint_known_at[CPI_NODE]),
        graphs=t6p_graphs,
        label_bound=VALIDATION_LABEL_BOUND,
        endpoint_known_at=t6a_aux.endpoint_known_at,
        proxy_nodes=tuple(t312_nodes),
        proxy_first_vintage=t311_first_vintages,
        proxy_oldest_levels=t6a_aux.oldest_levels,
    )
    t6p_digest = write_bundle(
        t6p_inputs, t6p_records, t6p_out, code_commit=t6p_commit, project_root=PROJECT_ROOT,
        environment=environment_record(),
    )
    t6p_loaded = load_bundle(t6p_out)                           # read it back now, not after the run
    assert t6p_loaded.manifest.content_digest == t6p_digest
    assert len(t6p_loaded.graph_digests) == len(t6p_records)
    print("6a.PREGATE2 bundle:", t6p_out, "content_digest", t6p_digest, "graphs", len(t6p_records))


# In[ ]:


# 6a.EXE-run: the selected base matrix (#83), in parallel and timed; only with ABACUS_6A_FULL=1.
import json
import os
import pickle
import time

from dataclasses import replace as dc_replace

from abacus_core.experiment_contracts import EdgeSet, last_label_eligible_origin
from abacus_core.model.device import device_class
from abacus_core.model.graph_parallel import build_fixedb_refs, fit_workers, parallel_map
from abacus_core.model.aux_labels import build_auxiliary_labels
from abacus_core.model.edges import build_edge_index
from abacus_core.model.run_specs import DF_FLOOR, VALIDATION_SEEDS, RunSpec
from abacus_core.model.walkforward import (
    batches_for_shared_inputs, build_joint_fold_inputs_from_histories, cuda_determinism, cuda_preflight,
    device_timing, ensemble, map_forked, run_matrix,
)
from abacus_core.timing import VALIDATION_LABEL_BOUND
from abacus_core.tuning.ffd import (
    absent_series, apply_arm2, extend_walk_panel, invert_ffd_step, pi_h_from_log, walk_arm2_h1,
)
from abacus_core.tuning.arm3 import arm3_graph
from abacus_core.tuning.bundle import fold_graph_from_record
from abacus_core.tuning.graph import PairFamilyInputs, build_graphs_for_floors, fixedb_keys_for, load_graph_definitions
from abacus_core.tuning import controls
from abacus_core.tuning.controls import check_arm1_source_graphs, read_arm1_digest
from abacus_core.tuning.handoff import resolve_arm1_handoff
from abacus_core.tuning.oos import frozen_specs, load_authority, run_frozen_matrix

T6A_CASES = ("cpi_only", "forecast_all")
if os.environ.get("ABACUS_6A_FULL") == "1":
    T6A_WORKERS = fit_workers()
    T6A_PERIOD = os.environ.get("ABACUS_6A_PERIOD", "test")
    T6A_ARMS = tuple(arm.strip() for arm in os.environ.get("ABACUS_6A_ARMS", "arm1").split(","))
    if not all(T6A_ARMS):
        raise ValueError("ABACUS_6A_ARMS must name at least one arm, not an empty entry")
    if len(set(T6A_ARMS)) != len(T6A_ARMS):
        raise ValueError(f"ABACUS_6A_ARMS repeats an arm: {T6A_ARMS}")
    if not set(T6A_ARMS) <= {"arm1", "arm2", "arm3", "arm4", "arm5"}:
        t6a_unknown = sorted(set(T6A_ARMS) - {"arm1", "arm2", "arm3", "arm4", "arm5"})
        raise ValueError(
            f"ABACUS_6A_ARMS names arms this build does not run: {t6a_unknown}; use arm1, arm2, arm3, arm4 or arm5")
    if T6A_PERIOD == "validation" and T6A_ARMS != ("arm1",):
        raise ValueError("the graph controls are test-only: ABACUS_6A_PERIOD=validation runs arm1 alone")
    # DU-008 and Amendment 4 make the registered run CUDA-only, so the default is the
    # registered path: a development run on CPU has to ask for it by name.
    T6A_DEVICE = os.environ.get("ABACUS_6A_DEVICE", "cuda")
    with cuda_determinism(T6A_DEVICE):                                # an unknown or unavailable device fails before any work
        cuda_preflight(T6A_DEVICE)                                    # and so does a GPU that cannot run a kernel in a spawned worker
    if T6A_PERIOD == "test":                                          # PR-3.12: no test fit without a verified freeze
        if "ABACUS_6A_FREEZE" not in os.environ or "ABACUS_6A_EXPECT" not in os.environ:
            raise RuntimeError("the test period needs a verified freeze: set ABACUS_6A_FREEZE and ABACUS_6A_EXPECT")
        t6a_freeze, t6a_expected = load_authority(os.environ["ABACUS_6A_FREEZE"], os.environ["ABACUS_6A_EXPECT"])
        t6a_full_specs = frozen_specs(t6a_freeze, t6a_test_ids, cases=T6A_CASES, arms=T6A_ARMS)
    elif T6A_PERIOD == "validation":
        if t6a_validation_matrix is None:
            raise RuntimeError("validation folds are unavailable until #201 provides the quarterly geometry")
        if "ABACUS_6A_APPROVED_SELECTION" not in os.environ:
            raise RuntimeError("validation needs an approved selection: set ABACUS_6A_APPROVED_SELECTION")
        t6a_approved = [RunSpec(**row) for row in json.loads(Path(os.environ["ABACUS_6A_APPROVED_SELECTION"]).read_text())]
        if not t6a_approved:
            raise ValueError("the approved selection is empty")
        if len(set(t6a_approved)) != len(t6a_approved):
            raise ValueError("the approved selection repeats a spec")
        if not set(t6a_approved) <= set(t6a_validation_matrix):
            raise ValueError("the approved selection holds a spec outside the validation matrix")
        t6a_seen = {}
        for t6a_spec in t6a_approved:
            t6a_seen.setdefault((t6a_spec.horizon, t6a_spec.fold_id, t6a_spec.arm, t6a_spec.case), set()).add(t6a_spec.seed)
        if any(seeds != set(VALIDATION_SEEDS) for seeds in t6a_seen.values()):
            raise ValueError("every selected fold needs all three validation seeds for each case it holds")
        t6a_full_specs = tuple(sorted(t6a_approved))
        if any(spec.arm != "arm1" for spec in t6a_full_specs):
            raise ValueError("the graph controls are test-only: the validation selection may name arm1 alone")
    else:
        raise ValueError(f"ABACUS_6A_PERIOD must be 'test' or 'validation', not {T6A_PERIOD!r}")

    t6a_freeze_digest = t6a_freeze.freeze_digest if T6A_PERIOD == "test" else None
    if T6A_ROOT is not None:                                # all of this fails now, not after the fits
        t6a_commit = T6A_COMMIT                                       # resolved, and the root claimed, in 6a-root
        t6a_prereg = prereg_digest(PROJECT_ROOT)
        t6a_config_ids = {}                                           # one panel config per (horizon, case)
        for t6a_key in sorted({(s.horizon, s.case) for s in t6a_full_specs}):
            t6a_configs = {tuple(sorted(s.hyperparameters.items())) for s in t6a_full_specs if (s.horizon, s.case) == t6a_key}
            if len(t6a_configs) > 1:
                raise ValueError(f"horizon {t6a_key[0]} case {t6a_key[1]} holds more than one configuration; a panel row set has one config_id")
            t6a_config_ids[t6a_key] = config_digest(dict(next(iter(t6a_configs))))
        # the panel's MASE reference, checked before any fit
        t6a_scales = mase_denominators.set_index(["fold_id", "horizon_m"])["mase_denominator"]
        t6a_no_scale = sorted(
            k for k in {(s.fold_id, s.horizon) for s in t6a_full_specs}
            if not (k in t6a_scales.index and np.isfinite(t6a_scales.loc[k]) and t6a_scales.loc[k] > 0))
        if t6a_no_scale:
            raise ValueError(
                f"no finite positive MASE scale for (fold_id, horizon) {t6a_no_scale}; the panel could not be written")
        t6a_out = T6A_ROOT
    else:
        # Every fit is written as it finishes and the ensemble, panel and timing files follow,
        # so a run with no root computes the whole matrix and then throws it away.  That is a
        # silent no-op, not a dry run: refuse it and name the cell that claims the root.
        raise ValueError(
            "6a.EXE needs an output root: set ABACUS_6A_ROOT so the 6a-root cell claims it "
            "before any frame is built; a run that writes nothing is refused"
        )
    # Every arm this build runs inherits Arm 1's frozen floor (DU-007), so a non-30 floor is allowed for
    # each of them; the guard stays so a future arm cannot arrive at a floor nobody built a graph for.
    if any(s.df_floor != DF_FLOOR and s.arm not in ("arm1", "arm2", "arm3", "arm4", "arm5") for s in t6a_full_specs):
        raise ValueError("6a.EXE builds a floor other than 30 for the arms this build runs")
    t6a_arm2 = "arm2" in T6A_ARMS
    t6a_arm3 = "arm3" in T6A_ARMS
    t6a_arm2_cpi_d = None
    t6a_arm2_level_frames = None
    if t6a_arm2:
        t6a_arm2_cpi_d = float(ARM2_FFD_CONFIG["series"][ARM2_FFD_CONFIG["target"]]["d"])
        print(f"6a.EXE arm2 CPI d*={t6a_arm2_cpi_d:g} (DU-014 label table)", flush=True)
        if t6a_arm2_cpi_d == 0.0:
            t6a_arm2_log = np.log(t312_fd_level.astype(float))
            t6a_arm2_level_frames = {}
            for t6a_h, t6a_frame in cpi_pi_target_frames.items():
                t6a_copy = t6a_frame.copy()
                t6a_origins = pd.PeriodIndex(pd.to_datetime(t6a_copy["origin"]), freq="M")
                t6a_copy["target_value"] = [
                    float(t6a_arm2_log.loc[month + t6a_h])
                    if (month + t6a_h) in t6a_arm2_log.index and pd.notna(t6a_arm2_log.loc[month + t6a_h])
                    else np.nan
                    for month in t6a_origins
                ]
                t6a_arm2_level_frames[t6a_h] = t6a_copy
        elif 0.0 < t6a_arm2_cpi_d < 1.0:
            raise RuntimeError(
                f"STOP-D: Arm 2 CPI d*={t6a_arm2_cpi_d:g} needs the h=1 GNN walk; FitResult is "
                "pickle-only (spec 2.5). Helpers invert_ffd_step/walk_arm2_h1/extend_walk_panel "
                "are tested. Wire the walk inside the worker; do not fit Arm 2 h>1 on pi^h."
            )
        elif t6a_arm2_cpi_d != 1.0:
            raise RuntimeError(f"STOP-D: Arm 2 CPI d*={t6a_arm2_cpi_d:g} is not in {{0, 1}} or (0, 1)")
    t6a_extra_floors = sorted({s.df_floor for s in t6a_full_specs if s.df_floor != DF_FLOOR})
    # EDGE_INDEX holds floor 30 and Arm 1's raw survivors are not kept as a GraphRecord there, so an
    # Arm 3 run rebuilds floor 30 for its keys and asserts it against the pinned EDGE_INDEX below.
    t6a_graph_floors = sorted(set(t6a_extra_floors) | ({DF_FLOOR} if t6a_arm3 else set()))
    t6a_graph_at = {}
    t6a_graph_records = {}
    t6a_definitions = None
    if t6a_graph_floors or t6a_arm2:                                  # one definition load for every graph this cell builds
        t6a_definitions = load_graph_definitions()
    if t6a_graph_floors:                                              # a frozen 15 or 20, and floor 30 for Arm 3's k
        t6a_pair_keys = sorted({(s.horizon, s.fold_id) for s in t6a_full_specs
                                if s.df_floor != DF_FLOOR or (t6a_arm3 and s.df_floor == DF_FLOOR)})
        t6a_pairs = {
            (h, fold_id): PairFamilyInputs(
                changes=t312_d_by_fold[fold_id], standardized=t312_z_by_fold[fold_id],
                fold=t312_folds[h][fold_id], horizon=h, nodes=tuple(t312_nodes),
                overlap_pairs=tuple(t312_overlap), cpi_id=CPI_NODE,
            )
            for h, fold_id in t6a_pair_keys
        }
        t6a_found = parallel_map(
            lambda key: fixedb_keys_for(t6a_pairs[key], t6a_definitions),
            t6a_pair_keys, GRAPH_WORKERS,
        )
        t6a_refs = build_fixedb_refs(set().union(*t6a_found), fixedb_reference, GRAPH_WORKERS, FIXEDB_REF)
        t6a_built = parallel_map(
            lambda key: build_graphs_for_floors(
                t6a_pairs[key], t6a_definitions, floors=tuple(t6a_graph_floors), ref_cache=t6a_refs),
            t6a_pair_keys, GRAPH_WORKERS,
        )
        for t6a_group in t6a_built:
            for t6a_record in t6a_group:
                t6a_graph_records[(t6a_record.horizon, t6a_record.fold_id, t6a_record.floor)] = t6a_record
                t6a_graph_at[(t6a_record.horizon, t6a_record.fold_id, t6a_record.floor)] = fold_graph_from_record(
                    t6a_record, t312_nodes,
                )
    if t6a_arm3:                                                      # the rebuild must reproduce the pinned Arm 1 graph before Arm 3 reads k
        for t6a_h, t6a_fold_id, t6a_floor in sorted(t6a_graph_records):
            if t6a_floor != DF_FLOOR:
                continue
            t6a_rebuilt = t6a_graph_at[(t6a_h, t6a_fold_id, t6a_floor)]
            t6a_pinned = EDGE_INDEX[EdgeKey("arm1", t6a_h, t6a_fold_id, len(t312_nodes))]
            if (controls.digest_of_graph(t6a_rebuilt.edge_index, t6a_rebuilt.edge_type, tuple(t312_nodes))
                    != controls.digest_of_graph(t6a_pinned.edge_index, t6a_pinned.edge_type, tuple(t312_nodes))):
                raise AssertionError(
                    f"STOP-6A-ARM3: the floor-30 rebuild of Arm 1 h={t6a_h} fold={t6a_fold_id} does not "
                    "reproduce the pinned EDGE_INDEX graph")
    t6a_admissible = candidate_pairs(t312_nodes, t312_overlap)[0]     # the one D-033 family; the rewire never enumerates another
    # Arm 3 takes Arm 1's source graph, so it needs the same digest hard stop as Arm 4; Arms 2 and 5 do not.
    t6a_digest_arms = tuple(arm for arm in T6A_ARMS if arm in ("arm3", "arm4"))
    t6a_controls = tuple(arm for arm in T6A_ARMS if arm in ("arm4", "arm5"))
    if t6a_digest_arms:                                               # the pre-fit hard stop: no digest arm fits before this passes
        t6a_handoff = resolve_arm1_handoff(require_digest=True)        # ABACUS_6A_ARM1_DIGEST, or the argument; no default
        if t6a_handoff.digest is None:                                # require_digest=True already refuses this
            raise RuntimeError("STOP-6A-EXE: resolve_arm1_handoff returned no digest path")
        t6a_arm1_digest = read_arm1_digest(t6a_handoff.digest)
        t6a_rebuilt = {}
        for t6a_spec in t6a_full_specs:
            if t6a_spec.arm not in t6a_digest_arms:
                continue
            t6a_graph_key = (t6a_spec.horizon, t6a_spec.fold_id, t6a_spec.df_floor)
            t6a_source = (EDGE_INDEX[EdgeKey("arm1", t6a_spec.horizon, t6a_spec.fold_id, len(t312_nodes))]
                          if t6a_spec.df_floor == DF_FLOOR else t6a_graph_at[t6a_graph_key])
            t6a_rebuilt[t6a_graph_key] = (t6a_source.edge_index, t6a_source.edge_type, tuple(t312_nodes))
        check_arm1_source_graphs(t6a_rebuilt, t6a_arm1_digest, freeze_digest=t6a_freeze.freeze_digest,
                                 control_device_class=controls.worker_device_class(T6A_DEVICE))
    def t6a_arm1_source(h, fold_id, floor):
        if floor == DF_FLOOR:
            entry = EDGE_CACHE[(fold_id, h)]
            return (entry["edgeset"], EDGE_INDEX[EdgeKey("arm1", h, fold_id, len(t312_nodes))],
                    bool(entry["record"]["fallback"]))
        record = t6a_graph_records[(h, fold_id, floor)]
        source = controls.source_edgeset(
            record, fold=t312_folds[h][fold_id], horizon=h, excluded_pairs=t312_overlap,
        )
        return source, t6a_graph_at[(h, fold_id, floor)], bool(record.fallback)

    t6a_control_graphs = {}
    t6a_rewire_report = []
    if t6a_controls:
        for t6a_key in sorted({(s.horizon, s.fold_id, s.df_floor, s.arm)
                               for s in t6a_full_specs if s.arm in t6a_controls}):
            t6a_h, t6a_fold_id, t6a_floor, t6a_arm = t6a_key
            if t6a_arm == "arm5":
                t6a_graph = controls.control_graph(
                    "arm5", node_ids=t312_nodes, horizon=t6a_h, fold_id=t6a_fold_id, floor=t6a_floor,
                )
            else:
                t6a_source, t6a_source_index, t6a_fallback = t6a_arm1_source(t6a_h, t6a_fold_id, t6a_floor)
                t6a_graph = controls.control_graph(
                    "arm4", node_ids=t312_nodes, horizon=t6a_h, fold_id=t6a_fold_id, floor=t6a_floor,
                    source=t6a_source, source_edge_index=t6a_source_index,
                    source_fallback=t6a_fallback, admissible=t6a_admissible,
                )
            t6a_control_graphs[t6a_key] = t6a_graph.edge_index
            t6a_rewire_report.append(t6a_graph.report)
    if t6a_controls and t6a_rewire_report:
        controls.write_rewire_report(
            t6a_out / "rewire_report.json", t6a_rewire_report,
            freeze_digest=t6a_freeze.freeze_digest, period=T6A_PERIOD,
            arms=t6a_controls, node_ids=t312_nodes,
        )
    t6a_arm2_absent = {}
    t6a_arm2_records = {}
    t6a_arm2_graphs = {}
    t6a_arm2_report = []
    if t6a_arm2:
        t6a_arm2_obs_start = {name: t312_rep_by_fold[0][name].first_valid_index() for name in t312_nodes}
        t6a_arm2_floors = tuple(sorted({s.df_floor for s in t6a_full_specs if s.arm == "arm2"}))
        t6a_arm2_keys = sorted({(s.horizon, s.fold_id) for s in t6a_full_specs if s.arm == "arm2"})
        t6a_arm2_pairs = {}
        for t6a_h, t6a_fold_id in t6a_arm2_keys:                      # D-111: the A-5 mask is per fold, on Arm 2's own inputs
            t6a_fold = t312_folds[t6a_h][t6a_fold_id]
            t6a_absent = absent_series(ARM2_FFD_CONFIG, t6a_arm2_obs_start, t6a_fold.train_start.to_period("M"))
            t6a_arm2_absent[(t6a_h, t6a_fold_id)] = t6a_absent
            t6a_z2 = apply_arm2(t312_rep_by_fold[t6a_fold_id], t312_z_by_fold[t6a_fold_id], ARM2_FFD_CONFIG)
            t6a_present = tuple(name for name in t312_nodes if name not in t6a_absent)
            t6a_arm2_pairs[(t6a_h, t6a_fold_id)] = PairFamilyInputs(
                changes=t312_d_by_fold[t6a_fold_id], standardized=t6a_z2[list(t6a_present)],
                fold=t6a_fold, horizon=t6a_h, nodes=t6a_present,
                overlap_pairs=tuple(pair for pair in t312_overlap if set(pair) <= set(t6a_present)),
                cpi_id=CPI_NODE,
            )
        t6a_found2 = parallel_map(
            lambda key: fixedb_keys_for(t6a_arm2_pairs[key], t6a_definitions), t6a_arm2_keys, GRAPH_WORKERS,
        )
        t6a_refs2 = build_fixedb_refs(set().union(*t6a_found2), fixedb_reference, GRAPH_WORKERS, FIXEDB_REF)
        t6a_built2 = parallel_map(
            lambda key: build_graphs_for_floors(
                t6a_arm2_pairs[key], t6a_definitions, floors=t6a_arm2_floors, ref_cache=t6a_refs2),
            t6a_arm2_keys, GRAPH_WORKERS,
        )
        for t6a_group in t6a_built2:                                  # Arm 2 has no EDGE_INDEX entry: every floor is built here
            for t6a_record in t6a_group:
                t6a_key = (t6a_record.horizon, t6a_record.fold_id, t6a_record.floor)
                t6a_absent = t6a_arm2_absent[(t6a_record.horizon, t6a_record.fold_id)]
                t6a_edgeset = controls.source_edgeset(
                    t6a_record, fold=t312_folds[t6a_record.horizon][t6a_record.fold_id],
                    horizon=t6a_record.horizon, excluded_pairs=t312_overlap, arm="arm2",
                )
                t6a_arm2_records[t6a_key] = t6a_record
                t6a_arm2_graphs[t6a_key] = build_edge_index(
                    t6a_edgeset, t312_nodes, present=tuple(name not in t6a_absent for name in t312_nodes),
                )
        print("6a.EXE arm2 graphs:", len(t6a_arm2_graphs), "over", len(t6a_arm2_keys), "keys", flush=True)
    t6a_arm3_graphs = {}
    t6a_arm3_report = []
    if t6a_arm3:
        for t6a_key in sorted({(s.horizon, s.fold_id, s.df_floor) for s in t6a_full_specs if s.arm == "arm3"}):
            t6a_h, t6a_fold_id, t6a_floor = t6a_key
            t6a_fold = t312_folds[t6a_h][t6a_fold_id]
            t6a_graph3 = arm3_graph(
                record=t6a_graph_records[t6a_key], z=t312_z_by_fold[t6a_fold_id], fold=t6a_fold,
                horizon=t6a_h, nodes=t312_nodes, overlap_pairs=t312_overlap,
                rows=granger_rows(t6a_fold, t6a_h), corr=lead_lag_spearman,
                fdr=bh_select, fallback=fallback_edgeset,
            )
            t6a_arm3_graphs[t6a_key] = t6a_graph3.edge_index
            t6a_arm3_report.append(t6a_graph3.report)
        print("6a.EXE arm3 graphs:", len(t6a_arm3_graphs), flush=True)
    t6a_clock = {"start": time.perf_counter()}
    if not all(f.month_ends == tuple(month_ends) for h in HORIZONS for f in t312_folds[h]):   # one grid
        raise ValueError("every fold must share the one month grid")
    t6a_folds = sorted({(s.horizon, s.fold_id) for s in t6a_full_specs})
    t6a_needed = sorted({p for h, fold_id in t6a_folds
                         for p in (*t312_folds[h][fold_id].train_positions, *t312_folds[h][fold_id].test_positions)})
    t6a_grid = pd.PeriodIndex(month_ends, freq="M")                  # D-089: one first-release label table per (h, fold), built now
    t6a_target_nodes = tuple(t312_nodes.index(n) for n in (CPI_NODE, *T6A_AUX_NODES))
    if t6a_target_nodes[0] != t425_cpi:
        raise ValueError("the CPI node must be the first target node")
    t6a_label_bound = VALIDATION_LABEL_BOUND if T6A_PERIOD == "validation" else t6a_grid[-1]
    t6a_lag_max = max(int(t311_policies[n]["L_s"]) for n in t312_nodes)
    t6a_aux_labels = {}
    for h, fold_id in t6a_folds:                                      # before the workers start; t6a_inputs_for runs once per arm
        fold = t312_folds[h][fold_id]
        if not all(frame.index.equals(pd.PeriodIndex(fold.month_ends, freq="M"))
                   for frame in (t6a_aux.levels, t6a_aux.endpoint_known_at, t6a_aux.oldest_levels)):
            raise ValueError("the auxiliary frames must sit on the fold's month grid")
        t6a_last_end = pd.Timestamp(fold.month_ends[max(fold.train_positions) + h]).to_period("M")
        if (fold.test_start.to_period("M") - t6a_last_end).n < t6a_lag_max:
            raise ValueError(
                f"h={h} fold {fold_id}: a training label may not be published by test_start; the margin is under the publication lag")
        t6a_aux_labels[(h, fold_id)] = build_auxiliary_labels(
            t6a_aux.levels, horizon=h, target_node=CPI_NODE, auxiliary_nodes=T6A_AUX_NODES, label_bound=t6a_label_bound,
            endpoint_known_at=t6a_aux.endpoint_known_at, label_known_by=fold.test_start, proxy_nodes=tuple(t312_nodes),
            proxy_first_vintage=t311_first_vintages, proxy_oldest_levels=t6a_aux.oldest_levels,
        )
    if any(s.case == "forecast_all" and (s.horizon, s.fold_id) not in t6a_aux_labels for s in t6a_full_specs):   # unreachable while the loop above covers every fold
        raise ValueError("forecast_all needs auxiliary labels, and none were built for one of its folds")
    t6a_frames = dict(zip(t6a_needed, map_forked(lambda p: t423_frame(month_ends[p])[0], t6a_needed, T6A_WORKERS)))
    t6a_clock["frames"] = time.perf_counter()
    t6a_frames_arm2 = {}
    t6a_arm2_frame_start = t6a_clock["frames"]
    if t6a_arm2:                                                      # Arm 2's own transform, on the same one-sided as-of history
        t6a_arm2_transform = lambda levels: apply_arm2(levels, apply_arm1(levels, t311_flags), ARM2_FFD_CONFIG)
        t6a_frames_arm2 = dict(zip(
            t6a_needed,
            map_forked(
                lambda p: t423_frame(month_ends[p], transform=t6a_arm2_transform)[0], t6a_needed, T6A_WORKERS,
            ),
        ))
        t6a_clock["frames"] = time.perf_counter()                     # both frame passes together are the frames stage
    print("6a.EXE frames:", len(t6a_frames), "in", round(t6a_arm2_frame_start - t6a_clock["start"]), "s", flush=True)
    if t6a_arm2:
        print("6a.EXE arm2 frames:", len(t6a_frames_arm2), "in",
              round(t6a_clock["frames"] - t6a_arm2_frame_start), "s", flush=True)

    def t6a_inputs_for(key, floor, head):
        h, fold_id, arm = key
        fold = t312_folds[h][fold_id]
        t6a_absent = t6a_arm2_absent.get((h, fold_id), ()) if arm == "arm2" else ()
        t6a_arm_frames = t6a_frames_arm2 if arm == "arm2" else t6a_frames

        def t6a_frame_at(position):                                   # D-111: the mask is a per-fold copy, never a mutation
            frame = t6a_arm_frames[position]
            if not t6a_absent:
                return frame
            masked = frame.copy()
            masked.loc[:, list(t6a_absent)] = np.nan
            return masked

        scaler = fit_node_scaler(t6a_frame_at(fold.test_positions[0]), t312_nodes, fold.train_positions)   # D-022
        panels = {p: build_panel_tensor(t6a_frame_at(p), t312_nodes, t423_seasonal, scaler)
                  for p in (*fold.train_positions, *fold.test_positions)}
        if arm == "arm2":
            graph = t6a_arm2_graphs[(h, fold_id, floor)]
        elif arm == "arm3":
            graph = t6a_arm3_graphs[(h, fold_id, floor)]
        elif arm in ("arm4", "arm5"):
            graph = t6a_control_graphs[(h, fold_id, floor, arm)]
        elif floor == DF_FLOOR:
            graph = EDGE_INDEX[EdgeKey("arm1", h, fold_id, len(t312_nodes))]
        else:
            graph = t6a_graph_at[(h, fold_id, floor)]
        edge_index, edge_type = graph.edge_index, graph.edge_type
        t6a_targets = (
            t6a_arm2_level_frames if arm == "arm2" and t6a_arm2_level_frames is not None else cpi_pi_target_frames
        )
        return build_joint_fold_inputs_from_histories(
            fold, h, panels, t6a_targets, t6a_target_nodes, edge_index, edge_type,
            cpi_histories=t425b_cpi, component_histories=t425b_components, lag_months=T425A_LAG, arm=arm,
            n_short_lags=head[0], sd_window=head[1], df_floor=floor,
            auxiliary=t6a_aux_labels[(h, fold_id)],
        )

    if "ABACUS_6A_FOLD_DUMP" in os.environ:                          # one real fold for verification/6a-cpu-cuda-drift (DU-008)
        t6a_first = t6a_full_specs[0]
        Path(os.environ["ABACUS_6A_FOLD_DUMP"]).write_bytes(
            pickle.dumps((t6a_first, t6a_inputs_for(
                (t6a_first.horizon, t6a_first.fold_id, t6a_first.arm),
                t6a_first.df_floor, (t6a_first.short_lag_count, t6a_first.volatility_window),
            ))))
    t6a_deterministic, t6a_threads = torch.are_deterministic_algorithms_enabled(), torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    t6a_done = []

    def t6a_progress(result):
        if T6A_ROOT is not None:                            # each fit is written as it finishes and held no longer
            write_fit(result, t6a_out, code_commit=t6a_commit, prereg_hash=t6a_prereg, freeze_digest=t6a_freeze_digest)
        t6a_done.append(result.wall_seconds)
        if len(t6a_done) % max(1, len(t6a_full_specs) // 10) == 0 or len(t6a_done) == len(t6a_full_specs):
            print("6a.EXE progress:", len(t6a_done), "of", len(t6a_full_specs), "fits,",
                  round(time.perf_counter() - t6a_clock["frames"]), "s since the frames; mean fit",
                  round(float(np.mean(t6a_done)), 2), "s", flush=True)

    try:
        with cuda_determinism(T6A_DEVICE):                            # cuBLAS, TF32 and cuDNN settings, set before the workers start
            t6a_by_spec = {}
            for t6a_batch in batches_for_shared_inputs(t6a_full_specs):
                t6a_floor = t6a_batch[0].df_floor
                t6a_head = (t6a_batch[0].short_lag_count, t6a_batch[0].volatility_window)

                def t6a_batch_inputs(key, floor=t6a_floor, head=t6a_head):
                    return t6a_inputs_for(key, floor, head)

                if T6A_PERIOD == "test":
                    t6a_piece = run_frozen_matrix(t6a_batch, t6a_batch_inputs, t6a_freeze, t6a_expected,
                                                 on_result=t6a_progress, workers=T6A_WORKERS, device=T6A_DEVICE)
                else:
                    t6a_piece = run_matrix(t6a_batch, t6a_batch_inputs, on_result=t6a_progress, workers=T6A_WORKERS,
                                          device=T6A_DEVICE)
                for t6a_result in t6a_piece:
                    t6a_by_spec[t6a_result.spec] = t6a_result
            t6a_full = tuple(t6a_by_spec[t6a_spec] for t6a_spec in t6a_full_specs)
            if t6a_arm2 and t6a_arm2_cpi_d == 0.0:
                t6a_arm2_log = np.log(t312_fd_level.astype(float))
                t6a_converted = []
                for t6a_result in t6a_full:
                    if t6a_result.spec.arm != "arm2":
                        t6a_converted.append(t6a_result)
                        continue
                    t6a_forecasts = []
                    for t6a_fc in t6a_result.forecasts:
                        t6a_origin = pd.Timestamp(t6a_fc.origin).to_period("M")
                        t6a_forecasts.append(dc_replace(
                            t6a_fc,
                            value=pi_h_from_log(float(t6a_fc.value), float(t6a_arm2_log.loc[t6a_origin]), t6a_fc.horizon),
                        ))
                    t6a_converted.append(t6a_result._replace(forecasts=tuple(t6a_forecasts)))
                t6a_full = tuple(t6a_converted)
    finally:                                                          # a failed run must not leave the kernel pinned
        torch.use_deterministic_algorithms(t6a_deterministic)
        torch.set_num_threads(t6a_threads)
    t6a_clock["fits"] = time.perf_counter()
    t6a_full_ensemble = ensemble(t6a_full, seeds=VALIDATION_SEEDS if T6A_PERIOD == "validation" else SEEDS)
    if len(t6a_full) != len(t6a_full_specs):
        raise RuntimeError(f"{len(t6a_full)} fits returned for {len(t6a_full_specs)} specs")
    if not all(np.isfinite(r.losses).all() and all(np.isfinite(f.value) for f in r.forecasts) for r in t6a_full):
        raise RuntimeError("a fit returned a non-finite loss or forecast")
    t6a_retained = sum(len(r.forecasts) for r in t6a_full if r.spec.seed == SEEDS[0])   # counted from the retained positions
    if len(t6a_full_ensemble) != t6a_retained:
        raise RuntimeError(f"the ensemble holds {len(t6a_full_ensemble)} forecasts, not the {t6a_retained} retained")
    t6a_fit_seconds = [r.wall_seconds for r in t6a_full]
    t6a_deficient = [r for r in t6a_full if r.head_report is not None and r.head_report.rank < r.head_report.n_parameters]
    for t6a_fit in t6a_deficient:                                     # D-058: a rank-deficient start is reported, not hidden
        print("RANK-DEFICIENT joint OLS start:", t6a_fit.spec.horizon, t6a_fit.spec.fold_id, t6a_fit.spec.case,
              "seed", t6a_fit.spec.seed, t6a_fit.head_report)
    t6a_timing = {
        "period": T6A_PERIOD, "arms": list(T6A_ARMS), "fits": len(t6a_full), "workers": T6A_WORKERS,
        "frames": len(t6a_frames),
        "frames_wall_s": round(t6a_clock["frames"] - t6a_clock["start"], 1),
        "fits_wall_s": round(t6a_clock["fits"] - t6a_clock["frames"], 1),
        "fit_s_mean": round(float(np.mean(t6a_fit_seconds)), 2),
        "fit_s_max": round(float(np.max(t6a_fit_seconds)), 2),
        "fit_hours": round(budget_hours(1, float(np.sum(t6a_fit_seconds))), 2),
        "fit_s_mean_by_case": {c: round(float(np.mean([r.wall_seconds for r in t6a_full if r.spec.case == c])), 2)
                               for c in sorted({r.spec.case for r in t6a_full})},
        "epochs": sorted({s.epochs for s in t6a_full_specs}), "hidden": sorted({s.hidden for s in t6a_full_specs}),
        **device_timing(t6a_full, T6A_DEVICE, wall_seconds=t6a_clock["fits"] - t6a_clock["frames"]),   # raises unless every fit ran on the device
        "test_exclusions": sum(len(r.test_exclusions) for r in t6a_full if (r.spec.case, r.spec.seed) == (CASES[0], SEEDS[0])),
        "rank_deficient": [{"horizon": h, "fold_id": fold_id, "arm": arm}
                           for h, fold_id, arm in sorted({(r.spec.horizon, r.spec.fold_id, r.spec.arm) for r in t6a_deficient})],
    }
    print("6a.EXE timing:", json.dumps(t6a_timing))
    print("6a.EXE:", len(t6a_full_ensemble), "seed-ensemble forecasts over", len(t6a_folds), "horizon-fold pairs x",
          len(T6A_CASES), "case x", len(T6A_ARMS), "arm(s)")
    if T6A_ROOT is not None and t6a_arm2:                             # the Arm 2 diagnostic fields of 3.4.2 (ext), facts only
        for t6a_key in sorted({(s.horizon, s.fold_id, s.df_floor) for s in t6a_full_specs if s.arm == "arm2"}):
            t6a_h, t6a_fold_id, t6a_floor = t6a_key
            t6a_record = t6a_arm2_records[t6a_key]
            t6a_absent = t6a_arm2_absent[(t6a_h, t6a_fold_id)]
            t6a_arm1_edges = (tuple(EDGE_CACHE[(t6a_fold_id, t6a_h)]["edgeset"].edges) if t6a_floor == DF_FLOOR
                              else tuple(t6a_graph_records[t6a_key].final_edges))
            t6a_arm2_report.append({
                "arm": "arm2", "horizon": t6a_h, "fold_id": t6a_fold_id, "floor": t6a_floor,
                "n_survivors": len(t6a_record.raw_survivors),
                "fallback": bool(t6a_record.fallback),
                "absent_series": list(t6a_absent),
                "n_edges": int(t6a_arm2_graphs[t6a_key].edge_index.shape[1]),
                "graph_digest": controls.digest_of_graph(
                    t6a_arm2_graphs[t6a_key].edge_index, t6a_arm2_graphs[t6a_key].edge_type, tuple(t312_nodes)),
                "jaccard_vs_arm1": float(edge_jaccard(t6a_record.final_edges, t6a_arm1_edges)),
                "n_changed_columns": int(sum(
                    1 for name in t312_nodes
                    if ARM2_FFD_CONFIG["series"][name]["eligible"]
                    and ARM2_FFD_CONFIG["series"][name]["d"] < 1.0 and name not in t6a_absent)),
            })
        controls.write_rewire_report(
            t6a_out / "arm2_report.json", t6a_arm2_report,
            freeze_digest=t6a_freeze_digest, period=T6A_PERIOD, arms=("arm2",), node_ids=t312_nodes,
            schema="abacus-arm2-report-v1",
            extra={"frozen_config_sha256": ARM2_FFD_CONFIG_SHA256, "l_max": float(ARM2_FFD_CONFIG["l_max"]),
                   "code_commit": t6a_commit},
        )
        print("6a.EXE arm2 report:", t6a_out / "arm2_report.json", "with", len(t6a_arm2_report), "keys")
    if T6A_ROOT is not None and t6a_arm3:
        controls.write_rewire_report(
            t6a_out / "arm3_report.json", t6a_arm3_report,
            freeze_digest=t6a_freeze_digest, period=T6A_PERIOD, arms=("arm3",), node_ids=t312_nodes,
            schema="abacus-arm3-report-v1", extra={"code_commit": t6a_commit},
        )
        print("6a.EXE arm3 report:", t6a_out / "arm3_report.json", "with", len(t6a_arm3_report), "keys")
    if T6A_ROOT is not None:
        (t6a_out / "timing.json").write_text(json.dumps(t6a_timing, indent=2) + "\n")
        pd.DataFrame([vars(e) for e in t6a_full_ensemble]).to_csv(t6a_out / "ensemble.csv", index=False)
        t6a_panel_dirs = {}
        for t6a_arm in T6A_ARMS:                                      # one panel per arm; Arm 1 keeps the name `stgnn`
            t6a_panel_name = "stgnn" if t6a_arm == "arm1" else f"stgnn-{t6a_arm}"
            t6a_panel = pd.concat([panel_from_ensemble(
                [e for e in t6a_full_ensemble if (e.horizon, e.case) == t6a_key and e.arm == t6a_arm],
                cpi_pi_target_frames, model_id=t6a_panel_name, config_id=t6a_config_id)
                for t6a_key, t6a_config_id in t6a_config_ids.items()], ignore_index=True)
            t6a_mase = mase_denominators.rename(columns={"horizon_m": "h", "mase_denominator": "scale"})[["fold_id", "h", "scale"]].merge(
                t6a_panel[["fold_id", "h"]].drop_duplicates(), on=["fold_id", "h"])      # the RW denominators, for the panel's pairs only
            t6a_panel_dirs[t6a_arm] = write_panel(t6a_panel, t6a_mase, t6a_out, name=t6a_panel_name, period=T6A_PERIOD,
                                                  code_commit=t6a_commit, freeze_digest=t6a_freeze_digest)
        t6a_stored_rows = sum(len(read_panel(path, freeze_digest=t6a_freeze_digest).panel)
                              for path in t6a_panel_dirs.values())
        if t6a_stored_rows != len(t6a_full_ensemble):
            raise RuntimeError(f"the stored panel holds {t6a_stored_rows} rows, not the {len(t6a_full_ensemble)}")
        if len(list(iter_fits(t6a_out))) != len(t6a_full):
            raise RuntimeError("the root does not hold one fit per spec")
        read_fit(artefact_dir(t6a_out, t6a_full[0].spec), freeze_digest=t6a_freeze_digest)   # one fit round-trips
else:
    print("6a.EXE: skipped; set ABACUS_6A_FULL=1 to run the full matrix")


# In[ ]:


# 6a.PREFLIGHT-run: the standalone, offline Arm 1 source-graph preflight (#78, plan 2.2); off unless
# ABACUS_6A_PREFLIGHT=1. It reads Arm 1's saved fits under ABACUS_6A_ARM1_ROOTS, writes the small source-graph
# digest file to ABACUS_6A_ARM1_DIGEST_OUT and reports every (h, fold, floor) key's rewire outcome. It fits
# nothing, needs no GPU and runs no Phase 3 Granger; the output path has no default.
# It runs after the fold-geometry cells and reuses t312_folds/t6a_test_ids/t312_nodes/t312_overlap/candidate_pairs:
# no fits, no GPU, no Granger of its own, and no second fold builder.
import os
from pathlib import Path

from abacus_core.tuning.controls import write_arm1_digest
from abacus_core.tuning.handoff import resolve_arm1_handoff
from abacus_core.tuning.oos import frozen_specs, load_authority

if os.environ.get("ABACUS_6A_PREFLIGHT") != "1":
    print("6a.PREFLIGHT: skipped; set ABACUS_6A_PREFLIGHT=1 with ABACUS_6A_ARM1_ROOTS, ABACUS_6A_ARM1_DIGEST_OUT, "
          "ABACUS_6A_FREEZE and ABACUS_6A_EXPECT to write the Arm 1 source-graph digest file")
else:
    t6a_preflight_missing = [name for name in ("ABACUS_6A_ARM1_DIGEST_OUT", "ABACUS_6A_FREEZE", "ABACUS_6A_EXPECT")
                             if not os.environ.get(name)]
    if t6a_preflight_missing:
        raise RuntimeError(f"STOP-6A-PREFLIGHT: set {t6a_preflight_missing}")
    t6a_preflight_handoff = resolve_arm1_handoff(require_roots=True)   # ABACUS_6A_ARM1_ROOTS has no default
    t6a_preflight_out = Path(os.environ["ABACUS_6A_ARM1_DIGEST_OUT"])
    t6a_preflight_freeze, _ = load_authority(os.environ["ABACUS_6A_FREEZE"], os.environ["ABACUS_6A_EXPECT"])
    t6a_preflight_specs = frozen_specs(t6a_preflight_freeze, t6a_test_ids, cases=T6A_CASES, arms=("arm1",))
    t6a_preflight_folds = {(h, fold.fold_id): fold for h in HORIZONS for fold in t312_folds[h]}
    t6a_preflight_family = candidate_pairs(t312_nodes, t312_overlap)[0]   # the one D-033 family, never a second one
    t6a_preflight_report = write_arm1_digest(
        t6a_preflight_handoff.roots, t6a_preflight_out, specs=t6a_preflight_specs, folds=t6a_preflight_folds,
        freeze_digest=t6a_preflight_freeze.freeze_digest, admissible=t6a_preflight_family,
    )
    print("6a.PREFLIGHT:", t6a_preflight_report.total, "graph keys over", t6a_preflight_report.n_fits, "Arm 1 fits in",
          t6a_preflight_report.n_roots, "root(s):", sum(k.degenerate for k in t6a_preflight_report.keys), "degenerate,",
          sum(k.low_change for k in t6a_preflight_report.keys), "low-change")
    print("6a.PREFLIGHT: wrote the source-graph digest file to", t6a_preflight_report.digest_path)


# ## Phase 5 · Tasks 5.1.1 and 5.2.1 — The mandatory SARIMA and full-pool XGBoost CPI benchmarks
# 
# PR-14.1/A-13 require univariate SARIMA and full-pool XGBoost among the benchmark panel every arm, including the ST-GNN above, is compared against on pi^h. Both are scored here on the same rolling folds this notebook already built (`t312_folds`), one per entry in `FOLD_ASOF`, the same frozen target (`cpi_pi_target_frames`, PR-2.1), and the same purge/embargo geometry (purge = h, embargo = max(3, h-1)) — not a separate, looser evaluation protocol. `abacus_core.benchmarks.sarima_baseline.SARIMABenchmark` and `abacus_core.benchmarks.xgboost_baseline.FullPoolXGBoostBenchmark` do the fitting; every `Forecast` they return still goes through `experiment_contracts.Forecast.__post_init__`, so an origin outside its own fold's test block or a target-object typo would raise here exactly as it would anywhere else in this notebook.
# 
# Both benchmarks are origin-safe by construction, not by convention. SARIMA's parameters are fit once per fold on as-of CPIAUCNS levels up to `train_end` (the snapshot at the fold's `test_start`, DU-011; the first-disclosed series that every pi^h target is scored against supplies only the release clock); its state is then walked forward origin by origin inside the test block, folding in only already-released history strictly before each origin, each month at the value known as of the origin that folds it in and never the origin's own month, so "monthly information updates" (PR-3.3, PR-14.5) do not require a parameter re-fit. A non-converged or explosive fit raises rather than scoring silently. XGBoost's full 30-node lagged pool (PR-14.3 fixes this feature set; no Arm-1-filtered variant is built) is built from one `monthly_history_asof` snapshot **per origin month**, not one snapshot shared across a fold's whole test block — every lagged feature at a given origin reflects only what was known as of that same origin (D-044, PR-19.12), the identical `fallback=True` call every other panel in this notebook already uses, so the approved DU-001 proxy exception still applies. Training rows are further bounded by `last_label_eligible_origin`, identical to the Granger screen's own bound.
# 

# In[ ]:


# 5.1.1-run SARIMA benchmark (DU-009: S1-S4 tuning registry); each candidate is fit on the
# PR-3.14-trimmed validation folds only, the winner per horizon is selected there, then a separate
# OOS rerun fits only the frozen winner on the test folds. On validation folds every rule goes
# through sarima_adapter, so C.5's fit ladder and its labelled airline fallback apply to S1-S3 as
# well as S4 (DU-009). Test folds run the same ladder and the same labelled S1 fallback:
# fit_with_ladder for a frozen S1-S3 order, and select_order_by_aicc for S4, which has no
# fixed order and searches per fold by training-only AICc over the 72-order grid.
from abacus_core.benchmarks.sarima_baseline import (
    SARIMABenchmark, asof_cpi_inputs, fit_with_ladder, select_order_by_aicc,
)
from abacus_core.tuning.registry import SARIMA_FALLBACK_RULE
from abacus_core.tuning.benchmarks import sarima_adapter
from abacus_core.tuning.protocol import FIRST_TEST_FOLD_ID
from abacus_core.model.artefacts import persist_benchmark_freeze
from abacus_core.benchmarks.tuning import (
    SARIMA_ORDER_RULES, fallback_ids_at_horizon, freeze_selection, select_candidate,
    validation_required_mask, verify_freeze,
)
from abacus_core.experiment_contracts import ContractViolation

t511_grid = pd.PeriodIndex(month_ends, freq="M")
t511_cpi_level = t312_fd_level.reindex(t511_grid).reset_index(drop=True)
t511_known_at_by_month = t312_fd_cpi["known_at"].copy()
t511_known_at_by_month.index = pd.PeriodIndex(t312_fd_cpi.index, freq="M")
t511_cpi_known_at = t511_known_at_by_month.reindex(t511_grid).reset_index(drop=True)
assert len(t511_cpi_level) == len(month_ends)
assert len(t511_cpi_known_at) == len(month_ends)

# DU-011: SARIMA estimates on as-of CPI levels like every other benchmark (PR-14.5), so the
# first-disclosed series above is only the release clock and the fallback for a month a
# snapshot lacks.  The snapshots are the same `monthly_history_asof(..., fallback=True)` calls
# the as-of panels use, cached by date because folds and horizons overlap.
t511_asof_snapshots = {}
t511_asof_cache = {}


def t511_asof_levels(t511_date):
    if t511_date not in t511_asof_snapshots:
        t511_hist, _t511_flags = monthly_history_asof(
            t311_events_by_series, t511_date, t311_policies, t311_first_vintages, fallback=True,
        )
        t511_asof_snapshots[t511_date] = t511_hist.loc[:t511_date.to_period("M"), "CPIAUCNS"].astype(float)
    return t511_asof_snapshots[t511_date]


def t511_asof_inputs(t511_fold, t511_h):
    t511_key = (t511_fold.fold_id, t511_h)
    if t511_key not in t511_asof_cache:
        t511_asof_cache[t511_key] = asof_cpi_inputs(
            t511_fold, t511_cpi_level, t511_cpi_known_at, t511_asof_levels,
        )
    return t511_asof_cache[t511_key]

# Partitioned by actual trim membership, not by position: trim.fold_ids is not always the
# first len(fold_ids) folds by index, so a length-based slice can leak a validation fold
# into "test" (or the reverse) when it is not (HTM3 review of PR #217).
T511_TRIM_FOLD_IDS = {t511_h: frozenset(t312_trim[t511_h].fold_ids) for t511_h in HORIZONS}
T511_VALIDATION_FOLDS = {
    t511_h: tuple(w for w in t312_folds[t511_h] if w.fold_id in T511_TRIM_FOLD_IDS[t511_h])
    for t511_h in HORIZONS
}
T511_TEST_FOLDS = {
    t511_h: tuple(w for w in t312_folds[t511_h] if w.fold_id not in T511_TRIM_FOLD_IDS[t511_h])
    for t511_h in HORIZONS
}


# C.5 registers the fallback as the S1 airline rule, and the registry is the one place
# that says which rule that is.  Reading it here is what keeps the substitution and its
# label from drifting onto a different order.
T511_AIRLINE = next(c for c in SARIMA_ORDER_RULES if c.candidate_id == SARIMA_FALLBACK_RULE)
assert T511_AIRLINE.order is not None and T511_AIRLINE.seasonal_order is not None


def t511_fit_one(t511_candidate, t511_fold, t511_h):
    """Fit `t511_candidate` on one (fold, horizon) under the registered C.5 policy.

    C.5 calls the ladder and the airline fallback "fixed numerical policy, not a tuning
    axis", so both stages run them: a validation fold through `sarima_adapter`, a test
    fold through `fit_with_ladder` for S1-S3 and through `select_order_by_aicc` for S4.
    The fallback is the registry's S1 rule, never a local default.

    Returns ``(model, fell_back)``.  The flag is carried out rather than dropped because
    Amendment 4 registers the substitution as labelled: a fold scored under the airline
    rule has to be distinguishable from one fitted under its own rule, on either stage.
    """
    t511_level, t511_known_at = t511_asof_inputs(t511_fold, t511_h)
    if t511_fold.fold_id >= FIRST_TEST_FOLD_ID:
        if t511_candidate.order is None:            # S4 has no fixed order: search it
            t511_found = select_order_by_aicc(
                t511_fold, t511_h, t511_level, t511_known_at, seed=0,
                fallback_order=T511_AIRLINE.order,
                fallback_seasonal_order=T511_AIRLINE.seasonal_order,
            )
            return t511_found.benchmark, any(
                a.method == "fallback" and a.converged for a in t511_found.attempts
            )
        return fit_with_ladder(
            t511_fold, t511_h, t511_level, t511_known_at,
            order=t511_candidate.order, seasonal_order=t511_candidate.seasonal_order,
            fallback_order=T511_AIRLINE.order,
            fallback_seasonal_order=T511_AIRLINE.seasonal_order,
            seed=0,
        )[:2]
    t511_result = sarima_adapter(
        t511_fold, t511_h, t511_level, t511_known_at, seed=0,
        s_id=t511_candidate.candidate_id,
    )
    return t511_result.benchmark, bool(t511_result.selection.fallback)


def t511_fit_candidate_on_folds(t511_candidate, t511_folds_by_h):
    """One candidate's {(fold_id, h): (Forecast, ...)}, its fit failures and its fallbacks."""
    t511_forecasts_by_key = {}
    t511_failures = {}
    t511_fallbacks = {}
    for t511_h, t511_folds in t511_folds_by_h.items():
        for t511_fold in t511_folds:
            try:
                t511_model, t511_fell_back = t511_fit_one(t511_candidate, t511_fold, t511_h)
                t511_predicted = t511_model.predict()
            except (ContractViolation, ValueError, RuntimeError, np.linalg.LinAlgError) as t511_error:
                t511_failures[(t511_fold.fold_id, t511_h)] = str(t511_error)
                continue
            t511_forecasts_by_key[(t511_fold.fold_id, t511_h)] = t511_predicted
            if t511_fell_back:
                t511_fallbacks[(t511_fold.fold_id, t511_h)] = True
            assert len(t511_predicted) == len(t511_fold.test_positions)
            assert all(np.isfinite(f.value) for f in t511_predicted)
    return t511_forecasts_by_key, t511_failures, t511_fallbacks


def t511_candidate_harness_frame(t511_forecasts_by_key):
    """Adapt one candidate's {(fold_id, h): (Forecast, ...)} into the harness's own row shape."""
    t511_rows = []
    for (t511_fold_id, t511_h), t511_forecasts in t511_forecasts_by_key.items():
        t511_indexed = cpi_pi_target_frames[t511_h].set_index("origin")
        for t511_forecast in t511_forecasts:
            t511_target_row = t511_indexed.loc[t511_forecast.origin]
            t511_rows.append({
                "fold_id": t511_fold_id, "h": t511_h, "origin": t511_forecast.origin,
                "target_value": (
                    float(t511_target_row["target_value"]) if pd.notna(t511_target_row["target_value"]) else np.nan
                ),
                "forecast": float(t511_forecast.value),
            })
    t511_frame = pd.DataFrame(t511_rows, columns=["fold_id", "h", "origin", "target_value", "forecast"])
    t511_frame["fold_id"] = t511_frame["fold_id"].astype(int)
    t511_frame["h"] = t511_frame["h"].astype(int)
    return t511_frame


SARIMA_CANDIDATE_VALIDATION_FORECASTS = {}
SARIMA_CANDIDATE_VALIDATION_FIT_FAILURES = {}
SARIMA_CANDIDATE_VALIDATION_FALLBACKS = {}
for t511_candidate in SARIMA_ORDER_RULES:
    t511_forecasts, t511_failures, t511_fallbacks = t511_fit_candidate_on_folds(
        t511_candidate, T511_VALIDATION_FOLDS,
    )
    SARIMA_CANDIDATE_VALIDATION_FORECASTS[t511_candidate.candidate_id] = t511_forecasts
    SARIMA_CANDIDATE_VALIDATION_FIT_FAILURES[t511_candidate.candidate_id] = t511_failures
    SARIMA_CANDIDATE_VALIDATION_FALLBACKS[t511_candidate.candidate_id] = t511_fallbacks
    print(f"sarima candidate {t511_candidate.candidate_id} (validation): "
          f"{len(t511_forecasts)} fitted, {len(t511_failures)} fit failures, "
          f"{len(t511_fallbacks)} airline fallbacks")

SARIMA_CANDIDATE_VALIDATION_HARNESS = {
    t511_candidate_id: t511_candidate_harness_frame(t511_forecasts_by_key)
    for t511_candidate_id, t511_forecasts_by_key in SARIMA_CANDIDATE_VALIDATION_FORECASTS.items()
}

SARIMA_SELECTIONS = {}
SARIMA_FROZEN = {}
for t511_h in HORIZONS:
    t511_required = validation_required_mask(T511_VALIDATION_FOLDS[t511_h], t511_h, t312_trim[t511_h])
    t511_result = select_candidate(
        "sarima", t511_h, t511_required, SARIMA_CANDIDATE_VALIDATION_HARNESS,
        fallbacks=fallback_ids_at_horizon(SARIMA_CANDIDATE_VALIDATION_FALLBACKS, t511_h),
    )
    SARIMA_SELECTIONS[t511_h] = t511_result
    t511_winner = next(c for c in SARIMA_ORDER_RULES if c.candidate_id == t511_result.selected_candidate_id)
    SARIMA_FROZEN[t511_h] = freeze_selection(
        t511_result,
        candidate_params={
            "order": list(t511_winner.order) if t511_winner.order is not None else None,
            "seasonal_order": (
                list(t511_winner.seasonal_order) if t511_winner.seasonal_order is not None else None
            ),
        },
    )

if T6A_ROOT is not None:                                             # the OOS rerun verifies the freeze read back from disk
    SARIMA_FROZEN = persist_benchmark_freeze(T6A_ROOT, SARIMA_FROZEN)

print("\nsarima selections (S1-S4, DU-009):")
for t511_h, t511_result in SARIMA_SELECTIONS.items():
    print(f"  h={t511_h}: winner={t511_result.selected_candidate_id} pooled_mse={t511_result.pooled_mse:.6f}")

# OOS rerun: only the frozen winner per horizon is fit on the test folds, and only with T6A_TEST_PERIOD (6a-root).
SARIMA_FORECASTS = {}
SARIMA_FIT_FAILURES = {}
SARIMA_TEST_FALLBACKS = {}
for t511_h in HORIZONS:
    t511_winner_id = SARIMA_SELECTIONS[t511_h].selected_candidate_id
    t511_winner = next(c for c in SARIMA_ORDER_RULES if c.candidate_id == t511_winner_id)
    verify_freeze(
        SARIMA_FROZEN[t511_h], candidate_id=t511_winner_id,
        candidate_params={
            "order": list(t511_winner.order) if t511_winner.order is not None else None,
            "seasonal_order": (
                list(t511_winner.seasonal_order) if t511_winner.seasonal_order is not None else None
            ),
        },
    )
    for t511_key, t511_forecast in SARIMA_CANDIDATE_VALIDATION_FORECASTS[t511_winner_id].items():
        if t511_key[1] == t511_h:
            SARIMA_FORECASTS[t511_key] = t511_forecast
    for t511_key, t511_reason in SARIMA_CANDIDATE_VALIDATION_FIT_FAILURES[t511_winner_id].items():
        if t511_key[1] == t511_h:
            SARIMA_FIT_FAILURES[t511_key] = t511_reason
    if T6A_TEST_PERIOD and T511_TEST_FOLDS[t511_h]:
        t511_test_forecasts, t511_test_failures, t511_test_fallbacks = t511_fit_candidate_on_folds(
            t511_winner, {t511_h: T511_TEST_FOLDS[t511_h]},
        )
        SARIMA_FORECASTS.update(t511_test_forecasts)
        SARIMA_FIT_FAILURES.update(t511_test_failures)
        SARIMA_TEST_FALLBACKS[t511_h] = t511_test_fallbacks

print("\nsarima airline fallbacks per horizon (Amendment 4: both periods):")
for t511_h in HORIZONS:
    t511_winner_id = SARIMA_SELECTIONS[t511_h].selected_candidate_id
    t511_validation_ids = fallback_ids_at_horizon(
        SARIMA_CANDIDATE_VALIDATION_FALLBACKS, t511_h,
    ).get(t511_winner_id, ())
    t511_test_ids = tuple(sorted(
        t511_fold_id for (t511_fold_id, t511_key_h) in SARIMA_TEST_FALLBACKS.get(t511_h, {})
        if t511_key_h == t511_h
    ))
    print(f"  h={t511_h} winner={t511_winner_id}: validation folds={list(t511_validation_ids)}; "
          f"test folds={list(t511_test_ids)}")

t511_rows = []
for (t511_fold_id, t511_h), t511_forecasts in SARIMA_FORECASTS.items():
    t511_frame = cpi_pi_target_frames[t511_h].iloc[list(t312_folds[t511_h][t511_fold_id].test_positions)]
    t511_actual = t511_frame["target_value"].to_numpy(dtype=float)
    t511_pred = np.array([forecast.value for forecast in t511_forecasts])
    t511_available = t511_frame["target_available"].to_numpy(dtype=bool) & np.isfinite(t511_actual)
    t511_abs_error = np.abs(t511_pred[t511_available] - t511_actual[t511_available])
    t511_rows.append({
        "h": t511_h,
        "fold_id": t511_fold_id,
        "n_scored": int(t511_available.sum()),
        "mae": float(t511_abs_error.mean()) if t511_available.any() else np.nan,
    })

SARIMA_SUMMARY = pd.DataFrame(t511_rows)
# every fold fit once per horizon: the validation folds, and the test folds only with T6A_TEST_PERIOD
assert len(SARIMA_FORECASTS) + len(SARIMA_FIT_FAILURES) == sum(
    len(T511_VALIDATION_FOLDS[t511_h]) + (len(T511_TEST_FOLDS[t511_h]) if T6A_TEST_PERIOD else 0) for t511_h in HORIZONS)
# A fold's whole test block can predate h months before the data ends (pi_summary's
# missing_labels above), so a scored fold with zero available labels is expected
# near the end, not a bug; a fit failure is tracked separately, above.
print(SARIMA_SUMMARY.groupby("h")["mae"].describe()[["count", "mean", "min", "max"]].to_string())
print("sarima_forecasts", len(SARIMA_FORECASTS), "sarima_fit_failures", len(SARIMA_FIT_FAILURES))
for t511_key, t511_reason in sorted(SARIMA_FIT_FAILURES.items()):
    print("  failed fold", t511_key[0], "h", t511_key[1], ":", t511_reason)


# ### Task 5.2.1 — Full-pool XGBoost feature table
# 
# One `monthly_history_asof` snapshot per origin month, not one snapshot shared across a fold's whole test block. A single shared snapshot taken at a fold's last test month let later releases and revisions leak backward into earlier rows — reproduced independently during review: an origin's own lag-0 feature came back non-missing and changed when a revision disclosed months later was edited, even though nothing about that origin's own information set had changed. Here, every row at origin *t* is built from a `monthly_history_asof(..., t, ...)` call made at *t* itself (the identical `fallback=True` call every other panel in this notebook already uses, so the approved DU-001 proxy exception still applies), so lag *L* at origin *t* is month *t − L* as known at *t* — never as known at some later date. The resulting per-origin table does not depend on which fold or horizon reads it, so it is built once and reused by every `(fold, horizon)` pair below. Training rows are still bounded by `last_label_eligible_origin`, the same bound Task 3.1.2's Granger screen uses.
# 

# In[ ]:


# 5.2.1-defs one origin-safe history snapshot per month; reused by every fold, horizon and lags_per_node
from abacus_core.benchmarks.features import DEFAULT_LAGS, fourier2
from abacus_core.benchmarks.xgboost_baseline import FullPoolXGBoostBenchmark

t521_grid = pd.PeriodIndex(month_ends, freq="M")
t521_origin_z = {}
for t521_position, t521_origin in enumerate(month_ends):
    t521_hist, _t521_flags = monthly_history_asof(
        t311_events_by_series, t521_origin, t311_policies, t311_first_vintages, fallback=True,
    )
    t521_hist = t521_hist.loc[:t521_origin.to_period("M")]
    t521_origin_z[t521_position] = apply_arm1(represent_levels(t521_hist, t311_policies), t311_flags)


def t521_build_features(t521_lags_per_node):
    """One origin-indexed feature table at `t521_lags_per_node` lags per node (DU-009: X1-X13 vary this)."""
    t521_rows = []
    for t521_position in range(len(month_ends)):
        t521_wanted = [t521_grid[t521_position] - t521_lag for t521_lag in range(t521_lags_per_node)]
        t521_slice = t521_origin_z[t521_position].reindex(index=t521_wanted, columns=t312_nodes)
        t521_row = {
            f"{t312_nodes[t521_col]}__lag{t521_lag}": t521_slice.iat[t521_lag, t521_col]
            for t521_lag in range(t521_lags_per_node)
            for t521_col in range(len(t312_nodes))
        }
        t521_row.update(zip(
            ("sin_1", "cos_1", "sin_2", "cos_2"), fourier2(t521_grid[[t521_position]])[0],
        ))
        t521_rows.append(t521_row)
    return pd.DataFrame(t521_rows, index=t521_grid)


t521_features = t521_build_features(DEFAULT_LAGS)

# The leak this replaces: an origin's own lag-0 reads from a frame built as of
# that same origin, so it is missing exactly when nothing has been released yet.
assert pd.isna(t521_features.loc[pd.Period("2000-01", freq="M"), "CPIAUCNS__lag0"])
print("origin_safe_features", t521_features.shape)


# In[ ]:


# 5.2.1-run XGBoost benchmark (DU-009: X1-X13 tuning registry); each candidate is fit on the
# PR-3.14-trimmed validation folds only, the winner per horizon is selected there, then a separate
# OOS rerun fits only the frozen winner on the test folds -- the losing candidates never touch test data.
from abacus_core.model.artefacts import persist_benchmark_freeze
from abacus_core.benchmarks.tuning import (
    XGBOOST_CANDIDATES, freeze_selection, select_candidate, validation_required_mask, verify_freeze,
)
from abacus_core.benchmarks.xgboost_baseline import DEFAULT_XGBOOST_PARAMS
from abacus_core.benchmarks.features import lag_coverage

# Partitioned by actual trim membership, not by position: trim.fold_ids is not always the
# first len(fold_ids) folds by index, so a length-based slice can leak a validation fold
# into "test" (or the reverse) when it is not (HTM3 review of PR #217).
T522_TRIM_FOLD_IDS = {t522_h: frozenset(t312_trim[t522_h].fold_ids) for t522_h in HORIZONS}
T522_VALIDATION_FOLDS = {
    t522_h: tuple(w for w in t312_folds[t522_h] if w.fold_id in T522_TRIM_FOLD_IDS[t522_h])
    for t522_h in HORIZONS
}
T522_TEST_FOLDS = {
    t522_h: tuple(w for w in t312_folds[t522_h] if w.fold_id not in T522_TRIM_FOLD_IDS[t522_h])
    for t522_h in HORIZONS
}

XGBOOST_FEATURE_TABLES = {
    t522_lags: t521_build_features(t522_lags)
    for t522_lags in sorted({t522_c.lags_per_node for t522_c in XGBOOST_CANDIDATES})
}

# A missing lag is missing history. Record which lags each table has; do not fail the run.
t522_validation_positions = sorted({p for h in HORIZONS for p in t312_trim[h].positions})
for t522_lags, t522_table in XGBOOST_FEATURE_TABLES.items():
    t522_coverage = lag_coverage(t522_table, rows=t522_validation_positions)
    print(f"xgb lag coverage, {t522_lags} lags per node:")
    print(t522_coverage.to_string(index=False))
    t522_dark = t522_coverage.loc[~t522_coverage["live"], "node"].tolist()
    if t522_dark:
        print(f"flag: nodes with no live lag at {t522_lags} lags per node:", t522_dark)


def t522_xgb_params_for(t522_candidate):
    return {
        **DEFAULT_XGBOOST_PARAMS,
        "learning_rate": t522_candidate.learning_rate,
        "n_estimators": t522_candidate.n_estimators,
        "max_depth": t522_candidate.max_depth,
        "min_child_weight": t522_candidate.min_child_weight,
    }


def t522_fit_candidate_on_folds(t522_candidate, t522_folds_by_h):
    """One candidate's {(fold_id, h): (Forecast, ...)}, over `t522_folds_by_h`."""
    t522_features = XGBOOST_FEATURE_TABLES[t522_candidate.lags_per_node]
    t522_xgb_params = t522_xgb_params_for(t522_candidate)
    t522_forecasts_by_key = {}
    for t522_h, t522_folds in t522_folds_by_h.items():
        t522_target = cpi_pi_target_frames[t522_h]["target_value"]
        t522_known_at = cpi_pi_target_frames[t522_h]["target_known_at"]
        assert len(t522_target) == len(month_ends)
        for t522_fold in t522_folds:
            assert len(t522_features) == len(t522_fold.month_ends)
            t522_model = FullPoolXGBoostBenchmark.fit(
                t522_fold, t522_h, t522_features, t522_target, t522_known_at,
                seed=0, xgb_params=t522_xgb_params,
            )
            t522_forecasts = t522_model.predict(t522_features)
            t522_forecasts_by_key[(t522_fold.fold_id, t522_h)] = t522_forecasts
            assert len(t522_forecasts) == len(t522_fold.test_positions)
            assert all(np.isfinite(f.value) for f in t522_forecasts)
    return t522_forecasts_by_key


def t522_candidate_harness_frame(t522_forecasts_by_key):
    """Adapt one candidate's {(fold_id, h): (Forecast, ...)} into the harness's own row shape."""
    t522_rows = []
    for (t522_fold_id, t522_h), t522_forecasts in t522_forecasts_by_key.items():
        t522_indexed = cpi_pi_target_frames[t522_h].set_index("origin")
        for t522_forecast in t522_forecasts:
            t522_target_row = t522_indexed.loc[t522_forecast.origin]
            t522_rows.append({
                "fold_id": t522_fold_id, "h": t522_h, "origin": t522_forecast.origin,
                "target_value": (
                    float(t522_target_row["target_value"]) if pd.notna(t522_target_row["target_value"]) else np.nan
                ),
                "forecast": float(t522_forecast.value),
            })
    t522_frame = pd.DataFrame(t522_rows, columns=["fold_id", "h", "origin", "target_value", "forecast"])
    t522_frame["fold_id"] = t522_frame["fold_id"].astype(int)
    t522_frame["h"] = t522_frame["h"].astype(int)
    return t522_frame


XGBOOST_CANDIDATE_VALIDATION_FORECASTS = {}
for t522_candidate in XGBOOST_CANDIDATES:
    t522_forecasts = t522_fit_candidate_on_folds(t522_candidate, T522_VALIDATION_FOLDS)
    XGBOOST_CANDIDATE_VALIDATION_FORECASTS[t522_candidate.candidate_id] = t522_forecasts
    print(f"xgboost candidate {t522_candidate.candidate_id} (validation): {len(t522_forecasts)} fitted")

XGBOOST_CANDIDATE_VALIDATION_HARNESS = {
    t522_candidate_id: t522_candidate_harness_frame(t522_forecasts_by_key)
    for t522_candidate_id, t522_forecasts_by_key in XGBOOST_CANDIDATE_VALIDATION_FORECASTS.items()
}

XGBOOST_SELECTIONS = {}
XGBOOST_FROZEN = {}
for t522_h in HORIZONS:
    t522_required = validation_required_mask(T522_VALIDATION_FOLDS[t522_h], t522_h, t312_trim[t522_h])
    t522_result = select_candidate("xgboost", t522_h, t522_required, XGBOOST_CANDIDATE_VALIDATION_HARNESS)
    XGBOOST_SELECTIONS[t522_h] = t522_result
    t522_winner = next(c for c in XGBOOST_CANDIDATES if c.candidate_id == t522_result.selected_candidate_id)
    XGBOOST_FROZEN[t522_h] = freeze_selection(
        t522_result,
        candidate_params={
            "learning_rate": t522_winner.learning_rate, "n_estimators": t522_winner.n_estimators,
            "max_depth": t522_winner.max_depth, "min_child_weight": t522_winner.min_child_weight,
            "lags_per_node": t522_winner.lags_per_node,
        },
    )

if T6A_ROOT is not None:                                             # the OOS rerun verifies the freeze read back from disk
    XGBOOST_FROZEN = persist_benchmark_freeze(T6A_ROOT, XGBOOST_FROZEN)

print("\nxgboost selections (X1-X13, DU-009):")
for t522_h, t522_result in XGBOOST_SELECTIONS.items():
    print(f"  h={t522_h}: winner={t522_result.selected_candidate_id} pooled_mse={t522_result.pooled_mse:.6f}")

# OOS rerun: only the frozen winner per horizon is fit on the test folds.
XGBOOST_FORECASTS = {}
for t522_h in HORIZONS:
    t522_winner_id = XGBOOST_SELECTIONS[t522_h].selected_candidate_id
    t522_winner = next(c for c in XGBOOST_CANDIDATES if c.candidate_id == t522_winner_id)
    verify_freeze(
        XGBOOST_FROZEN[t522_h], candidate_id=t522_winner_id,
        candidate_params={
            "learning_rate": t522_winner.learning_rate, "n_estimators": t522_winner.n_estimators,
            "max_depth": t522_winner.max_depth, "min_child_weight": t522_winner.min_child_weight,
            "lags_per_node": t522_winner.lags_per_node,
        },
    )
    for t522_key, t522_forecast in XGBOOST_CANDIDATE_VALIDATION_FORECASTS[t522_winner_id].items():
        if t522_key[1] == t522_h:
            XGBOOST_FORECASTS[t522_key] = t522_forecast
    if T6A_TEST_PERIOD and T522_TEST_FOLDS[t522_h]:
        XGBOOST_FORECASTS.update(t522_fit_candidate_on_folds(t522_winner, {t522_h: T522_TEST_FOLDS[t522_h]}))

t522_rows = []
for (t522_fold_id, t522_h), t522_forecasts in XGBOOST_FORECASTS.items():
    t522_frame = cpi_pi_target_frames[t522_h].iloc[list(t312_folds[t522_h][t522_fold_id].test_positions)]
    t522_actual = t522_frame["target_value"].to_numpy(dtype=float)
    t522_pred = np.array([forecast.value for forecast in t522_forecasts])
    t522_available = t522_frame["target_available"].to_numpy(dtype=bool) & np.isfinite(t522_actual)
    t522_abs_error = np.abs(t522_pred[t522_available] - t522_actual[t522_available])
    t522_rows.append({
        "h": t522_h,
        "fold_id": t522_fold_id,
        "n_scored": int(t522_available.sum()),
        "mae": float(t522_abs_error.mean()) if t522_available.any() else np.nan,
    })

XGBOOST_SUMMARY = pd.DataFrame(t522_rows)
assert len(XGBOOST_FORECASTS) == sum(                              # as SARIMA: test folds only with T6A_TEST_PERIOD
    len(T522_VALIDATION_FOLDS[t522_h]) + (len(T522_TEST_FOLDS[t522_h]) if T6A_TEST_PERIOD else 0) for t522_h in HORIZONS)
# Same end-of-sample shortfall as the SARIMA summary above: expected, not a bug.
print(XGBOOST_SUMMARY.groupby("h")["mae"].describe()[["count", "mean", "min", "max"]].to_string())
print("xgboost_forecasts", len(XGBOOST_FORECASTS), "folds_with_no_scored_label",
      int(XGBOOST_SUMMARY["n_scored"].eq(0).sum()))


# ## Phase 5 outcomes
# 
# Both benchmarks now produce one `Forecast` per fold's test origin, at every horizon, validated against `experiment_contracts.Forecast`'s own origin/target-object invariants and scored against the same frozen pi^h target every other arm in this notebook is scored against. Per A-15, SARIMA is the nested comparator for the AR head (Giacomini-White); XGBoost is non-nested against the ST-GNN (DM+HLN) — neither test is run here, this cell only checks that both benchmark panels are complete and gives a descriptive MAE by horizon, not a significance verdict.
# 
# The cross-model MAE table below is only produced when every `(fold, horizon)` combination either model found scoreable has a *valid* forecast from *both* models. A SARIMA fit failure removes that combination from SARIMA's own summary (it is never silently dropped — it is recorded in `SARIMA_FIT_FAILURES` above), which would otherwise leave the two models' averages computed over different evaluation samples: not a common-fold comparison at all. When coverage is incomplete, the table is replaced with an explicit list of which combinations are missing and why, rather than presenting a partial comparison as if it were the full one. The SARIMA order used here is whichever of S1-S4 Task 6a.2.4's tuning registry selected and froze per horizon (DU-009), not a fixed provisional default; S4's order can also vary fold by fold (its own per-fold AICc search), so "the SARIMA order" is no longer a single constant above this cell.
# 

# In[ ]:


# 5-summary benchmark-panel MAE by horizon, SARIMA vs full-pool XGBoost
# Required: every (fold, h) either model found scoreable (a target label exists),
# not just the ones SARIMA happened to converge on -- a fit failure must shrink
# the comparison's scope, never silently shrink only one side of it.
t5_sarima_valid = {(row.fold_id, row.h) for row in SARIMA_SUMMARY.itertuples() if row.n_scored > 0}
t5_xgboost_valid = {(row.fold_id, row.h) for row in XGBOOST_SUMMARY.itertuples() if row.n_scored > 0}
t5_required_scoreable = t5_sarima_valid | t5_xgboost_valid
t5_common_valid = t5_sarima_valid & t5_xgboost_valid
t5_missing = t5_required_scoreable - t5_common_valid

if t5_missing:
    print(
        f"t5_comparison INCOMPLETE: {len(t5_missing)} of {len(t5_required_scoreable)} "
        f"required, scoreable (fold, h) combinations lack a valid forecast from both "
        f"models (see SARIMA_FIT_FAILURES above); the cross-model MAE table is not "
        f"produced, since it would average the two models over different evaluation "
        f"samples rather than a common-fold comparison."
    )
    for t5_fold_id, t5_h in sorted(t5_missing):
        t5_reason = "no SARIMA fit" if (t5_fold_id, t5_h) not in t5_sarima_valid else "no XGBoost score"
        print("  missing fold", t5_fold_id, "h", t5_h, ":", t5_reason)
else:
    # Restrict each summary to the required (fold, h) pairs before concatenating: either
    # summary can also carry an end-of-sample (fold, h) with n_scored == 0 (expected, not
    # a bug), which is correctly excluded from the comparison, not counted as a common row.
    t5_sarima_restricted = SARIMA_SUMMARY[
        SARIMA_SUMMARY.apply(lambda row: (row.fold_id, row.h) in t5_required_scoreable, axis=1)
    ]
    t5_xgboost_restricted = XGBOOST_SUMMARY[
        XGBOOST_SUMMARY.apply(lambda row: (row.fold_id, row.h) in t5_required_scoreable, axis=1)
    ]
    t5_comparison = pd.concat([
        t5_sarima_restricted.assign(model_id=SARIMABenchmark.MODEL_ID),
        t5_xgboost_restricted.assign(model_id=FullPoolXGBoostBenchmark.MODEL_ID),
    ], ignore_index=True)
    t5_by_horizon = (
        t5_comparison.groupby(["h", "model_id"])["mae"]
        .mean()
        .unstack("model_id")
        .sort_index()
    )
    assert set(t5_comparison["model_id"]) == {SARIMABenchmark.MODEL_ID, FullPoolXGBoostBenchmark.MODEL_ID}
    assert len(t5_comparison) == 2 * len(t5_required_scoreable)
    print("t5_comparison complete:", len(t5_required_scoreable), "common scoreable folds")
    print(t5_by_horizon.to_string())


# ## Phase 6a · Task 6a.2.4 — The baseline harness: six mandatory benchmarks on identical folds
# 
# A-13 requires six mandatory benchmarks reported at every horizon, on identical folds, vintages and target object: the matched-horizon random walk, Atkeson–Ohanian, seasonal naive, the gasoline–oil bridge regression, SARIMA and full-pool XGBoost. The first four are Tasks 5.1.3–5.1.6's cells above; SARIMA and XGBoost are Tasks 5.1.1 and 5.2.1. `abacus_core.benchmarks.harness` fits nothing — it takes each benchmark's own forecasts, adapted below into one `(fold_id, h, origin, target_value, forecast)` shape, and computes the common scoreable `(fold_id, h, origin)` set every benchmark shares (so one benchmark's gap never silently shrinks only its own average, and a partially-scored fold never lets another model's average run over origins the first model never scored) and the A-14 metric table: MASE against the matched-RW denominator (mean and median across folds), a separate ratio against Atkeson–Ohanian, RMSE, MAE, directional accuracy on inflation acceleration, and n_eff. A-3 and PR-3.14 require the 2000-2009 validation period and the 2010-2025 test period reported separately and never pooled, so the comparison below is run once per period, each restricted to its own common scoreable rows. The test period runs only in a full run from a verified freeze (`T6A_TEST_PERIOD`, set in the 6a-root cell), the same authority 6a.EXE's test matrix needs: without it no benchmark is fit on a test fold, and this cell scores validation only and says so.

# In[ ]:


# 6a.2.4-adapt each benchmark's own forecasts into the harness's (fold_id, h, origin, target_value, forecast) shape
from abacus_core.benchmarks.harness import (
    comparison_table, coverage_table, describe_missing, headline_table,
    split_validation_test, summarize,
)


def t6a24_fold_frame(origin_frames, value_column, folds_by_horizon):
    """One row per (fold_id, h, origin) test position, read from an origin-indexed benchmark frame."""
    rows = []
    for h, folds in folds_by_horizon.items():
        indexed = origin_frames[h].set_index("origin")
        for fold in folds:
            for position in fold.test_positions:
                origin = fold.month_ends[position]
                row = indexed.loc[origin]
                rows.append({
                    "fold_id": fold.fold_id, "h": h, "origin": origin,
                    "target_value": float(row["target_value"]) if pd.notna(row["target_value"]) else np.nan,
                    "forecast": float(row[value_column]) if pd.notna(row[value_column]) else np.nan,
                })
    frame = pd.DataFrame(rows, columns=["fold_id", "h", "origin", "target_value", "forecast"])
    frame["fold_id"] = frame["fold_id"].astype(int)
    frame["h"] = frame["h"].astype(int)
    return frame


def t6a24_forecast_dict_frame(forecasts_by_key):
    """One row per test origin, read from a {(fold_id, h): (Forecast, ...)} mapping (SARIMA, XGBoost)."""
    rows = []
    for (fold_id, h), forecasts in forecasts_by_key.items():
        indexed = cpi_pi_target_frames[h].set_index("origin")
        for forecast in forecasts:
            target_row = indexed.loc[forecast.origin]
            rows.append({
                "fold_id": fold_id, "h": h, "origin": forecast.origin,
                "target_value": float(target_row["target_value"]) if pd.notna(target_row["target_value"]) else np.nan,
                "forecast": float(forecast.value),
            })
    frame = pd.DataFrame(rows, columns=["fold_id", "h", "origin", "target_value", "forecast"])
    frame["fold_id"] = frame["fold_id"].astype(int)
    frame["h"] = frame["h"].astype(int)
    return frame


t6a24_bridge = pd.concat(bridge_frames.values(), ignore_index=True).rename(
    columns={"horizon_m": "h", "bridge_forecast": "forecast"},
)[["fold_id", "h", "origin", "target_value", "forecast"]].copy()
t6a24_bridge["fold_id"] = t6a24_bridge["fold_id"].astype(int)
t6a24_bridge["h"] = t6a24_bridge["h"].astype(int)

t6a24_frames = {
    "matched_rw": t6a24_fold_frame(rw_frames, "rw_forecast", t312_folds),
    "atkeson_ohanian": t6a24_fold_frame(ao_frames, "ao_forecast", t312_folds),
    "seasonal_naive": t6a24_fold_frame(seasonal_frames, "seasonal_forecast", t312_folds),
    "bridge_regression": t6a24_bridge,
    SARIMABenchmark.MODEL_ID: t6a24_forecast_dict_frame(SARIMA_FORECASTS),
    FullPoolXGBoostBenchmark.MODEL_ID: t6a24_forecast_dict_frame(XGBOOST_FORECASTS),
}
for t6a24_model_id, t6a24_frame in t6a24_frames.items():
    t6a24_summary = summarize(t6a24_frame, model_id=t6a24_model_id)
    print(t6a24_model_id, "rows:", len(t6a24_frame), "scored:", int(t6a24_summary["n_scored"].sum()))


# In[ ]:


# 6a.2.4-run the common-fold cross-benchmark comparison, validation and test reported separately (A-3, PR-3.14)
from abacus_core.benchmarks.tuning import test_required_mask, validation_required_mask

t6a24_prior_actuals = {
    t6a24_h: cpi_pi_target_frames[t6a24_h].set_index("origin")["target_value"]
    for t6a24_h in HORIZONS
}

t6a24_validation_scoreable = {t6a24_h: set(t312_trim[t6a24_h].origins) for t6a24_h in HORIZONS}

t6a24_validation_frames = {}
t6a24_test_frames = {}
for t6a24_model_id, t6a24_frame in t6a24_frames.items():
    t6a24_validation_frames[t6a24_model_id], t6a24_test_frames[t6a24_model_id] = split_validation_test(
        t6a24_frame, validation_scoreable_origins=t6a24_validation_scoreable,
    )

# Coverage is counted over the registered (fold_id, h, origin) set, derived from the folds and
# never from the frames: validation is the PR-3.14 trim, test is every test-period origin whose
# label is realised. A row every model missed still counts as missing for all of them.
t6a24_required = {
    "validation": set().union(*(
        validation_required_mask(t312_folds[t6a24_h], t6a24_h, t312_trim[t6a24_h]) for t6a24_h in HORIZONS)),
    "test": set().union(*(
        test_required_mask(t312_folds[t6a24_h], t6a24_h, cpi_pi_target_frames[t6a24_h]) for t6a24_h in HORIZONS)),
}


def t6a24_run(t6a24_period_frames, t6a24_label):
    # Parity (Heera, 2026-11-18): no benchmark and no model drops a fold because another
    # could not forecast there.  The coverage table says where each one actually scored, so a
    # reader can see when two numbers are not like for like; mae/rmse/mase/directional_accuracy
    # below are the like-for-like calculation on the origins every model reached (needed for a
    # paired significance test across the whole panel), but ratio_vs_ao is pairwise -- each
    # model's own ratio against Atkeson-Ohanian uses only the origins that model and AO share,
    # never narrowed by some other model's own poor coverage (HTM3 review of PR #221; D-094).
    t6a24_headline = headline_table(
        t6a24_period_frames, mase_denominators=mase_denominators, ao_model_id="atkeson_ohanian",
        required=t6a24_required[t6a24_label], prior_actuals=t6a24_prior_actuals,
    )
    t6a24_coverage = coverage_table(t6a24_period_frames, required=t6a24_required[t6a24_label])
    t6a24_table, t6a24_common, t6a24_missing = comparison_table(
        t6a24_period_frames, mase_denominators=mase_denominators, ao_model_id="atkeson_ohanian",
        prior_actuals=t6a24_prior_actuals,
    )
    print(f"6a.2.4 {t6a24_label} headline (each model on the origins it scored):")
    print(t6a24_headline.round(4).to_string(index=False))
    print(f"6a.2.4 {t6a24_label} coverage per model (no model drops a fold for another):")
    print(t6a24_coverage.to_string(index=False))
    assert len(t6a24_common) > 0, f"no (fold_id, h, origin) row is scoreable by every one of the six benchmarks ({t6a24_label})"
    print(f"6a.2.4 {t6a24_label} like-for-like: common scoreable (fold_id, h, origin) rows:", len(t6a24_common))
    for t6a24_line in describe_missing(t6a24_missing):
        print(" ", t6a24_line)
    print(t6a24_table.round(4).to_string(index=False))
    return t6a24_table, t6a24_common, t6a24_missing, t6a24_headline, t6a24_coverage


t6a24_validation_table, t6a24_validation_common, t6a24_validation_missing, t6a24_validation_headline, t6a24_validation_coverage = t6a24_run(
    t6a24_validation_frames, "validation")
# The test comparison runs only with T6A_TEST_PERIOD (6a-root): without it no benchmark has a test forecast.
t6a24_test_table = t6a24_test_common = t6a24_test_missing = t6a24_test_headline = t6a24_test_coverage = None
if T6A_TEST_PERIOD:
    t6a24_test_table, t6a24_test_common, t6a24_test_missing, t6a24_test_headline, t6a24_test_coverage = t6a24_run(
        t6a24_test_frames, "test")
else:
    print("6a.2.4 test: not scored; the test period needs ABACUS_6A_FULL=1 and a verified freeze")


# In[ ]:


# 6a.2.4-build the paired-loss panel for downstream task 6b.2.1: one row per (fold_id, h, origin),
# one column per model's absolute error, restricted to that period's common scoreable rows so
# every model has a value at every row -- the precondition a paired test (e.g. Diebold-Mariano)
# needs. Validation and test stay separate panels, matching every other A-3/PR-3.14 split here.

def t6a24_paired_loss_panel(t6a24_period_frames, t6a24_common_keys):
    t6a24_keys_frame = pd.DataFrame(sorted(t6a24_common_keys), columns=["fold_id", "h", "origin"])
    t6a24_panel = t6a24_keys_frame.set_index(["fold_id", "h", "origin"])
    for t6a24_model_id, t6a24_frame in t6a24_period_frames.items():
        t6a24_indexed = t6a24_frame.set_index(["fold_id", "h", "origin"])
        t6a24_error = (t6a24_indexed["forecast"] - t6a24_indexed["target_value"]).abs()
        t6a24_panel[t6a24_model_id] = t6a24_error.reindex(t6a24_panel.index)
    assert t6a24_panel.notna().all().all(), "every common row must be scored by every model"
    return t6a24_panel.reset_index()


t6a24_validation_paired_loss = t6a24_paired_loss_panel(t6a24_validation_frames, t6a24_validation_common)
t6a24_test_paired_loss = None
if T6A_TEST_PERIOD:
    t6a24_test_paired_loss = t6a24_paired_loss_panel(t6a24_test_frames, t6a24_test_common)

print("6a.2.4 paired-loss panel (validation):", t6a24_validation_paired_loss.shape)
if T6A_TEST_PERIOD:
    print("6a.2.4 paired-loss panel (test):      ", t6a24_test_paired_loss.shape)
t6a24_validation_paired_loss.head()


# In[ ]:


# 6a.2.4-persist: with ABACUS_6A_ROOT set, write the six benchmarks' validation and test panels, the A-14 tables,
# the paired-loss panels and the selection trace under the root, the test ones only with T6A_TEST_PERIOD. The test
# panel names the benchmark freeze the OOS reruns were verified against: the SHA-256 of benchmarks/freeze.json.
# Rows are case cpi_only, arm arm1, config_id = model_id. The trace is the only on-disk record of why a
# benchmark candidate won: eligibility,
# coverage and pooled MSE for every candidate, winners and losers alike.
from abacus_core.benchmarks.tuning import sarima_fallback_frame, selection_trace_frame
from abacus_core.model.artefacts import read_benchmark_freeze, write_benchmark_panel

if T6A_ROOT is not None:
    t6a24_freeze = read_benchmark_freeze(T6A_ROOT)
    if set(t6a24_freeze.configs) != {(f, h) for f in ("bridge", "sarima", "xgboost") for h in HORIZONS}:
        raise RuntimeError(f"the benchmark freeze holds {sorted(t6a24_freeze.configs)}, not every family at every horizon")
    t6a24_periods = [("validation", t6a24_validation_frames, None)]
    if T6A_TEST_PERIOD:
        t6a24_periods.append(("test", t6a24_test_frames, t6a24_freeze.digest))
    for t6a24_period, t6a24_period_frames, t6a24_digest in t6a24_periods:
        write_benchmark_panel(t6a24_period_frames, mase_denominators, T6A_ROOT, period=t6a24_period,
                              code_commit=T6A_COMMIT, freeze_digest=t6a24_digest)
    for t6a24_name, t6a24_table in {
            "a14-validation": t6a24_validation_table, "a14-test": t6a24_test_table,
            "a14-headline-validation": t6a24_validation_headline, "a14-headline-test": t6a24_test_headline,
            "a14-coverage-validation": t6a24_validation_coverage, "a14-coverage-test": t6a24_test_coverage,
            "paired-loss-validation": t6a24_validation_paired_loss, "paired-loss-test": t6a24_test_paired_loss}.items():
        if t6a24_table is None:                                      # a test table outside T6A_TEST_PERIOD
            continue
        t6a24_table.to_csv(T6A_ROOT / "benchmarks" / f"{t6a24_name}.csv", index=False)
    selection_trace_frame({
        (t6a24_family, t6a24_h): t6a24_result
        for t6a24_family, t6a24_selections in (
            ("bridge", BRIDGE_SELECTIONS), ("sarima", SARIMA_SELECTIONS), ("xgboost", XGBOOST_SELECTIONS),
        )
        for t6a24_h, t6a24_result in t6a24_selections.items()
    }).to_csv(T6A_ROOT / "benchmarks" / "selection-trace.csv", index=False)
    sarima_fallback_frame(
        SARIMA_CANDIDATE_VALIDATION_FALLBACKS, SARIMA_TEST_FALLBACKS,
        {t511_h: SARIMA_SELECTIONS[t511_h].selected_candidate_id for t511_h in HORIZONS},
    ).to_csv(T6A_ROOT / "benchmarks" / "sarima-fallbacks.csv", index=False)
    print("6a.2.4: benchmark panels, A-14 tables, paired-loss panels and the selection trace written under", T6A_ROOT)


# In[ ]:


# 6a.EXE-freeze-inputs (G2-2 ref 43): write the three files `tuning freeze` already reads.
# Off by default. Set ABACUS_6A_WRITE_FREEZE_INPUTS=1 with ABACUS_6A_ROOT and ABACUS_6A_MASE_DIGEST.
# Manifests are omitted unless all five recorded digests are supplied as env vars; missing ones are
# not invented. A selected bridge row is written as not_evaluated. This cell does not freeze.
import os
from pathlib import Path

from abacus_core.model.artefacts import read_benchmark_freeze
from abacus_core.tuning.freeze_build import (
    approved_mase_reference,
    assemble_expect,
    benchmark_status_from_harness,
    write_freeze_input,
)

if os.environ.get("ABACUS_6A_WRITE_FREEZE_INPUTS") != "1":
    print("6a freeze-inputs: skipped; set ABACUS_6A_WRITE_FREEZE_INPUTS=1 to write the freeze CLI files")
else:
    t6a_root = Path(os.environ["ABACUS_6A_ROOT"])
    t6a_inputs = t6a_root / "freeze-inputs"
    t6a_inputs.mkdir(parents=True, exist_ok=True)
    write_freeze_input(
        t6a_inputs / "mase-reference.json",
        approved_mase_reference(digest=os.environ["ABACUS_6A_MASE_DIGEST"]).to_dict(),
    )
    t6a_manifest_env = {
        "code_digest": os.environ.get("ABACUS_6A_CODE_DIGEST"),
        "data_digest": os.environ.get("ABACUS_6A_DATA_DIGEST"),
        "backend_digest": os.environ.get("ABACUS_6A_BACKEND_DIGEST"),
        "stationarity_digest": os.environ.get("ABACUS_6A_STATIONARITY_DIGEST"),
        "overlap_pairs_digest": os.environ.get("ABACUS_6A_OVERLAP_PAIRS_DIGEST"),
    }
    t6a_manifests = {key: value for key, value in t6a_manifest_env.items() if value}
    if t6a_manifests:
        write_freeze_input(
            t6a_inputs / "expect.json",
            assemble_expect(manifests=t6a_manifests),
        )
    write_freeze_input(
        t6a_inputs / "benchmark-status.json",
        list(benchmark_status_from_harness(read_benchmark_freeze(t6a_root).configs)),
    )
    print("6a freeze-inputs: wrote", t6a_inputs)


# ## Phase 6b — Task 6b.2.1 — Forecast-comparison significance battery
# 
# This section runs the A-15 pairwise significance battery: Giacomini-White as the primary test against each mandatory benchmark, with Clark-West and Diebold-Mariano (HLN) only where the registered dispatch allows them. Only h=6 can gate; h=1 and h=3 are inferential and h=12 is descriptive, so its p-values are diagnostic only and never a significance claim.

# In[ ]:


# 6b.2.1-smoke: a deterministic synthetic battery over all four horizons. It builds its own inline
# frames on the notebook's month-end geometry, reads no file, fits nothing and draws no random number;
# only h=6 is gated, and every printed line says this is not an empirical result.
import numpy as np
import pandas as pd

from abacus_core import inference as t6b21_inference

t6b21_horizons = (1, 3, 6, 12)
assert t6b21_horizons == t6b21_inference.SUPPORTED_HORIZONS
t6b21_benchmarks = t6b21_inference.mandatory_benchmarks()
assert len(t6b21_benchmarks) == 6
t6b21_origins = pd.date_range("2000-01-31", periods=96, freq="ME")
assert bool(t6b21_origins.is_month_end.all())
t6b21_positions = np.arange(len(t6b21_origins), dtype=np.float64)
t6b21_target = 2.0 + np.sin(t6b21_positions / 3.0) + 0.05 * t6b21_positions
t6b21_base = pd.DataFrame({
    "fold_id": np.repeat(np.arange(4), 24),
    "origin": t6b21_origins,
    "target_value": t6b21_target,
})
t6b21_reports = {}
for t6b21_h in t6b21_horizons:
    t6b21_frame = t6b21_base.assign(h=t6b21_h)
    t6b21_frames = {
        "stgnn": t6b21_frame.assign(forecast=t6b21_target + 0.4 * np.sin(t6b21_positions / 8.0)),
    }
    for t6b21_offset, t6b21_benchmark in enumerate(t6b21_benchmarks):
        t6b21_frames[t6b21_benchmark] = t6b21_frame.assign(
            forecast=t6b21_target
            + (0.9 + 0.2 * t6b21_offset) * np.sin(t6b21_positions / 8.0 + 1.1 + 0.2 * t6b21_offset),
        )
    t6b21_denominators = {(t6b21_fold, t6b21_h): 1.0 + 0.5 * t6b21_fold for t6b21_fold in range(4)}
    assert all(np.isfinite(t6b21_scale) and t6b21_scale > 0 for t6b21_scale in t6b21_denominators.values())
    t6b21_required = t6b21_base.assign(h=t6b21_h).loc[:, ["fold_id", "h", "origin"]]
    t6b21_reports[t6b21_h] = t6b21_inference.compare(
        t6b21_frames,
        model_id="stgnn",
        benchmarks=t6b21_benchmarks,
        horizon=t6b21_h,
        mase_denominators=t6b21_denominators,
        required_origins=t6b21_required,
        period="synthetic",
        case="smoke",
        arm="arm1",
    )
t6b21_gate = t6b21_inference.gating_verdict(t6b21_reports[6])
assert tuple(sorted(t6b21_reports)) == t6b21_horizons
assert all(len(t6b21_reports[t6b21_h].pairs) == len(t6b21_benchmarks) for t6b21_h in t6b21_horizons)
assert all(t6b21_reports[t6b21_h].synthetic for t6b21_h in t6b21_horizons)
t6b21_h12 = [t6b21_record for t6b21_pair in t6b21_reports[12].pairs for t6b21_record in t6b21_pair.statistics]
assert any(t6b21_record.status == "estimable" for t6b21_record in t6b21_h12)
assert all(
    t6b21_record.status == "not_estimable"
    or (t6b21_record.verdict == "descriptive" and t6b21_record.significant is None)
    for t6b21_record in t6b21_h12
)
assert t6b21_gate.status in ("pass", "fail", "not_established")
assert t6b21_gate.synthetic
print("6b.2.1 smoke: synthetic battery over all four horizons; not an empirical result")
for t6b21_h in t6b21_horizons:
    print(f"  h={t6b21_h}: {len(t6b21_reports[t6b21_h].pairs)} pairs")
print(f"6b.2.1 smoke: h=6 gate = {t6b21_gate.status} (synthetic - not an empirical result)")


# In[ ]:


# 6b.2.1-run: the off-by-default real-data path. With ABACUS_6B_INFERENCE=1 it reads the two verified
# panels under ABACUS_6A_ROOT, requires ABACUS_6B_CASE and ABACUS_6B_ARM by name, and compares the
# selected model against the six mandatory benchmarks on the notebook's own timing geometry. It fits
# nothing, writes nothing, turns on no training flag and never falls back to synthetic or smoke.
import os
from pathlib import Path

import pandas as pd

from abacus_core import inference as t6b21_inference
from abacus_core.model.artefacts import read_benchmark_freeze, read_panel
from abacus_core.tuning.oos import load_authority

if os.environ.get("ABACUS_6B_INFERENCE") != "1":
    print("6b.2.1: skipped; set ABACUS_6B_INFERENCE=1 (with ABACUS_6A_ROOT, ABACUS_6B_CASE and ABACUS_6B_ARM) to read a verified panel pair")
else:
    t6b21_missing = [
        t6b21_name
        for t6b21_name in ("ABACUS_6A_ROOT", "ABACUS_6B_CASE", "ABACUS_6B_ARM")
        if not os.environ.get(t6b21_name)
    ]
    if t6b21_missing:
        raise RuntimeError(f"STOP-6B21-INPUT: set {t6b21_missing} to read a verified panel pair")
    t6b21_period = os.environ.get("ABACUS_6B_PERIOD", "test")
    if t6b21_period not in ("validation", "test"):
        raise RuntimeError(f"STOP-6B21-INPUT: ABACUS_6B_PERIOD must be 'validation' or 'test', not {t6b21_period!r}")
    t6b21_root = Path(os.environ["ABACUS_6A_ROOT"])
    t6b21_case = os.environ["ABACUS_6B_CASE"]
    t6b21_arm = os.environ["ABACUS_6B_ARM"]
    t6b21_model_dir = t6b21_root / "panels" / "stgnn"
    t6b21_benchmark_dir = t6b21_root / "panels" / f"benchmarks-{t6b21_period}"
    for t6b21_dir in (t6b21_model_dir, t6b21_benchmark_dir):
        if not t6b21_dir.is_dir():
            raise RuntimeError(f"STOP-6B21-INPUT: no verified panel at {t6b21_dir}")
    if t6b21_period == "test":
        if not (os.environ.get("ABACUS_6A_FREEZE") and os.environ.get("ABACUS_6A_EXPECT")):
            raise RuntimeError(
                "STOP-6B21-INPUT: a test-period panel needs the tuning freeze it ran under: "
                "set ABACUS_6A_FREEZE and ABACUS_6A_EXPECT"
            )
        t6b21_freeze, t6b21_freeze_expect = load_authority(os.environ["ABACUS_6A_FREEZE"], os.environ["ABACUS_6A_EXPECT"])
        t6b21_model_freeze = t6b21_freeze.freeze_digest
        t6b21_benchmark_freeze_path = t6b21_root / "benchmarks" / "freeze.json"
        if not t6b21_benchmark_freeze_path.is_file():
            raise RuntimeError(f"STOP-6B21-INPUT: no benchmark freeze at {t6b21_benchmark_freeze_path}")
        t6b21_benchmark_freeze = read_benchmark_freeze(t6b21_root).digest
    else:
        t6b21_model_freeze, t6b21_benchmark_freeze = None, None
    t6b21_model = read_panel(t6b21_model_dir, freeze_digest=t6b21_model_freeze)
    t6b21_benchmark = read_panel(t6b21_benchmark_dir, freeze_digest=t6b21_benchmark_freeze)
    t6b21_benchmarks = t6b21_inference.mandatory_benchmarks()
    t6b21_reports = {}
    for t6b21_h in HORIZONS:
        if t6b21_period == "test":
            t6b21_ids = set(t6a_test_ids[t6b21_h])
            t6b21_required = pd.DataFrame(
                [
                    (t6b21_fold.fold_id, t6b21_h, t6b21_origin)
                    for t6b21_fold in t312_folds[t6b21_h]
                    if t6b21_fold.fold_id in t6b21_ids
                    for t6b21_origin in t6b21_fold.test_origins
                ],
                columns=["fold_id", "h", "origin"],
            )
        else:
            t6b21_trim = t312_trim[t6b21_h]
            t6b21_position_fold = {
                t6b21_position: t6b21_fold.fold_id
                for t6b21_fold in t312_folds[t6b21_h]
                for t6b21_position in t6b21_fold.test_positions
            }
            t6b21_required = pd.DataFrame(
                [
                    (t6b21_position_fold[t6b21_position], t6b21_h, t6b21_origin)
                    for t6b21_position, t6b21_origin in zip(t6b21_trim.positions, t6b21_trim.origins)
                ],
                columns=["fold_id", "h", "origin"],
            )
        t6b21_model_rows = t6b21_model.panel.loc[
            (t6b21_model.panel["h"] == t6b21_h)
            & (t6b21_model.panel["case"] == t6b21_case)
            & (t6b21_model.panel["arm"] == t6b21_arm)
        ]
        t6b21_benchmark_rows = t6b21_benchmark.panel.loc[t6b21_benchmark.panel["h"] == t6b21_h]
        if t6b21_model_rows.empty or t6b21_benchmark_rows.empty:
            raise RuntimeError(
                f"STOP-6B21-INPUT: no h={t6b21_h} rows for case {t6b21_case!r} arm {t6b21_arm!r} under {t6b21_root}"
            )
        t6b21_reports[t6b21_h] = t6b21_inference.compare_panels(
            t6b21_model_rows,
            t6b21_benchmark_rows,
            model_mase_reference=t6b21_model.mase_reference,
            benchmark_mase_reference=t6b21_benchmark.mase_reference,
            model_manifest=t6b21_model.manifest,
            benchmark_manifest=t6b21_benchmark.manifest,
            model_id="stgnn",
            benchmarks=t6b21_benchmarks,
            horizon=t6b21_h,
            required_origins=t6b21_required,
            period=t6b21_period,
            case=t6b21_case,
            arm=t6b21_arm,
        )
    for t6b21_h in HORIZONS:
        t6b21_report = t6b21_reports[t6b21_h]
        print(
            f"6b.2.1 {t6b21_period}: h={t6b21_h} {len(t6b21_report.pairs)} pairs, "
            f"{sum(t6b21_pair.paired_observations for t6b21_pair in t6b21_report.pairs)} paired observations"
        )
    if t6b21_period == "test":
        t6b21_gate = t6b21_inference.gating_verdict(t6b21_reports[6])
        print(f"6b.2.1 test: h=6 gate = {t6b21_gate.status}")
    else:
        print("6b.2.1 validation: the h=6 gate is not evaluated on validation rows")


# ## Phase 6b - Task 6b.2.5 - Target-date stratified reporting and n_eff
# 
# The reporting layer over the 6b.2.1 battery and the 6b.1 metrics (PR-17.1, PR-15.5, PR-16.6). The cell below is off by default; with `ABACUS_6B_STRATIFIED=1` it runs a synthetic smoke call. A stratum report never reaches the h = 6 gate.

# In[ ]:


# 6b.2.5-smoke: off by default. With ABACUS_6B_STRATIFIED=1 it runs the stratified reporting layer on
# deterministic synthetic frames built inline. It reads no file and no forecast panel, fits nothing,
# writes nothing and draws no random number; every printed line says this is not an empirical result.
import os

import numpy as np
import pandas as pd

import abacus_core.reporting.stratified as t6b25_stratified
from abacus_core import inference as t6b25_inference

t6b25_status = "6b.2.5: skipped; set ABACUS_6B_STRATIFIED=1 to run the synthetic stratified-reporting smoke call"
if os.environ.get("ABACUS_6B_STRATIFIED") == "1":
    t6b25_horizons = t6b25_inference.SUPPORTED_HORIZONS
    t6b25_benchmarks = t6b25_inference.mandatory_benchmarks()
    t6b25_origins = pd.date_range("2005-01-31", periods=240, freq="ME")
    t6b25_positions = np.arange(len(t6b25_origins), dtype=np.float64)
    t6b25_target = 2.0 + np.sin(t6b25_positions / 3.0) + 0.01 * t6b25_positions
    t6b25_base = pd.DataFrame({
        "fold_id": np.repeat(np.arange(20), 12),
        "origin": t6b25_origins,
        "target_value": t6b25_target,
    })
    t6b25_frames, t6b25_required = {}, {}
    for t6b25_h in t6b25_horizons:
        t6b25_frame = t6b25_base.assign(h=t6b25_h)
        t6b25_members = {
            "stgnn": t6b25_frame.assign(forecast=t6b25_target + 0.4 * np.sin(t6b25_positions / 8.0)),
        }
        for t6b25_offset, t6b25_benchmark in enumerate(t6b25_benchmarks):
            t6b25_members[t6b25_benchmark] = t6b25_frame.assign(
                forecast=t6b25_target
                + (0.9 + 0.2 * t6b25_offset) * np.sin(t6b25_positions / 8.0 + 1.1 + 0.2 * t6b25_offset),
            )
        t6b25_frames[t6b25_h] = t6b25_members
        t6b25_required[t6b25_h] = t6b25_frame.loc[:, ["fold_id", "h", "origin"]]
    t6b25_scope = dict(
        required_origins_by_horizon=t6b25_required,
        model_id="stgnn",
        mase_denominators={
            (t6b25_fold, t6b25_h): 1.0 + 0.1 * t6b25_fold for t6b25_fold in range(20) for t6b25_h in t6b25_horizons
        },
        period="synthetic",
        case="smoke",
        arm="arm1",
    )
    # PR-17.1: target date first, origin date second, each on the full sample.
    t6b25_by_target = t6b25_stratified.compare_strata(t6b25_frames, benchmarks=t6b25_benchmarks, **t6b25_scope)
    t6b25_by_origin = t6b25_stratified.compare_strata(
        t6b25_frames, benchmarks=t6b25_benchmarks, basis=t6b25_stratified.SECONDARY_BASIS, **t6b25_scope,
    )
    # PR-17.1 trimmed arm (target months 2020M3 to 2020M8 removed). With no strata named it covers the whole
    # sample and the 2020-2025 window (D-102, ruling d). DM+HLN is reported not estimable on the hole in the
    # calendar, and GW and CW carry the arm (ruling a).
    t6b25_trimmed = t6b25_stratified.compare_strata(
        t6b25_frames, benchmarks=t6b25_benchmarks, trimmed=True, **t6b25_scope,
    )
    assert {t6b25_report.stratum for t6b25_report in t6b25_trimmed} == {"all", "2020-2025"}
    t6b25_trimmed_dm = [
        t6b25_record
        for t6b25_report in t6b25_trimmed if t6b25_report.stratum == "all"
        for t6b25_pair in t6b25_report.pairs
        for t6b25_record in t6b25_pair.statistics if t6b25_record.statistic == "diebold_mariano_hln"
    ]
    assert len(t6b25_trimmed_dm) > 0
    assert all(
        (t6b25_record.status, t6b25_record.reason) == ("not_estimable", "irregular_hln_sample")
        for t6b25_record in t6b25_trimmed_dm
    )
    print(
        f"6b.2.5 smoke: {len(t6b25_trimmed_dm)} DM+HLN statistics on the whole-sample trimmed arm, "
        "each not_estimable (irregular_hln_sample)"
    )
    # A stratum report is not a gate input.
    try:
        t6b25_inference.gating_verdict(t6b25_by_target[0])
    except ValueError as t6b25_refusal:
        print(f"6b.2.5 smoke: the h=6 gate refuses a stratum report ({t6b25_refusal})")
    else:
        raise AssertionError("6b.2.5 smoke: gating_verdict accepted a stratum report")
    t6b25_reports = t6b25_by_target + t6b25_by_origin + t6b25_trimmed
    assert all(t6b25_report.synthetic for t6b25_report in t6b25_reports)
    assert all(t6b25_report.scope.endswith(t6b25_report.label) for t6b25_report in t6b25_reports)
    t6b25_statistics = t6b25_stratified.statistics_table(t6b25_reports)
    t6b25_metrics = t6b25_stratified.metrics_table(t6b25_reports)
    t6b25_columns = list(t6b25_statistics.columns)
    assert t6b25_columns.index("n_eff") == t6b25_columns.index("p_value") + 1
    t6b25_estimable = t6b25_statistics.loc[t6b25_statistics["status"] == "estimable"]
    assert len(t6b25_estimable) > 0 and bool(t6b25_estimable["n_eff"].notna().all())
    for t6b25_table in (t6b25_statistics, t6b25_metrics):
        t6b25_text = t6b25_stratified.render_table(t6b25_table)
        assert not bool((t6b25_text == "").any().any()) and not bool(t6b25_text.isna().any().any())
    print(
        f"6b.2.5 smoke: {len(t6b25_by_target)} target-date reports, {len(t6b25_by_origin)} origin-date reports, "
        f"{len(t6b25_trimmed)} trimmed reports"
    )
    print(
        f"6b.2.5 smoke: {len(t6b25_statistics)} statistic rows, {len(t6b25_estimable)} estimable with n_eff, "
        f"{len(t6b25_statistics) - len(t6b25_estimable)} not estimable with a reason"
    )
    t6b25_status = "6b.2.5 smoke: synthetic stratified report; not an empirical result"
print(t6b25_status)


# In[ ]:


# 6b.ATTRIBUTION-run: the read-only PR-8.3 attribution of Arm 1 against the Arm 4 and Arm 5 graph controls
# (#87, plan 3); off unless ABACUS_6B_ATTRIBUTION=1. It reads the three saved test panels -- Arm 1's under
# ABACUS_6A_ARM1_ROOTS and the controls' under the ABACUS_6A_ROOT control root -- and the rewire report the
# control run wrote there. It fits nothing, needs no GPU, runs no Phase 3 Granger and writes one JSON artifact
# under the control root.
import dataclasses
import json
import os
from pathlib import Path

import pandas as pd

from abacus_core import attribution
from abacus_core.model.artefacts import read_panel
from abacus_core.tuning import controls
from abacus_core.tuning.handoff import resolve_arm1_handoff
from abacus_core.tuning.oos import load_authority

if os.environ.get("ABACUS_6B_ATTRIBUTION") != "1":
    print("6b.ATTRIBUTION: skipped; set ABACUS_6B_ATTRIBUTION=1 with ABACUS_6A_ARM1_ROOTS, ABACUS_6A_ROOT, "
          "ABACUS_6A_FREEZE and ABACUS_6A_EXPECT after the control run has written rewire_report.json")
else:
    t6b_attribution_missing = [name for name in ("ABACUS_6A_ROOT", "ABACUS_6A_FREEZE", "ABACUS_6A_EXPECT")
                               if not os.environ.get(name)]
    if t6b_attribution_missing:
        raise RuntimeError(f"STOP-6B-ATTRIBUTION: set {t6b_attribution_missing}")
    t6b_handoff = resolve_arm1_handoff(require_roots=True)             # ABACUS_6A_ARM1_ROOTS has no default
    t6b_control_root = Path(os.environ["ABACUS_6A_ROOT"])
    t6b_freeze, _ = load_authority(os.environ["ABACUS_6A_FREEZE"], os.environ["ABACUS_6A_EXPECT"])
    t6b_rewire_path = t6b_control_root / "rewire_report.json"
    if not t6b_rewire_path.is_file():
        raise RuntimeError(f"STOP-6B-ATTRIBUTION: no rewire report at {t6b_rewire_path}")
    t6b_rewire = json.loads(t6b_rewire_path.read_text(encoding="utf-8"))
    if not isinstance(t6b_rewire, dict) or t6b_rewire.get("schema") != controls.REWIRE_REPORT_SCHEMA:
        raise RuntimeError(f"STOP-6B-ATTRIBUTION: {t6b_rewire_path} is not a {controls.REWIRE_REPORT_SCHEMA} report")
    if t6b_rewire.get("freeze_digest") != t6b_freeze.freeze_digest:
        raise RuntimeError(f"STOP-6B-ATTRIBUTION: the rewire report records a different freeze")
    if t6b_rewire.get("period") != "test" or "arm4" not in t6b_rewire.get("arms", ()):
        raise RuntimeError(f"STOP-6B-ATTRIBUTION: the rewire report is not the test-period Arm 4 report")
    if list(t6b_rewire.get("node_ids", ())) != list(t312_nodes):
        raise RuntimeError(f"STOP-6B-ATTRIBUTION: the rewire report records a different node order")
    t6b_rewire_keys = [entry for entry in t6b_rewire.get("keys", ()) if entry.get("arm") == "arm4"]
    if not t6b_rewire_keys:
        raise RuntimeError(f"STOP-6B-ATTRIBUTION: the rewire report holds no Arm 4 keys")
    t6b_arm1_panels = [root / "panels" / attribution.ARM_MODEL_IDS["arm1"]
                       for root in t6b_handoff.roots if (root / "panels" / attribution.ARM_MODEL_IDS["arm1"]).is_dir()]
    if len(t6b_arm1_panels) != 1:
        raise RuntimeError(
            f"STOP-6B-ATTRIBUTION: expected exactly one Arm 1 panel at panels/{attribution.ARM_MODEL_IDS['arm1']} "
            f"under the Arm 1 root(s), found {len(t6b_arm1_panels)}")
    t6b_stored = {
        t6b_arm: read_panel(
            t6b_arm1_panels[0] if t6b_arm == "arm1" else t6b_control_root / "panels" / attribution.ARM_MODEL_IDS[t6b_arm],
            freeze_digest=t6b_freeze.freeze_digest)
        for t6b_arm in attribution.ARM_ORDER
    }
    t6b_panels = {
        t6b_arm: attribution.ArmPanel(arm=t6b_arm, panel=t6b_stored[t6b_arm].panel,
                                      manifest=t6b_stored[t6b_arm].manifest, node_ids=tuple(t312_nodes), seeds=SEEDS)
        for t6b_arm in attribution.ARM_ORDER
    }
    t6b_test_ids = {h: set(t6a_test_ids[h]) for h in HORIZONS}
    t6b_required_origins = pd.DataFrame(
        [(fold.fold_id, h, origin) for h in HORIZONS for fold in t312_folds[h] if fold.fold_id in t6b_test_ids[h]
         for origin in fold.test_origins],
        columns=["fold_id", "h", "origin"],
    )
    t6b_selected_floors = {(item.cell.horizon, item.cell.supervision): item.selected.df_floor for item in t6b_freeze.cells}
    t6b_degenerate_keys = tuple(
        (int(entry["horizon"]), int(entry["fold_id"]), int(entry["floor"]))
        for entry in t6b_rewire_keys if bool(entry["degenerate"])
    )
    t6b_changed_fractions = {
        (int(entry["horizon"]), int(entry["fold_id"]), int(entry["floor"])): float(entry["changed_fraction"])
        for entry in t6b_rewire_keys
    }
    t6b_report = attribution.evaluate_attribution(
        arm1=t6b_panels["arm1"], arm4=t6b_panels["arm4"], arm5=t6b_panels["arm5"],
        mase_reference=t6b_stored["arm1"].mase_reference, required_origins=t6b_required_origins,
        degenerate_keys=t6b_degenerate_keys, changed_fractions=t6b_changed_fractions,
        selected_floors=t6b_selected_floors,
    )
    for t6b_variant in (t6b_report.headline, t6b_report.excluding_degenerate, t6b_report.excluding_low_change):
        for t6b_case in t6b_variant.cases:
            t6b_pairs = ", ".join(
                f"{pair.control_arm}: mase_delta_median={pair.adjusted_mase_delta_median} gw={pair.gw.verdict}"
                for pair in t6b_case.pairs)
            t6b_gate = "" if t6b_case.gate is None else f" gate={t6b_case.gate}"
            print(f"6b.ATTRIBUTION {t6b_variant.label}: {t6b_case.case} h={t6b_case.horizon}{t6b_gate} [{t6b_pairs}]")
    t6b_attribution_path = t6b_control_root / "attribution.json"
    t6b_attribution_path.write_text(json.dumps(dataclasses.asdict(t6b_report), indent=2, sort_keys=True) + "\n")
    print("6b.ATTRIBUTION: wrote", t6b_attribution_path, "with", len(t6b_degenerate_keys), "degenerate and",
          len(t6b_report.low_change_keys), "low-change keys")


# In[ ]:


# 6b.ARM23-COMPARE-run: the read-only, DESCRIPTIVE comparison of Arm 1 against Arm 2 and Arm 3
# (plan section 3, the #87 analogue). PR-8.1 registers no gate for Arms 2 and 3, so this emits no
# verdict: each pair reports its adjusted MASE, the signed median-MASE difference (comparator minus
# Arm 1, so positive means Arm 1 is lower), the Giacomini-White direction and p-value, n_eff and
# coverage, each on its own intersection of required origins. Off unless ABACUS_6A_ARM23_COMPARE=1.
# It reads the saved test panels -- Arm 1's under ABACUS_6A_ARM1_ROOTS, the comparators' under
# ABACUS_6A_ROOT -- fits nothing, needs no GPU and runs no Granger work.
import json
import os
from pathlib import Path

import pandas as pd

from abacus_core import attribution
from abacus_core.model.artefacts import read_panel
from abacus_core.tuning.handoff import resolve_arm1_handoff
from abacus_core.tuning.oos import load_authority

if os.environ.get("ABACUS_6A_ARM23_COMPARE") != "1":
    print("6b.ARM23-COMPARE: skipped; set ABACUS_6A_ARM23_COMPARE=1 with ABACUS_6A_ARM1_ROOTS, "
          "ABACUS_6A_ROOT, ABACUS_6A_FREEZE and ABACUS_6A_EXPECT after the Arm 2 and Arm 3 run")
else:
    t6b23_missing = [name for name in ("ABACUS_6A_ROOT", "ABACUS_6A_FREEZE", "ABACUS_6A_EXPECT")
                     if not os.environ.get(name)]
    if t6b23_missing:
        raise RuntimeError(f"STOP-6B-ARM23: set {t6b23_missing}")
    t6b23_handoff = resolve_arm1_handoff(require_roots=True)
    t6b23_root = Path(os.environ["ABACUS_6A_ROOT"])
    t6b23_freeze, _ = load_authority(os.environ["ABACUS_6A_FREEZE"], os.environ["ABACUS_6A_EXPECT"])
    t6b23_arm1_panels = [root / "panels" / attribution.ARM_MODEL_IDS["arm1"]
                         for root in t6b23_handoff.roots
                         if (root / "panels" / attribution.ARM_MODEL_IDS["arm1"]).is_dir()]
    if len(t6b23_arm1_panels) != 1:
        raise RuntimeError(
            f"STOP-6B-ARM23: expected exactly one Arm 1 panel under the Arm 1 root(s), found {len(t6b23_arm1_panels)}")
    t6b23_stored = {"arm1": read_panel(t6b23_arm1_panels[0], freeze_digest=t6b23_freeze.freeze_digest)}
    t6b23_available = {}
    for t6b23_arm in attribution.COMPARATOR_ARMS:                      # a missing arm (owner no-go) is skipped, not a crash
        t6b23_panel_dir = t6b23_root / "panels" / attribution.ARM_MODEL_IDS[t6b23_arm]
        t6b23_available[t6b23_arm] = t6b23_panel_dir.is_dir()
        if not t6b23_available[t6b23_arm]:
            print(f"6b.ARM23-COMPARE: skipping {t6b23_arm}, no panel at {t6b23_panel_dir}")
    t6b23_comparators = attribution.select_comparator_arms(t6b23_available)
    for t6b23_arm in t6b23_comparators:
        t6b23_stored[t6b23_arm] = read_panel(
            t6b23_root / "panels" / attribution.ARM_MODEL_IDS[t6b23_arm], freeze_digest=t6b23_freeze.freeze_digest)
    t6b23_panels = {
        t6b23_arm: attribution.ArmPanel(
            arm=t6b23_arm, panel=t6b23_stored[t6b23_arm].panel, manifest=t6b23_stored[t6b23_arm].manifest,
            node_ids=tuple(t312_nodes), seeds=SEEDS)
        for t6b23_arm in ("arm1", *t6b23_comparators)
    }
    t6b23_test_ids = {h: set(t6a_test_ids[h]) for h in HORIZONS}
    t6b23_required_origins = pd.DataFrame(
        [(fold.fold_id, h, origin) for h in HORIZONS for fold in t312_folds[h] if fold.fold_id in t6b23_test_ids[h]
         for origin in fold.test_origins],
        columns=["fold_id", "h", "origin"],
    )
    t6b23_absent = []
    t6b23_arm2_report = t6b23_root / "arm2_report.json"
    if t6b23_arm2_report.is_file():
        t6b23_document = json.loads(t6b23_arm2_report.read_text(encoding="utf-8"))
        if t6b23_document.get("schema") != "abacus-arm2-report-v1":
            raise RuntimeError(f"STOP-6B-ARM23: {t6b23_arm2_report} is not an abacus-arm2-report-v1 report")
        if t6b23_document.get("freeze_digest") != t6b23_freeze.freeze_digest:
            raise RuntimeError("STOP-6B-ARM23: the Arm 2 report records a different freeze")
        t6b23_absent = [
            {"horizon": int(entry["horizon"]), "fold_id": int(entry["fold_id"]),
             "absent_series": list(entry["absent_series"])}
            for entry in t6b23_document["keys"]
        ]
    t6b23_records = []
    for t6b23_arm in t6b23_comparators:
        t6b23_rows = attribution.compare_arm_pair_panels(
            arm1=t6b23_panels["arm1"], comparator=t6b23_panels[t6b23_arm],
            mase_reference=t6b23_stored["arm1"].mase_reference,
            required_origins=t6b23_required_origins,
        )
        t6b23_records.extend(attribution.comparison_records(t6b23_rows))
    for t6b23_row in t6b23_records:
        print(f"6b.ARM23-COMPARE arm1 vs {t6b23_row['comparator_arm']} {t6b23_row['case']} "
              f"h={t6b23_row['horizon']} delta_median={t6b23_row['adjusted_mase_delta_median']} "
              f"gw={t6b23_row['gw_direction']}/{t6b23_row['gw_status']} n_eff={t6b23_row['n_eff']} "
              f"paired={t6b23_row['paired_origins']}")
    if any(record["absent_series"] for record in t6b23_absent):
        print("6b.ARM23-COMPARE arm2 keys with an absent series:",
              [(record["horizon"], record["fold_id"]) for record in t6b23_absent
               if record["absent_series"]])
    t6b23_document = {
        "schema": "abacus-arm23-comparison-v1",
        "gate": "none: PR-8.1 registers no gate for arm2 or arm3; this comparison is descriptive",
        "freeze_digest": t6b23_freeze.freeze_digest,
        "period": "test",
        "arm1_manifest": t6b23_panels["arm1"].manifest,
        "comparator_manifests": {arm: t6b23_panels[arm].manifest for arm in t6b23_comparators},
        "skipped_comparators": [arm for arm in attribution.COMPARATOR_ARMS if arm not in t6b23_comparators],
        "arm2_absent_series": t6b23_absent,
        "keys": t6b23_records,
    }
    t6b23_path = t6b23_root / "arm23_comparison.json"
    t6b23_path.write_text(json.dumps(t6b23_document, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print("6b.ARM23-COMPARE: wrote", t6b23_path, "with", len(t6b23_records), "descriptive rows and no verdict")

