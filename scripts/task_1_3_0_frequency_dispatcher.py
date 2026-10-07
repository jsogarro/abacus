# %% [markdown]
# ## Phase 1 · Step 1.3 · Task 1.3.0 — Frequency alignment, as-of history, DU-001
# Notebook cells reimplement aggregation. They do not import `abacus_core.alignment`.
# Parity against `align_monthly` is checked outside the notebook.

# %% [defs]
# 1.3.0-defs monthly aggregation
# 1.3.0-1 policy view is a plain dict:
# series, native_cadence, mode, period_policy, cross_month_week, L_s, arm1_class, log_or_arcsinh.
# Version ties follow the same order as events_asof: period_end, period_start, known_at, version.


def _as_timestamp(value):
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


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

# %%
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
events = pd.read_csv(
    t130_PROJECT_ROOT / "data/derived-v5/master_events.csv",
    usecols=["series", "period_start", "period_end", "known_at", "value", "version", "state"],
    dtype={"series": "string", "version": "string", "state": "string", "value": "float64"},
    parse_dates=["period_start", "period_end"],
)
events = events.loc[events["series"].isin(DEMO_SERIES) & (events["state"] == "finite") & events["value"].notna()]
events["known_at"] = pd.to_datetime(events["known_at"], utc=True).dt.tz_localize(None)
events["version"] = events["version"].astype(str)
events_by_series = {
    series: frame.drop(columns=["state"]).reset_index(drop=True)
    for series, frame in events.groupby("series", observed=True)
}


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
