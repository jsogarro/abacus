"""As-of monthly histories and the frozen Arm 1 transformation (Tasks 1.3.0 and 3.1.1).

The definitions are the ones the notebook used to define inline, moved here without
change so the notebook, the graph adapter and the build step read one source.
A history is policy-driven: ``monthly_history_asof`` takes a plain dict per series
(series, native_cadence, mode, period_policy, cross_month_week, L_s, arm1_class,
log_or_arcsinh). Version ties follow the order of events_asof: period_end,
period_start, known_at, version.

The bodies are intentionally unannotated: ``tests/shared/test_phase3_modules.py`` pins them
byte for byte to the notebook export while the notebook still defines its own copies.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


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


def one_month_change(rep):
    return rep.diff(1)
