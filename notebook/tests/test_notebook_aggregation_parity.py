# Draft CI parity test for Task 1.3.0.
# SOURCE_OVERRIDE stays None in CI. Locally it points at the task .py file
# until the owner pastes the defs cell into the notebook.
# At PR time, copy this file to notebook/tests/test_notebook_aggregation_parity.py
# and add !/notebook/tests/test_notebook_aggregation_parity.py after line 98 of .gitignore.
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from abacus_core.alignment import AlignmentPolicy, align_monthly

SOURCE_OVERRIDE = None
MARKER = "# 1.3.0-defs monthly aggregation"
REAL_SERIES = ["CPIAUCNS", "DCOILWTICO", "GASREGW", "DHHNGSP", "ICNSA", "NFCI"]


def project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "notebook" / "Abacus_Unified_STGNN_FINAL.ipynb").is_file():
            return candidate
    raise FileNotFoundError("project root was not found")


def defs_sources() -> list[str]:
    if SOURCE_OVERRIDE is not None:
        text = Path(SOURCE_OVERRIDE).read_text(encoding="utf-8")
        parts = re.split(r"(?m)^# %%.*\n", text)
        return [part.lstrip("\n") for part in parts if part.lstrip("\n").startswith(MARKER)]
    notebook = json.loads((project_root() / "notebook" / "Abacus_Unified_STGNN_FINAL.ipynb").read_text(encoding="utf-8"))
    found = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = cell["source"]
        text = "".join(source) if isinstance(source, list) else str(source)
        if text.startswith(MARKER):
            found.append(text)
    return found


def load_defs() -> dict:
    found = defs_sources()
    if len(found) != 1:
        raise AssertionError(f"expected one defs cell starting with the marker, found {len(found)}")
    namespace = {"pd": pd, "np": np}
    exec(compile(found[0], "1.3.0-defs", "exec"), namespace)
    return namespace


def values_match(left, right) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    if pd.isna(left) or pd.isna(right):
        return False
    return bool(np.isclose(float(left), float(right), rtol=0, atol=1e-12))


def synthetic_events() -> pd.DataFrame:
    rows = [
        ["M_SERIES", "2020-01-01", "2020-01-31", "2020-01-20", 10.0, "v1"],
        ["M_SERIES", "2020-01-01", "2020-01-31", "2020-02-15", 12.0, "v2"],
        ["M_SERIES", "2020-02-01", "2020-02-29", "2020-02-20", 20.0, "v1"],
        ["M_SERIES", "2020-03-01", "2020-03-31", "2020-03-10", 30.0, "v1"],
        ["D_MEAN", "2020-01-02", "2020-01-02", "2020-01-03", 1.0, "v1"],
        ["D_MEAN", "2020-01-02", "2020-01-02", "2020-02-01", 100.0, "v2"],
        ["D_MEAN", "2020-01-03", "2020-01-03", "2020-01-04", -37.63, "v1"],
        ["D_MEAN", "2020-01-06", "2020-01-06", "2020-01-07", 20.0, "v1"],
        ["D_MEAN", "2020-01-07", "2020-01-07", "2020-01-08", 30.0, "v1"],
        ["D_MEAN", "2020-01-08", "2020-01-08", "2020-01-09", 40.0, "v1"],
        ["D_MEAN", "2020-02-03", "2020-02-03", "2020-01-15", 99.0, "late"],
        ["D_LAST", "2020-01-10", "2020-01-10", "2020-01-11", 1.0, "v1"],
        ["D_LAST", "2020-01-20", "2020-01-20", "2020-01-21", 2.0, "v1"],
        ["D_LAST", "2020-01-31", "2020-01-31", "2020-02-01", 3.0, "v1"],
        ["D_SUM", "2020-01-01", "2020-01-01", "2020-01-02", 4.0, "v1"],
        ["D_SUM", "2020-01-02", "2020-01-02", "2020-01-03", 5.0, "v1"],
        ["D_SUM", "2020-01-03", "2020-01-03", "2020-01-04", 6.0, "v1"],
        ["W_POINT", "2020-01-06", "2020-01-06", "2020-01-07", 3.0, "v1"],
        ["W_POINT", "2020-01-13", "2020-01-13", "2020-01-14", 5.0, "v1"],
        ["W_POINT", "2019-12-30", "2020-01-05", "2020-01-06", 100.0, "straddle"],
        ["W_END", "2019-12-30", "2020-01-05", "2020-01-06", 8.0, "straddle"],
        ["W_END", "2020-01-06", "2020-01-12", "2020-01-13", 9.0, "inside"],
        ["W_END", "2020-01-27", "2020-02-02", "2020-02-03", 50.0, "next"],
        ["W_EXCLUDE", "2019-12-30", "2020-01-05", "2020-01-06", 8.0, "straddle"],
        ["W_EXCLUDE", "2020-01-06", "2020-01-12", "2020-01-13", 9.0, "inside"],
        ["W_EXCLUDE", "2020-01-27", "2020-02-02", "2020-02-03", 50.0, "next"],
    ]
    frame = pd.DataFrame(rows, columns=["series", "period_start", "period_end", "known_at", "value", "version"])
    for column in ("period_start", "period_end", "known_at"):
        frame[column] = pd.to_datetime(frame[column])
    return frame


def synthetic_policies():
    specs = {
        "M_SERIES": ("M", "passthrough", "calendar_month", "not_applicable"),
        "D_MEAN": ("D", "mean", "observation_day", "not_applicable"),
        "D_LAST": ("D", "last", "observation_day", "not_applicable"),
        "D_SUM": ("D", "sum", "observation_day", "not_applicable"),
        "W_POINT": ("W", "mean", "monday_point", "point_date"),
        "W_END": ("W", "mean", "week_ending_saturday", "end_date"),
        "W_EXCLUDE": ("W", "sum", "week_ending_saturday", "exclude"),
    }
    plain = {}
    typed = {}
    for series, (cadence, mode, period, cross) in specs.items():
        plain[series] = {
            "series": series, "native_cadence": cadence, "mode": mode, "period_policy": period,
            "cross_month_week": cross, "L_s": 0, "arm1_class": "diff", "log_or_arcsinh": None,
        }
        typed[series] = AlignmentPolicy(
            series=series, native_cadence=cadence, mode=mode, period_policy=period, cross_month_week=cross,
        )
    return plain, typed


def rows_used_at_origins(events: pd.DataFrame, origins) -> pd.DataFrame:
    """Keep the version align_monthly would select at each origin.

    Later revisions that no listed origin can see are omitted. The kept rows
    reproduce align_monthly for those origins.
    """
    ordered = events.sort_values(["series", "period_end", "period_start", "known_at", "version"])
    parts = []
    for origin in origins:
        available = ordered.loc[ordered["known_at"] <= origin]
        parts.append(available.drop_duplicates(["series", "period_start", "period_end"], keep="last"))
    return pd.concat(parts, ignore_index=True).drop_duplicates(
        ["series", "period_start", "period_end", "known_at", "version"]
    )


def assert_history_matches(namespace, events, plain, typed, origins, first_vintages) -> None:
    by_series = {
        series: events.loc[events["series"] == series].reset_index(drop=True)
        for series in plain
    }
    aligned_all = align_monthly(events, origins, typed)
    for origin in origins:
        history, flags = namespace["monthly_history_asof"](
            by_series, origin, plain, first_vintages, fallback=False,
        )
        aligned = aligned_all.loc[aligned_all["origin"] == pd.Timestamp(origin)].set_index("series")
        ref = pd.Timestamp(origin).to_period("M")
        for series in plain:
            left = history.loc[ref, series] if ref in history.index else np.nan
            right = aligned.loc[series, "value"]
            if not values_match(left, right):
                raise AssertionError(f"STOP-B1 value mismatch {series} {origin}: {left} != {right}")
            count_rows = flags.loc[(flags["series"] == series) & (flags["ref_month"] == ref), "observed_count"]
            left_count = int(count_rows.iloc[0]) if len(count_rows) else 0
            right_count = int(aligned.loc[series, "observed_count"])
            if left_count != right_count:
                raise AssertionError(
                    f"STOP-B1 count mismatch {series} {origin}: {left_count} != {right_count}"
                )


def registry_policies(series_ids, lag=0):
    root = project_root()
    registry = json.loads((root / "config" / "alfred_series.json").read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in registry["series"]}
    plain = {}
    typed = {}
    for series in series_ids:
        row = by_id[series]
        mode = row["aggregation"]["mode"]
        cross = row["aggregation"]["cross_month_week"]
        plain[series] = {
            "series": series,
            "native_cadence": row["native_cadence"],
            "mode": mode,
            "period_policy": row["period_policy"],
            "cross_month_week": cross,
            "L_s": lag,
            "arm1_class": "diff",
            "log_or_arcsinh": None,
        }
        typed[series] = AlignmentPolicy(
            series=series,
            native_cadence=row["native_cadence"],
            mode=mode,
            period_policy=row["period_policy"],
            cross_month_week=cross,
        )
    return plain, typed


def month_end_origins(first_dates, count=24) -> list[pd.Timestamp]:
    latest = max(pd.Timestamp(value) for value in first_dates)
    start = latest + pd.offsets.MonthEnd(0)
    if start <= latest:
        start = start + pd.offsets.MonthEnd(1)
    grid = pd.date_range(start, "2025-12-31", freq="ME")
    if len(grid) < count:
        raise AssertionError(f"only {len(grid)} month-ends after {latest.date()}")
    step = max(1, len(grid) // count)
    origins = list(grid[::step][:count])
    if len(origins) != count:
        origins = list(grid[:count])
    return origins


class NotebookAggregationParityTests(unittest.TestCase):
    def test_marker_matches_one_cell(self) -> None:
        self.assertEqual(len(defs_sources()), 1)

    def test_synthetic_layer_matches_align_monthly(self) -> None:
        namespace = load_defs()
        events = synthetic_events()
        plain, typed = synthetic_policies()
        origins = [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-29")]
        first = {series: "1990-01-01" for series in plain}
        assert_history_matches(namespace, events, plain, typed, origins, first)
        by_series = {series: events.loc[events["series"] == series] for series in plain}
        january, _flags = namespace["monthly_history_asof"](
            by_series, origins[0], plain, first, fallback=False,
        )
        february, _flags = namespace["monthly_history_asof"](
            by_series, origins[1], plain, first, fallback=False,
        )
        self.assertTrue(values_match(january.loc[pd.Period("2020-01", freq="M"), "M_SERIES"], 10.0))
        self.assertTrue(values_match(february.loc[pd.Period("2020-01", freq="M"), "M_SERIES"], 12.0))
        self.assertGreater(float(january.loc[pd.Period("2020-01", freq="M"), "D_MEAN"]), 0)
        self.assertNotEqual(
            float(january.loc[pd.Period("2020-01", freq="M"), "W_END"]),
            float(january.loc[pd.Period("2020-01", freq="M"), "W_EXCLUDE"]),
        )

    def test_real_layer_five_nonmonthly_plus_cpi(self) -> None:
        root = project_root()
        meta = json.loads((root / "config" / "series_config_metadata_v1.json").read_text(encoding="utf-8"))
        first = {series: meta["series"][series]["first_vintage"] for series in REAL_SERIES}
        origins = month_end_origins(first.values(), 24)
        self.assertTrue(all(origin > pd.Timestamp(date) for origin in origins for date in first.values()))
        events = pd.read_csv(
            root / "data" / "derived-v5" / "master_events.csv",
            usecols=["series", "period_start", "period_end", "known_at", "value", "version", "state"],
            dtype={"series": "string", "version": "string", "state": "string", "value": "float64"},
            parse_dates=["period_start", "period_end"],
        )
        events = events.loc[events["series"].isin(REAL_SERIES) & (events["state"] == "finite") & events["value"].notna()].copy()
        events["known_at"] = pd.to_datetime(events["known_at"], utc=True).dt.tz_localize(None)
        events["version"] = events["version"].astype(str)
        events = events.drop(columns=["state"])
        plain, typed = registry_policies(REAL_SERIES, lag=0)
        visible = rows_used_at_origins(events, origins)
        assert_history_matches(load_defs(), visible, plain, typed, origins, first)

    def test_withdrawn_observation_is_not_resurrected(self) -> None:
        # DCOILWTICO 2013-12-25: 98.85 known 2013-12-28, withdrawn by the 2014-01-09 vintage.
        root = project_root()
        namespace = load_defs()
        series = "DCOILWTICO"
        frozen = json.loads((root / "config" / "frozen_series_config_v1.json").read_text(encoding="utf-8"))
        meta = json.loads((root / "config" / "series_config_metadata_v1.json").read_text(encoding="utf-8"))
        first = {series: meta["series"][series]["first_vintage"]}
        plain, _typed = registry_policies([series], lag=frozen["series"][series]["publication_lag_months"])
        by_series = namespace["load_events_by_series"](root / "data" / "derived-v5" / "master_events.csv", [series])
        day = pd.Timestamp("2013-12-25")

        before = namespace["select_versions_asof"](by_series[series], pd.Timestamp("2014-01-08"), first[series])
        self.assertEqual(before.loc[before["period_start"] == day, "value"].tolist(), [98.85])

        history, flags = namespace["monthly_history_asof"](
            by_series, pd.Timestamp("2014-01-31"), plain, first, fallback=True,
        )
        december = pd.Period("2013-12", freq="M")
        count = flags.loc[(flags["series"] == series) & (flags["ref_month"] == december), "observed_count"]
        self.assertEqual(count.tolist(), [21])
        self.assertTrue(values_match(history.loc[december, series], 97.6252380952381))
        after = namespace["select_versions_asof"](by_series[series], pd.Timestamp("2014-01-31"), first[series])
        self.assertFalse(bool((after["period_start"] == day).any()))


if __name__ == "__main__":
    unittest.main()
