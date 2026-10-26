"""AR notebook history uses registered policy and actual publication evidence."""
import ast
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from abacus_core.model.ar_skip import build_ar_design
from abacus_core.model.cpi_history import load_cpi_lookback
from abacus_core.timing import TimingPolicy, build_monthly_folds

ROOT = Path(__file__).resolve().parents[2]
CPI = "CPIAUCNS"


class NotebookHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        document = json.loads((ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb").read_text())
        namespace = {"pd": pd, "np": np}
        for cell in document["cells"]:
            source = "".join(cell["source"])
            if cell["cell_type"] == "code" and source.startswith("# 1.3.0-defs"):
                exec(source, namespace)
            if cell.get("id") == "t424a-defs":
                selected = [node for node in ast.parse(source).body
                            if isinstance(node, ast.FunctionDef) and node.name == "t424a_cpi_history"]
                exec(compile(ast.Module(body=selected, type_ignores=[]), "notebook-history", "exec"), namespace)
        metadata = json.loads((ROOT / "config/series_config_metadata_v1.json").read_text())
        registry = json.loads((ROOT / "config/alfred_series.json").read_text())
        frozen = json.loads((ROOT / "config/frozen_series_config_v1.json").read_text())
        row = next(row for row in registry["series"] if row["id"] == CPI)
        cls.lag = frozen["series"][CPI]["publication_lag_months"]
        policy = {"native_cadence": row["native_cadence"], "mode": row["aggregation"]["mode"],
                  "cross_month_week": row["aggregation"]["cross_month_week"],
                  "period_policy": row["period_policy"], "L_s": cls.lag}
        events = pd.read_csv(ROOT / "data/derived-v5/master_events.csv")
        events = events.loc[events.series.eq(CPI) & events.state.eq("finite") & events.value.notna()].copy()
        for column in ("period_start", "period_end", "known_at"):
            events[column] = pd.to_datetime(events[column], utc=True).dt.tz_localize(None)
        events["version"] = events["version"].astype(str)
        cls.events = pd.concat([load_cpi_lookback(ROOT / "data/cpi-lookback.json"), events], ignore_index=True)
        namespace.update(CPI_NODE=CPI, T424A_CPI_ONLY={CPI: cls.events},
                         t311_first_vintages={CPI: metadata["series"][CPI]["first_vintage"]},
                         t311_policies={CPI: policy})
        cls.namespace = namespace

    def test_first_origin_keeps_all_thirteen_genuinely_published_levels(self):
        origin = pd.Timestamp("1990-01-31")
        self.assertLess(origin, pd.Timestamp(self.namespace["t311_first_vintages"][CPI]))
        history, published = self.namespace["t424a_cpi_history"](origin)
        self.assertEqual(list(history.dropna().index), list(pd.period_range("1988-12", "1989-12", freq="M")))
        self.assertTrue((published <= origin).all())

    def test_future_release_is_not_admitted_by_the_lookback(self):
        origin = pd.Timestamp("1990-01-31")
        changed = self.events.copy()
        changed.loc[changed.period_end.eq(pd.Timestamp("1989-12-31")), "known_at"] = pd.Timestamp("1990-02-01")
        history, published = self.namespace["t424a_cpi_history"](origin, {CPI: changed})
        self.assertNotIn(pd.Period("1989-12", freq="M"), history.dropna().index)
        self.assertTrue((published <= origin).all())

    def test_real_fold_counts_use_the_notebooks_registered_history_selector(self):
        month_ends = pd.date_range("1990-01-31", periods=432, freq="ME")
        truth = self.events.sort_values("known_at").drop_duplicates("period_end").set_index("period_end")
        for horizon, expected in {1: 116, 3: 114, 6: 109, 12: 97}.items():
            policy = TimingPolicy(mode="rolling", rolling_window_years=10, validation_months=0,
                                  test_months=12, embargo_months=max(3, horizon - 1), purge_months=horizon,
                                  stage_id="3.1.2", rolling_status="verified")
            for fold in build_monthly_folds(month_ends, policy, n_folds=None)[:2]:
                with self.subTest(horizon=horizon, fold=fold.fold_id):
                    labels = np.full(len(month_ends), np.nan)
                    known = [pd.NaT] * len(month_ends)
                    histories = {}
                    for position in fold.train_positions:
                        origin = fold.month_ends[position]
                        base = truth.loc[origin]
                        future = truth.loc[origin + pd.offsets.MonthEnd(horizon)]
                        labels[position] = 1200 / horizon * np.log(future.value / base.value)
                        known[position] = max(base.known_at, future.known_at)
                        histories[position] = self.namespace["t424a_cpi_history"](origin)[0]
                    design = build_ar_design(histories, fold=fold, horizon=horizon, labels=labels,
                                             label_known_at=known, lag_months=self.lag)
                    self.assertEqual(design.exclusions, ())
                    self.assertEqual(len(design.rows), expected)
                    self.assertEqual(design.positions, fold.train_positions)


if __name__ == "__main__":
    unittest.main()
