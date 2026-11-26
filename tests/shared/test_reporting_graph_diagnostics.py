"""Descriptive out-of-sample graph diagnostics (D-109)."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import torch

from abacus_core.experiment_contracts import ExperimentRun, Forecast
from abacus_core.model.artefacts import PANEL_COLUMNS, write_fit, write_panel
from abacus_core.model.device import device_class
from abacus_core.model.walkforward import MODEL_ID, FitResult
from abacus_core.reporting import graph_diagnostics as gd
from abacus_core.seeding import SeedRecord
from abacus_core.tuning.graph import ExcludedPair, GraphRecord, extract_definition_source, load_graph_definitions
from test_model_walkforward import fold, spec
from test_model_walkforward import setUpModule as _wf_setUpModule, tearDownModule as _wf_tearDownModule
from unittest import mock

_FSYNC = mock.patch("abacus_core.model.artefacts._fsync_dir", lambda path: None)


def setUpModule() -> None:
    _wf_setUpModule()
    _FSYNC.start()


def tearDownModule() -> None:
    _FSYNC.stop()
    _wf_tearDownModule()

COMMIT = "a" * 40
PREREG = ExperimentRun.FROZEN_PREREG_HASH or "b" * 64
FREEZE = "c" * 64
NODES = ("CPIAUCNS",) + tuple(f"S{i:02d}" for i in range(1, 15))
SA = ("S01", "S02")
CONFIG = "e" * 64


def seed_record(seed: int) -> SeedRecord:
    return SeedRecord(seed=seed, python_hash_seed=None, python_version="3.12.0", numpy_version="2.0.0")


def plant_fit(
    root: Path, *, case: str = "cpi_only", arm: str = "arm1", horizon: int = 6, fold_id: int = 40,
    seed: int = 0, edges: Sequence[tuple[int, int]] = ((1, 2),), values: Sequence[float] | None = None,
    df_floor: int = 20, attention: bool = True,
) -> Path:
    window = fold(h=horizon, fold_id=fold_id, test=2)
    origins = [window.month_ends[position] for position in window.test_positions]
    numbers = list(values) if values is not None else [1.0 * (seed + 1), 2.0 * (seed + 1)]
    forecasts = tuple(
        Forecast(
            fold=window, origin=origin, horizon=horizon,
            target_date=origin + pd.offsets.MonthEnd(horizon),
            model_id=MODEL_ID, arm=arm, seed=seed, value=float(value),
            target_object=Forecast.FROZEN_TARGET_OBJECT,
        )
        for origin, value in zip(origins, numbers, strict=True)
    )
    n_nodes = len(NODES)
    n_test = len(origins)
    if edges:
        index = torch.tensor([[src for src, _dst in edges], [dst for _src, dst in edges]], dtype=torch.int64)
    else:
        index = torch.zeros((2, 0), dtype=torch.int64)
    types = torch.zeros(len(edges), dtype=torch.int64)
    h0 = torch.ones(n_test, n_nodes, 4)
    attn = (torch.ones(n_test, len(edges)), torch.ones(n_test, len(edges))) if attention and edges else ()
    embeddings = (torch.ones(n_test, n_nodes, 4), 2 * torch.ones(n_test, n_nodes, 4)) if attention else ()
    result = FitResult(
        spec=spec(case, seed=seed, h=horizon, fold_id=fold_id, arm=arm, df_floor=df_floor),
        forecasts=forecasts, losses=(0.1,),
        h0=h0, attention=attn, embeddings=embeddings,
        edge_index=index, edge_type=types, node_ids=NODES,
        inputs_digest="d" * 64, seed_record=seed_record(seed), wall_seconds=0.01,
        device="cpu", device_class=device_class("cpu"),
    )
    return write_fit(result, root, code_commit=COMMIT, prereg_hash=PREREG, freeze_digest=FREEZE)


def plant_panel(root: Path, name: str, arm: str, rows: list[dict[str, object]]) -> Path:
    frame = pd.DataFrame(rows, columns=list(PANEL_COLUMNS))
    frame["scored"] = frame["scored"].astype(bool)
    frame["fold_id"] = frame["fold_id"].astype("int64")
    frame["h"] = frame["h"].astype("int64")
    reference = pd.DataFrame(
        [{"fold_id": int(fold_id), "h": 6, "scale": 2.0}
         for fold_id in sorted({int(row["fold_id"]) for row in rows})],
        columns=["fold_id", "h", "scale"],
    )
    reference["fold_id"] = reference["fold_id"].astype("int64")
    reference["h"] = reference["h"].astype("int64")
    return write_panel(frame, reference, root, name=name, period="test", code_commit=COMMIT, freeze_digest=FREEZE)


def panel_row(*, case: str, arm: str, fold_id: int, origin: str, target: float, forecast: float) -> dict[str, object]:
    return {
        "model_id": MODEL_ID, "case": case, "arm": arm, "config_id": CONFIG,
        "fold_id": fold_id, "h": 6, "origin": pd.Timestamp(origin),
        "target_value": target, "forecast": forecast, "scored": True,
    }


def make_record(
    *,
    floor: int = 30,
    fold_id: int = 40,
    horizon: int = 6,
    tested: tuple[tuple[str, str], ...] = (("S01", "CPIAUCNS"),),
    excluded: tuple[ExcludedPair, ...] = (),
    p_raw: dict[tuple[str, str], float] | None = None,
    q_bh: dict[tuple[str, str], float] | None = None,
    survivors: tuple[tuple[str, str], ...] | None = None,
    fallback: bool = False,
    final_edges: tuple[tuple[str, str], ...] | None = None,
) -> GraphRecord:
    candidates = tested + tuple((item.cause, item.effect) for item in excluded)
    raw = p_raw or {pair: 0.01 * (i + 1) for i, pair in enumerate(tested)}
    adjusted = q_bh or {pair: 0.04 * (i + 1) for i, pair in enumerate(tested)}
    kept = survivors if survivors is not None else tested
    edges = final_edges if final_edges is not None else (tuple((NODES[i], node) for i, node in enumerate(NODES)) if fallback else kept)
    return GraphRecord(
        floor=floor, fold_id=fold_id, horizon=horizon, reference="fixedb", row_count=100,
        node_set=NODES, candidates=candidates, tested=tested, excluded=excluded,
        family_size=len(tested), p_raw=MappingProxyType(raw), q_bh=MappingProxyType(adjusted),
        raw_survivors=kept, n_by=0, n_bh_F=0, fallback=fallback,
        fallback_edges=edges if fallback else (), final_edges=edges,
        estimator="correlation" if fallback else "granger",
        lag_order=1 if fallback else 6,
        cpi_in_degree=sum(1 for _cause, effect in edges if effect == "CPIAUCNS"),
        isolated_nodes=(),
    )


class RankingTests(unittest.TestCase):
    def test_a_three_way_tie_at_the_top_10_boundary_yields_twelve(self) -> None:
        degrees = {NODES[0]: 0}
        for i, value in enumerate([20, 19, 18, 17, 16, 15, 14, 13, 12, 10, 10, 10, 5, 1], start=1):
            degrees[NODES[i]] = value
        rows = gd.rank_per_fold(degrees, cut=10)
        names = [row["series"] for row in rows if not row["cpi_added"]]
        self.assertEqual(len(names), 12)
        self.assertEqual({row["rank_in"] for row in rows if row["in_degree"] == 10}, {10})
        added = next(row for row in rows if row["cpi_added"])
        self.assertEqual(added["series"], "CPIAUCNS")
        self.assertEqual(added["in_degree"], 0)
        self.assertEqual(added["rank_in"], 15)

    def test_zero_in_degree_is_excluded_unless_cpi(self) -> None:
        degrees = {name: 0 for name in NODES}
        degrees["S01"] = 3
        rows = gd.rank_per_fold(degrees, cut=5)
        self.assertEqual([row["series"] for row in rows], ["S01", "CPIAUCNS"])
        self.assertTrue(next(row for row in rows if row["series"] == "CPIAUCNS")["cpi_added"])

    def test_across_fold_count_tie_breaks_on_mean_in_degree_then_expands(self) -> None:
        appearances = {"A": 3, "B": 3, "C": 1}
        tied = gd.rank_across_folds(appearances, {"A": 2.0, "B": 1.0, "C": 9.0}, cut=1, cpi="Z")
        self.assertEqual([row["series"] for row in tied if not row["cpi_added"]], ["A"])
        expanded = gd.rank_across_folds(appearances, {"A": 2.0, "B": 2.0, "C": 9.0}, cut=1, cpi="Z")
        self.assertEqual({row["series"] for row in expanded if not row["cpi_added"]}, {"A", "B"})
        self.assertTrue(any(row["series"] == "Z" and row["cpi_added"] for row in expanded))

    def test_two_hop_reach_stops_at_two(self) -> None:
        # 3 -> 2 -> 1 -> 0 (CPI). 2-hop from CPI is {1, 2}, not 3.
        edges = np.array([[3, 2, 1], [2, 1, 0]], dtype=np.int64)
        self.assertEqual(gd.two_hop_reach(edges, 0, 4), 2)
        self.assertEqual(gd.attention_entropy(np.array([1.0])), None)
        self.assertIsNone(gd.attention_entropy(np.array([0.0, 0.0])))
        self.assertAlmostEqual(gd.attention_entropy(np.array([0.5, 0.5])) or 0.0, 1.0)


class StructureAndModelUseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.root))
        self.arm1 = self.root / "arm1"
        self.ctrl = self.root / "ctrl"

    def _world(self, *, isolated: bool = True, arm4_equal: bool = True) -> None:
        edges = () if isolated else ((1, 0),)
        window = fold(h=6, fold_id=40, test=2)
        origins = [str(window.month_ends[position].date()) for position in window.test_positions]
        rows: dict[str, list[dict[str, object]]] = {"arm1": [], "arm4": [], "arm5": []}
        for case in ("cpi_only", "forecast_all"):
            for seed in range(5):
                plant_fit(self.arm1, case=case, arm="arm1", seed=seed, edges=edges, fold_id=40)
                arm4_values = [1.0 * (seed + 1), 2.0 * (seed + 1)] if arm4_equal else [9.0, 8.0]
                plant_fit(self.ctrl, case=case, arm="arm4", seed=seed, edges=edges, values=arm4_values, fold_id=40)
                plant_fit(self.ctrl, case=case, arm="arm5", seed=seed, edges=(), values=[3.0, 4.0],
                          fold_id=40, attention=False)
            forecasts = {"arm1": 1.0, "arm4": 1.0 if arm4_equal else 9.0, "arm5": 9.0}
            for arm in ("arm1", "arm4", "arm5"):
                rows[arm].extend([
                    panel_row(case=case, arm=arm, fold_id=40, origin=origins[0], target=2.0, forecast=forecasts[arm]),
                    panel_row(case=case, arm=arm, fold_id=40, origin=origins[1], target=2.0, forecast=forecasts[arm]),
                ])
        plant_panel(self.arm1, "stgnn", "arm1", rows["arm1"])
        plant_panel(self.ctrl, "stgnn-arm4", "arm4", rows["arm4"])
        plant_panel(self.ctrl, "stgnn-arm5", "arm5", rows["arm5"])

    def test_structure_round_trip_and_seed_mismatch_is_refused(self) -> None:
        plant_fit(self.arm1, edges=((1, 0), (2, 0)), fold_id=40)
        for seed in range(1, 5):
            plant_fit(self.arm1, seed=seed, edges=((1, 0), (2, 0)), fold_id=40)
        flags = {(6, 40, 20): {"fallback": False, "source_estimator": "granger"}}
        table = gd.structure_table(self.arm1, freeze_digest=FREEZE, rewire_flags=flags,
                                   sa_exception_series=SA, predictors=NODES[1:])
        row = table.iloc[0]
        self.assertEqual(row["cpi_in_degree"], 2)
        self.assertEqual(json.loads(row["cpi_sources"]), ["S01", "S02"])
        self.assertFalse(bool(row["graph_isolated_cpi"]))
        self.assertEqual(row["cpi_reach_2hop"], 2)
        plant_fit(self.arm1, case="forecast_all", seed=1, edges=((3, 0),), fold_id=40)
        plant_fit(self.arm1, case="forecast_all", seed=0, edges=((1, 0), (2, 0)), fold_id=40)
        with self.assertRaisesRegex(gd.GraphDiagnosticsError, "graph differs across seeds"):
            gd.structure_table(self.arm1, freeze_digest=FREEZE, rewire_flags=flags,
                               sa_exception_series=SA, predictors=NODES[1:])

    def test_bitwise_equality_and_both_inert_flags(self) -> None:
        self._world(isolated=True, arm4_equal=True)
        flags = {(6, 40, 20): {"fallback": False, "source_estimator": "granger"}}
        structure = gd.structure_table(self.arm1, freeze_digest=FREEZE, rewire_flags=flags,
                                       sa_exception_series=SA, predictors=NODES[1:])
        model_use = gd.model_use_table(
            self.arm1, self.ctrl, freeze_digest=FREEZE,
            arm1_panel=self.arm1 / "panels" / "stgnn",
            arm4_panel=self.ctrl / "panels" / "stgnn-arm4",
            arm5_panel=self.ctrl / "panels" / "stgnn-arm5",
        )
        row = model_use[(model_use["case"] == "cpi_only")].iloc[0]
        self.assertTrue(bool(row["arm1_eq_arm4_bitwise"]))
        self.assertFalse(bool(row["arm1_eq_arm5_bitwise"]))
        self.assertTrue(bool(row["inert_vs_noise_arm4"]))
        self.assertIn("inert_vs_noise", row.index)
        self.assertGreater(row["mase_delta_arm5"], 0)  # Arm 1 better than Arm 5 on this toy
        self.assertTrue(bool(structure.iloc[0]["graph_isolated_cpi"]))


class ScreenJoinTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.root))

    def test_bh_count_matches_extracted_notebook_select(self) -> None:
        definitions = load_graph_definitions()
        bh_select = definitions.binding(15)["bh_select"]
        tested = tuple((f"S{i:02d}", "CPIAUCNS") for i in range(1, 6))
        p_raw = {pair: p for pair, p in zip(tested, (0.001, 0.01, 0.04, 0.2, 0.8), strict=True)}
        p = np.array([p_raw[pair] for pair in tested], dtype=float)
        _reject05, adjusted = bh_select(p, 0.05)
        q_bh = {pair: float(value) for pair, value in zip(tested, adjusted, strict=True)}
        table = gd.screen_table(
            [make_record(tested=tested, p_raw=p_raw, q_bh=q_bh)],
            fitted_keys={(6, 40, 30)},
        )
        row = table.iloc[0]
        for q, column in ((0.05, "cpi_n_at_q005"), (0.10, "n_bh_at_q010"), (0.20, "n_bh_at_q020")):
            reject, _adjusted = bh_select(p, q)
            count = int(np.sum(np.asarray(adjusted) <= q))
            self.assertEqual(count, int(np.sum(reject)))
            self.assertEqual(int(row[column]), count)

    def test_join_copy_rule_and_split_counts(self) -> None:
        arm1 = self.root / "arm1"
        ctrl = self.root / "ctrl"
        window = fold(h=6, fold_id=40, test=2)
        origins = [str(window.month_ends[p].date()) for p in window.test_positions]
        for seed in range(5):
            plant_fit(arm1, seed=seed, edges=(), fold_id=40)
            plant_fit(ctrl, arm="arm4", seed=seed, edges=(), fold_id=40)
            plant_fit(ctrl, arm="arm5", seed=seed, edges=(), values=[3.0, 4.0], fold_id=40, attention=False)
        for arm, root, forecast, name in (
            ("arm1", arm1, 1.0, "stgnn"), ("arm4", ctrl, 1.0, "stgnn-arm4"), ("arm5", ctrl, 3.0, "stgnn-arm5"),
        ):
            plant_panel(root, name, arm, [
                panel_row(case="cpi_only", arm=arm, fold_id=40, origin=origins[0], target=2.0, forecast=forecast),
                panel_row(case="cpi_only", arm=arm, fold_id=40, origin=origins[1], target=2.0, forecast=forecast),
            ])
        flags = {(6, 40, 20): {"fallback": False, "source_estimator": "granger"}}
        structure = gd.structure_table(arm1, freeze_digest=FREEZE, rewire_flags=flags,
                                       sa_exception_series=SA, predictors=NODES[1:])
        model_use = gd.model_use_table(
            arm1, ctrl, freeze_digest=FREEZE,
            arm1_panel=arm1 / "panels" / "stgnn",
            arm4_panel=ctrl / "panels" / "stgnn-arm4",
            arm5_panel=ctrl / "panels" / "stgnn-arm5",
        )
        selection = {
            "selections": [{
                "cell_id": "h6-cpi_only", "candidate_id": "C-A1-N9-G20",
                "trace": [
                    {"candidate_id": "C-A1-N9-G15", "loss": 3.0, "stage": "cross_block"},
                    {"candidate_id": "C-A1-N9-G20", "loss": 2.0, "stage": "cross_block"},
                    {"candidate_id": "C-A1-N9-G30", "loss": 4.0, "stage": "cross_block"},
                ],
            }]
        }
        selection_path = self.root / "selection.json"
        selection_path.write_text(json.dumps(selection), encoding="utf-8")
        offline = self.root / "offline"
        gd.write_graph_diagnostics(
            offline, phase="offline", structure=structure, model_use=model_use,
            floor_choice=gd.floor_choice_table(selection_path),
            manifest={"freeze_digest": FREEZE},
        )
        explanation = pd.read_csv(offline / "explanation.csv")
        self.assertNotIn("family_size", explanation.columns)
        self.assertEqual(len(explanation), 1)
        splits = pd.read_csv(offline / "explanation_splits.csv")
        iso = splits[(splits["split"] == "isolation") & (splits["metric"] == "n_folds")]
        self.assertEqual(int(iso["value"].sum()), 1)
        self.assertTrue({"mase_delta_arm4", "mase_delta_arm5"} <= set(splits["split"]))
        entropy = splits[splits["split"] == "cpi_attention_entropy_l0"]
        self.assertEqual(int(entropy["n_folds"].iloc[0]), 0)

        excluded = (
            ExcludedPair("S02", "CPIAUCNS", "insufficient_df", 40.0, 10.0, 0),
            ExcludedPair("S03", "CPIAUCNS", "overlap", 80.0, 60.0, 0),
        )
        record = make_record(
            floor=20, tested=(("S01", "CPIAUCNS"),), excluded=excluded,
            p_raw={("S01", "CPIAUCNS"): 0.2}, q_bh={("S01", "CPIAUCNS"): 0.4},
            survivors=(),
        )
        screen = gd.screen_table([record], fitted_keys={(6, 40, 20)})
        pairs = gd.screen_cpi_pairs([record], fitted_keys={(6, 40, 20)})
        self.assertTrue(all(row["effect"] == "CPIAUCNS" for row in pairs))
        screen_dir = self.root / "screen"
        other_structure = structure.copy()
        other_structure["n_edges"] = 999
        gd.write_graph_diagnostics(
            screen_dir, phase="screen", structure=other_structure, model_use=model_use,
            floor_choice=gd.floor_choice_table(selection_path),
            screen=screen, cpi_pairs=pairs, offline_dir=offline,
            manifest={"freeze_digest": FREEZE},
        )
        copied = pd.read_csv(screen_dir / "explanation.csv")
        self.assertEqual(list(copied["n_edges"]), list(explanation["n_edges"]))
        self.assertIn("family_size", copied.columns)
        self.assertNotIn("screen_records.jsonl", {p.name for p in screen_dir.iterdir()})
        manifest = json.loads((screen_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["phases"], ["screen"])
        self.assertEqual(manifest["offline_explanation_sha256"], gd.file_sha256(offline / "explanation.csv"))
        screen_splits = pd.read_csv(screen_dir / "explanation_splits.csv")
        reasons = screen_splits[screen_splits["split"].str.startswith("cpi_excluded_")]
        tested = int(screen_splits[(screen_splits["split"] == "cpi_tested") & (screen_splits["isolated"])]["value"].iloc[0])
        excluded_sum = int(reasons[reasons["isolated"]]["value"].sum())
        self.assertEqual(tested + excluded_sum, 3)

    def test_hash_mismatch_stops_before_writing(self) -> None:
        offline = self.root / "offline"
        offline.mkdir()
        (offline / "explanation.csv").write_text("case,horizon\n", encoding="utf-8")
        (offline / "manifest.json").write_text(json.dumps({"explanation_sha256": "0" * 64}), encoding="utf-8")
        with self.assertRaisesRegex(gd.GraphDiagnosticsError, "does not match"):
            gd.verify_offline_explanation_hash(offline)

    def test_non_empty_out_dir_is_refused(self) -> None:
        out = self.root / "out"
        out.mkdir()
        (out / "x").write_text("no", encoding="utf-8")
        with self.assertRaisesRegex(gd.GraphDiagnosticsError, "not empty"):
            gd.write_graph_diagnostics(
                out, phase="offline", structure=pd.DataFrame(), model_use=pd.DataFrame(),
                floor_choice=pd.DataFrame(), manifest={},
            )

    def test_no_default_paths_in_the_module(self) -> None:
        source = Path(gd.__file__).read_text(encoding="utf-8")
        self.assertNotIn("verification/graph-diagnostics", source)
        self.assertNotIn("verification\\\\graph-diagnostics", source)
        self.assertNotIn("6a-arm1-oos", source)


class ExportExtractTests(unittest.TestCase):
    def test_sa_exception_series_comes_from_the_export(self) -> None:
        export = Path(__file__).resolve().parents[2] / "notebook" / "Abacus_Unified_STGNN_FINAL.py"
        series = gd.load_sa_exception_series(export)
        self.assertGreater(len(series), 0)
        self.assertTrue(all(isinstance(name, str) for name in series))
        sources = extract_definition_source(export.read_text(encoding="utf-8"), filename=str(export))
        self.assertTrue(sources)

    def test_digest_gate_refuses_a_changed_missing_or_extra_key(self) -> None:
        from abacus_core.tuning.controls import Arm1Digest, check_arm1_source_graphs, digest_of_graph

        index = torch.tensor([[1], [0]], dtype=torch.int64)
        types = torch.zeros(1, dtype=torch.int64)
        nodes = NODES
        digest = Arm1Digest(
            freeze_digest=FREEZE,
            device_class={"device": "cpu", "torch": "2.0"},
            graphs={(6, 40, 20): digest_of_graph(index, types, nodes)},
        )
        tensors = {(6, 40, 20): (index, types, nodes)}
        check_arm1_source_graphs(tensors, digest, freeze_digest=FREEZE, control_device_class=None)
        with self.assertRaisesRegex(ValueError, "mismatched"):
            other = torch.tensor([[2], [0]], dtype=torch.int64)
            check_arm1_source_graphs({(6, 40, 20): (other, types, nodes)}, digest, freeze_digest=FREEZE)
        with self.assertRaisesRegex(ValueError, "missing"):
            check_arm1_source_graphs({}, digest, freeze_digest=FREEZE)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            extra = dict(tensors)
            extra[(6, 41, 20)] = (index, types, nodes)
            check_arm1_source_graphs(extra, digest, freeze_digest=FREEZE)
        with self.assertRaisesRegex(ValueError, "freeze"):
            check_arm1_source_graphs(tensors, digest, freeze_digest="d" * 64)
