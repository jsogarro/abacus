"""Self-contained goldens for the existing panel/graph provenance contract."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import inspect
import json
import subprocess
import sys
import tempfile
import unittest
from collections import UserDict
from contextlib import ExitStack
from datetime import date, datetime, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from abacus_core.provenance import PanelData, canonical_hash, capture_edges, capture_panel


class ToList[T]:
    def __init__(self, value: T) -> None:
        self.value = value

    def tolist(self) -> T:
        return self.value


class Transposed[T]:
    def __init__(self, rows: T) -> None:
        self.T = ToList(rows)


class Label:
    def __str__(self) -> str:
        return "fixture label"


def world_fixture() -> pd.DataFrame:
    world = pd.DataFrame({
        "series": ["b", "a", "a"],
        "value": [float("nan"), 1.25, float("inf")],
        "available_at": [pd.Timestamp("2020-03-01", tz="UTC"),
                         pd.Timestamp("2020-02-01", tz="UTC"), pd.NaT],
        "raw": [".", "1.25", "Infinity"],
    })
    world.attrs = {"provider": {"source": "fixture"}, "retained_missing": True}
    return world


def panel_fixture(world: pd.DataFrame | None = None) -> PanelData:
    return {
        "node_names": ["a", "b"], "node_class": ["macro", "corp"],
        "feature_policy": "per_origin_asof",
        "time_index": pd.date_range("2020-01-31", periods=2, freq="ME", tz="UTC"),
        "X": np.array([[[1.25], [float("nan")]], [[2.5], [3.0]]], dtype=np.float64),
        "source_events": world_fixture() if world is None else world,
    }


def edge_fixture() -> tuple[NDArray[np.int64], NDArray[np.int16]]:
    return (np.array([[1, 0, 1, 0], [0, 1, 0, 0]], dtype=np.int64),
            np.array([2, 0, 2, -1], dtype=np.int16))


class OfflineTests(unittest.TestCase):
    def setUp(self) -> None:
        stack = ExitStack()
        self.addCleanup(stack.close)
        for name in ("socket.socket.connect", "socket.socket.connect_ex",
                     "socket.create_connection", "socket.getaddrinfo"):
            stack.enter_context(patch(name, side_effect=AssertionError("Offline provenance test")))


class CanonicalHashTests(OfflineTests):
    def test_exact_json_scalar_bytes(self) -> None:
        fixtures = [(None, b"null"), (True, b"true"), (False, b"false"),
                    (1, b"1"), (1.0, b"1.0"), (-0.0, b"-0.0"),
                    (2**80, b"1208925819614629174706176"),
                    ("π", b'"\\u03c0"'), ([], b"[]"), ({}, b"{}")]
        for value, payload in fixtures:
            with self.subTest(value=repr(value)):
                self.assertEqual(canonical_hash(value), hashlib.sha256(payload).hexdigest())
        self.assertNotEqual(canonical_hash(1), canonical_hash(1.0))
        self.assertNotEqual(canonical_hash(0.0), canonical_hash(-0.0))

    def test_mixed_numpy_and_dictionary_order_golden(self) -> None:
        value = {"a": np.array([1, 2], dtype=np.int16),
                 "b": (np.float32(3.5), None, True), "text": "π"}
        expected = "773ef186721d794b97b338726865d709af76f0164dcc813c5704a25682926636"
        self.assertEqual(canonical_hash(value), expected)
        self.assertEqual(canonical_hash({"text": "π", "b": [3.5, None, True], "a": [1, 2]}), expected)
        self.assertNotEqual(canonical_hash([1, 2]), canonical_hash([2, 1]))

    def test_nonfinite_encoding_golden_and_literal_equivalence(self) -> None:
        value = [float("nan"), float("inf"), float("-inf"), -0.0]
        expected = "7a1f864ce96e2abcfdcfdf17f254a3b7d4932981c0fb07ced6a5acfe09c8c022"
        self.assertEqual(canonical_hash(value), expected)
        self.assertEqual(canonical_hash([{"nonfinite": "nan"}, {"nonfinite": "inf"},
                                         {"nonfinite": "-inf"}, -0.0]), expected)
        for dtype in (np.float16, np.float32, np.float64):
            self.assertEqual(canonical_hash(np.array(value, dtype=dtype)), expected)

    def test_key_stringification_collision_golden(self) -> None:
        value = {1: "first", "1": "last", None: "missing", (2, 3): "tuple"}
        self.assertEqual(canonical_hash(value),
                         "d547190eb4b7f7fff3308243de364d19a84c8baa157e08c9d56e6c29983928b2")
        self.assertEqual(canonical_hash(value), canonical_hash({"1": "last", "None": "missing", "(2, 3)": "tuple"}))
        self.assertNotEqual(canonical_hash({1: "first", "1": "last"}),
                            canonical_hash({"1": "last", 1: "first"}))
        self.assertEqual(canonical_hash({np.int64(2): True, Label(): False}),
                         canonical_hash({"2": True, "fixture label": False}))

    def test_unknown_types_keep_string_fallback_golden(self) -> None:
        value = [date(2020, 1, 31), Decimal("1.20"), b"raw", complex(1, 2), pd.NA, pd.NaT]
        self.assertEqual(canonical_hash(value),
                         "ff71a4f3db8caac960f5f4d521927ecd265288c8bdaf9c6cb97198a7113d055e")
        for item in (Label(), Fraction(1, 3), datetime(2020, 1, 1, tzinfo=timezone.utc),
                     Path("relative/fixture"), {1, 2}, UserDict({"a": 1})):
            self.assertEqual(canonical_hash(item), canonical_hash(str(item)))

    def test_numpy_scalar_dtypes_and_multidimensional_arrays(self) -> None:
        fixtures = [(np.int8(-2), -2), (np.int16(-2), -2), (np.int32(-2), -2), (np.int64(-2), -2),
                    (np.uint8(2), 2), (np.uint16(2), 2), (np.uint32(2), 2), (np.uint64(2**63), 2**63),
                    (np.float16(1.25), 1.25), (np.float32(1.25), 1.25), (np.float64(1.25), 1.25),
                    (np.float32(0.1), 0.10000000149011612),
                    (np.bool_(False), False), (np.str_("π"), "π"), (np.bytes_(b"abc"), "b'abc'"),
                    (np.complex128(1 + 2j), "(1+2j)"),
                    (np.datetime64("2020-01-31", "D"), "2020-01-31"),
                    (np.datetime64("2020-01-31", "ns"), 1580428800000000000),
                    (np.timedelta64(2, "D"), "2 days, 0:00:00"), (np.timedelta64(2, "ns"), 2),
                    (np.array((1, 2.5), dtype=[("n", "i4"), ("v", "f8")])[()], [1, 2.5]),
                    (np.array(7), 7), (np.empty((0, 2)), []),
                    (np.arange(12).reshape(2, 2, 3), [[[0, 1, 2], [3, 4, 5]], [[6, 7, 8], [9, 10, 11]]])]
        for value, expected in fixtures:
            with self.subTest(dtype=str(value.dtype)):
                self.assertEqual(canonical_hash(value), canonical_hash(expected))
        self.assertEqual(canonical_hash(np.array([np.int16(1), "x", None], dtype=object)),
                         canonical_hash([1, "x", None]))

    def test_tolist_duck_type_and_container_precedence(self) -> None:
        class DictWithToList(dict[str, int]):
            def tolist(self) -> None:
                raise AssertionError("Dictionary normalization comes first")

        class ListWithToList(list[int]):
            def tolist(self) -> None:
                raise AssertionError("List normalization comes first")

        self.assertEqual(canonical_hash(ToList({"x": ToList((1, 2))})), canonical_hash({"x": [1, 2]}))
        self.assertEqual(canonical_hash(DictWithToList(a=1)), canonical_hash({"a": 1}))
        self.assertEqual(canonical_hash(ListWithToList([1, 2])), canonical_hash([1, 2]))

    def test_noncallable_and_failing_tolist_preserve_exceptions(self) -> None:
        class Noncallable:
            tolist = 1

        class Failing:
            def tolist(self) -> None:
                raise LookupError("conversion fixture")

        with self.assertRaisesRegex(TypeError, "'int' object is not callable"):
            canonical_hash(Noncallable())
        with self.assertRaisesRegex(LookupError, "conversion fixture"):
            canonical_hash(Failing())

    def test_absent_and_failing_tolist_properties(self) -> None:
        class Absent(Label):
            @property
            def tolist(self) -> None:
                raise AttributeError("not provided")

        class Failing:
            @property
            def tolist(self) -> None:
                raise ValueError("property fixture")

        self.assertEqual(canonical_hash(Absent()), canonical_hash("fixture label"))
        with self.assertRaisesRegex(ValueError, "property fixture"):
            canonical_hash(Failing())

    def test_cycles_fail_without_changing_inputs(self) -> None:
        value: list[object] = []
        value.append(value)
        with self.assertRaises(RecursionError):
            canonical_hash(value)
        self.assertIs(value[0], value)

    def test_normalization_does_not_mutate_or_detach_input_objects(self) -> None:
        array = np.array([[1.5, np.nan], [-0.0, np.inf]], dtype=np.float32)
        original = array.copy()
        sequence = [array, {"keep": (1, 2)}]
        value = {2: sequence, "object": Label()}
        keys = list(value)
        canonical_hash(value)
        np.testing.assert_array_equal(array, original)
        self.assertEqual(array.dtype, original.dtype)
        self.assertEqual(array.tobytes(), original.tobytes())
        self.assertEqual(list(value), keys)
        self.assertIs(value[2], sequence)
        self.assertIs(sequence[0], array)
        self.assertEqual(sequence[1], {"keep": (1, 2)})


class PanelCaptureTests(OfflineTests):
    def test_panel_golden_preserves_all_fields_dates_and_raw_missing_records(self) -> None:
        self.assertEqual(capture_panel(panel_fixture()), {
            "node_names": ["a", "b"], "node_class": ["macro", "corp"],
            "feature_policy": "per_origin_asof",
            "origins": ["2020-01-31 00:00:00+00:00", "2020-02-29 00:00:00+00:00"],
            "input_hash": "e2d26c46b7dd7380a4b2979c37ebe27cddff4367535918ce2edeea28b90a9573",
            "world_hash": "958eaf3555ada1c5d7d609f9508886b21f6b7ea01363f744a67170fe4782ca45",
        })

    def test_world_row_and_column_order_and_index_do_not_change_capture(self) -> None:
        world = world_fixture()
        expected = capture_panel(panel_fixture(world))
        reordered = world.iloc[::-1, ::-1].copy()
        reordered.index = pd.Index([100, 200, 300], name="unhashed_index")
        self.assertEqual(capture_panel(panel_fixture(reordered)), expected)

    def test_world_values_dates_raw_fields_and_duplicates_affect_only_world(self) -> None:
        original = world_fixture()
        expected = capture_panel(panel_fixture(original))
        worlds = []
        for column, value in (("value", 9.0), ("available_at", pd.Timestamp("2020-04-01", tz="UTC")),
                              ("raw", "changed")):
            world = original.copy(deep=True)
            world.loc[0, column] = value
            worlds.append(world)
        worlds.append(pd.concat([original, original.iloc[[0]]], ignore_index=True))
        for world in worlds:
            captured = capture_panel(panel_fixture(world))
            self.assertEqual(captured["input_hash"], expected["input_hash"])
            self.assertNotEqual(captured["world_hash"], expected["world_hash"])

    def test_features_order_origins_and_policy_affect_only_input(self) -> None:
        expected = capture_panel(panel_fixture())
        changes = [dict(X=[[[9], [None]], [[2.5], [3.0]]]), dict(node_names=["b", "a"]),
                   dict(node_class=["corp", "macro"]), dict(feature_policy="another policy"),
                   dict(time_index=["2020-02-29", "2020-01-31"])]
        for change in changes:
            with self.subTest(change=next(iter(change))):
                data = panel_fixture()
                data.update(change)
                actual = capture_panel(data)
                self.assertNotEqual(actual["input_hash"], expected["input_hash"])
                self.assertEqual(actual["world_hash"], expected["world_hash"])

    def test_equivalent_legacy_panel_sequences(self) -> None:
        data = panel_fixture()
        expected = capture_panel(data)
        data["node_names"] = ("a", "b")
        data["node_class"] = np.array(["macro", "corp"])
        data["time_index"] = expected["origins"]
        data["X"] = [[[1.25], [float("nan")]], [[2.5], [3.0]]]
        self.assertEqual(capture_panel(data), expected)

    def test_complete_world_preferred_to_masked_source(self) -> None:
        data = panel_fixture()
        expected = capture_panel(data)
        data["world_events"] = data["source_events"]
        data["source_events"] = pd.DataFrame({"masked": [0]})
        self.assertEqual(capture_panel(data), expected)
        del data["source_events"]
        self.assertEqual(capture_panel(data), expected)

    def test_explicit_none_world_does_not_fall_back_to_source(self) -> None:
        data = panel_fixture()
        data["world_events"] = None
        with self.assertRaisesRegex(ValueError, "^Source events are required for world provenance$"):
            capture_panel(data)

    def test_absent_or_none_source_keeps_required_world_error(self) -> None:
        data = panel_fixture()
        del data["source_events"]
        with self.assertRaisesRegex(ValueError, "^Source events are required for world provenance$"):
            capture_panel(data)
        data["source_events"] = None
        with self.assertRaises(ValueError):
            capture_panel(data)

    def test_empty_world_and_feature_policy_default(self) -> None:
        data = panel_fixture(pd.DataFrame())
        del data["feature_policy"]
        actual = capture_panel(data)
        self.assertEqual(actual["feature_policy"], "unspecified")
        self.assertEqual(actual["world_hash"], hashlib.sha256(b"[]").hexdigest())
        data["feature_policy"] = None
        self.assertIsNone(capture_panel(data)["feature_policy"])
        self.assertNotEqual(actual["input_hash"], capture_panel(data)["input_hash"])

    def test_record_source_duck_type_without_event_validation(self) -> None:
        class RawWorld:
            def to_dict(self, orient: str) -> list[dict[str, object]]:
                if orient != "records":
                    raise AssertionError(orient)
                return [{"unrecognized": ".", "nullable": None}]

        data = panel_fixture()
        data["source_events"] = RawWorld()
        self.assertEqual(capture_panel(data)["world_hash"],
                         canonical_hash([{"unrecognized": ".", "nullable": None}]))

    def test_missing_fields_and_invalid_world_keep_legacy_exceptions(self) -> None:
        for key in ("time_index", "node_names", "node_class", "X"):
            data = panel_fixture()
            del data[key]
            with self.subTest(key=key), self.assertRaises(KeyError) as error:
                capture_panel(data)
            self.assertEqual(error.exception.args, (key,))
        data = panel_fixture()
        data["source_events"] = object()
        with self.assertRaisesRegex(AttributeError, "to_dict"):
            capture_panel(data)

    def test_capture_preserves_input_dtypes_dates_attrs_and_containers(self) -> None:
        world = world_fixture()
        before = world.copy(deep=True)
        attributes = copy.deepcopy(world.attrs)
        data = panel_fixture(world)
        features = data["X"]
        self.assertIsInstance(features, np.ndarray)
        feature_bytes = features.tobytes()
        origins = data["time_index"]
        policy = {"custom": ["preserved reference"]}
        data["feature_policy"] = policy
        result = capture_panel(data)
        pd.testing.assert_frame_equal(world, before, check_exact=True)
        self.assertEqual(world.attrs, attributes)
        self.assertIs(data["X"], features)
        self.assertEqual(features.tobytes(), feature_bytes)
        self.assertEqual(features.dtype, np.dtype("float64"))
        self.assertIs(data["time_index"], origins)
        self.assertIs(result["feature_policy"], policy)
        self.assertIsNot(result["node_names"], data["node_names"])
        self.assertIsNot(result["node_class"], data["node_class"])
        result["node_names"].reverse()
        self.assertEqual(data["node_names"], ["a", "b"])
        world.attrs["unhashed"] = "metadata does not change the legacy fingerprint"
        self.assertEqual(capture_panel(data)["world_hash"], result["world_hash"])


class EdgeCaptureTests(OfflineTests):
    def test_edge_golden_sorts_counts_duplicates_and_retains_fold_type(self) -> None:
        fold = np.int64(3)
        actual = capture_edges(edge_fixture(), fold, "fixed", ["a", "b"])
        self.assertEqual(actual, {
            "fold": fold, "graph_mode": "fixed",
            "edges": [[0, 0, -1], [0, 1, 0], [1, 0, 2], [1, 0, 2]],
            "relation_counts": {"-1": 1, "0": 1, "2": 2},
            "topology_hash": "e93f669b7259b54aa3c033332a398ec7ce2aac1045f3d5de176e1f4b2e200b90",
            "topology_scope": "graph supplied to training; layer self-loops are implicit",
        })
        self.assertIs(actual["fold"], fold)
        self.assertTrue(all(type(item) is int for edge in actual["edges"] for item in edge))

    def test_edge_permutations_and_numpy_dtype_do_not_change_topology(self) -> None:
        ei, et = edge_fixture()
        expected = capture_edges((ei, et), 3, "fixed", ["a", "b"])
        self.assertEqual(capture_edges((ei[:, ::-1].astype(np.float32), et[::-1].astype(np.int64)),
                                       3, "fixed", ("a", "b")), expected)

    def test_node_order_relations_and_endpoints_change_topology(self) -> None:
        ei, et = edge_fixture()
        expected = capture_edges((ei, et), 0, "fixed", ["a", "b"])
        changed_relations = et.copy()
        changed_relations[0] = 1
        changed_endpoints = ei.copy()
        changed_endpoints[0, 0] = 0
        changes = [((ei, changed_relations), ["a", "b"]),
                   ((changed_endpoints, et), ["a", "b"]), ((ei, et), ["b", "a"])]
        for edges, names in changes:
            self.assertNotEqual(capture_edges(edges, 0, "fixed", names)["topology_hash"],
                                expected["topology_hash"])

    def test_fold_and_graph_mode_metadata_do_not_change_topology(self) -> None:
        fixed = capture_edges(edge_fixture(), 0, "fixed", ["a", "b"])
        learned = capture_edges(edge_fixture(), {"legacy": 1}, "learned", ["a", "b"])
        self.assertEqual(learned["topology_hash"], fixed["topology_hash"])
        self.assertEqual(learned["fold"], {"legacy": 1})
        self.assertEqual(learned["topology_scope"],
                         "supplied relation graph; learned adjacency varies by forward pass")
        self.assertEqual(capture_edges(edge_fixture(), 0, None, ["a", "b"])["topology_scope"],
                         fixed["topology_scope"])

    def test_empty_graph_golden(self) -> None:
        result = capture_edges((np.empty((2, 0), dtype=np.int64), np.empty(0, dtype=np.int64)),
                               0, "none", ["a", "b"])
        self.assertEqual(result["edges"], [])
        self.assertEqual(result["relation_counts"], {})
        self.assertEqual(result["topology_hash"],
                         "1193cbe1c7a68d3838ccf23651830a75d7f5d2923e7bd1d95713be7d55f51a0e")

    def test_tensor_like_ducks_and_legacy_integer_coercions(self) -> None:
        edges = [Transposed([["1", b"0"], [False, np.float64(1.9)]]), ToList(["2", -1.9])]
        result = capture_edges(edges, 0, "fixed", ["a", "b"])
        self.assertEqual(result["edges"], [[0, 1, -1], [1, 0, 2]])
        self.assertEqual(result["relation_counts"], {"-1": 1, "2": 1})

    def test_unequal_edge_relation_counts_retain_zip_truncation(self) -> None:
        result = capture_edges((Transposed([[0, 1], [1, 0]]), ToList([4])), 0, "fixed", [])
        self.assertEqual(result["edges"], [[0, 1, 4]])
        result = capture_edges((Transposed([[0, 1]]), ToList([4, "ignored invalid int"])), 0, "fixed", [])
        self.assertEqual(result["edges"], [[0, 1, 4]])
        result = capture_edges((Transposed([[0, 1, 2]]), ToList([])), 0, "fixed", [])
        self.assertEqual(result["edges"], [])

    def test_invalid_edge_shapes_and_integer_values_preserve_exceptions(self) -> None:
        cases = [((Transposed([[0, 1, 2]]), ToList([0])), ValueError),
                 ((Transposed([[0]]), ToList([0])), ValueError),
                 ((Transposed(0), ToList([0])), TypeError),
                 ((Transposed([[0, 1]]), ToList(0)), TypeError),
                 ((Transposed([[None, 1]]), ToList([0])), TypeError),
                 ((Transposed([["bad", 1]]), ToList([0])), ValueError),
                 ((Transposed([[0, 1]]), ToList([np.nan])), ValueError),
                 ((Transposed([[0, 1]]), ToList([np.inf])), OverflowError),
                 (([[0], [1]], ToList([0])), AttributeError),
                 ((Transposed([[0, 1]]), [0]), AttributeError),
                 ((Transposed([[0, 1]]),), ValueError)]
        for edges, error_type in cases:
            with self.subTest(edges=repr(edges)), self.assertRaises(error_type):
                capture_edges(edges, 0, "fixed", [])

    def test_capture_does_not_mutate_edge_arrays_names_or_metadata(self) -> None:
        ei, et = edge_fixture()
        originals = ei.copy(), et.copy()
        names = ["a", "b"]
        fold = {"legacy": [1]}
        result = capture_edges((ei, et), fold, "fixed", names)
        for value, original in zip((ei, et), originals):
            np.testing.assert_array_equal(value, original)
            self.assertEqual(value.dtype, original.dtype)
            self.assertEqual(value.tobytes(), original.tobytes())
        result["edges"][0][0] = 99
        np.testing.assert_array_equal(ei, originals[0])
        self.assertEqual(names, ["a", "b"])
        self.assertIs(result["fold"], fold)
        self.assertEqual(fold, {"legacy": [1]})

    def test_input_world_and_topology_hashes_keep_distinct_meanings(self) -> None:
        data = panel_fixture()
        panel = capture_panel(data)
        graph = capture_edges(edge_fixture(), 0, "fixed", data["node_names"])
        self.assertEqual(len({panel["input_hash"], panel["world_hash"], graph["topology_hash"]}), 3)
        data["X"] = [99]
        self.assertNotEqual(capture_panel(data)["input_hash"], panel["input_hash"])
        self.assertEqual(capture_panel(data)["world_hash"], panel["world_hash"])
        self.assertEqual(capture_edges(edge_fixture(), 0, "fixed", data["node_names"])["topology_hash"],
                         graph["topology_hash"])


class ImportCompatibilityTests(OfflineTests):
    def test_old_path_reexports_identical_public_functions_and_call_shapes(self) -> None:
        path = Path(__file__).resolve().parents[2] / "notebook" / "abacus_provenance.py"
        spec = importlib.util.spec_from_file_location("provenance_compat_fixture", path)
        self.assertIsNotNone(spec)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        expected = {"canonical_hash": (canonical_hash, ["value"]),
                    "capture_panel": (capture_panel, ["data"]),
                    "capture_edges": (capture_edges, ["edges", "fold", "graph_mode", "node_names"])}
        self.assertEqual(set(module.__all__), set(expected))
        for name, (function, parameters) in expected.items():
            self.assertIs(getattr(module, name), function)
            signature = inspect.signature(function)
            self.assertEqual(list(signature.parameters), parameters)
            self.assertTrue(all(parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
                                for parameter in signature.parameters.values()))
        self.assertEqual(module.capture_panel(data=panel_fixture()), capture_panel(panel_fixture()))
        self.assertEqual(module.capture_edges(edges=edge_fixture(), fold=0, graph_mode="fixed", node_names=[]),
                         capture_edges(edge_fixture(), 0, "fixed", []))

    def test_installed_import_from_unrelated_cwd_has_no_operational_side_effects(self) -> None:
        code = r'''
import importlib.abc
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

attempts = []
forbidden = {"torch", "torch_geometric", "streamlit", "plotly", "xgboost", "statsmodels",
             "pydantic", "requests", "dotenv", "numpy", "pandas"}

class BlockImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in forbidden or fullname == "abacus_core.temporal":
            attempts.append("import:" + fullname)
            raise AssertionError("Operational import forbidden")

def audit(event, args):
    if event.startswith("socket.") or event == "subprocess.Popen":
        attempts.append(event)
        raise AssertionError("Operational call forbidden")
    if event == "open" and isinstance(args[0], (str, bytes)):
        name = os.fsdecode(args[0]).replace("\\", "/").rsplit("/", 1)[-1]
        if name in {".env", ".netrc"} or name.startswith(".env."):
            attempts.append("credential file")
            raise AssertionError("Credential file read forbidden")

def environment_read(*args):
    attempts.append("environment read")
    raise AssertionError("Environment read forbidden")

sys.meta_path.insert(0, BlockImports())
sys.addaudithook(audit)
with patch.object(os._Environ, "__getitem__", environment_read):
    import abacus_core.provenance as provenance
    assert provenance.canonical_hash(None) == "74234e98afe7498fb5daf1f36ac2d78acc339464f950703b8c019892f982b90b"
assert attempts == [], attempts
assert not forbidden.intersection(sys.modules), forbidden.intersection(sys.modules)
assert Path.cwd() not in Path(provenance.__file__).parents
print(json.dumps({"origin": provenance.__file__, "attempts": attempts}))
'''
        with tempfile.TemporaryDirectory(prefix="abacus-provenance-import-") as directory:
            process = subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=directory,
                                     env={}, capture_output=True, text=True, timeout=30, check=False)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        self.assertEqual(json.loads(process.stdout)["attempts"], [])


if __name__ == "__main__":
    unittest.main()
