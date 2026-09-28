"""Tests for the versioned deterministic reference trace."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from abacus_core.determinism import REFERENCE_SCHEMA, reference_digest, reference_trace
from abacus_core.seeding import SEEDS

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "resources" / "determinism" / "reference-v1.json"
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def _object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise AssertionError(f"{label} must be a JSON object")
    return value


class DeterminismTests(unittest.TestCase):
    def setUp(self) -> None:
        self.python_state = random.getstate()
        self.numpy_state = np.random.get_state()
        self.addCleanup(random.setstate, self.python_state)
        self.addCleanup(np.random.set_state, self.numpy_state)

    def test_trace_has_the_versioned_shape_and_four_distinct_streams(self) -> None:
        first = reference_trace(0)
        second = reference_trace(1)
        expected_keys = {
            "schema",
            "seed",
            "numpy",
            "python_random",
            "legacy_numpy",
            "int64_le",
            "float64_le",
        }
        self.assertEqual(set(first), expected_keys)
        self.assertEqual(first["schema"], REFERENCE_SCHEMA)
        self.assertEqual(first["seed"], 0)
        self.assertEqual(first["numpy"], np.__version__)
        for field in ("python_random", "legacy_numpy"):
            stream = first[field]
            self.assertIsInstance(stream, list)
            self.assertEqual(len(stream), 8)
            self.assertTrue(all(isinstance(value, str) for value in stream))
        for field in ("int64_le", "float64_le"):
            payload = first[field]
            self.assertIsInstance(payload, str)
            self.assertEqual(len(payload), 1024)
            decoded = bytes.fromhex(payload)
            self.assertEqual(len(decoded), 512)
        self.assertEqual(len(np.frombuffer(bytes.fromhex(str(first["int64_le"])), dtype="<i8")), 64)
        self.assertEqual(len(np.frombuffer(bytes.fromhex(str(first["float64_le"])), dtype="<f8")), 64)
        for field in ("python_random", "legacy_numpy", "int64_le", "float64_le"):
            self.assertNotEqual(first[field], second[field], msg=field)

    def test_golden_fixture_matches_all_five_seed_digests(self) -> None:
        fixture = _object(json.loads(FIXTURE.read_text(encoding="utf-8")), "fixture")
        self.assertEqual(set(fixture), {"schema", "numpy", "digests"})
        self.assertEqual(fixture["schema"], REFERENCE_SCHEMA)
        self.assertEqual(fixture["numpy"], np.__version__)
        digests = _object(fixture["digests"], "digests")
        self.assertEqual(set(digests), {str(seed) for seed in SEEDS})
        for seed in SEEDS:
            with self.subTest(seed=seed):
                expected = digests[str(seed)]
                self.assertIsInstance(expected, str)
                self.assertIsNotNone(_DIGEST.fullmatch(str(expected)))
                self.assertEqual(reference_digest(seed), expected)
        self.assertEqual(len(set(digests.values())), len(SEEDS))

    def test_invalid_seed_is_rejected_without_changing_global_rngs(self) -> None:
        python_before = random.getstate()
        numpy_before = np.random.get_state()
        with self.assertRaisesRegex(ValueError, "0..4294967295"):
            reference_trace(-1)
        self.assertEqual(random.getstate(), python_before)
        numpy_after = np.random.get_state()
        self.assertEqual(numpy_after[0], numpy_before[0])
        np.testing.assert_array_equal(numpy_after[1], numpy_before[1])
        self.assertEqual(numpy_after[2:], numpy_before[2:])

    def test_cli_output_is_hash_seed_independent_and_matches_fixture(self) -> None:
        fixture_bytes = FIXTURE.read_bytes()
        snippet = "\n".join((
            "import runpy, sys",
            "sys.path.insert(0, sys.argv[1])",
            "sys.argv = ['abacus_core.determinism']",
            "runpy.run_module('abacus_core.determinism', run_name='__main__')",
        ))

        for hash_seed in ("1", "2"):
            with self.subTest(PYTHONHASHSEED=hash_seed):
                result = subprocess.run(
                    [sys.executable, "-B", "-s", "-c", snippet, str(ROOT / "src")],
                    env=dict(os.environ, PYTHONHASHSEED=hash_seed),
                    capture_output=True,
                    timeout=30,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, msg=result.stderr.decode(errors="replace"))
                self.assertEqual(result.stderr, b"")
                self.assertEqual(result.stdout, fixture_bytes)

    def test_cli_rejects_unexpected_arguments(self) -> None:
        snippet = "\n".join((
            "import runpy, sys",
            "sys.path.insert(0, sys.argv[1])",
            "sys.argv = ['abacus_core.determinism', '--unexpected']",
            "runpy.run_module('abacus_core.determinism', run_name='__main__')",
        ))
        result = subprocess.run(
            [sys.executable, "-B", "-s", "-c", snippet, str(ROOT / "src")],
            env=dict(os.environ, PYTHONHASHSEED="1"),
            capture_output=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, b"")
        self.assertIn(b"unrecognized arguments", result.stderr)


if __name__ == "__main__":
    unittest.main()
