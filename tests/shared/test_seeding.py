"""Tests for the shared Python and NumPy seeding entry point."""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

import numpy as np

from abacus_core.seeding import SEEDS, SeedRecord, seed_everything

ROOT = Path(__file__).resolve().parents[2]


class SeedingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.python_state = random.getstate()
        self.numpy_state = np.random.get_state()
        self.addCleanup(random.setstate, self.python_state)
        self.addCleanup(np.random.set_state, self.numpy_state)

    def test_seed_tuple_and_all_three_streams_repeat_and_differ(self) -> None:
        self.assertEqual(SEEDS, (0, 1, 2, 3, 4))

        def streams(seed: int) -> tuple[list[float], list[float], list[float]]:
            generator, _ = seed_everything(seed)
            return (
                [random.random() for _ in range(8)],
                np.random.random(8).tolist(),
                generator.random(8).tolist(),
            )

        first = streams(7)
        self.assertEqual(first, streams(7))
        other = streams(8)
        for first_stream, other_stream in zip(first, other, strict=True):
            self.assertNotEqual(first_stream, other_stream)

    def test_seed_boundaries_and_exact_integer_validation(self) -> None:
        for seed in (0, 2**32 - 1):
            with self.subTest(seed=seed):
                _, record = seed_everything(seed)
                self.assertEqual(record.seed, seed)

        for seed in (True, 1.0, -1, 2**32, None, "3", np.int64(3)):
            with self.subTest(seed=seed):
                python_before = random.getstate()
                numpy_before = np.random.get_state()
                with self.assertRaisesRegex(ValueError, "0..4294967295"):
                    seed_everything(seed)
                self.assertEqual(random.getstate(), python_before)
                numpy_after = np.random.get_state()
                self.assertEqual(numpy_after[0], numpy_before[0])
                np.testing.assert_array_equal(numpy_after[1], numpy_before[1])
                self.assertEqual(numpy_after[2:], numpy_before[2:])

    def test_seed_record_is_frozen_and_json_serializable(self) -> None:
        environment = os.environ.copy()
        with patch.dict(os.environ, {"PYTHONHASHSEED": "41"}):
            _, present = seed_everything(7)
            self.assertEqual(present.python_hash_seed, "41")
        with patch.dict(os.environ, {}, clear=True):
            _, absent = seed_everything(7)
            self.assertIsNone(absent.python_hash_seed)
        self.assertEqual(os.environ.copy(), environment)

        self.assertEqual(present.python_version, platform.python_version())
        self.assertEqual(present.numpy_version, np.__version__)
        self.assertEqual(
            set(present.to_dict()),
            {"seed", "python_hash_seed", "python_version", "numpy_version"},
        )
        self.assertEqual(json.loads(json.dumps(present.to_dict())), present.to_dict())
        with self.assertRaises(FrozenInstanceError):
            setattr(present, "seed", 8)
        self.assertIsInstance(absent, SeedRecord)

    def test_process_hash_seed_varies_without_changing_seeded_streams(self) -> None:
        snippet = "\n".join((
            "import sys",
            "sys.path.insert(0, sys.argv[1])",
            "import json, random",
            "import numpy as np",
            "from abacus_core.seeding import seed_everything",
            "generator, _ = seed_everything(7)",
            "streams = {",
            "    'python': [random.random().hex() for _ in range(8)],",
            "    'legacy_numpy': np.asarray(np.random.random(8), dtype='<f8').tobytes().hex(),",
            "    'generator': np.asarray(generator.random(8), dtype='<f8').tobytes().hex(),",
            "}",
            "hash_probe = [hash(value) for value in ('abacus', 'reproducibility', 'c3')]",
            "print(json.dumps({'hash_probe': hash_probe, 'streams': streams}))",
        ))

        def run(hash_seed: str) -> dict[str, object]:
            result = subprocess.run(
                [sys.executable, "-B", "-s", "-c", snippet, str(ROOT / "src")],
                env=dict(os.environ, PYTHONHASHSEED=hash_seed),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            output: object = json.loads(result.stdout)
            if not isinstance(output, dict):
                self.fail(f"child output must be a JSON object, got {type(output).__name__}")
            return output

        first = run("1")
        repeated = run("1")
        changed = run("2")
        self.assertEqual(first["hash_probe"], repeated["hash_probe"])
        self.assertNotEqual(first["hash_probe"], changed["hash_probe"])
        self.assertEqual(first["streams"], repeated["streams"])
        self.assertEqual(first["streams"], changed["streams"])
