"""Contract tests for the Arm 1 handoff resolver (Tasks 6a.2.3 / 6b.2.4).

The resolver's whole job is to answer *where* the handoff is claimed to be and
to refuse to guess.  These tests therefore cover the refusals as carefully as
the successes: an unset variable, an empty entry, and — the property the plan
cares about most — the absence of any default or hard-coded location.

Nothing here touches a real Arm 1 root, the digest file's contents or any
outcome; paths are never created and never read.  Resolution is partial by
design — each caller states which inputs it needs — so the tests cover
roots-only and digest-only callers as well as both together.
"""

from __future__ import annotations

import ast
import dataclasses
import os
from pathlib import Path
import unittest
from unittest import mock

from abacus_core.tuning import handoff
from abacus_core.tuning.handoff import (
    Arm1Handoff,
    HandoffError,
    resolve_arm1_handoff,
)

ROOTS = "ABACUS_6A_ARM1_ROOTS"
DIGEST = "ABACUS_6A_ARM1_DIGEST"
SEP = os.pathsep


def _module_source() -> str:
    return Path(handoff.__file__).read_text(encoding="utf-8")


def _module_string_constants() -> list[str]:
    """Every string literal in the module, docstrings excluded."""

    tree = ast.parse(_module_source())
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            first = node.body[0] if node.body else None
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                docstrings.add(id(first.value))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]


class UnsetVariableTests(unittest.TestCase):
    def test_unset_roots_names_the_variable(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(HandoffError) as caught:
                resolve_arm1_handoff(require_roots=True)
        self.assertIsInstance(caught.exception, ValueError)
        self.assertIn(ROOTS, str(caught.exception))

    def test_unset_digest_names_the_variable(self) -> None:
        with mock.patch.dict(os.environ, {ROOTS: str(Path("shard-a"))}, clear=True):
            with self.assertRaises(HandoffError) as caught:
                resolve_arm1_handoff(require_digest=True)
        self.assertIn(DIGEST, str(caught.exception))

    def test_unset_roots_still_reported_when_digest_is_set(self) -> None:
        with mock.patch.dict(os.environ, {DIGEST: "digest.json"}, clear=True):
            with self.assertRaises(HandoffError) as caught:
                resolve_arm1_handoff(require_roots=True)
        self.assertIn(ROOTS, str(caught.exception))

    def test_an_exported_empty_value_counts_as_unset(self) -> None:
        with mock.patch.dict(
            os.environ, {ROOTS: "", DIGEST: "   "}, clear=True
        ):
            with self.assertRaises(HandoffError) as roots_error:
                resolve_arm1_handoff(require_roots=True)
            with self.assertRaises(HandoffError) as digest_error:
                resolve_arm1_handoff(require_digest=True)
        self.assertIn(ROOTS, str(roots_error.exception))
        self.assertIn(DIGEST, str(digest_error.exception))


class EnvironmentResolutionTests(unittest.TestCase):
    def test_reads_both_variables(self) -> None:
        with mock.patch.dict(
            os.environ,
            {ROOTS: str(Path("shard-a")), DIGEST: str(Path("digest.json"))},
            clear=True,
        ):
            handoff_value = resolve_arm1_handoff()
        self.assertEqual(handoff_value.roots, (Path("shard-a"),))
        self.assertEqual(handoff_value.digest, Path("digest.json"))

    def test_splits_roots_on_pathsep(self) -> None:
        raw = SEP.join(["shard-a", "shard-b", "shard-c"])
        with mock.patch.dict(
            os.environ, {ROOTS: raw, DIGEST: "digest.json"}, clear=True
        ):
            handoff_value = resolve_arm1_handoff()
        self.assertEqual(
            handoff_value.roots,
            (Path("shard-a"), Path("shard-b"), Path("shard-c")),
        )

    def test_rejects_empty_entry_in_variable(self) -> None:
        raw = SEP.join(["shard-a", "", "shard-b"])
        with mock.patch.dict(
            os.environ, {ROOTS: raw, DIGEST: "digest.json"}, clear=True
        ):
            with self.assertRaises(HandoffError) as caught:
                resolve_arm1_handoff()
        self.assertIn("empty entry", str(caught.exception))

    def test_rejects_trailing_separator(self) -> None:
        with mock.patch.dict(
            os.environ, {ROOTS: f"shard-a{SEP}", DIGEST: "digest.json"}, clear=True
        ):
            with self.assertRaises(HandoffError) as caught:
                resolve_arm1_handoff()
        self.assertIn("empty entry", str(caught.exception))


class ArgumentOverrideTests(unittest.TestCase):
    def test_arguments_override_environment(self) -> None:
        with mock.patch.dict(
            os.environ,
            {ROOTS: "from-env", DIGEST: "env-digest.json"},
            clear=True,
        ):
            handoff_value = resolve_arm1_handoff(
                roots=[Path("arg-a"), "arg-b"], digest=Path("arg-digest.json")
            )
        self.assertEqual(handoff_value.roots, (Path("arg-a"), Path("arg-b")))
        self.assertEqual(handoff_value.digest, Path("arg-digest.json"))

    def test_single_root_argument(self) -> None:
        handoff_value = resolve_arm1_handoff(
            roots=Path("only-shard"), digest="digest.json"
        )
        self.assertEqual(handoff_value.roots, (Path("only-shard"),))

    def test_string_root_argument_splits_on_pathsep(self) -> None:
        handoff_value = resolve_arm1_handoff(
            roots=SEP.join(["a", "b"]), digest="digest.json"
        )
        self.assertEqual(handoff_value.roots, (Path("a"), Path("b")))

    def test_explicit_argument_works_with_nothing_in_the_environment(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            handoff_value = resolve_arm1_handoff(
                roots=["shard-a"], digest="digest.json"
            )
        self.assertEqual(handoff_value.roots, (Path("shard-a"),))
        self.assertEqual(handoff_value.digest, Path("digest.json"))

    def test_empty_entry_in_argument_is_rejected(self) -> None:
        for roots in (["shard-a", ""], ["shard-a", "   "], "", f"{SEP}shard-a"):
            with self.subTest(roots=roots):
                with self.assertRaises(HandoffError) as caught:
                    resolve_arm1_handoff(roots=roots, digest="digest.json")
                self.assertIn("empty entry", str(caught.exception))

    def test_empty_sequence_is_rejected(self) -> None:
        with self.assertRaises(HandoffError) as caught:
            resolve_arm1_handoff(roots=[], digest="digest.json")
        self.assertIn("at least one", str(caught.exception))

    def test_empty_digest_argument_is_rejected(self) -> None:
        with self.assertRaises(HandoffError) as caught:
            resolve_arm1_handoff(roots=["shard-a"], digest="")
        self.assertIn("digest", str(caught.exception))


class PartialResolutionTests(unittest.TestCase):
    """Each caller states what it needs: the preflight roots, the control run the digest."""

    def test_digest_only_resolution_succeeds_with_roots_unset(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            handoff_value = resolve_arm1_handoff(
                digest="digest.json", require_digest=True
            )
        self.assertIsNone(handoff_value.roots)
        self.assertEqual(handoff_value.digest, Path("digest.json"))

    def test_roots_only_resolution_succeeds_with_digest_unset(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            handoff_value = resolve_arm1_handoff(
                roots=["shard-a"], require_roots=True
            )
        self.assertEqual(handoff_value.roots, (Path("shard-a"),))
        self.assertIsNone(handoff_value.digest)

    def test_digest_only_resolution_from_the_environment(self) -> None:
        with mock.patch.dict(os.environ, {DIGEST: "digest.json"}, clear=True):
            handoff_value = resolve_arm1_handoff(require_digest=True)
        self.assertIsNone(handoff_value.roots)
        self.assertEqual(handoff_value.digest, Path("digest.json"))

    def test_roots_only_resolution_from_the_environment(self) -> None:
        raw = SEP.join(["shard-a", "shard-b"])
        with mock.patch.dict(os.environ, {ROOTS: raw}, clear=True):
            handoff_value = resolve_arm1_handoff(require_roots=True)
        self.assertEqual(handoff_value.roots, (Path("shard-a"), Path("shard-b")))
        self.assertIsNone(handoff_value.digest)

    def test_requiring_the_missing_input_raises_for_either_side(self) -> None:
        with mock.patch.dict(os.environ, {ROOTS: "shard-a"}, clear=True):
            with self.assertRaises(HandoffError) as caught:
                resolve_arm1_handoff(require_digest=True)
        self.assertIn(DIGEST, str(caught.exception))
        with mock.patch.dict(os.environ, {DIGEST: "digest.json"}, clear=True):
            with self.assertRaises(HandoffError) as caught:
                resolve_arm1_handoff(require_roots=True)
        self.assertIn(ROOTS, str(caught.exception))

    def test_requiring_both_succeeds_when_both_are_present(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            handoff_value = resolve_arm1_handoff(
                roots=["shard-a"], digest="digest.json",
                require_roots=True, require_digest=True,
            )
        self.assertEqual(handoff_value.roots, (Path("shard-a"),))
        self.assertEqual(handoff_value.digest, Path("digest.json"))

    def test_an_unrequested_but_present_input_is_still_resolved(self) -> None:
        with mock.patch.dict(
            os.environ, {ROOTS: "shard-a", DIGEST: "digest.json"}, clear=True
        ):
            handoff_value = resolve_arm1_handoff()
        self.assertEqual(handoff_value.roots, (Path("shard-a"),))
        self.assertEqual(handoff_value.digest, Path("digest.json"))

    def test_neither_requested_nor_supplied_raises(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(HandoffError) as caught:
                resolve_arm1_handoff()
        self.assertIn("nothing to resolve", str(caught.exception))

    def test_neither_requested_with_only_empty_variables_raises(self) -> None:
        with mock.patch.dict(os.environ, {ROOTS: "", DIGEST: ""}, clear=True):
            with self.assertRaises(HandoffError) as caught:
                resolve_arm1_handoff()
        self.assertIn("nothing to resolve", str(caught.exception))


class NoDefaultLocationTests(unittest.TestCase):
    def test_unset_environment_never_yields_an_unrequested_path(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(HandoffError):
                resolve_arm1_handoff()
            self.assertIsNone(resolve_arm1_handoff(roots=["shard-a"]).digest)
            self.assertIsNone(resolve_arm1_handoff(digest="digest.json").roots)
            with self.assertRaises(HandoffError):
                resolve_arm1_handoff(require_roots=True)
            with self.assertRaises(HandoffError):
                resolve_arm1_handoff(require_digest=True)

    def test_paths_are_taken_verbatim_without_existence_checks(self) -> None:
        missing_root = Path("does-not-exist") / "arm1-root"
        missing_digest = Path("does-not-exist") / "digest.json"
        handoff_value = resolve_arm1_handoff(
            roots=missing_root, digest=missing_digest
        )
        self.assertFalse(missing_root.exists())
        self.assertFalse(missing_digest.exists())
        self.assertEqual(handoff_value.roots, (missing_root,))
        self.assertEqual(handoff_value.digest, missing_digest)

    def test_no_path_literal_is_hard_coded_in_the_module(self) -> None:
        literals = _module_string_constants()
        self.assertTrue(literals, "expected the module to define variable names")
        for literal in literals:
            with self.subTest(literal=literal):
                self.assertNotIn("/", literal)
                self.assertNotIn("\\", literal)
                self.assertNotIn("~", literal)

    def test_no_module_level_path_constant(self) -> None:
        tree = ast.parse(_module_source())
        for node in tree.body:
            if isinstance(node, ast.Assign):
                with self.subTest(line=node.lineno):
                    self.assertNotIsInstance(node.value, ast.Call)
            elif isinstance(node, ast.AnnAssign):
                with self.subTest(line=node.lineno):
                    self.assertNotIsInstance(node.value, ast.Call)

    def test_module_does_not_contain_known_location_tokens(self) -> None:
        source = _module_source()
        for token in ("vast-outputs", "derived-v5", "data/", "results/"):
            with self.subTest(token=token):
                self.assertNotIn(token, source)

    def test_only_this_module_names_the_handoff_variables(self) -> None:
        package = Path(handoff.__file__).parent
        for path in sorted(package.glob("*.py")):
            with self.subTest(module=path.name):
                text = path.read_text(encoding="utf-8")
                if path.name == "handoff.py":
                    self.assertIn(ROOTS, text)
                    self.assertIn(DIGEST, text)
                else:
                    self.assertNotIn(ROOTS, text)
                    self.assertNotIn(DIGEST, text)


class ContractShapeTests(unittest.TestCase):
    def test_handoff_is_frozen(self) -> None:
        self.assertTrue(dataclasses.is_dataclass(Arm1Handoff))
        value = Arm1Handoff(roots=(Path("a"),), digest=Path("d.json"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            value.digest = Path("other.json")  # type: ignore[misc]

    def test_roots_are_a_tuple_of_paths(self) -> None:
        value = resolve_arm1_handoff(roots=["a", "b"], digest="d.json")
        self.assertIsInstance(value.roots, tuple)
        self.assertTrue(all(isinstance(root, Path) for root in value.roots))
        self.assertIsInstance(value.digest, Path)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(HandoffError, ValueError))


if __name__ == "__main__":
    unittest.main()
