"""Explicit command modes for the tuning package.

Task 6a.1.1 shipped ``plan``: it reports the active record's digest, cells and
rounds and the fit budget each approved record implies, without acquiring data,
fitting anything or reading a stored outcome.  Task 6a.1.2 adds ``registry``,
which prints the literal approved candidate tables and their canonical digest.
Task 6a.1.3 adds ``check-freeze``, which loads a freeze document and verifies it
against the approved registry, policy and plan — plus, when ``--expect`` supplies
them, the data-dependent manifests, origin geometry and scoring masks.
``run-validation`` invokes the staged search's entry point and fails closed: the
canonical folds, panels and histories do not exist in this checkout, so the
command reports the blocking readiness reasons and exits non-zero rather than
fitting anything.  A command that cannot run must refuse rather than print a
stand-in result.

Importing this module has no side effects: nothing is read, printed or fitted
until ``main`` is called.  The registry and freeze modules are imported inside
their commands so the ``plan`` path keeps the lighter import surface.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys
from typing import TYPE_CHECKING

from .protocol import SearchPlan, compute_fit_count, plan_readiness

if TYPE_CHECKING:
    from .freeze import ExpectedContext

__all__: tuple[str, ...] = ("main", "build_parser")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m abacus_core.tuning",
        description=(
            "Inspect the approved hyperparameter search plan and registry, and verify a freeze "
            "document against the approved context.  No command in this stage fits a model, "
            "acquires data or reads a stored outcome."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands.add_parser(
        "plan",
        help="print the active plan record and the fit budget of every approved record",
        description=(
            "Print the active search plan's digest, cells, rounds and readiness, then the "
            "fit count implied by each approved record.  Computed from the records only."
        ),
    )
    commands.add_parser(
        "registry",
        help="print the literal approved candidate tables and their canonical digest",
        description=(
            "Print the transcribed A/N/F/G/B/S/X tables and the fixed controls, then the "
            "SHA-256 of their canonical JSON.  Computed from the tables only."
        ),
    )
    check = commands.add_parser(
        "check-freeze",
        help="verify a freeze document against the approved context",
        description=(
            "Load a freeze document, then verify it against the approved registry, policy and "
            "plan and, when --expect supplies them, the data-dependent manifests, origin "
            "geometry and scoring masks.  Nothing is fitted, acquired or written."
        ),
    )
    check.add_argument("path", help="path to the freeze JSON document")
    check.add_argument(
        "--expect",
        metavar="PATH",
        default=None,
        help=(
            "optional JSON file with the independently supplied manifests, geometry and masks "
            "to verify against; without it those inputs are reported as unverified"
        ),
    )
    check.add_argument(
        "--require-real",
        action="store_true",
        help="also apply the real gate, which refuses a test-only or incomplete freeze",
    )
    commands.add_parser(
        "run-validation",
        help="refuse the staged validation run until its canonical inputs exist",
        description=(
            "Attempt the DU-007 staged validation run.  The canonical folds, panels and "
            "histories do not exist in this checkout, so the command reports the blocking "
            "readiness reasons and exits non-zero without fitting anything."
        ),
    )
    return parser


def _run_plan_command() -> int:
    active = SearchPlan.baseline()
    readiness = plan_readiness(active)
    print(f"active plan: {active.name}")
    print(f"digest: {active.digest}")
    print(f"readiness: {readiness.state}")
    for reason in readiness.reasons:
        print(f"  blocked: {reason}")
    print("cells:")
    for cell in active.cells:
        print(f"  {cell.cell_id}")
    print("rounds:")
    for index, round_ in enumerate(active.rounds):
        print(
            f"  {index}: folds={round_.folds} seeds={list(round_.seeds)} "
            f"configs={round_.configs}"
        )
    print(
        "cross block: "
        f"{active.cross_block.combinations} combinations, "
        f"{active.cross_block.additional_combinations} additional fits after reuse"
    )
    print(f"inherited cells: {[item.child.cell_id for item in active.inheritance_map]}")
    print("fit budget:")
    for record in (SearchPlan.baseline(), SearchPlan.scenario_1(), SearchPlan.scenario_2()):
        state = "active" if record.active else "inactive"
        print(f"  {record.name} ({state}): {compute_fit_count(record)} fits")
    return 0


def _run_registry_command() -> int:
    from .registry import registry_digest, render

    print(render())
    print()
    print(f"registry digest: {registry_digest()}")
    return 0


def _expected_context(expect_path: str | None) -> ExpectedContext:
    """Build the verification context from the approved sources and an optional file.

    The policy, registry digest and plan always come from the approved modules —
    never from the document being checked.  Only the inputs the registry cannot
    know (manifests, origin geometry, scoring masks) are read from ``--expect``.
    """
    from ..types import decode_json
    from .freeze import (
        ExpectedContext,
        FreezeManifests,
        FreezeViolation,
        OriginGeometry,
    )

    if expect_path is None:
        return ExpectedContext.approved()
    raw = Path(expect_path).read_bytes()
    try:
        document: object = decode_json(raw)
    except ValueError:
        raise FreezeViolation(f"expectation file {expect_path!r} is not canonical JSON") from None
    if not isinstance(document, dict):
        raise FreezeViolation("the expectation file must be a JSON object")
    allowed = {"manifests", "geometry", "masks"}
    unknown = sorted(set(document) - allowed)
    if unknown:
        raise FreezeViolation(f"the expectation file carries unknown fields {unknown}")

    manifests = None
    if "manifests" in document:
        manifests = FreezeManifests.from_dict(document["manifests"], "expect.manifests")

    geometry = None
    if "geometry" in document:
        table = document["geometry"]
        if not isinstance(table, dict):
            raise FreezeViolation("expect.geometry must be a JSON object")
        geometry = {
            str(cell_id): OriginGeometry.from_dict(value, f"expect.geometry[{cell_id}]")
            for cell_id, value in table.items()
        }

    masks = None
    if "masks" in document:
        table = document["masks"]
        if not isinstance(table, dict):
            raise FreezeViolation("expect.masks must be a JSON object")
        masks = {}
        for cell_id, value in table.items():
            if not isinstance(value, str):
                raise FreezeViolation(f"expect.masks[{cell_id}] must be a string digest")
            masks[str(cell_id)] = value

    return ExpectedContext.approved(manifests=manifests, geometry=geometry, masks=masks)


def _run_check_freeze_command(path: str, expect_path: str | None, require_real: bool) -> int:
    from .freeze import FreezeViolation, check_freeze, load_frozen, require_frozen

    try:
        record = load_frozen(path)
    except FreezeViolation as error:
        print(f"FAIL: {error}")
        return 1
    try:
        expected = _expected_context(expect_path)
    except (FreezeViolation, OSError) as error:
        print(f"FAIL: the expected context is unusable: {error}")
        return 1

    check = check_freeze(record, expected)
    print(f"freeze: {record.freeze_id}")
    print(f"digest: {record.freeze_digest}")
    print(f"cells: {len(record.cells)}")
    print(f"test-only: {'yes' if record.test_only else 'no'}")
    print(f"complete: {'yes' if record.complete else 'no'}")
    if check.unverified:
        print(f"unverified expectations: {', '.join(check.unverified)}")
    print(check.describe())
    for reason in check.reasons:
        print(f"  rejected: {reason}")
    print(
        "authorises real execution: "
        f"{'yes' if check.authorises_real_execution else 'no'}"
    )
    if not check.ok:
        return 1
    if require_real:
        try:
            require_frozen(record, expected)
        except FreezeViolation as error:
            print(f"real gate: FAIL — {error}")
            return 1
        print("real gate: PASS")
    return 0


def _run_validation_command() -> int:
    """Refuse the staged validation run until a canonical bundle is supplied.

    ``canonical_provider()`` raises ``ReadinessError`` because nothing in this
    checkout produces the bundle, so the command fails closed.  The staged runner
    (:class:`~abacus_core.tuning.runner.ProviderStagedRunner`) is implemented and
    is what will run once the bundle exists; this command still never substitutes
    a stand-in result and never fits anything.
    """
    from .providers import ReadinessError, canonical_provider, provider_readiness

    readiness = provider_readiness(None)
    try:
        canonical_provider()
    except ReadinessError as error:
        refusal = str(error)
    else:
        refusal = (
            "a canonical bundle is available, but this command has no bundle path to load "
            "it from; the staged runner is implemented and awaits that loader"
        )
    print("run-validation: refused")
    print(f"readiness: {readiness.state}")
    for reason in readiness.reasons:
        print(f"  blocked: {reason}")
    print(f"error: {refusal}")
    print("fits performed: 0")
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(list(argv) if argv is not None else sys.argv[1:])
    if arguments.command == "plan":
        return _run_plan_command()
    if arguments.command == "registry":
        return _run_registry_command()
    if arguments.command == "check-freeze":
        return _run_check_freeze_command(
            arguments.path, arguments.expect, arguments.require_real
        )
    if arguments.command == "run-validation":
        return _run_validation_command()
    parser.error(f"unknown command {arguments.command!r}")
    return 2
