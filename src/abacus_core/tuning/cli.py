"""Explicit command modes for the tuning package.

Task 6a.1.1 shipped ``plan``: it reports the active record's digest, cells and
rounds and the fit budget each approved record implies, without acquiring data,
fitting anything or reading a stored outcome.  Task 6a.1.2 adds ``registry``,
which prints the literal approved candidate tables and their canonical digest.
``run-validation`` and the rest arrive with the stages that can actually execute
them; a command that cannot run must refuse rather than print a stand-in result.

Importing this module has no side effects: nothing is read, printed or fitted
until ``main`` is called.  The registry is imported inside its command so the
``plan`` path keeps the lighter import surface.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import sys

from .protocol import SearchPlan, compute_fit_count, plan_readiness

__all__: tuple[str, ...] = ("main", "build_parser")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m abacus_core.tuning",
        description=(
            "Inspect the approved hyperparameter search plan and registry. "
            "No command in this stage fits a model or reads a stored outcome."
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(list(argv) if argv is not None else sys.argv[1:])
    if arguments.command == "plan":
        return _run_plan_command()
    if arguments.command == "registry":
        return _run_registry_command()
    parser.error(f"unknown command {arguments.command!r}")
    return 2
