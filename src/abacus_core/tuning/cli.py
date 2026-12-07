"""Explicit command modes for the tuning package.

Task 6a.1.1 shipped ``plan``: it reports the active record's digest, cells and
rounds and the fit budget each approved record implies, without acquiring data,
fitting anything or reading a stored outcome.  Task 6a.1.2 adds ``registry``,
which prints the literal approved candidate tables and their canonical digest.
Task 6a.1.3 adds ``check-freeze``, which loads a freeze document and verifies it
against the approved registry, policy and plan — plus, when ``--expect`` supplies
them, the data-dependent manifests, origin geometry and scoring masks.
``run-validation`` loads a canonical input bundle, verifies it and runs the staged
search over it, writing the per-cell selection with its trace.  It takes an
explicit ``--device``: the registered validation run is CUDA-only (DU-008) and a
default would let a CPU run produce a number that looks fine.  ``run-v2-validation``
is the DU-020 Arm 1 v2 search: it calls ``run_v2_validation`` and writes that
selection and freeze.  The v2 test period is the notebook's 6a.EXE cell, which
calls ``run_v2_test``; the validation bundle has no test folds and no Arm 4 or
Arm 5 graphs.  A command that cannot run refuses rather than printing a stand-in
result.

Importing this module has no side effects: nothing is read, printed or fitted
until ``main`` is called.  The registry and freeze modules are imported inside
their commands so the ``plan`` path keeps the lighter import surface.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from .protocol import SearchPlan, compute_fit_count, plan_readiness

if TYPE_CHECKING:
    from .bundle import LoadedBundle
    from .freeze import BenchmarkFreeze, ExpectedContext, FreezeRecord, FreezeVariant, MaseReference

__all__: tuple[str, ...] = ("main", "build_parser")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m abacus_core.tuning",
        description=(
            "Inspect the approved hyperparameter search plan and registry, verify a freeze "
            "document, and run the Arm 1 v2 validation search.  run-v2-validation fits that "
            "search.  The other commands do not fit a model, acquire data or read a stored outcome."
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
    check.add_argument(
        "--inputs",
        metavar="PATH",
        default=None,
        help=(
            "optional canonical input bundle; when supplied, every cell's recorded graph "
            "digests are compared with the bundle's own graphs, which is the check that the "
            "freeze was selected on the graphs a run will actually fit"
        ),
    )
    validation = commands.add_parser(
        "run-validation",
        help="run the DU-007 staged validation search over a verified input bundle",
        description=(
            "Load and verify a canonical input bundle, run the DU-007 staged validation "
            "search on it and write the per-cell selection with its trace.  The device is "
            "mandatory because the registered run is CUDA-only (DU-008) and a silent "
            "default would run it on the wrong one.  Nothing is frozen and no out-of-sample "
            "fit is performed."
        ),
    )
    validation.add_argument(
        "--inputs",
        metavar="PATH",
        required=True,
        help="the canonical input bundle written by the notebook's 6a.PREGATE2 cell",
    )
    validation.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        required=True,
        help="the device to fit on; there is no default, so the artefact states which one ran",
    )
    validation.add_argument(
        "--output",
        metavar="PATH",
        required=True,
        help="where to write the selection and its trace, as JSON",
    )
    validation.add_argument(
        "--screen",
        choices=("original", "power"),
        default="original",
        help="original is the v1 search; power is v1.1 (DU-015) and writes a freeze",
    )
    validation.add_argument("--v1-freeze", metavar="PATH", help="the v1 freeze v1.1 inherits heads from")
    validation.add_argument("--expect", metavar="PATH", help="the expectation file for a power-screen run")
    validation.add_argument("--mase-reference", metavar="PATH", help="the MASE reference JSON for a power-screen run")
    validation.add_argument("--freeze-out", metavar="PATH", help="where a power-screen run writes its freeze")
    validation.add_argument("--freeze-id", metavar="ID", help="the power-screen freeze identifier")
    validation.add_argument("--seconds-per-fit", type=float, help="budget seconds for one power-screen fit")
    validation.add_argument("--workers", type=int, default=4, help="workers for a power-screen run (default 4)")
    validation.add_argument(
        "--allow-unregistered-device",
        action="store_true",
        help="allow a development power-screen run that is not the registered CUDA search",
    )
    v2_validation = commands.add_parser(
        "run-v2-validation",
        help="run the DU-020 Arm 1 v2 validation search and write its selection and freeze",
        description=(
            "Load a canonical input bundle, the v1 freeze that supplies each cell's head and "
            "df floor, the expectation file and the MASE reference, then call run_v2_validation. "
            "The registered run is CUDA, uses the 40 validation folds, and refuses an existing "
            "selection or freeze path. This command does not run the test period. The test "
            "period is the notebook 6a.EXE cell with ABACUS_6A_NETWORK=v2, which calls run_v2_test. "
            "--screen power is v2.1: the same files, on a power-screen bundle, calling run_v21_validation. "
            "The v2.1 test is that notebook cell with ABACUS_6A_SCREEN=power."
        ),
    )
    v2_validation.add_argument(
        "--screen",
        choices=("original", "power"),
        default="original",
        help="original is the v2 search; power is v2.1 (DU-015)",
    )
    v2_validation.add_argument(
        "--inputs", metavar="PATH", required=True, help="the canonical validation-input bundle",
    )
    v2_validation.add_argument(
        "--v1-freeze",
        metavar="PATH",
        required=True,
        help="the v1 freeze whose selected head and df floor each v2 cell inherits",
    )
    v2_validation.add_argument(
        "--expect",
        metavar="PATH",
        required=True,
        help="the expectation file; it must carry the data manifests for this bundle",
    )
    v2_validation.add_argument(
        "--mase-reference",
        metavar="PATH",
        required=True,
        help=(
            "the MASE reference as JSON with reference_id, scale_rule, sample_start, "
            "sample_end and digest"
        ),
    )
    v2_validation.add_argument(
        "--selection",
        metavar="PATH",
        required=True,
        help="where to write the sealed v2 selection; the path must not already exist",
    )
    v2_validation.add_argument(
        "--freeze-out",
        metavar="PATH",
        required=True,
        help="where to write the v2 freeze; the path must not already exist",
    )
    v2_validation.add_argument(
        "--freeze-id", metavar="ID", required=True, help="the v2 freeze record's identifier",
    )
    v2_validation.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        required=True,
        help="the device to fit on; the registered run refuses anything but cuda",
    )
    v2_validation.add_argument(
        "--workers",
        type=int,
        default=4,
        help="spawned CUDA workers (default 4)",
    )
    v2_validation.add_argument(
        "--seconds-per-fit",
        type=float,
        help="required for --screen power; the v2.1 budget uses this instead of a timed pilot",
    )
    v2_validation.add_argument(
        "--allow-unregistered-device",
        action="store_true",
        help=(
            "allow a development run that is not the registered CUDA search; "
            "the selection is sealed as a development run"
        ),
    )
    v2_validation.add_argument(
        "--benchmark-root",
        metavar="PATH",
        default=None,
        help=(
            "recorded benchmark root whose verified freeze rows are carried into the freeze "
            "(default: ABACUS_BENCH_ROOT if set, else none)"
        ),
    )
    v2_validation.add_argument(
        "--record-dir",
        metavar="PATH",
        default=None,
        help="optional directory for durable per-job records, resume, and parent heartbeat",
    )
    freeze = commands.add_parser(
        "freeze",
        help="build a freeze record from a verified bundle and a recorded selection",
        description=(
            "Load and verify a canonical input bundle and a selection written by "
            "run-validation, then write the freeze record PR-3.12's out-of-sample run "
            "needs.  The record is verified with check_freeze before it is written, so a "
            "freeze this command produces has already passed the gate check-freeze applies. "
            "Nothing is fitted."
        ),
    )
    freeze.add_argument(
        "--inputs", metavar="PATH", required=True, help="the canonical input bundle"
    )
    freeze.add_argument(
        "--selection", metavar="PATH", required=True, help="the selection run-validation wrote"
    )
    freeze.add_argument(
        "--expect",
        metavar="PATH",
        required=True,
        help=(
            "the expectation file; it must carry the data manifests, because a freeze "
            "records the data it was selected on and this command cannot invent them"
        ),
    )
    freeze.add_argument(
        "--mase-reference",
        metavar="PATH",
        required=True,
        help=(
            "the MASE reference the selection was scored on, as JSON with reference_id, "
            "scale_rule, sample_start, sample_end and digest; a freeze records it and this "
            "command cannot invent it"
        ),
    )
    freeze.add_argument(
        "--benchmark-status",
        metavar="PATH",
        required=True,
        help=(
            "the benchmark rows as a JSON list of {benchmark_id, horizon, status, "
            "candidate_id, detail, results_digest}; an empty list records that no benchmark "
            "was evaluated, which is a first-class outcome"
        ),
    )
    freeze.add_argument(
        "--allow-cpu-selection",
        action="store_true",
        help=(
            "allow a freeze from a non-CUDA selection; DU-008 makes the registered "
            "validation run CUDA-only, so this is for a development freeze only"
        ),
    )
    freeze.add_argument("--out", metavar="PATH", required=True, help="where to write the freeze")
    freeze.add_argument(
        "--freeze-id", metavar="ID", required=True, help="the record's identifier"
    )
    writers = commands.add_parser(
        "write-freeze-inputs",
        help="write the three freeze CLI inputs from recorded digests and the harness freeze",
        description=(
            "Write --mase-reference, --expect and/or --benchmark-status files the freeze "
            "command already reads. Manifests are all five recorded digests or none; "
            "missing ones are omitted, never invented. A selected bridge row is written "
            "as not_evaluated. Nothing here builds a freeze or authorises out-of-sample."
        ),
    )
    writers.add_argument("--mase-out", metavar="PATH", default=None, help="where to write the MASE reference JSON")
    writers.add_argument(
        "--mase-digest",
        metavar="HEX",
        default=None,
        help="SHA-256 of the operator's MASE scale table; required with --mase-out",
    )
    writers.add_argument("--expect-out", metavar="PATH", default=None, help="where to write the expectation JSON")
    for field in (
        "code-digest", "data-digest", "backend-digest", "stationarity-digest", "overlap-pairs-digest",
    ):
        writers.add_argument(f"--{field}", metavar="HEX", default=None)
    writers.add_argument(
        "--benchmark-freeze",
        metavar="PATH",
        default=None,
        help="root/benchmarks/freeze.json from the harness",
    )
    writers.add_argument(
        "--benchmark-status-out",
        metavar="PATH",
        default=None,
        help="where to write the benchmark-status JSON list",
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


def expected_context(
    expect_path: str | None,
    *,
    variant: Mapping[str, object] | FreezeVariant | None = None,
    v1_freeze_path: str | None = None,
) -> ExpectedContext:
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
        return ExpectedContext.approved(variant=variant, v1_freeze_path=v1_freeze_path)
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

    return ExpectedContext.approved(
        manifests=manifests,
        geometry=geometry,
        masks=masks,
        variant=variant,
        v1_freeze_path=v1_freeze_path,
    )


def _run_check_freeze_command(
    path: str, expect_path: str | None, require_real: bool, inputs_path: str | None = None
) -> int:
    from .freeze import FreezeViolation, check_freeze, load_frozen, require_frozen

    try:
        record = load_frozen(path)
    except FreezeViolation as error:
        print(f"FAIL: {error}")
        return 1
    try:
        expected = expected_context(expect_path)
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
    if inputs_path is not None:
        # D-092: the freeze records three graph digests per cell, and they mean nothing
        # unless they are the digests of the graphs the run will fit.  This is the check
        # #202 recorded as not yet possible.
        from .bundle import BundleError, load_bundle, verify_freeze_graphs

        try:
            bundle = load_bundle(inputs_path)
        except (BundleError, OSError) as error:
            print(f"graph check: FAIL — the input bundle is unusable: {error}")
            return 1
        try:
            verify_freeze_graphs(bundle, record)
        except BundleError as error:
            print(f"graph check: FAIL — {error}")
            return 1
        print(f"graph check: PASS against {inputs_path}")
    else:
        print("graph check: not run; pass --inputs to compare the freeze's graph digests")
    if require_real:
        try:
            require_frozen(record, expected)
        except FreezeViolation as error:
            print(f"real gate: FAIL — {error}")
            return 1
        print("real gate: PASS")
    return 0


def _run_validation_command(inputs_path: str, device: str, output_path: str) -> int:
    """Run the staged validation search over a verified bundle and record the selection.

    The bundle is verified before anything is fitted: its payload digests and manifest
    are checked by ``load_bundle``, so the folds, frames, histories and graphs this run
    reads are the ones the manifest names.  The bundle's recorded ``code_digest`` is
    compared with the running tree, so a run cannot report a bundle a different tree
    built.  ``--device`` is mandatory because the registered validation run is CUDA-only
    (DU-008); a default would let a CPU run produce a number that looks fine, so a CPU
    run says so in the artefact and on stdout.  Nothing is frozen and no out-of-sample
    fit is performed — the freeze is 6a.1.3's own artefact and the OOS pass is PR-3.12's.
    """
    import json
    from datetime import datetime, timezone

    from ..experiment_contracts import ExperimentRun
    from ..model.device import cuda_determinism
    from .bundle import BundleError, code_digest, load_bundle
    from .providers import ReadinessError, canonical_provider
    from .runner import ProviderStagedRunner
    from .search import run_staged_search

    try:
        bundle = load_bundle(inputs_path)
    except (BundleError, OSError) as error:
        print(f"FAIL: the input bundle is unusable: {error}")
        return 1
    # The bundle names the tree it was built from; this run must be that tree, or the
    # selection would report inputs no checked-out source can reproduce.
    running = code_digest(Path(__file__).resolve().parents[3])
    if running != bundle.manifest.code_digest:
        print(
            "FAIL: the bundle was built from another tree: recorded "
            f"{bundle.manifest.code_digest}, running {running}"
        )
        return 1
    try:
        provider = canonical_provider(bundle.inputs)
    except ReadinessError as error:
        print(f"FAIL: the provider refused the bundle: {error}")
        return 1

    if device != "cuda":
        # DU-008 and Amendment 4 make the registered validation run CUDA-only. A CPU run
        # is legal for a smoke test, so it is allowed rather than refused, but it says so
        # here and in the artefact, and no freeze may be built from it without a decision.
        print(
            f"WARNING: device {device!r} is not the registered CUDA path (DU-008); "
            "this selection is a smoke or development run and must not become a freeze"
        )

    plan = SearchPlan.baseline()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    prereg_hash = hashlib.sha256(
        (Path(__file__).resolve().parents[3] / "docs" / "preregistration.md").read_bytes()
    ).hexdigest()
    # Recording the hash is not pinning it: without this comparison an edited
    # pre-registration produces a selection that looks registered and is not.
    frozen = ExperimentRun.FROZEN_PREREG_HASH
    if frozen is not None and prereg_hash != frozen:
        print(
            "FAIL: docs/preregistration.md is not the frozen pre-registration: "
            f"recorded {frozen}, running {prereg_hash}"
        )
        return 1
    print(f"bundle: {inputs_path}")
    print(f"content digest: {bundle.manifest.content_digest}")
    print(f"code commit: {bundle.manifest.code_commit}")
    print(f"code digest: {bundle.manifest.code_digest} (matches the running tree)")
    print(f"preregistration: {prereg_hash}")
    print(f"started: {started_at}")
    print(f"device: {device}")
    print(f"plan: {plan.name} ({plan.digest})")
    try:
        with cuda_determinism(device):
            run = run_staged_search(plan, ProviderStagedRunner(provider, device=device))
    except (RuntimeError, ValueError, AssertionError) as error:
        print(f"FAIL: the staged search did not complete: {error}")
        return 1

    document = {
        "plan_digest": run.plan_digest,
        "registry_digest": run.registry_digest,
        "device": device,
        "registered_device": device == "cuda",
        "prereg_hash": prereg_hash,
        "started_at_utc": started_at,
        "bundle": {
            "path": str(Path(inputs_path).resolve()),
            "content_digest": bundle.manifest.content_digest,
            "fold_set_digest": bundle.manifest.fold_set_digest,
            "code_digest": bundle.manifest.code_digest,
            "code_commit": bundle.manifest.code_commit,
        },
        "selections": [
            {
                "cell_id": selection.cell.cell_id,
                "horizon": int(selection.cell.horizon),
                "supervision": selection.cell.supervision,
                "candidate_id": selection.candidate_id,
                "head_id": selection.settings.head_id,
                "neural_id": selection.settings.neural_id,
                "lambda_weight": selection.settings.lambda_weight,
                "df_floor": selection.settings.df_floor,
                "loss": selection.loss,
                "trace": [
                    {
                        "candidate_id": entry.candidate_id,
                        "stage": entry.stage,
                        # An unavailable loss is written as null: a diverged candidate has
                        # no finite pooled MSE, and Infinity is not valid JSON.
                        "loss": entry.loss if math.isfinite(entry.loss) else None,
                        "complete": bool(entry.complete),
                        "eligible": bool(entry.eligible),
                    }
                    for entry in selection.trace
                ],
            }
            for selection in run.selections
        ],
    }
    # The seal covers the whole document, so an edit to any field -- the device above all
    # -- is caught by `build_freeze` rather than trusted.  The receipt is the hash of the
    # bytes just written, so it cannot live inside those bytes.
    from .freeze_build import SELECTION_SEAL_FIELD, selection_seal, write_selection_receipt

    document[SELECTION_SEAL_FIELD] = selection_seal(document)
    payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8")
    Path(output_path).write_bytes(payload)
    file_sha = write_selection_receipt(output_path, started_at)

    print("selections:")
    for selection in run.selections:
        print(
            f"  {selection.cell.cell_id}: {selection.candidate_id} "
            f"loss={selection.loss:.6g} floor={selection.settings.df_floor}"
        )
    print(f"head-screen evaluations: {run.head_screen_evaluations}")
    print(f"selection written to: {output_path}")
    print(f"selection sha256: {file_sha}")
    print(f"receipt written to: {output_path}.sha256")
    return 0


def _run_freeze_command(
    inputs_path: str,
    selection_path: str,
    expect_path: str,
    mase_path: str,
    benchmark_path: str,
    out_path: str,
    freeze_id: str,
    allow_cpu_selection: bool = False,
) -> int:
    """Build a freeze record from a verified bundle and a recorded selection.

    The record is verified with ``check_freeze`` before it is written, so a freeze this
    command produces has already passed the gate ``check-freeze`` applies.  It fits
    nothing and reads no provider data.
    """
    import json

    from .bundle import BundleError, load_bundle
    from .freeze import BenchmarkFreeze, FreezeViolation, MaseReference, write_freeze
    from .freeze_build import FreezeBuildError, build_freeze

    def load(path: str, what: str) -> object:
        try:
            return json.loads(Path(path).read_bytes())
        except (OSError, ValueError) as error:
            raise FreezeBuildError(f"the {what} is unreadable: {error}") from error

    try:
        bundle = load_bundle(inputs_path)
    except (BundleError, OSError) as error:
        print(f"FAIL: the input bundle is unusable: {error}")
        return 1
    try:
        selection = load(selection_path, "selection")
        if not isinstance(selection, dict):
            raise FreezeBuildError("the selection must be a JSON object")
        reference = load(mase_path, "MASE reference")
        if not isinstance(reference, dict):
            raise FreezeBuildError("the MASE reference must be a JSON object")
        rows = load(benchmark_path, "benchmark status")
        if not isinstance(rows, list):
            raise FreezeBuildError("the benchmark status must be a JSON list")
        expected = expected_context(expect_path)
        record = build_freeze(
            bundle,
            selection,
            expected,
            freeze_id=freeze_id,
            allow_unregistered_device=allow_cpu_selection,
            mase_reference=MaseReference(
                reference_id=str(reference["reference_id"]),
                scale_rule=str(reference["scale_rule"]),
                sample_start=str(reference["sample_start"]),
                sample_end=str(reference["sample_end"]),
                digest=str(reference["digest"]),
            ),
            benchmarks=tuple(
                BenchmarkFreeze(
                    benchmark_id=str(row["benchmark_id"]),
                    horizon=int(row["horizon"]),
                    status=row["status"],
                    candidate_id=None if row.get("candidate_id") is None else str(row["candidate_id"]),
                    detail=str(row["detail"]),
                    results_digest=(
                        None if row.get("results_digest") is None else str(row["results_digest"])
                    ),
                )
                for row in rows
            ),
            selection_path=selection_path,
        )
    except (FreezeBuildError, FreezeViolation, KeyError, TypeError, ValueError) as error:
        print(f"FAIL: {error}")
        return 1
    try:
        digest = write_freeze(record, out_path)
    except FreezeViolation as error:
        print(f"FAIL: {error}")
        return 1

    print(f"freeze: {record.freeze_id}")
    print(f"digest: {digest}")
    print(f"selection sha256: {record.selection_sha256}")
    print(f"selection started: {record.selection_started_at_utc}")
    print(f"cells: {len(record.cells)}")
    print(f"benchmarks: {len(record.benchmarks)}")
    print(f"test-only: {'yes' if record.test_only else 'no'}")
    print(f"complete: {'yes' if record.complete else 'no'}")
    for cell in record.cells:
        print(
            f"  {cell.cell.cell_id}: {cell.selected_candidate_id} "
            f"floor={cell.selected.df_floor} folds={len(cell.folds)}"
        )
    print(f"written to: {out_path}")
    return 0


def _run_write_freeze_inputs_command(arguments: argparse.Namespace) -> int:
    """Write the freeze CLI's three input files from recorded values. Does not freeze."""
    from .freeze_build import (
        FreezeBuildError,
        approved_mase_reference,
        assemble_expect,
        benchmark_status_from_harness,
        write_freeze_input,
    )

    wrote: list[str] = []
    try:
        if arguments.mase_out is not None:
            if arguments.mase_digest is None:
                raise FreezeBuildError("--mase-out requires --mase-digest")
            write_freeze_input(arguments.mase_out, approved_mase_reference(digest=arguments.mase_digest).to_dict())
            wrote.append(f"mase-reference: {arguments.mase_out}")
        manifests = {
            "code_digest": arguments.code_digest,
            "data_digest": arguments.data_digest,
            "backend_digest": arguments.backend_digest,
            "stationarity_digest": arguments.stationarity_digest,
            "overlap_pairs_digest": arguments.overlap_pairs_digest,
        }
        supplied = {name: value for name, value in manifests.items() if value is not None}
        if arguments.expect_out is not None:
            write_freeze_input(
                arguments.expect_out,
                assemble_expect(manifests=supplied or None),
            )
            wrote.append(f"expect: {arguments.expect_out}")
        if arguments.benchmark_status_out is not None:
            if arguments.benchmark_freeze is None:
                raise FreezeBuildError("--benchmark-status-out requires --benchmark-freeze")
            from ..model.artefacts import read_benchmark_freeze

            freeze_path = Path(arguments.benchmark_freeze)
            if freeze_path.name != "freeze.json" or freeze_path.parent.name != "benchmarks":
                raise FreezeBuildError("--benchmark-freeze must be a path ending in benchmarks/freeze.json")
            stored = read_benchmark_freeze(freeze_path.parent.parent)
            write_freeze_input(
                arguments.benchmark_status_out,
                list(benchmark_status_from_harness(stored.configs)),
            )
            wrote.append(f"benchmark-status: {arguments.benchmark_status_out}")
    except (FreezeBuildError, OSError, ValueError) as error:
        print(f"FAIL: {error}")
        return 1
    if not wrote:
        print("FAIL: name at least one of --mase-out, --expect-out, --benchmark-status-out")
        return 1
    for line in wrote:
        print(f"wrote {line}")
    return 0


def _load_mase(path: str) -> MaseReference:
    import json

    from .freeze import FreezeViolation, MaseReference

    reference = json.loads(Path(path).read_bytes())
    if not isinstance(reference, dict):
        raise FreezeViolation("the MASE reference must be a JSON object")
    return MaseReference(
        reference_id=str(reference["reference_id"]),
        scale_rule=str(reference["scale_rule"]),
        sample_start=str(reference["sample_start"]),
        sample_end=str(reference["sample_end"]),
        digest=str(reference["digest"]),
    )


def _run_v11_validation_command(arguments: argparse.Namespace) -> int:
    """v1.1: the v1 search on the power screen. Writes the selection and the freeze."""
    from ..experiment_contracts import ContractViolation
    from .bundle import BundleError, load_bundle
    from .freeze import FreezeViolation, load_frozen
    from .power_launch import run_v11_validation
    from .power_registry import SCREEN_POLICY, build_v11_registry
    from .providers import canonical_provider
    from .v2_registry import cell_settings_from_v1_cells

    required = ("v1_freeze", "expect", "mase_reference", "freeze_out", "freeze_id", "seconds_per_fit")
    missing = [name for name in required if getattr(arguments, name) is None]
    if missing:
        print("FAIL: --screen power needs " + ", ".join("--" + name.replace("_", "-") for name in missing))
        return 1
    try:
        bundle = load_bundle(arguments.inputs)
    except (BundleError, OSError) as error:
        print(f"FAIL: the input bundle is unusable: {error}")
        return 1
    try:
        mase = _load_mase(arguments.mase_reference)
        v1 = load_frozen(arguments.v1_freeze)
        settings = cell_settings_from_v1_cells(v1.cells)
        registry = build_v11_registry({key: head for key, (head, _floor) in settings.items()})
        expected = expected_context(
            arguments.expect,
            variant={"network": "v1", "screen": "power", "screen_policy": dict(SCREEN_POLICY)},
            v1_freeze_path=arguments.v1_freeze,
        )
        print(f"bundle: {arguments.inputs}")
        print("screen: power")
        print(f"device: {arguments.device}")
        print(f"workers: {arguments.workers}")
        run_v11_validation(
            canonical_provider(bundle.inputs),
            registry,
            seconds_per_fit=arguments.seconds_per_fit,
            workers=arguments.workers,
            device=arguments.device,
            selection_path=arguments.output,
            freeze_path=arguments.freeze_out,
            freeze_id=arguments.freeze_id,
            expected=expected,
            mase_reference=mase,
            bundle=bundle,
            allow_unregistered_device=arguments.allow_unregistered_device,
        )
    except (
        ContractViolation, FreezeViolation, BundleError, OSError, KeyError, TypeError, ValueError,
    ) as error:
        print(f"FAIL: {error}")
        return 1
    print(f"selection written to: {arguments.output}")
    print(f"freeze written to: {arguments.freeze_out}")
    return 0


def _resolve_benchmark_root(raw: str | None) -> Path | None:
    if raw is not None:
        if not raw.strip():
            raise ValueError("--benchmark-root must be a non-empty path")
        return Path(raw)
    env = os.environ.get("ABACUS_BENCH_ROOT")
    if env is None:
        return None
    if not env.strip():
        raise ValueError("ABACUS_BENCH_ROOT is set but empty")
    return Path(env)


def _benchmarks_for_validation(
    raw_root: str | None, bundle: LoadedBundle, v1_freeze: FreezeRecord,
) -> tuple[BenchmarkFreeze, ...]:
    bench_root = _resolve_benchmark_root(raw_root)
    if bench_root is None:
        return ()
    from ..recorded_benchmarks import (
        RecordedBenchmarkError,
        load_recorded_benchmark_freeze,
        validation_target_digest,
    )

    benchmarks = load_recorded_benchmark_freeze(
        bench_root,
        target_digest=validation_target_digest(bundle),
        tuning_freeze=v1_freeze,
    )
    if benchmarks != tuple(v1_freeze.benchmarks):
        raise RecordedBenchmarkError(
            f"recorded benchmark freeze at {bench_root} does not match the v1 freeze's benchmark rows"
        )
    return benchmarks


def _run_v21_validation_command(arguments: argparse.Namespace) -> int:
    """v2.1: the v2 search on the power screen. Writes the selection and the freeze."""
    from ..experiment_contracts import ContractViolation
    from .bundle import BundleError, load_bundle
    from .freeze import FreezeViolation, load_frozen
    from .power_launch import run_v21_validation
    from .power_registry import SCREEN_POLICY, build_v21_registry
    from .providers import canonical_provider
    from .v2_registry import NETWORK_POLICY, cell_settings_from_v1_cells

    if arguments.seconds_per_fit is None:
        print("FAIL: --screen power needs --seconds-per-fit")
        return 1
    try:
        bundle = load_bundle(arguments.inputs)
    except (BundleError, OSError) as error:
        print(f"FAIL: the input bundle is unusable: {error}")
        return 1
    try:
        mase = _load_mase(arguments.mase_reference)
        v1 = load_frozen(arguments.v1_freeze)
        settings = cell_settings_from_v1_cells(v1.cells)
        registry = build_v21_registry(settings)
        expected = expected_context(
            arguments.expect,
            variant={
                "network": "v2",
                "network_policy": dict(NETWORK_POLICY),
                "screen": "power",
                "screen_policy": dict(SCREEN_POLICY),
            },
            v1_freeze_path=arguments.v1_freeze,
        )
        benchmarks = _benchmarks_for_validation(arguments.benchmark_root, bundle, v1)
        print(f"bundle: {arguments.inputs}")
        print("screen: power")
        print(f"device: {arguments.device}")
        print(f"workers: {arguments.workers}")
        run_v21_validation(
            canonical_provider(bundle.inputs),
            registry,
            seconds_per_fit=arguments.seconds_per_fit,
            workers=arguments.workers,
            device=arguments.device,
            selection_path=arguments.selection,
            freeze_path=arguments.freeze_out,
            freeze_id=arguments.freeze_id,
            expected=expected,
            mase_reference=mase,
            bundle=bundle,
            benchmarks=benchmarks,
            allow_unregistered_device=arguments.allow_unregistered_device,
            record_dir=arguments.record_dir,
        )
    except (
        ContractViolation, FreezeViolation, BundleError, OSError, KeyError, TypeError, ValueError,
    ) as error:
        print(f"FAIL: {error}")
        return 1
    print(f"selection written to: {arguments.selection}")
    print(f"freeze written to: {arguments.freeze_out}")
    return 0


def _run_v2_validation_command(arguments: argparse.Namespace) -> int:
    """Run the Arm 1 v2 validation search and write its selection and freeze.

    The bundle, the v1 freeze, the expectation file and the MASE reference are
    the caller's. ``run_v2_validation`` refuses a CPU device, a short fold set,
    a changed pre-registration, and an existing selection or freeze path unless
    ``--allow-unregistered-device`` marks a development run. ``--screen power``
    calls ``run_v21_validation`` instead. This does not fit the test period.
    """
    from ..experiment_contracts import ContractViolation
    from .bundle import BundleError, load_bundle
    from .freeze import FreezeViolation, load_frozen
    from .v2_launch import run_v2_validation
    from .v2_registry import NETWORK_POLICY, build_v2_registry, cell_settings_from_v1_cells

    if arguments.screen == "power":
        return _run_v21_validation_command(arguments)
    if arguments.seconds_per_fit is not None:
        print("FAIL: --seconds-per-fit is only used with --screen power")
        return 1
    try:
        bundle = load_bundle(arguments.inputs)
    except (BundleError, OSError) as error:
        print(f"FAIL: the input bundle is unusable: {error}")
        return 1
    try:
        mase = _load_mase(arguments.mase_reference)
        v1 = load_frozen(arguments.v1_freeze)
        registry = build_v2_registry(cell_settings_from_v1_cells(v1.cells))
        expected = expected_context(
            arguments.expect,
            variant={"network": "v2", "network_policy": dict(NETWORK_POLICY)},
            v1_freeze_path=arguments.v1_freeze,
        )
        benchmarks = _benchmarks_for_validation(arguments.benchmark_root, bundle, v1)
        print(f"bundle: {arguments.inputs}")
        print(f"v1 freeze: {arguments.v1_freeze}")
        print(f"device: {arguments.device}")
        print(f"workers: {arguments.workers}")
        selection = run_v2_validation(
            registry,
            selection_path=arguments.selection,
            freeze_path=arguments.freeze_out,
            freeze_id=arguments.freeze_id,
            bundle=bundle,
            expected=expected,
            mase_reference=mase,
            workers=arguments.workers,
            device=arguments.device,
            benchmarks=benchmarks,
            allow_unregistered_device=arguments.allow_unregistered_device,
            record_dir=arguments.record_dir,
        )
    except (
        ContractViolation, FreezeViolation, BundleError, OSError, KeyError, TypeError, ValueError,
    ) as error:
        print(f"FAIL: {error}")
        return 1
    print(f"selection written to: {arguments.selection}")
    print(f"freeze written to: {arguments.freeze_out}")
    print(f"development run: {'yes' if selection.development_run else 'no'}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(list(argv) if argv is not None else sys.argv[1:])
    if arguments.command == "plan":
        return _run_plan_command()
    if arguments.command == "registry":
        return _run_registry_command()
    if arguments.command == "check-freeze":
        return _run_check_freeze_command(
            arguments.path, arguments.expect, arguments.require_real, arguments.inputs
        )
    if arguments.command == "run-validation":
        if arguments.screen == "power":
            return _run_v11_validation_command(arguments)
        unused = [
            name for name in ("v1_freeze", "expect", "mase_reference", "freeze_out", "freeze_id", "seconds_per_fit")
            if getattr(arguments, name) is not None
        ]
        if unused or arguments.allow_unregistered_device:
            print("FAIL: those options belong to --screen power")
            return 1
        return _run_validation_command(arguments.inputs, arguments.device, arguments.output)
    if arguments.command == "run-v2-validation":
        return _run_v2_validation_command(arguments)
    if arguments.command == "freeze":
        return _run_freeze_command(
            arguments.inputs,
            arguments.selection,
            arguments.expect,
            arguments.mase_reference,
            arguments.benchmark_status,
            arguments.out,
            arguments.freeze_id,
            arguments.allow_cpu_selection,
        )
    if arguments.command == "write-freeze-inputs":
        return _run_write_freeze_inputs_command(arguments)
    parser.error(f"unknown command {arguments.command!r}")
    return 2
