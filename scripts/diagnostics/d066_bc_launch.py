"""Standard-library host launcher for Amendment A Wave B+C leak-down runs.

Runs on the bare host (Python 3.12 stdlib only, no third-party imports). Derives live git
origin/main and HEAD commits, Docker image ID, and file SHA-256 digests for the amended plan,
generator, paired helper, B+C runner, tests, and launcher; snapshots executed sources privately
in VAULT; and invokes the pinned container image by content-addressed ``image_id`` with the plan
bind-mounted read-only.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE = "abacus-v5-contract-check"
DEFAULT_KINDS = ("noise", "signal", "strong")
DEFAULT_PHASE_B_KINDS = ("noise", "strong")
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
CONTAINER_PLAN_PATH = "/plan/amendment-plan.md"
CONTAINER_PAIRED_MANIFEST = "/paired-ref/paired-manifest.json"
CONTAINER_PAIRED_CSV = "/paired-ref/paired.csv"
CONTAINER_PAIRED_PREDICTIONS = "/paired-ref/paired-predictions.npz"
PINNED_PAIRED_MANIFEST_SHA256 = "d742c6f4e409043171d1e237468372e73fd2d0d106d7ce250a0cd11903235e1f"

_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
_IMAGE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _default_snapshot_dir() -> Path:
    vault_root = Path(os.environ.get("VAULT_ROOT", str(Path.home() / "work" / "VAULT")))
    return vault_root / "reviews" / "abacus" / "d066-bc-snapshots"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_cmd(argv: Sequence[str], *, cwd: Path) -> str:
    proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"command {list(argv)!r} failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout.strip()


@dataclass(frozen=True)
class BCHostLaunchPlan:
    project_root: str
    plan_file: str
    snapshot_dir: str
    image: str
    image_id: str
    base_commit: str
    head_commit: str
    code_commit: str
    plan_sha256: str
    generator_sha256: str
    paired_sha256: str
    runner_sha256: str
    test_sha256: str
    launcher_sha256: str
    paired_manifest_sha256: str
    paired_csv_sha256: str
    paired_predictions_sha256: str
    pinned_paired_manifest_sha256: str
    kinds: tuple[str, ...]
    phase_b_kinds: tuple[str, ...]
    seeds: tuple[int, ...]
    docker_argv: tuple[str, ...]


@dataclass(frozen=True)
class BCHostLaunchOptions:
    project_root: Path = PROJECT
    snapshot_dir: Path | None = None
    image: str = DEFAULT_IMAGE
    kinds: tuple[str, ...] = DEFAULT_KINDS
    phase_b_kinds: tuple[str, ...] = DEFAULT_PHASE_B_KINDS
    seeds: tuple[int, ...] = DEFAULT_SEEDS


DEFAULT_LAUNCH_OPTIONS = BCHostLaunchOptions()


def _verify_pinned_paired_artifacts(
    paired_man_path: Path,
    paired_csv_path: Path,
    paired_npz_path: Path,
) -> tuple[str, str, str]:
    p_man_sha = _file_sha256(paired_man_path)
    if p_man_sha != PINNED_PAIRED_MANIFEST_SHA256:
        raise ValueError(
            f"paired-manifest.json SHA-256 does not match pinned Wave A-prime manifest: "
            f"actual={p_man_sha} != pinned={PINNED_PAIRED_MANIFEST_SHA256}",
        )
    p_csv_sha = _file_sha256(paired_csv_path)
    p_npz_sha = _file_sha256(paired_npz_path)
    manifest = json.loads(paired_man_path.read_text())
    if manifest.get("status") != "complete":
        raise ValueError(f"pinned paired manifest must be complete, got {manifest.get('status')!r}")
    out_sha = manifest.get("output_sha256", {})
    if out_sha.get("paired_csv") != p_csv_sha:
        raise ValueError("paired.csv SHA-256 disagrees with pinned paired-manifest.json")
    if out_sha.get("paired_predictions_npz") != p_npz_sha:
        raise ValueError("paired-predictions.npz SHA-256 disagrees with pinned paired-manifest.json")
    return p_man_sha, p_csv_sha, p_npz_sha


def derive_host_launch_plan(
    plan_file: Path,
    options: BCHostLaunchOptions = DEFAULT_LAUNCH_OPTIONS,
) -> BCHostLaunchPlan:
    """Derive live host git, Docker image ID, and source/plan digests and build pinned docker argv."""
    resolved_root = options.project_root.resolve()
    resolved_plan = plan_file.resolve()
    if not resolved_plan.is_file():
        raise FileNotFoundError(f"plan file missing: {resolved_plan}")
    resolved_snap = (_default_snapshot_dir() if options.snapshot_dir is None else options.snapshot_dir).resolve()

    gen_path = resolved_root / "scripts" / "diagnostics" / "d066_synthetic.py"
    paired_path = resolved_root / "scripts" / "diagnostics" / "d066_paired.py"
    run_path = resolved_root / "scripts" / "diagnostics" / "d066_leakdown.py"
    test_path = resolved_root / "tests" / "tooling" / "test_d066_leakdown_bc.py"
    launch_path = Path(__file__).resolve()
    ver_dir = resolved_root / "verification" / "d066-leakdown"
    paired_man_path = ver_dir / "paired-manifest.json"
    paired_csv_path = ver_dir / "paired.csv"
    paired_npz_path = ver_dir / "paired-predictions.npz"
    for path in (gen_path, paired_path, run_path, test_path, launch_path, paired_man_path, paired_csv_path, paired_npz_path):
        if not path.is_file():
            raise FileNotFoundError(f"required file missing: {path}")

    base_commit = _run_cmd(["git", "rev-parse", "origin/main"], cwd=resolved_root)
    head_commit = _run_cmd(["git", "rev-parse", "HEAD"], cwd=resolved_root)
    if not _COMMIT_RE.match(base_commit) or not _COMMIT_RE.match(head_commit):
        raise ValueError(f"unexpected git SHA output: base={base_commit!r}, head={head_commit!r}")
    dirty = bool(_run_cmd(["git", "status", "--porcelain"], cwd=resolved_root))
    code_commit = f"uncommitted working tree on {head_commit}" if dirty else head_commit

    image_id = _run_cmd(["docker", "image", "inspect", "--format", "{{.Id}}", options.image], cwd=resolved_root)
    if not _IMAGE_ID_RE.match(image_id):
        raise ValueError(f"unexpected docker image ID for {options.image!r}: {image_id!r}")

    plan_sha = _file_sha256(resolved_plan)
    gen_sha = _file_sha256(gen_path)
    paired_sha = _file_sha256(paired_path)
    run_sha = _file_sha256(run_path)
    test_sha = _file_sha256(test_path)
    launch_sha = _file_sha256(launch_path)
    p_man_sha, p_csv_sha, p_npz_sha = _verify_pinned_paired_artifacts(paired_man_path, paired_csv_path, paired_npz_path)
    for sha in (plan_sha, gen_sha, paired_sha, run_sha, test_sha, launch_sha, p_man_sha, p_csv_sha, p_npz_sha):
        if not _HEX64_RE.match(sha):
            raise ValueError(f"invalid SHA-256 digest: {sha!r}")

    docker_argv = (
        "docker", "run", "--rm",
        "--mount", f"type=bind,source={resolved_root},target=/work",
        "--mount", f"type=bind,source={resolved_plan},target={CONTAINER_PLAN_PATH},readonly",
        "--mount", f"type=bind,source={paired_man_path},target={CONTAINER_PAIRED_MANIFEST},readonly",
        "--mount", f"type=bind,source={paired_csv_path},target={CONTAINER_PAIRED_CSV},readonly",
        "--mount", f"type=bind,source={paired_npz_path},target={CONTAINER_PAIRED_PREDICTIONS},readonly",
        "-w", "/work",
        image_id,
        "python", "-B", "scripts/diagnostics/d066_leakdown.py",
        "--kinds", *options.kinds,
        "--phase-b-kinds", *options.phase_b_kinds,
        "--seeds", *(str(s) for s in options.seeds),
        "--base-commit", base_commit,
        "--head-commit", head_commit,
        "--code-commit", code_commit,
        "--image", options.image,
        "--image-id", image_id,
        "--plan-file", CONTAINER_PLAN_PATH,
        "--plan-sha256", plan_sha,
        "--expected-generator-sha256", gen_sha,
        "--expected-runner-sha256", run_sha,
        "--expected-test-sha256", test_sha,
        "--paired-manifest", CONTAINER_PAIRED_MANIFEST,
        "--paired-csv", CONTAINER_PAIRED_CSV,
        "--paired-predictions", CONTAINER_PAIRED_PREDICTIONS,
        "--expected-paired-manifest-sha256", p_man_sha,
        "--expected-paired-csv-sha256", p_csv_sha,
        "--expected-paired-predictions-sha256", p_npz_sha,
        "--expected-paired-helper-sha256", paired_sha,
    )
    return BCHostLaunchPlan(
        project_root=str(resolved_root),
        plan_file=str(resolved_plan),
        snapshot_dir=str(resolved_snap),
        image=options.image,
        image_id=image_id,
        base_commit=base_commit,
        head_commit=head_commit,
        code_commit=code_commit,
        plan_sha256=plan_sha,
        generator_sha256=gen_sha,
        paired_sha256=paired_sha,
        runner_sha256=run_sha,
        test_sha256=test_sha,
        launcher_sha256=launch_sha,
        paired_manifest_sha256=p_man_sha,
        paired_csv_sha256=p_csv_sha,
        paired_predictions_sha256=p_npz_sha,
        pinned_paired_manifest_sha256=PINNED_PAIRED_MANIFEST_SHA256,
        kinds=options.kinds,
        phase_b_kinds=options.phase_b_kinds,
        seeds=options.seeds,
        docker_argv=docker_argv,
    )


def snapshot_executed_sources(plan: BCHostLaunchPlan) -> dict[str, str]:
    """Copy exact executed generator, paired helper, B+C runner, test, and launcher sources into VAULT."""
    root = Path(plan.project_root)
    snap_dir = Path(plan.snapshot_dir)
    if snap_dir.is_relative_to(root):
        raise ValueError(f"refusing to write private snapshots inside the repository: {snap_dir}")
    snap_dir.mkdir(parents=True, exist_ok=True)
    sources = (
        ("generator", root / "scripts" / "diagnostics" / "d066_synthetic.py", plan.generator_sha256),
        ("paired", root / "scripts" / "diagnostics" / "d066_paired.py", plan.paired_sha256),
        ("runner", root / "scripts" / "diagnostics" / "d066_leakdown.py", plan.runner_sha256),
        ("test", root / "tests" / "tooling" / "test_d066_leakdown_bc.py", plan.test_sha256),
        ("launcher", Path(__file__).resolve(), plan.launcher_sha256),
    )
    written: dict[str, str] = {}
    for label, src, expected_sha in sources:
        dest = snap_dir / f"{src.stem}.executed-{expected_sha[:8]}{src.suffix}"
        shutil.copyfile(src, dest)
        actual_sha = _file_sha256(dest)
        if actual_sha != expected_sha:
            raise RuntimeError(f"snapshot verification mismatch for {label}: {actual_sha} != {expected_sha}")
        written[label] = str(dest)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stdlib host launcher for Amendment A Wave B+C leak-down runs",
        allow_abbrev=False,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Derive live provenance and print JSON launch plan only")
    mode.add_argument("--execute", action="store_true", help="Snapshot executed sources and launch pinned container")
    parser.add_argument("--plan-file", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    parser.add_argument("--snapshot-dir", type=Path, default=None)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--kinds", nargs="+", default=list(DEFAULT_KINDS))
    parser.add_argument("--phase-b-kinds", nargs="+", default=list(DEFAULT_PHASE_B_KINDS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    args = parser.parse_args(argv)

    plan = derive_host_launch_plan(
        args.plan_file,
        BCHostLaunchOptions(
            project_root=args.project_root,
            snapshot_dir=args.snapshot_dir,
            image=args.image,
            kinds=tuple(args.kinds),
            phase_b_kinds=tuple(args.phase_b_kinds),
            seeds=tuple(args.seeds),
        ),
    )
    if args.dry_run:
        sys.stdout.write(json.dumps(asdict(plan), indent=2) + "\n")
        return 0

    snapshots = snapshot_executed_sources(plan)
    sys.stdout.write(json.dumps({"snapshots": snapshots, "docker_argv": list(plan.docker_argv)}, indent=2) + "\n")
    sys.stdout.flush()
    proc = subprocess.run(plan.docker_argv, cwd=plan.project_root, check=False)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
