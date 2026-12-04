"""Standard-library host launcher for Amendment A Wave D learnability runs.

Runs on the bare host (Python 3.12 stdlib only, zero third-party imports). Derives live git
origin/main and HEAD commits, Docker image ID, and file SHA-256 digests for the amended plan,
d066_synthetic, d066_paired, d066_leakdown, d066_learnability (new generator + D runner),
Wave D tests, and launcher; verifies independently pinned Wave A-prime and Wave B+C baseline
manifests and their outputs; verifies a parent-created VAULT approved launch receipt
(``--approved-receipt``) against every live digest before snapshotting or launching Docker;
snapshots exact executed plan bytes, approved receipt, and sources privately in VAULT; and
invokes the pinned container image by content-addressed ``image_id`` with read-only mounts.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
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
DEFAULT_CONDITIONS = ("noise", "strong")
DEFAULT_TRAIN_SIZES = (109, 218, 436)
DEFAULT_NUISANCE_COUNTS = (29, 5)
DEFAULT_NUISANCE_REGIMES = ("iid", "persistent_correlated")
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_MASTER_TRAIN_SIZE = 436
DEFAULT_N_TEST = 500

CONTAINER_PLAN_PATH = "/plan/amendment-plan.md"
CONTAINER_RECEIPT_PATH = "/plan/approved-receipt.json"
CONTAINER_REF_DIR = "/baseline-ref"
PINNED_PAIRED_MANIFEST_SHA256 = "d742c6f4e409043171d1e237468372e73fd2d0d106d7ce250a0cd11903235e1f"
PINNED_BC_MANIFEST_SHA256 = "cde7f8ecf79b54e190ab83271444ef739a75973d7a85719f7ff560dfbecc0a0a"

_BASELINE_FILES = (
    "paired-manifest.json",
    "paired.csv",
    "paired-predictions.npz",
    "bc-manifest.json",
    "stages.csv",
    "decomposition.csv",
    "dynamics.csv",
    "bc-predictions.npz",
)
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
_IMAGE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _default_snapshot_dir() -> Path:
    vault_root = Path(os.environ.get("VAULT_ROOT", str(Path.home() / "work" / "VAULT")))
    return vault_root / "reviews" / "abacus" / "d066-d-snapshots"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_cmd(argv: Sequence[str], *, cwd: Path) -> str:
    proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"command {list(argv)!r} failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout.strip()


@dataclass(frozen=True)
class DHostLaunchPlan:
    project_root: str
    plan_file: str
    snapshot_dir: str
    approved_receipt: str
    approved_receipt_sha256: str
    approved_receipt_verified: bool
    image: str
    image_id: str
    base_commit: str
    head_commit: str
    code_commit: str
    plan_sha256: str
    synthetic_sha256: str
    paired_sha256: str
    bc_leakdown_sha256: str
    learnability_sha256: str
    test_sha256: str
    launcher_sha256: str
    paired_manifest_sha256: str
    bc_manifest_sha256: str
    pinned_paired_manifest_sha256: str
    pinned_bc_manifest_sha256: str
    conditions: tuple[str, ...]
    train_sizes: tuple[int, ...]
    nuisance_counts: tuple[int, ...]
    nuisance_regimes: tuple[str, ...]
    seeds: tuple[int, ...]
    master_train_size: int
    n_test: int
    docker_argv: tuple[str, ...]


@dataclass(frozen=True)
class DHostLaunchOptions:
    project_root: Path = PROJECT
    snapshot_dir: Path | None = None
    image: str = DEFAULT_IMAGE
    conditions: tuple[str, ...] = DEFAULT_CONDITIONS
    train_sizes: tuple[int, ...] = DEFAULT_TRAIN_SIZES
    nuisance_counts: tuple[int, ...] = DEFAULT_NUISANCE_COUNTS
    nuisance_regimes: tuple[str, ...] = DEFAULT_NUISANCE_REGIMES
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    master_train_size: int = DEFAULT_MASTER_TRAIN_SIZE
    n_test: int = DEFAULT_N_TEST


DEFAULT_LAUNCH_OPTIONS = DHostLaunchOptions()


def _is_canonical_options(options: DHostLaunchOptions) -> bool:
    return (
        set(options.conditions) == set(DEFAULT_CONDITIONS)
        and len(options.conditions) == len(DEFAULT_CONDITIONS)
        and set(options.train_sizes) == set(DEFAULT_TRAIN_SIZES)
        and len(options.train_sizes) == len(DEFAULT_TRAIN_SIZES)
        and set(options.nuisance_counts) == set(DEFAULT_NUISANCE_COUNTS)
        and len(options.nuisance_counts) == len(DEFAULT_NUISANCE_COUNTS)
        and set(options.nuisance_regimes) == set(DEFAULT_NUISANCE_REGIMES)
        and len(options.nuisance_regimes) == len(DEFAULT_NUISANCE_REGIMES)
        and set(options.seeds) == set(DEFAULT_SEEDS)
        and len(options.seeds) == len(DEFAULT_SEEDS)
        and options.master_train_size == DEFAULT_MASTER_TRAIN_SIZE
        and options.n_test == DEFAULT_N_TEST
    )


def _verify_pinned_manifest(
    label: str,
    manifest_path: Path,
    pinned_sha: str,
    expected_outputs: Sequence[tuple[str, Path]],
) -> str:
    actual_sha = _file_sha256(manifest_path)
    if actual_sha != pinned_sha:
        raise ValueError(
            f"{label} SHA-256 does not match pinned manifest: actual={actual_sha} != pinned={pinned_sha}",
        )
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete":
        raise ValueError(f"pinned {label} must be complete, got {manifest.get('status')!r}")
    out_sha = manifest.get("output_sha256", {})
    for key, path in expected_outputs:
        if out_sha.get(key) != _file_sha256(path):
            raise ValueError(f"{path.name} SHA-256 disagrees with pinned {label}")
    return actual_sha


def _verify_pinned_baselines(ver_dir: Path) -> tuple[str, str]:
    p_sha = _verify_pinned_manifest(
        "paired-manifest.json",
        ver_dir / "paired-manifest.json",
        PINNED_PAIRED_MANIFEST_SHA256,
        (("paired_csv", ver_dir / "paired.csv"), ("paired_predictions_npz", ver_dir / "paired-predictions.npz")),
    )
    bc_sha = _verify_pinned_manifest(
        "bc-manifest.json",
        ver_dir / "bc-manifest.json",
        PINNED_BC_MANIFEST_SHA256,
        (
            ("stages_csv", ver_dir / "stages.csv"),
            ("decomposition_csv", ver_dir / "decomposition.csv"),
            ("dynamics_csv", ver_dir / "dynamics.csv"),
            ("bc_predictions_npz", ver_dir / "bc-predictions.npz"),
        ),
    )
    return p_sha, bc_sha


def _verify_host_approved_receipt(
    receipt_path: Path,
    resolved_root: Path,
    expected_digests: Mapping[str, str],
) -> tuple[str, str]:
    resolved_receipt = receipt_path.resolve()
    if resolved_receipt.is_relative_to(resolved_root):
        raise ValueError(f"approved receipt must live outside the repository: {resolved_receipt}")
    if not resolved_receipt.is_file():
        raise FileNotFoundError(f"approved receipt missing: {resolved_receipt}")
    receipt_sha = _file_sha256(resolved_receipt)
    parsed = json.loads(resolved_receipt.read_text())
    if not isinstance(parsed, Mapping):
        raise TypeError("approved receipt must be a JSON object")
    if parsed.get("wave") != "D" or parsed.get("status") != "approved":
        raise ValueError(
            f"approved receipt must have wave='D' and status='approved', got "
            f"wave={parsed.get('wave')!r}, status={parsed.get('status')!r}",
        )
    for key, live_val in expected_digests.items():
        if parsed.get(key) != live_val:
            raise ValueError(
                f"approved receipt mismatch for {key}: receipt={parsed.get(key)!r} != live={live_val!r}",
            )
    return str(resolved_receipt), receipt_sha


def _collect_live_digests(
    resolved_root: Path,
    resolved_plan: Path,
    ver_dir: Path,
) -> dict[str, str]:
    diag = resolved_root / "scripts" / "diagnostics"
    syn_path = diag / "d066_synthetic.py"
    paired_path = diag / "d066_paired.py"
    bc_path = diag / "d066_leakdown.py"
    learn_path = diag / "d066_learnability.py"
    test_path = resolved_root / "tests" / "tooling" / "test_d066_learnability.py"
    launch_path = Path(__file__).resolve()
    baseline_paths = tuple(ver_dir / name for name in _BASELINE_FILES)
    for path in (syn_path, paired_path, bc_path, learn_path, test_path, launch_path, *baseline_paths):
        if not path.is_file():
            raise FileNotFoundError(f"required file missing: {path}")

    p_man_sha, bc_man_sha = _verify_pinned_baselines(ver_dir)
    digests = {
        "plan_sha256": _file_sha256(resolved_plan),
        "synthetic_sha256": _file_sha256(syn_path),
        "paired_sha256": _file_sha256(paired_path),
        "bc_leakdown_sha256": _file_sha256(bc_path),
        "learnability_sha256": _file_sha256(learn_path),
        "test_sha256": _file_sha256(test_path),
        "launcher_sha256": _file_sha256(launch_path),
        "paired_manifest_sha256": p_man_sha,
        "bc_manifest_sha256": bc_man_sha,
    }
    for name, sha in digests.items():
        if not _HEX64_RE.match(sha):
            raise ValueError(f"invalid SHA-256 digest for {name}: {sha!r}")
    return digests


@dataclass(frozen=True)
class _DockerArgvInputs:
    resolved_root: Path
    resolved_plan: Path
    ver_dir: Path
    image_id: str
    base_commit: str
    head_commit: str
    code_commit: str
    digests: Mapping[str, str]
    receipt_str: str
    receipt_sha: str


def _build_docker_argv(options: DHostLaunchOptions, inp: _DockerArgvInputs) -> tuple[str, ...]:
    mounts: list[str] = [
        "--mount", f"type=bind,source={inp.resolved_root},target=/work",
        "--mount", f"type=bind,source={inp.resolved_plan},target={CONTAINER_PLAN_PATH},readonly",
        "--mount", f"type=bind,source={inp.receipt_str},target={CONTAINER_RECEIPT_PATH},readonly",
    ]
    for name in _BASELINE_FILES:
        mounts.extend(("--mount", f"type=bind,source={inp.ver_dir / name},target={CONTAINER_REF_DIR}/{name},readonly"))

    d = inp.digests
    return (
        "docker", "run", "--rm",
        *mounts,
        "-w", "/work",
        inp.image_id,
        "python", "-B", "scripts/diagnostics/d066_learnability.py",
        "--conditions", *options.conditions,
        "--train-sizes", *(str(b) for b in options.train_sizes),
        "--nuisance-counts", *(str(n) for n in options.nuisance_counts),
        "--nuisance-regimes", *options.nuisance_regimes,
        "--seeds", *(str(s) for s in options.seeds),
        "--master-train-size", str(options.master_train_size),
        "--n-test", str(options.n_test),
        "--base-commit", inp.base_commit,
        "--head-commit", inp.head_commit,
        "--code-commit", inp.code_commit,
        "--image", options.image,
        "--image-id", inp.image_id,
        "--plan-file", CONTAINER_PLAN_PATH,
        "--plan-sha256", d["plan_sha256"],
        "--expected-synthetic-sha256", d["synthetic_sha256"],
        "--expected-learnability-sha256", d["learnability_sha256"],
        "--expected-test-sha256", d["test_sha256"],
        "--expected-launcher-sha256", d["launcher_sha256"],
        "--approved-receipt", CONTAINER_RECEIPT_PATH,
        "--expected-receipt-sha256", inp.receipt_sha,
        "--paired-manifest", f"{CONTAINER_REF_DIR}/paired-manifest.json",
        "--paired-csv", f"{CONTAINER_REF_DIR}/paired.csv",
        "--paired-predictions", f"{CONTAINER_REF_DIR}/paired-predictions.npz",
        "--bc-manifest", f"{CONTAINER_REF_DIR}/bc-manifest.json",
        "--bc-stages", f"{CONTAINER_REF_DIR}/stages.csv",
        "--bc-decomposition", f"{CONTAINER_REF_DIR}/decomposition.csv",
        "--bc-dynamics", f"{CONTAINER_REF_DIR}/dynamics.csv",
        "--bc-predictions", f"{CONTAINER_REF_DIR}/bc-predictions.npz",
        "--expected-paired-manifest-sha256", d["paired_manifest_sha256"],
        "--expected-bc-manifest-sha256", d["bc_manifest_sha256"],
        "--expected-paired-helper-sha256", d["paired_sha256"],
        "--expected-bc-helper-sha256", d["bc_leakdown_sha256"],
    )


def derive_host_launch_plan(
    plan_file: Path,
    approved_receipt: Path,
    options: DHostLaunchOptions = DEFAULT_LAUNCH_OPTIONS,
) -> DHostLaunchPlan:
    """Derive live host git, image ID, digests, and verify canonical grid + VAULT approved receipt."""
    if not _is_canonical_options(options):
        raise ValueError(
            "refusing non-canonical Wave D grid on canonical outputs; canonical publication requires "
            "the exact registered 120-cell grid (noise/strong, B=109/218/436, nuis=29/5, "
            "iid/persistent_correlated, seeds 0-4, master=436, n_test=500)",
        )
    resolved_root = options.project_root.resolve()
    resolved_plan = plan_file.resolve()
    if not resolved_plan.is_file():
        raise FileNotFoundError(f"plan file missing: {resolved_plan}")
    resolved_snap = (_default_snapshot_dir() if options.snapshot_dir is None else options.snapshot_dir).resolve()
    ver_dir = resolved_root / "verification" / "d066-leakdown"

    base_commit = _run_cmd(["git", "rev-parse", "origin/main"], cwd=resolved_root)
    head_commit = _run_cmd(["git", "rev-parse", "HEAD"], cwd=resolved_root)
    if not _COMMIT_RE.match(base_commit) or not _COMMIT_RE.match(head_commit):
        raise ValueError(f"unexpected git SHA output: base={base_commit!r}, head={head_commit!r}")
    dirty = bool(_run_cmd(["git", "status", "--porcelain"], cwd=resolved_root))
    code_commit = f"uncommitted working tree on {head_commit}" if dirty else head_commit

    image_id = _run_cmd(["docker", "image", "inspect", "--format", "{{.Id}}", options.image], cwd=resolved_root)
    if not _IMAGE_ID_RE.match(image_id):
        raise ValueError(f"unexpected docker image ID for {options.image!r}: {image_id!r}")

    digests = _collect_live_digests(resolved_root, resolved_plan, ver_dir)
    expected_receipt_digests = {"image_id": image_id, **digests}
    receipt_str, receipt_sha = _verify_host_approved_receipt(
        approved_receipt, resolved_root, expected_receipt_digests,
    )

    docker_argv = _build_docker_argv(
        options,
        _DockerArgvInputs(
            resolved_root=resolved_root,
            resolved_plan=resolved_plan,
            ver_dir=ver_dir,
            image_id=image_id,
            base_commit=base_commit,
            head_commit=head_commit,
            code_commit=code_commit,
            digests=digests,
            receipt_str=receipt_str,
            receipt_sha=receipt_sha,
        ),
    )
    return DHostLaunchPlan(
        project_root=str(resolved_root),
        plan_file=str(resolved_plan),
        snapshot_dir=str(resolved_snap),
        approved_receipt=receipt_str,
        approved_receipt_sha256=receipt_sha,
        approved_receipt_verified=True,
        image=options.image,
        image_id=image_id,
        base_commit=base_commit,
        head_commit=head_commit,
        code_commit=code_commit,
        plan_sha256=digests["plan_sha256"],
        synthetic_sha256=digests["synthetic_sha256"],
        paired_sha256=digests["paired_sha256"],
        bc_leakdown_sha256=digests["bc_leakdown_sha256"],
        learnability_sha256=digests["learnability_sha256"],
        test_sha256=digests["test_sha256"],
        launcher_sha256=digests["launcher_sha256"],
        paired_manifest_sha256=digests["paired_manifest_sha256"],
        bc_manifest_sha256=digests["bc_manifest_sha256"],
        pinned_paired_manifest_sha256=PINNED_PAIRED_MANIFEST_SHA256,
        pinned_bc_manifest_sha256=PINNED_BC_MANIFEST_SHA256,
        conditions=options.conditions,
        train_sizes=options.train_sizes,
        nuisance_counts=options.nuisance_counts,
        nuisance_regimes=options.nuisance_regimes,
        seeds=options.seeds,
        master_train_size=options.master_train_size,
        n_test=options.n_test,
        docker_argv=docker_argv,
    )


def snapshot_executed_sources(plan: DHostLaunchPlan) -> dict[str, str]:
    """Copy exact executed plan bytes, approved receipt, generator/runner, helpers, tests, and launcher into VAULT."""
    root = Path(plan.project_root)
    snap_dir = Path(plan.snapshot_dir)
    if snap_dir.is_relative_to(root):
        raise ValueError(f"refusing to write private snapshots inside the repository: {snap_dir}")
    snap_dir.mkdir(parents=True, exist_ok=True)
    diag = root / "scripts" / "diagnostics"
    sources = (
        ("plan", Path(plan.plan_file), plan.plan_sha256),
        ("approved_receipt", Path(plan.approved_receipt), plan.approved_receipt_sha256),
        ("synthetic", diag / "d066_synthetic.py", plan.synthetic_sha256),
        ("paired", diag / "d066_paired.py", plan.paired_sha256),
        ("bc_leakdown", diag / "d066_leakdown.py", plan.bc_leakdown_sha256),
        ("learnability", diag / "d066_learnability.py", plan.learnability_sha256),
        ("test", root / "tests" / "tooling" / "test_d066_learnability.py", plan.test_sha256),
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
        description="Stdlib host launcher for Amendment A Wave D learnability runs",
        allow_abbrev=False,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Verify VAULT receipt and print JSON launch plan only")
    mode.add_argument("--execute", action="store_true", help="Verify VAULT receipt, snapshot plan/sources, and launch container")
    parser.add_argument("--plan-file", type=Path, required=True)
    parser.add_argument("--approved-receipt", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    parser.add_argument("--snapshot-dir", type=Path, default=None)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    parser.add_argument("--train-sizes", nargs="+", type=int, default=list(DEFAULT_TRAIN_SIZES))
    parser.add_argument("--nuisance-counts", nargs="+", type=int, default=list(DEFAULT_NUISANCE_COUNTS))
    parser.add_argument("--nuisance-regimes", nargs="+", default=list(DEFAULT_NUISANCE_REGIMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--master-train-size", type=int, default=DEFAULT_MASTER_TRAIN_SIZE)
    parser.add_argument("--n-test", type=int, default=DEFAULT_N_TEST)
    args = parser.parse_args(argv)

    plan = derive_host_launch_plan(
        args.plan_file,
        args.approved_receipt,
        DHostLaunchOptions(
            project_root=args.project_root,
            snapshot_dir=args.snapshot_dir,
            image=args.image,
            conditions=tuple(args.conditions),
            train_sizes=tuple(args.train_sizes),
            nuisance_counts=tuple(args.nuisance_counts),
            nuisance_regimes=tuple(args.nuisance_regimes),
            seeds=tuple(args.seeds),
            master_train_size=args.master_train_size,
            n_test=args.n_test,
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
