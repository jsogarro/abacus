#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

# Reuse setup's config, lock, GPU inventory, and driver-floor checks. Sourcing
# setup.sh only defines functions and constants; its main guard prevents setup.
readonly PREFLIGHT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$PREFLIGHT_DIR/setup.sh"

usage_preflight() {
    cat <<'USAGE'
Usage: scripts/vast/preflight.sh [--root PATH] [--config PATH]

Check host GPU/driver visibility and run one small CUDA operation inside the
prepared runtime. No Abacus fit is started.

  --root PATH    Prepared data root (default: $ABACUS_HOME or ~/abacus)
  --config PATH  Private instance config (default: infra/vast/instance.json)
  -h, --help     Show this help
USAGE
}

runtime_probe_code() {
    cat <<'PYTHON'
import json, re, sys
expected_torch, expected_cuda, expected_gpu, expected_count = sys.argv[1:]
result = {
    "torch_version": None, "cuda_version": None, "cuda_available": False,
    "device_count": 0, "device_name": None, "gpu_compute_capability": None,
    "operation": "float32_8x8_matrix_multiply", "operation_device": None,
    "operation_status": "not_run", "failure_code": None,
}
try:
    import torch
except Exception:
    result["failure_code"] = "torch_import_failed"
else:
    result["torch_version"] = str(torch.__version__)
    result["cuda_version"] = str(torch.version.cuda or "")
    try:
        result["cuda_available"] = bool(torch.cuda.is_available())
        result["device_count"] = int(torch.cuda.device_count())
    except Exception:
        result["failure_code"] = "cuda_device_query_failed"
    if result["cuda_available"] and result["device_count"] > 0:
        try:
            properties = torch.cuda.get_device_properties(0)
            name = str(properties.name)
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _().+\-]{0,127}", name):
                result["device_name"] = name
            result["gpu_compute_capability"] = f"{int(properties.major)}.{int(properties.minor)}"
        except Exception:
            result["failure_code"] = "cuda_device_query_failed"
    if result["torch_version"] != expected_torch:
        result["failure_code"] = "torch_version_mismatch"
    elif result["cuda_version"] != expected_cuda:
        result["failure_code"] = "cuda_version_mismatch"
    elif not result["cuda_available"]:
        result["failure_code"] = "cuda_unavailable"
    elif result["device_count"] != int(expected_count):
        result["failure_code"] = "cuda_device_count_mismatch"
    elif result["device_name"] is None or expected_gpu.replace("_", " ").casefold() not in result["device_name"].casefold():
        result["failure_code"] = "cuda_device_mismatch"
    elif result["failure_code"] is None:
        try:
            device = torch.device("cuda:0")
            left = torch.arange(64, device=device, dtype=torch.float32).reshape(8, 8)
            right = torch.eye(8, device=device, dtype=torch.float32)
            product = torch.matmul(left, right)
            torch.cuda.synchronize(device)
            result["operation_device"] = str(product.device)
            if product.device.type == "cuda" and bool(torch.isfinite(product).all().item()):
                result["operation_status"] = "passed"
            else:
                result["operation_status"] = "failed"
                result["failure_code"] = "cuda_operation_invalid_result"
        except Exception:
            result["operation_status"] = "failed"
            result["failure_code"] = "cuda_operation_failed"
    if result["failure_code"] is None and result["operation_status"] != "passed":
        result["failure_code"] = "cuda_operation_failed"
print(json.dumps(result, separators=(",", ":")))
raise SystemExit(0 if result["operation_status"] == "passed" else 1)
PYTHON
}

write_evidence() {
    local destination="$1"
    local host_arch="$2"
    local host_status="$3"
    local host_inventory="$4"
    local host_compute="$5"
    local runtime_status="$6"
    local probe_output="$7"
    local failures="$8"

    python3 - "$destination" "$SOURCE_SHA" "$RUNTIME_NAME" "$RUNTIME_LOCK_SHA256" \
        "$RUNTIME_IMAGE" "$RUNTIME_IMAGE_ID" "$GPU_NAME" "$GPU_COUNT" \
        "$host_arch" "$host_status" "$host_inventory" "$host_compute" "$runtime_status" \
        "$probe_output" "$failures" <<'PYTHON'
import csv, datetime, json, os, re, sys, tempfile
from pathlib import Path

(destination, source_sha, runtime_name, lock_sha, image, image_id, expected_gpu,
 expected_count, host_arch, host_status, inventory, compute_text, runtime_status, probe_text,
 failures_text) = sys.argv[1:]
name_re = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _().+\-]{0,127}\Z")
version_re = re.compile(r"[0-9]+(?:\.[0-9]+){1,2}\Z")
devices = []
inventory_rows = list(csv.reader(inventory.splitlines()))
compute_rows = list(csv.reader(compute_text.splitlines()))
for index, row in enumerate(inventory_rows):
    if len(row) != 2:
        continue
    name, driver = (part.strip() for part in row)
    device = {"name": name, "driver_version": driver}
    if index < len(compute_rows) and len(compute_rows[index]) == 2:
        compute_name, capability = (part.strip() for part in compute_rows[index])
        if compute_name == name and re.fullmatch(r"[0-9]+\.[0-9]+", capability):
            device["compute_capability"] = capability
    if name_re.fullmatch(name) and version_re.fullmatch(driver):
        devices.append(device)

runtime = {
    "status": runtime_status, "pinned_torch_version": "2.8.0+cu128",
    "pinned_cuda_version": "12.8", "torch_version": None, "cuda_version": None,
    "cuda_available": None, "device_count": None, "device_name": None,
    "gpu_compute_capability": None, "operation": "float32_8x8_matrix_multiply",
    "operation_device": None, "operation_status": "not_run", "failure_code": None,
}
try:
    probe = json.loads(probe_text) if probe_text else {}
except ValueError:
    probe = {}
if isinstance(probe, dict):
    for field, limit in (("torch_version", 64), ("cuda_version", 32)):
        value = probe.get(field)
        if isinstance(value, str) and len(value) <= limit:
            runtime[field] = value
    if isinstance(probe.get("cuda_available"), bool):
        runtime["cuda_available"] = probe["cuda_available"]
    count = probe.get("device_count")
    if isinstance(count, int) and not isinstance(count, bool):
        runtime["device_count"] = count
    name = probe.get("device_name")
    if isinstance(name, str) and name_re.fullmatch(name):
        runtime["device_name"] = name
    capability = probe.get("gpu_compute_capability")
    if isinstance(capability, str) and re.fullmatch(r"[0-9]+\.[0-9]+", capability):
        runtime["gpu_compute_capability"] = capability
    if probe.get("operation_device") == "cuda:0":
        runtime["operation_device"] = "cuda:0"
    if probe.get("operation_status") in {"passed", "failed"}:
        runtime["operation_status"] = probe["operation_status"]
    allowed = {
        "torch_import_failed", "torch_version_mismatch", "cuda_version_mismatch",
        "cuda_unavailable", "cuda_device_query_failed", "cuda_device_count_mismatch",
        "cuda_device_mismatch", "cuda_operation_invalid_result", "cuda_operation_failed",
    }
    if probe.get("failure_code") in allowed:
        runtime["failure_code"] = probe["failure_code"]

failure_codes = [part for part in failures_text.split(",") if re.fullmatch(r"[a-z0-9_]+", part)]
report = {
    "schema_version": 1,
    "checked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "source_sha": source_sha, "runtime_name": runtime_name,
    "runtime_lock_sha256": lock_sha, "runtime_image": image, "runtime_image_id": image_id,
    "host": {
        "architecture": host_arch if re.fullmatch(r"[A-Za-z0-9_.-]{1,32}", host_arch) else "unknown",
        "runtime_architecture_supported": host_arch == "x86_64",
        "gpu_visibility_status": host_status, "expected_gpu_token": expected_gpu,
        "expected_gpu_count": int(expected_count), "devices": devices,
    },
    "cuda_runtime": runtime, "abacus_fit_device_usage": "not_tested",
    "readiness_status": "passed" if host_status == "passed" and host_arch == "x86_64" and runtime_status == "passed" else "failed",
    "failure_codes": failure_codes,
}
target = Path(destination)
descriptor, temporary_name = tempfile.mkstemp(prefix=".gpu-preflight.", suffix=".tmp", dir=target.parent)
try:
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.chmod(temporary_name, 0o640)
    os.replace(temporary_name, target)
except OSError:
    try:
        os.unlink(temporary_name)
    except OSError:
        pass
    raise SystemExit(1)
PYTHON
}

append_failure() {
    local code="$1"
    [[ -z "${failure_text:-}" ]] || failure_text+=","
    failure_text+="$code"
}

main() {
    local root="${ABACUS_HOME:-${HOME:?HOME must be set}/abacus}"
    local config_file="$REPO_ROOT/infra/vast/instance.json"
    local argument=""
    local metadata=""
    local image_id=""
    local inventory=""
    local host_compute=""
    local host_arch="unknown"
    local host_status="failed"
    local runtime_status="not_run"
    local probe_output=""
    local probe_exit="not_run"
    local failure_text=""
    local timestamp=""
    local evidence_path=""
    local runtime_code=""
    local source_snapshot=""
    local gpu_tier_status="not_run"
    local gpu_tier_output=""
    local evidence_runtime_status=""

    while (( $# > 0 )); do
        argument="$1"
        case "$argument" in
            --help|-h) usage_preflight; return 0 ;;
            --root)
                (( $# >= 2 )) || { fail "--root requires a path"; return 2; }
                root="$2"; shift 2 ;;
            --config)
                (( $# >= 2 )) || { fail "--config requires a path"; return 2; }
                config_file="$2"; shift 2 ;;
            *) fail "unknown argument: $argument"; usage_preflight >&2; return 2 ;;
        esac
    done

    [[ "$root" == /* ]] || root="$PWD/$root"
    [[ "$config_file" == /* ]] || config_file="$PWD/$config_file"
    if [[ -L "$root" || ! -d "$root" ]]; then
        fail "prepared Abacus data root is missing or is a symbolic link"; return 1
    fi
    root="$(cd "$root" && pwd -P)"
    local directory
    for directory in releases shared outputs provenance; do
        if [[ -L "$root/$directory" || ! -d "$root/$directory" ]]; then
            fail "prepared Abacus data layout is incomplete or contains a symbolic link"; return 1
        fi
    done

    python3 "$REPO_ROOT/scripts/vast/manage.py" validate --config "$config_file" >/dev/null 2>&1 || {
        fail "private instance config is invalid"; return 1;
    }
    load_config_fields_for_preflight "$config_file" || return 1
    verify_runtime_lock "$REPO_ROOT/infra/vast/requirements-gpu.lock" "$RUNTIME_LOCK_SHA256" || return 1

    source_snapshot="$root/releases/$SOURCE_SHA"
    metadata="$(python3 - "$root" "$SOURCE_SHA" "$RUNTIME_NAME" "$GPU_NAME" "$RUNTIME_LOCK_SHA256" <<'PYTHON'
import json, re, sys
from pathlib import Path

root = Path(sys.argv[1]).resolve(strict=True)
source_sha, runtime_name, gpu_token, lock_sha = sys.argv[2:]
try:
    release = root / "releases" / source_sha
    current = root / "shared" / "current"
    marker = release / ".abacus-source-sha"
    if not current.is_symlink() or current.resolve(strict=True) != release:
        raise ValueError
    if marker.is_symlink() or not marker.is_file() or marker.read_text(encoding="utf-8").strip() != source_sha:
        raise ValueError
    matches = []
    for path in (root / "provenance").glob("runtime-*.json"):
        if path.is_symlink() or not path.is_file():
            continue
        value = json.loads(path.read_text(encoding="utf-8"))
        gpu_name = value.get("gpu_name") if isinstance(value, dict) else None
        if (
            isinstance(value, dict)
            and value.get("schema_version") == 1
            and value.get("source_sha", "").lower() == source_sha.lower()
            and value.get("runtime_name") == runtime_name
            and value.get("runtime_lock_sha256", "").lower() == lock_sha.lower()
            and value.get("torch_version") == "2.8.0+cu128"
            and value.get("cuda_runtime_version") == "12.8"
            and isinstance(gpu_name, str)
            and gpu_token.replace("_", " ").casefold() in gpu_name.casefold()
            and re.fullmatch(r"abacus-gpu:[A-Za-z0-9._-]{1,128}", str(value.get("runtime_image", "")))
            and re.fullmatch(r"sha256:[a-fA-F0-9]{64}", str(value.get("runtime_image_id", "")))
        ):
            matches.append((value["runtime_image"], value["runtime_image_id"]))
    unique = sorted(set(matches))
    if len(unique) != 1:
        raise ValueError
    print("\n".join(unique[0]))
except (OSError, UnicodeError, ValueError, TypeError, RecursionError, RuntimeError, AttributeError, KeyError):
    print("no unique matching runtime provenance or source snapshot", file=sys.stderr)
    raise SystemExit(1)
PYTHON
    )" || { fail "no unique matching runtime provenance or source snapshot"; return 1; }
    local metadata_field=""
    local metadata_fields=()
    while IFS= read -r metadata_field; do metadata_fields+=("$metadata_field"); done <<< "$metadata"
    if (( ${#metadata_fields[@]} != 2 )); then
        fail "runtime provenance returned an unexpected field count"; return 1
    fi
    RUNTIME_IMAGE="${metadata_fields[0]}"
    RUNTIME_IMAGE_ID="${metadata_fields[1]}"

    host_arch="$(uname -m 2>/dev/null || true)"
    if [[ "$host_arch" != "x86_64" ]]; then append_failure "host_architecture_unsupported"; fi
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        append_failure "host_nvidia_smi_missing"
    elif ! inventory="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null)"; then
        append_failure "host_gpu_inventory_failed"
    else
        if check_nvidia_inventory "$GPU_NAME" "$GPU_COUNT" "$CUDA_128_MIN_DRIVER" "$inventory"; then
            host_status="passed"
        else
            append_failure "host_gpu_contract_failed"
        fi
        if host_compute="$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null)" \
            && python3 - "$inventory" "$host_compute" <<'PYTHON'
import csv, re, sys
inventory_rows = list(csv.reader(sys.argv[1].splitlines()))
rows = list(csv.reader(sys.argv[2].splitlines()))
inventory = [tuple(part.strip() for part in row) for row in inventory_rows if len(row) == 2]
devices = [tuple(part.strip() for part in row) for row in rows if len(row) == 2]
valid = (
    len(devices) == len(inventory)
    and all(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _().+\-]{0,127}", name)
        and re.fullmatch(r"[0-9]+\.[0-9]+", capability)
        and name == inventory[index][0]
        for index, (name, capability) in enumerate(devices)
    )
)
raise SystemExit(0 if valid else 1)
PYTHON
        then
            :
        else
            host_status="failed"
            append_failure "host_gpu_architecture_unavailable"
        fi
    fi

    if [[ "$host_status" == "passed" && "$host_arch" == "x86_64" ]]; then
        if ! command -v docker >/dev/null 2>&1; then
            append_failure "docker_missing"
        elif ! image_id="$(docker image inspect --format '{{.Id}}' "$RUNTIME_IMAGE" 2>/dev/null)"; then
            append_failure "runtime_image_unavailable"
        elif [[ "$image_id" != "$RUNTIME_IMAGE_ID" ]]; then
            append_failure "runtime_image_id_mismatch"
        else
            runtime_code="$(runtime_probe_code)"
            if probe_output="$(docker run --rm --pull=never --network none --gpus all \
                --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp --security-opt no-new-privileges --cap-drop ALL \
                --env HOME=/tmp \
                --mount "type=bind,source=$source_snapshot,target=/work,readonly" \
                --workdir /work "$RUNTIME_IMAGE" python -c "$runtime_code" \
                "$TORCH_VERSION" "$CUDA_RUNTIME_VERSION" "$GPU_NAME" "$GPU_COUNT" 2>/dev/null)"; then
                probe_exit="0"
            else
                probe_exit="$?"
            fi
            if [[ "$probe_exit" == "0" ]] && python3 - "$probe_output" "$TORCH_VERSION" \
                "$CUDA_RUNTIME_VERSION" "$GPU_NAME" "$GPU_COUNT" <<'PYTHON'
import json, re, sys
try:
    result = json.loads(sys.argv[1])
    torch_version, cuda_version, gpu_name = sys.argv[2:5]
    count = int(sys.argv[5])
    device_name = result.get("device_name")
    valid = (
        isinstance(result, dict)
        and result.get("torch_version") == torch_version
        and result.get("cuda_version") == cuda_version
        and result.get("cuda_available") is True
        and result.get("device_count") == count
        and isinstance(device_name, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _().+\-]{0,127}", device_name)
        and gpu_name.replace("_", " ").casefold() in device_name.casefold()
        and isinstance(result.get("gpu_compute_capability"), str)
        and re.fullmatch(r"[0-9]+\.[0-9]+", result["gpu_compute_capability"])
        and result.get("operation") == "float32_8x8_matrix_multiply"
        and result.get("operation_device") == "cuda:0"
        and result.get("operation_status") == "passed"
        and result.get("failure_code") is None
    )
except (TypeError, ValueError, KeyError):
    valid = False
raise SystemExit(0 if valid else 1)
PYTHON
            then
                runtime_status="passed"
            else
                runtime_status="failed"
                append_failure "cuda_runtime_probe_failed"
            fi
        fi
    fi

    if [[ "$runtime_status" == "passed" ]]; then
        if [[ -d "$source_snapshot/tests/gpu" ]]; then
            # Run as the operator: setup.sh stages the source 0750, which a root
            # container without capabilities cannot read.
            if gpu_tier_output="$(docker run --rm --pull=never --network none --gpus all \
                --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp --security-opt no-new-privileges --cap-drop ALL \
                --env HOME=/tmp --env PYTHONDONTWRITEBYTECODE=1 \
                --env CUBLAS_WORKSPACE_CONFIG=:4096:8 --env PYTORCH_NVML_BASED_CUDA_CHECK=1 \
                --mount "type=bind,source=$source_snapshot,target=/work,readonly" \
                --workdir /work "$RUNTIME_IMAGE" python -m unittest discover -s tests/gpu 2>&1)" \
                && [[ "$gpu_tier_output" =~ Ran\ ([0-9]+)\ test ]] && (( BASH_REMATCH[1] > 0 )); then
                gpu_tier_status="passed"
            else
                gpu_tier_status="failed"
                append_failure "gpu_tests_failed"
            fi
        else
            gpu_tier_status="skipped"
        fi
    fi
    evidence_runtime_status="$runtime_status"
    [[ "$gpu_tier_status" != "failed" ]] || evidence_runtime_status="failed"

    timestamp="$(date -u '+%Y%m%dT%H%M%SZ')"
    evidence_path="$root/provenance/gpu-preflight-${SOURCE_SHA:0:12}-${timestamp}-$$.json"
    if ! write_evidence "$evidence_path" "$host_arch" "$host_status" "$inventory" \
        "$host_compute" "$evidence_runtime_status" "$probe_output" "$failure_text"; then
        fail "could not write sanitized preflight evidence"; return 1
    fi

    [[ "$host_status" == "passed" ]] \
        && printf 'Host GPU visibility: PASS (%s configured device(s), driver floor %s).\n' "$GPU_COUNT" "$CUDA_128_MIN_DRIVER" \
        || printf 'Host GPU visibility: FAIL.\n'
    if [[ "$runtime_status" == "passed" ]]; then
        printf 'CUDA runtime: PASS (Torch %s, CUDA %s; small CUDA operation completed).\n' "$TORCH_VERSION" "$CUDA_RUNTIME_VERSION"
    elif [[ "$runtime_status" == "failed" ]]; then
        printf 'CUDA runtime: FAIL (pinned runtime or CUDA operation did not pass).\n'
    else
        printf 'CUDA runtime: NOT RUN (a prerequisite failed).\n'
    fi
    case "$gpu_tier_status" in
        passed) printf 'GPU test tier: PASS (tests/gpu ran in the pinned runtime).\n' ;;
        failed) printf 'GPU test tier: FAIL (tests/gpu failed or ran zero tests).\n' ;;
        skipped) printf 'GPU test tier: SKIPPED (no tests/gpu in the staged source).\n' ;;
    esac
    printf 'Abacus fit/device use: NOT TESTED.\nSanitized evidence: %s\n' "$evidence_path"
    if [[ "$host_status" != "passed" || "$host_arch" != "x86_64" || "$evidence_runtime_status" != "passed" ]]; then
        fail "GPU environment preflight failed; review failure_codes in the evidence file"; return 1
    fi
    printf 'GPU environment preflight passed; this does not establish Abacus fit/device support.\n'
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
