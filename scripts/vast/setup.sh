#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'
umask 027

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
# Preserve the repository's torch==2.8.0 pin as its CUDA 12.8 build. PyTorch
# documents cu128 for 2.8 and Blackwell support beginning in 2.7; NVIDIA lists
# RTX 5090 as CC 12.0 and CUDA 12.8's Linux driver floor as 570.26. PyTorch
# 2.12's newer cu130 guidance does not override this pinned application runtime.
# Sources: pytorch.org/get-started/previous-versions/, pytorch.org/blog/pytorch-2-7/,
# developer.nvidia.com/cuda/gpus, docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/.
readonly CUDA_128_MIN_DRIVER="570.26"
readonly TORCH_VERSION="2.8.0+cu128"
readonly CUDA_RUNTIME_VERSION="12.8"
readonly TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"
readonly PYPI_INDEX_URL="https://pypi.org/simple"

BUILD_CONTEXT=""
SETUP_LOCK_DIR=""
SETUP_MANIFEST_PATH=""

usage() {
    cat <<'USAGE'
Usage: scripts/vast/setup.sh [--config PATH] [--root PATH]

Verify the configured Ubuntu 22.04 GPU VM, stage the exact committed Abacus
source snapshot, and build the hash-locked PyTorch CUDA runtime image.

The config must be a private, ignored infra/vast/instance.json file. This
script does not install host packages or drivers, enroll users, or train.
USAGE
}

fail() {
    printf 'error: %s\n' "$1" >&2
    return 1
}

check_os_release_file() {
    local os_release_file="$1"
    local os_id=""
    local os_version=""
    local key=""
    local value=""

    if [[ ! -f "$os_release_file" || ! -r "$os_release_file" ]]; then
        fail "cannot read operating system release metadata: $os_release_file"
        return 1
    fi

    while IFS='=' read -r key value; do
        value="${value%\"}"
        value="${value#\"}"
        case "$key" in
            ID) os_id="$value" ;;
            VERSION_ID) os_version="$value" ;;
        esac
    done < "$os_release_file"

    if [[ "$os_id" != "ubuntu" || "$os_version" != "22.04" ]]; then
        fail "expected Ubuntu 22.04; found ID=${os_id:-unknown} VERSION_ID=${os_version:-unknown}"
        return 1
    fi
}

version_is_at_least() {
    local actual="$1"
    local minimum="$2"
    local actual_parts=()
    local minimum_parts=()
    local index=0
    local actual_part=0
    local minimum_part=0

    if [[ ! "$actual" =~ ^[0-9]+(\.[0-9]+){1,2}$ || ! "$minimum" =~ ^[0-9]+(\.[0-9]+){1,2}$ ]]; then
        return 2
    fi

    IFS='.' read -r -a actual_parts <<< "$actual"
    IFS='.' read -r -a minimum_parts <<< "$minimum"
    for index in 0 1 2; do
        actual_part="${actual_parts[$index]:-0}"
        minimum_part="${minimum_parts[$index]:-0}"
        actual_part=$((10#$actual_part))
        minimum_part=$((10#$minimum_part))
        if (( actual_part > minimum_part )); then
            return 0
        fi
        if (( actual_part < minimum_part )); then
            return 1
        fi
    done
    return 0
}

check_nvidia_inventory() {
    local expected_gpu="$1"
    local expected_count="$2"
    local minimum_driver="$3"
    local inventory="$4"
    local gpu_name=""
    local driver_version=""
    local extra=""
    local matching_count=0
    local total_count=0
    local normalized_expected="${expected_gpu//_/ }"

    if [[ ! "$expected_count" =~ ^[1-9][0-9]*$ ]]; then
        fail "configured GPU count is invalid"
        return 1
    fi

    while IFS=',' read -r gpu_name driver_version extra; do
        [[ -n "$gpu_name" || -n "$driver_version" ]] || continue
        gpu_name="${gpu_name#"${gpu_name%%[![:space:]]*}"}"
        gpu_name="${gpu_name%"${gpu_name##*[![:space:]]}"}"
        driver_version="${driver_version#"${driver_version%%[![:space:]]*}"}"
        driver_version="${driver_version%"${driver_version##*[![:space:]]}"}"
        if [[ -n "$extra" || -z "$gpu_name" || -z "$driver_version" ]]; then
            fail "nvidia-smi returned malformed GPU inventory"
            return 1
        fi
        if [[ ! "$gpu_name" =~ ^[A-Za-z0-9\ _()+.-]+$ ]]; then
            fail "nvidia-smi returned an unexpected GPU name"
            return 1
        fi
        total_count=$((total_count + 1))
        if [[ "$(printf '%s' "$gpu_name" | tr '[:upper:]' '[:lower:]')" == *"$(printf '%s' "$normalized_expected" | tr '[:upper:]' '[:lower:]')"* ]]; then
            matching_count=$((matching_count + 1))
            if ! version_is_at_least "$driver_version" "$minimum_driver"; then
                fail "NVIDIA driver $driver_version is below the CUDA 12.8 / Blackwell minimum $minimum_driver"
                return 1
            fi
        fi
    done <<< "$inventory"

    if (( total_count != expected_count || matching_count != expected_count )); then
        fail "expected $expected_count ${normalized_expected} GPU(s); nvidia-smi reported $total_count device(s) and $matching_count matches"
        return 1
    fi
}

parse_config_values() {
    local output="$1"
    local extra=""

    IFS='|' read -r SOURCE_SHA RUNTIME_NAME GPU_NAME GPU_COUNT RUNTIME_LOCK_SHA256 extra <<< "$output"
    if [[ -n "$extra" || -z "${SOURCE_SHA:-}" || -z "${RUNTIME_NAME:-}" || -z "${GPU_NAME:-}" || -z "${GPU_COUNT:-}" || -z "${RUNTIME_LOCK_SHA256:-}" ]]; then
        fail "validated config returned an unexpected field count"
        return 1
    fi

    if [[ ! "$SOURCE_SHA" =~ ^[a-fA-F0-9]{40}$ || ! "$RUNTIME_NAME" =~ ^[A-Za-z0-9._-]{1,63}$ || ! "$GPU_NAME" =~ ^[A-Za-z0-9_]{1,63}$ || ! "$GPU_COUNT" =~ ^[1-9][0-9]*$ || ! "$RUNTIME_LOCK_SHA256" =~ ^[a-fA-F0-9]{64}$ ]]; then
        fail "validated config returned malformed source, runtime, or GPU fields"
        return 1
    fi
}

verify_runtime_lock() {
    local lock_file="$1"
    local expected_sha256="$2"
    local actual_line=""
    local actual_sha256=""

    if [[ ! -f "$lock_file" || -L "$lock_file" || ! -r "$lock_file" ]]; then
        fail "GPU runtime lock is missing, unreadable, or a symbolic link: $lock_file"
        return 1
    fi
    if [[ ! "$expected_sha256" =~ ^[a-fA-F0-9]{64}$ ]]; then
        fail "runtime_lock_sha256 must be a SHA-256 digest"
        return 1
    fi
    if ! grep -Eq '^torch==2\.8\.0\+cu128([[:space:]]|$)' "$lock_file"; then
        fail "GPU runtime lock must pin torch==2.8.0+cu128"
        return 1
    fi
    if ! grep -Eq '^torch-geometric==2\.6\.1([[:space:]]|$)' "$lock_file"; then
        fail "GPU runtime lock does not preserve the repository's torch-geometric==2.6.1 pin"
        return 1
    fi
    if ! grep -Eq '^pydantic==2\.13\.5([[:space:]]|$)' "$lock_file"; then
        fail "GPU runtime lock must pin pydantic==2.13.5 for Abacus materialization checks"
        return 1
    fi

    actual_line="$(sha256sum "$lock_file")"
    actual_sha256="${actual_line%%[[:space:]]*}"
    if [[ "$(printf '%s' "$actual_sha256" | tr '[:upper:]' '[:lower:]')" != "$(printf '%s' "$expected_sha256" | tr '[:upper:]' '[:lower:]')" ]]; then
        fail "GPU runtime lock digest differs from runtime_lock_sha256 in the config"
        return 1
    fi
}

read_pinned_python_base() {
    local dockerfile="$1"
    local base_image=""

    if [[ ! -f "$dockerfile" || -L "$dockerfile" ]]; then
        fail "project Dockerfile is missing or a symbolic link"
        return 1
    fi
    base_image="$(awk '$1 == "FROM" { print $2; exit }' "$dockerfile")"
    if [[ ! "$base_image" =~ ^python:3\.12\.8-slim-bookworm@sha256:[a-fA-F0-9]{64}$ ]]; then
        fail "project Dockerfile does not declare the pinned Python 3.12.8 base image digest"
        return 1
    fi
    printf '%s\n' "$base_image"
}

check_abacus_origin() {
    local repository="$1"
    local origin_url=""

    origin_url="$(git -C "$repository" config --local --get remote.origin.url 2>/dev/null)" || {
        fail "Abacus checkout has no origin remote"
        return 1
    }
    case "$origin_url" in
        https://github.com/jsogarro/abacus|https://github.com/jsogarro/abacus.git|\
        git@github.com:jsogarro/abacus|git@github.com:jsogarro/abacus.git|\
        ssh://git@github.com/jsogarro/abacus|ssh://git@github.com/jsogarro/abacus.git)
            ;;
        *)
            fail "checkout origin is not the Abacus repository"
            return 1
            ;;
    esac
}

check_source_checkout() {
    local repository="$1"
    local expected_sha="$2"
    local actual_sha=""
    local status_output=""

    check_abacus_origin "$repository" || return 1
    actual_sha="$(git -C "$repository" rev-parse --verify HEAD^{commit})" || {
        fail "cannot resolve the Abacus checkout commit"
        return 1
    }
    if [[ "$(printf '%s' "$actual_sha" | tr '[:upper:]' '[:lower:]')" != "$(printf '%s' "$expected_sha" | tr '[:upper:]' '[:lower:]')" ]]; then
        fail "checkout HEAD does not match source_sha in the config"
        return 1
    fi
    status_output="$(git -C "$repository" status --porcelain --untracked-files=normal)"
    if [[ -n "$status_output" ]]; then
        fail "Abacus checkout has uncommitted or untracked changes; commit the selected source snapshot first"
        return 1
    fi
}

ensure_layout() {
    local root="$1"
    local directory=""

    if [[ -L "$root" ]]; then
        fail "Abacus data root must not be a symbolic link: $root"
        return 1
    fi
    mkdir -p "$root"
    for directory in releases shared outputs provenance; do
        if [[ -L "$root/$directory" ]]; then
            fail "Abacus data directory must not be a symbolic link: $root/$directory"
            return 1
        fi
        mkdir -p "$root/$directory"
    done
}

stage_source_snapshot() {
    local repository="$1"
    local root="$2"
    local source_sha="$3"
    local release_directory="$root/releases/$source_sha"
    local marker="$release_directory/.abacus-source-sha"
    local existing_sha=""
    local staging_directory=""

    mkdir -p "$root/releases"
    if [[ -e "$release_directory" || -L "$release_directory" ]]; then
        if [[ -L "$release_directory" || ! -d "$release_directory" || ! -f "$marker" || -L "$marker" ]]; then
            fail "source release path exists but is not a complete managed snapshot: $release_directory"
            return 1
        fi
        existing_sha="$(<"$marker")"
        if [[ "$(printf '%s' "$existing_sha" | tr '[:upper:]' '[:lower:]')" != "$(printf '%s' "$source_sha" | tr '[:upper:]' '[:lower:]')" ]]; then
            fail "existing source snapshot marker does not match its release path"
            return 1
        fi
        if [[ -w "$release_directory" ]]; then
            fail "existing source snapshot is writable; review it before setup: $release_directory"
            return 1
        fi
        printf '%s\n' "$release_directory"
        return 0
    fi

    staging_directory="$(mktemp -d "$root/releases/.stage.XXXXXX")"
    if ! git -C "$repository" archive --format=tar "$source_sha" | tar -xf - -C "$staging_directory"; then
        chmod -R u+w "$staging_directory"
        rm -rf "$staging_directory"
        fail "could not stage source archive for $source_sha"
        return 1
    fi
    printf '%s\n' "$source_sha" > "$staging_directory/.abacus-source-sha"
    if [[ -e "$release_directory" || -L "$release_directory" ]]; then
        rm -rf "$staging_directory"
        fail "source release appeared during staging; rerun after reviewing the existing path"
        return 1
    fi
    if ! mv "$staging_directory" "$release_directory"; then
        chmod -R u+w "$staging_directory"
        rm -rf "$staging_directory"
        fail "could not install the source snapshot atomically"
        return 1
    fi
    chmod -R a-w "$release_directory" || {
        fail "could not make the staged source snapshot read-only: $release_directory"
        return 1
    }
    printf '%s\n' "$release_directory"
}

link_shared_source() {
    local root="$1"
    local release_directory="$2"
    local current_link="$root/shared/current"
    local temporary_link="$root/shared/.current.$$"
    local previous_release=""
    local previous_sha=""
    local previous_marker=""

    if [[ -e "$current_link" && ! -L "$current_link" ]]; then
        fail "shared/current exists and is not a managed symbolic link"
        return 1
    fi
    if [[ -L "$current_link" ]]; then
        previous_release="$(readlink "$current_link")" || {
            fail "cannot read the existing shared/current link"
            return 1
        }
        if [[ "$previous_release" == "$release_directory" ]]; then
            return 0
        fi
        case "$previous_release" in
            "$root/releases/"*) ;;
            *)
                fail "shared/current points outside managed source releases; refusing to replace it"
                return 1
                ;;
        esac
        previous_sha="${previous_release##*/}"
        previous_marker="$previous_release/.abacus-source-sha"
        if [[ ! "$previous_sha" =~ ^([a-fA-F0-9]{40}|[a-fA-F0-9]{64})$ || -L "$previous_release" || ! -d "$previous_release" || -L "$previous_marker" || ! -f "$previous_marker" ]]; then
            fail "shared/current target is not a complete managed source snapshot"
            return 1
        fi
        if [[ "$(<"$previous_marker")" != "$previous_sha" || -w "$previous_release" ]]; then
            fail "shared/current target has an invalid marker or writable source tree"
            return 1
        fi
    fi
    if [[ -e "$temporary_link" || -L "$temporary_link" ]]; then
        fail "temporary shared source link already exists"
        return 1
    fi
    ln -s "$release_directory" "$temporary_link"
    if ! python3 - "$temporary_link" "$current_link" <<'PY'
import os
import sys

os.replace(sys.argv[1], sys.argv[2])
PY
    then
        rm -f "$temporary_link"
        fail "could not atomically update shared/current"
        return 1
    fi
}

render_runtime_dockerfile() {
    local dockerfile_path="$1"
    local base_image="$2"

    cat > "$dockerfile_path" <<DOCKERFILE
FROM $base_image
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY requirements-gpu.lock /tmp/requirements-gpu.lock
RUN python -m pip install --no-cache-dir --require-hashes --only-binary=:all: --index-url $PYPI_INDEX_URL --extra-index-url $TORCH_INDEX_URL -r /tmp/requirements-gpu.lock && python -m pip check
RUN echo /work/src > "\$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/abacus-work-src.pth"
WORKDIR /work
CMD ["python"]
DOCKERFILE
}

runtime_probe_code() {
    cat <<'PYTHON'
from pathlib import Path
import sys
import torch
import abacus_core
import abacus_core.materialize

python_version = ".".join(map(str, sys.version_info[:3]))
cuda_version = torch.version.cuda or ""
source_import_path = str(Path(abacus_core.__file__).resolve())
expected = (
    python_version == sys.argv[3]
    and torch.__version__ == sys.argv[1]
    and cuda_version == sys.argv[2]
    and source_import_path == sys.argv[4]
)
print("|".join([python_version, torch.__version__, cuda_version, source_import_path]))
raise SystemExit(0 if expected else 1)
PYTHON
}

run_runtime_probe() {
    local image_tag="$1"
    local source_snapshot="$2"
    local probe_code=""

    probe_code="$(runtime_probe_code)"
    # Unprivileged and read-only: the probe imports code from the staged source. It runs as the
    # operator because setup.sh stages that source 0750, which a capability-free root cannot read.
    docker run --rm --network none \
        --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp --security-opt no-new-privileges --cap-drop ALL \
        --env HOME=/tmp \
        --mount "type=bind,source=$source_snapshot,target=/work,readonly" \
        --workdir /work "$image_tag" \
        python -c "$probe_code" "$TORCH_VERSION" "$CUDA_RUNTIME_VERSION" 3.12.8 \
        /work/src/abacus_core/__init__.py
}

build_runtime_image() {
    local root="$1"
    local lock_file="$2"
    local source_sha="$3"
    local lock_sha256="$4"
    local base_image="$5"
    local source_snapshot="$6"
    local image_tag="abacus-gpu:${source_sha:0:12}-${lock_sha256:0:12}"
    local image_metadata=""
    local expected_labels="${source_sha}|${lock_sha256}|${base_image}"
    local runtime_probe=""
    local image_id=""

    # Callers run this as `build_runtime_image ... || return 1`, which turns `set -e` off in here,
    # so every step reports its own failure.
    BUILD_CONTEXT="$(mktemp -d "$root/.runtime-build.XXXXXX")" || { fail "could not create a build context under $root"; return 1; }
    cp "$lock_file" "$BUILD_CONTEXT/requirements-gpu.lock" || { fail "could not copy the runtime lock into the build context"; return 1; }
    render_runtime_dockerfile "$BUILD_CONTEXT/Dockerfile" "$base_image" || { fail "could not write the runtime Dockerfile"; return 1; }

    if image_metadata="$(docker image inspect --format '{{index .Config.Labels "io.abacus.source-sha"}}|{{index .Config.Labels "io.abacus.runtime-lock-sha256"}}|{{index .Config.Labels "io.abacus.python-base"}}' "$image_tag" 2>/dev/null)"; then
        if [[ "$image_metadata" != "$expected_labels" ]]; then
            fail "existing GPU runtime image tag has different provenance labels: $image_tag"
            return 1
        fi
    else
        docker build \
            --file "$BUILD_CONTEXT/Dockerfile" \
            --tag "$image_tag" \
            --label "io.abacus.source-sha=$source_sha" \
            --label "io.abacus.runtime-lock-sha256=$lock_sha256" \
            --label "io.abacus.python-base=$base_image" \
            "$BUILD_CONTEXT" || { fail "docker build failed for $image_tag"; return 1; }
    fi

    runtime_probe="$(run_runtime_probe "$image_tag" "$source_snapshot")" || {
        fail "GPU runtime image failed its pinned Python/Torch/CUDA and abacus_core import probe"
        return 1
    }
    parse_runtime_probe "$runtime_probe" || return 1
    image_id="$(docker image inspect --format '{{.Id}}' "$image_tag")"
    if [[ ! "$image_id" =~ ^sha256:[a-fA-F0-9]{64}$ ]]; then
        fail "Docker returned an invalid runtime image ID"
        return 1
    fi

    rm -f "$BUILD_CONTEXT/Dockerfile" "$BUILD_CONTEXT/requirements-gpu.lock" || { fail "could not clean the build context"; return 1; }
    rmdir "$BUILD_CONTEXT" || { fail "could not remove the build context $BUILD_CONTEXT"; return 1; }
    BUILD_CONTEXT=""
    GPU_IMAGE_TAG="$image_tag"
    GPU_IMAGE_ID="$image_id"
    RUNTIME_PROBE_VALUES="$runtime_probe"
}

parse_runtime_probe() {
    local output="$1"
    local extra=""

    IFS='|' read -r PYTHON_VERSION PYTORCH_VERSION CUDA_VERSION ABACUS_CORE_IMPORT_PATH extra <<< "$output"
    if [[ -n "$extra" || "$PYTHON_VERSION" != "3.12.8" || "$PYTORCH_VERSION" != "$TORCH_VERSION" || "$CUDA_VERSION" != "$CUDA_RUNTIME_VERSION" || "$ABACUS_CORE_IMPORT_PATH" != "/work/src/abacus_core/__init__.py" ]]; then
        fail "runtime probe returned values outside the pinned Python/Torch/CUDA/import contract"
        return 1
    fi
}

resolve_private_config() {
    local repository="$1"
    local config_path="$2"
    local python_code='from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve(strict=True))'
    local candidate_path=""

    if ! command -v python3 >/dev/null 2>&1; then
        fail "required host command is missing: python3"
        return 1
    fi
    if [[ "$config_path" == *$'\n'* || "$config_path" == *$'\t'* ]]; then
        fail "config path contains unsupported control characters"
        return 1
    fi
    RESOLVED_REPO_ROOT="$(python3 -c "$python_code" "$repository")" || {
        fail "cannot resolve the Abacus worktree root"
        return 1
    }
    if [[ "$config_path" != /* ]]; then
        config_path="$RESOLVED_REPO_ROOT/$config_path"
    fi
    case "/$config_path/" in
        */../*)
            fail "config path must not contain parent-directory traversal"
            return 1
            ;;
    esac

    candidate_path="$(python3 - "$RESOLVED_REPO_ROOT" "$config_path" 2>/dev/null <<'PY'
import os
from pathlib import Path
import sys

try:
    repository = Path(sys.argv[1]).resolve(strict=True)
    candidate = Path(sys.argv[2])
    resolved = candidate.resolve(strict=True)
    resolved.relative_to(repository)
    if candidate.is_symlink():
        raise ValueError("config file must not be a symbolic link")
    if any(ord(character) < 32 for character in str(resolved)):
        raise ValueError("config path contains unsupported control characters")
    if not resolved.is_file() or not os.access(str(resolved), os.R_OK):
        raise ValueError("config must be a readable regular file")
    print(resolved)
except (OSError, RuntimeError, ValueError):
    sys.exit(1)
PY
)" || {
        fail "config must resolve to a readable regular file below the real Abacus worktree"
        return 1
    }
    RESOLVED_CONFIG_PATH="$candidate_path"
    RESOLVED_CONFIG_RELATIVE="${RESOLVED_CONFIG_PATH#"$RESOLVED_REPO_ROOT"/}"
    if [[ "$RESOLVED_CONFIG_RELATIVE" == "$RESOLVED_CONFIG_PATH" || -z "$RESOLVED_CONFIG_RELATIVE" ]]; then
        fail "config must be a file below the real Abacus worktree"
        return 1
    fi
}

ensure_base_image() {
    local base_image="$1"

    if docker image inspect "$base_image" >/dev/null 2>&1; then
        return 0
    fi
    docker pull "$base_image"
    docker image inspect "$base_image" >/dev/null 2>&1 || {
        fail "Docker did not retain the exact pinned Python base image after pull"
        return 1
    }
}

# A rebuilt image (after `docker image prune`, say) has a new id. Leaving the manifest of the lost
# image would make setup fail and serve_notebook see two pinned images, so move it aside, not delete it.
supersede_stale_runtime_manifests() {
    local root="$1" source_sha="$2" lock_sha256="$3" image_id="$4"
    local path="" recorded="" stamp=""
    stamp="$(date -u +%Y%m%dT%H%M%SZ)"
    for path in "$root/provenance/runtime-${source_sha}-${lock_sha256:0:12}-"*.json; do
        [[ -f "$path" && ! -L "$path" ]] || continue
        recorded="$(sed -n 's/^  "runtime_image_id": "\(.*\)",$/\1/p' "$path")"
        [[ "$recorded" != "$image_id" ]] || continue
        mkdir -p "$root/provenance/superseded" || { fail "could not create $root/provenance/superseded"; return 1; }
        mv "$path" "$root/provenance/superseded/${path##*/}.$stamp" || { fail "could not move aside $path"; return 1; }
        printf 'note: runtime provenance %s superseded: the image id changed from %s to %s\n' "${path##*/}" "$recorded" "$image_id" >&2
    done
}

write_runtime_manifest() {
    local root="$1"
    local source_sha="$2"
    local lock_sha256="$3"
    local base_image="$4"
    local gpu_name="$5"
    local driver_version="$6"
    local image_tag="$7"
    local image_id="$8"
    local runtime_name="$9"
    local runtime_probe="${10}"
    local python_version=""
    local torch_version=""
    local cuda_runtime_version=""
    local abacus_core_import_path=""
    local extra=""
    local manifest_path="$root/provenance/runtime-${source_sha}-${lock_sha256:0:12}-${driver_version}.json"
    local temporary_path=""
    local content=""

    IFS='|' read -r python_version torch_version cuda_runtime_version abacus_core_import_path extra <<< "$runtime_probe"
    if [[ -n "$extra" || "$python_version" != "3.12.8" || "$torch_version" != "$TORCH_VERSION" || "$cuda_runtime_version" != "$CUDA_RUNTIME_VERSION" || "$abacus_core_import_path" != "/work/src/abacus_core/__init__.py" ]]; then
        fail "runtime provenance does not match the verified Python/Torch/CUDA probe"
        return 1
    fi

    content=$(cat <<JSON
{
  "schema_version": 1,
  "source_sha": "$source_sha",
  "runtime_name": "$runtime_name",
  "runtime_lock_sha256": "$lock_sha256",
  "python_base_image": "$base_image",
  "python_version": "$python_version",
  "torch_version": "$torch_version",
  "cuda_runtime_version": "$cuda_runtime_version",
  "abacus_core_import_path": "$abacus_core_import_path",
  "gpu_name": "$gpu_name",
  "nvidia_driver_version": "$driver_version",
  "runtime_image": "$image_tag",
  "runtime_image_id": "$image_id",
  "gpu_device_probe": "deferred_to_preflight"
}
JSON
)
    if [[ -f "$manifest_path" && ! -L "$manifest_path" && "$(<"$manifest_path")" == "$content" ]]; then
        printf '%s\n' "$manifest_path"
        return 0
    fi
    supersede_stale_runtime_manifests "$root" "$source_sha" "$lock_sha256" "$image_id" || return 1
    if [[ -e "$manifest_path" || -L "$manifest_path" ]]; then
        fail "runtime provenance already exists for this image with different contents: $manifest_path; inspect it, and if the image is the one you verified, move it into $root/provenance/superseded/ and rerun setup"
        return 1
    fi

    temporary_path="$(mktemp "$root/provenance/.runtime.XXXXXX")" || {
        fail "could not create temporary runtime provenance file"
        return 1
    }
    if ! printf '%s\n' "$content" > "$temporary_path"; then
        rm -f "$temporary_path"
        fail "could not write temporary runtime provenance file"
        return 1
    fi
    if ! chmod 0640 "$temporary_path"; then
        rm -f "$temporary_path"
        fail "could not set runtime provenance file permissions"
        return 1
    fi
    if ! mv "$temporary_path" "$manifest_path"; then
        rm -f "$temporary_path"
        fail "could not publish runtime provenance file"
        return 1
    fi
    printf '%s\n' "$manifest_path"
}

complete_runtime_setup() {
    local root="$1"
    local lock_file="$2"
    local source_sha="$3"
    local lock_sha256="$4"
    local base_image="$5"
    local release_directory="$6"
    local gpu_name="$7"
    local driver_version="$8"
    local runtime_name="$9"

    SETUP_MANIFEST_PATH=""
    build_runtime_image "$root" "$lock_file" "$source_sha" "$lock_sha256" "$base_image" "$release_directory" || return 1
    SETUP_MANIFEST_PATH="$(write_runtime_manifest "$root" "$source_sha" "$lock_sha256" "$base_image" "$gpu_name" "$driver_version" "$GPU_IMAGE_TAG" "$GPU_IMAGE_ID" "$runtime_name" "$RUNTIME_PROBE_VALUES")" || return 1
    link_shared_source "$root" "$release_directory" || return 1
}

load_validated_config() {
    local repository="$1"
    local relative_config="$2"
    local base_image="$3"
    local python_code='import importlib.util,pathlib,sys; p=pathlib.Path("/work/scripts/vast/manage.py"); s=importlib.util.spec_from_file_location("vast_manage",p); m=importlib.util.module_from_spec(s); sys.modules[s.name]=m; s.loader.exec_module(m); c=m.validate_config(m.load_config(pathlib.Path("/work")/sys.argv[1])); print("|".join([c["source_sha"],c["runtime_name"],c["requirements"]["gpu_name"],str(c["requirements"]["num_gpus"]),c["runtime_lock_sha256"]]))'
    local output=""

    output="$(docker run --rm --network none --mount "type=bind,source=$repository,target=/work,readonly" --workdir /work "$base_image" python -c "$python_code" "$relative_config")" || {
        fail "private instance config is invalid; see manage.py validate output above"
        return 1
    }
    parse_config_values "$output"
}

load_config_fields_for_preflight() {
    local config_file="$1"
    local output=""

    output="$(python3 - "$config_file" <<'PY'
import json
import re
import sys

def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result

def reject_constant(value):
    raise ValueError("non-finite JSON value")

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        config = json.load(handle, object_pairs_hook=unique_object, parse_constant=reject_constant)
    requirements = config.get("requirements") if isinstance(config, dict) else None
    if not isinstance(requirements, dict):
        raise ValueError("requirements must be a JSON object")
    source_sha = config.get("source_sha")
    runtime_name = config.get("runtime_name")
    gpu_name = requirements.get("gpu_name")
    gpu_count = requirements.get("num_gpus")
    runtime_lock_sha256 = config.get("runtime_lock_sha256")
    if not isinstance(source_sha, str) or not re.fullmatch(r"(?:[a-fA-F0-9]{40}|[a-fA-F0-9]{64})", source_sha):
        raise ValueError("source_sha must be a full Git object ID")
    if not isinstance(runtime_name, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,63}", runtime_name):
        raise ValueError("runtime_name is malformed")
    if not isinstance(gpu_name, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,63}", gpu_name):
        raise ValueError("requirements.gpu_name is malformed")
    if isinstance(gpu_count, bool) or not isinstance(gpu_count, int) or gpu_count < 1:
        raise ValueError("requirements.num_gpus must be a positive integer")
    if not isinstance(runtime_lock_sha256, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", runtime_lock_sha256):
        raise ValueError("runtime_lock_sha256 must be a SHA-256 digest")
    print("|".join([source_sha, runtime_name, gpu_name, str(gpu_count), runtime_lock_sha256]))
except (OSError, UnicodeError, ValueError, RecursionError) as error:
    print("cannot parse preflight config fields: " + str(error), file=sys.stderr)
    sys.exit(1)
PY
)" || {
        fail "private instance config fields are invalid; see the validation error above"
        return 1
    }
    parse_config_values "$output"
}

cleanup() {
    if [[ -n "$BUILD_CONTEXT" && -d "$BUILD_CONTEXT" ]]; then
        rm -f "$BUILD_CONTEXT/Dockerfile" "$BUILD_CONTEXT/requirements-gpu.lock"
        rmdir "$BUILD_CONTEXT" 2>/dev/null || true
    fi
    if [[ -n "$SETUP_LOCK_DIR" && -d "$SETUP_LOCK_DIR" ]]; then
        rmdir "$SETUP_LOCK_DIR" 2>/dev/null || true
    fi
}

main() {
    local config_file="$REPO_ROOT/infra/vast/instance.json"
    local root="${ABACUS_HOME:-${HOME:?HOME must be set}/abacus}"
    local base_image=""
    local config_relative=""
    local nvidia_inventory=""
    local driver_version=""
    local matching_gpu_name=""
    local lock_file="$REPO_ROOT/infra/vast/requirements-gpu.lock"
    local lock_line=""
    local lock_sha256=""
    local release_directory=""
    local setup_lock_dir=""
    local preflight_source_sha=""
    local preflight_runtime_name=""
    local preflight_gpu_name=""
    local preflight_gpu_count=""
    local preflight_runtime_lock_sha256=""
    local argument=""

    while (( $# > 0 )); do
        argument="$1"
        case "$argument" in
            --help|-h)
                usage
                return 0
                ;;
            --config)
                (( $# >= 2 )) || { fail "--config requires a path"; return 2; }
                config_file="$2"
                shift 2
                ;;
            --root)
                (( $# >= 2 )) || { fail "--root requires a path"; return 2; }
                root="$2"
                shift 2
                ;;
            *)
                fail "unknown argument: $argument"
                usage >&2
                return 2
                ;;
        esac
    done

    if [[ "$root" != /* ]]; then
        root="$PWD/$root"
    fi
    resolve_private_config "$REPO_ROOT" "$config_file" || return 1
    config_file="$RESOLVED_CONFIG_PATH"
    config_relative="$RESOLVED_CONFIG_RELATIVE"

    base_image="$(read_pinned_python_base "$REPO_ROOT/Dockerfile")" || return 1
    check_os_release_file /etc/os-release || return 1
    if [[ "$(uname -m)" != "x86_64" ]]; then
        fail "runtime is pinned for Linux x86_64; host architecture is $(uname -m)"
        return 1
    fi
    if [[ "$(id -u)" == "0" ]]; then
        fail "run setup as the unprivileged operator account; it does not install host packages or drivers"
        return 1
    fi

    for argument in docker git nvidia-smi sha256sum awk grep tar python3; do
        if ! command -v "$argument" >/dev/null 2>&1; then
            fail "required host command is missing: $argument"
            return 1
        fi
    done
    docker info >/dev/null
    if ! git -C "$RESOLVED_REPO_ROOT" check-ignore -q "$config_relative"; then
        fail "instance config is not Git-ignored; protect private account config before setup"
        return 1
    fi

    load_config_fields_for_preflight "$config_file" || return 1
    preflight_source_sha="$SOURCE_SHA"
    preflight_runtime_name="$RUNTIME_NAME"
    preflight_gpu_name="$GPU_NAME"
    preflight_gpu_count="$GPU_COUNT"
    preflight_runtime_lock_sha256="$RUNTIME_LOCK_SHA256"
    verify_runtime_lock "$lock_file" "$RUNTIME_LOCK_SHA256" || return 1
    lock_line="$(sha256sum "$lock_file")"
    lock_sha256="${lock_line%%[[:space:]]*}"
    check_source_checkout "$REPO_ROOT" "$SOURCE_SHA" || return 1

    nvidia_inventory="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)" || {
        fail "nvidia-smi could not read host GPU inventory"
        return 1
    }
    check_nvidia_inventory "$GPU_NAME" "$GPU_COUNT" "$CUDA_128_MIN_DRIVER" "$nvidia_inventory" || return 1
    matching_gpu_name="${nvidia_inventory%%,*}"
    matching_gpu_name="${matching_gpu_name#"${matching_gpu_name%%[![:space:]]*}"}"
    matching_gpu_name="${matching_gpu_name%"${matching_gpu_name##*[![:space:]]}"}"
    driver_version="${nvidia_inventory##*,}"
    driver_version="${driver_version#"${driver_version%%[![:space:]]*}"}"
    driver_version="${driver_version%"${driver_version##*[![:space:]]}"}"

    ensure_base_image "$base_image" || return 1
    load_validated_config "$RESOLVED_REPO_ROOT" "$config_relative" "$base_image" || return 1
    if [[ "$SOURCE_SHA" != "$preflight_source_sha" || "$RUNTIME_NAME" != "$preflight_runtime_name" || "$GPU_NAME" != "$preflight_gpu_name" || "$GPU_COUNT" != "$preflight_gpu_count" || "$RUNTIME_LOCK_SHA256" != "$preflight_runtime_lock_sha256" ]]; then
        fail "instance config changed between the host preflight and pinned validation"
        return 1
    fi

    if [[ -L "$root" ]]; then
        fail "Abacus data root must not be a symbolic link: $root"
        return 1
    fi
    mkdir -p "$root"
    setup_lock_dir="$root/.abacus-setup.lock"
    if ! mkdir "$setup_lock_dir" 2>/dev/null; then
        fail "another setup may be running or a previous setup left a lock; inspect before removing: $setup_lock_dir"
        return 1
    fi
    SETUP_LOCK_DIR="$setup_lock_dir"
    ensure_layout "$root" || return 1
    release_directory="$(stage_source_snapshot "$REPO_ROOT" "$root" "$SOURCE_SHA")" || return 1
    complete_runtime_setup "$root" "$lock_file" "$SOURCE_SHA" "$lock_sha256" "$base_image" "$release_directory" "$matching_gpu_name" "$driver_version" "$RUNTIME_NAME" || return 1

    printf 'Abacus setup complete.\n'
    printf 'Shared read-only source: %s\n' "$root/shared/current"
    printf 'Persistent outputs: %s\n' "$root/outputs"
    printf 'Pinned GPU runtime image: %s\n' "$GPU_IMAGE_TAG"
    printf 'Runtime provenance: %s\n' "$SETUP_MANIFEST_PATH"
    printf 'CUDA device execution remains pending the separate V5 preflight.\n'
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    trap cleanup EXIT
    main "$@"
fi
