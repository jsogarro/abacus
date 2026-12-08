#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'
umask 022

# The NVIDIA Container Toolkit lets Docker hand the GPU to a container. Vast's
# Ubuntu 22.04 VM template configures Docker's nvidia runtime and NVIDIA's apt
# source, but its cuda-12.9.1-auto image (Oct 2026) ships without the toolkit
# packages, so `docker run --gpus all` fails. Pin the version that source offers.
readonly TOOLKIT_VERSION="1.18.0-1"
readonly TOOLKIT_PACKAGES=(
    "nvidia-container-toolkit=$TOOLKIT_VERSION"
    "nvidia-container-toolkit-base=$TOOLKIT_VERSION"
    "libnvidia-container-tools=$TOOLKIT_VERSION"
    "libnvidia-container1=$TOOLKIT_VERSION"
)

readonly APT_SOURCES="${HOST_PREP_APT_SOURCES:-/etc/apt/sources.list.d}"
readonly DOCKER_DAEMON_JSON="${HOST_PREP_DOCKER_DAEMON_JSON:-/etc/docker/daemon.json}"
readonly OS_RELEASE="${HOST_PREP_OS_RELEASE:-/etc/os-release}"
readonly ROOT_AUTHORIZED_KEYS="${HOST_PREP_ROOT_AUTHORIZED_KEYS:-/root/.ssh/authorized_keys}"
readonly HOME_BASE="${HOST_PREP_HOME_BASE:-/home}"
readonly APT_LOCK_TIMEOUT="${HOST_PREP_LOCK_TIMEOUT:-300}"
readonly APT_LOCK_POLL="${HOST_PREP_LOCK_POLL:-5}"
readonly APT_LOCKS=(/var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/lib/apt/lists/lock)

usage() {
    cat <<'USAGE'
Usage: scripts/vast/host_prep.sh --operator NAME

Run once as root on a fresh Vast VM, before setup.sh. Creates the unprivileged
operator account (docker group, root's SSH keys), installs the host commands
setup.sh and preflight.sh need, and installs and configures the pinned NVIDIA
Container Toolkit. Safe to rerun: a prepared host installs nothing and keeps
Docker running. It never installs
GPU drivers or Docker; those come from the VM image. It turns off automatic
upgrades, stops and masks snapd, holds the installed NVIDIA driver packages
and the running kernel's packages, and enables GPU persistence mode. The NVIDIA
Container Toolkit is pinned at install but not held. To take security updates
on a long-lived box, release the holds:
  apt-mark unhold $(apt-mark showhold)    # then apt-get upgrade, then reboot

From a local checkout:
  ssh -p <port> root@<host> 'bash -s -- --operator abacus' < scripts/vast/host_prep.sh
USAGE
}

fail() {
    printf 'error: %s\n' "$1" >&2
    return 1
}

check_platform() {
    local key="" value="" os_id="" os_version=""
    [[ -r "$OS_RELEASE" ]] || { fail "cannot read $OS_RELEASE"; return 1; }
    while IFS='=' read -r key value; do
        value="${value%\"}"
        value="${value#\"}"
        case "$key" in
            ID) os_id="$value" ;;
            VERSION_ID) os_version="$value" ;;
        esac
    done < "$OS_RELEASE"
    if [[ "$os_id" != "ubuntu" || "$os_version" != "22.04" || "$(uname -m)" != "x86_64" ]]; then
        fail "expected Ubuntu 22.04 on x86_64; found ${os_id:-unknown} ${os_version:-unknown} $(uname -m)"
        return 1
    fi
}

# Host commands setup.sh and preflight.sh call, with the package providing each.
missing_host_packages() {
    local entry=""
    for entry in git:git python3:python3 tar:tar awk:gawk sha256sum:coreutils; do
        command -v "${entry%%:*}" >/dev/null 2>&1 || printf '%s\n' "${entry#*:}"
    done
}

ensure_operator() {
    local name="$1"
    local ssh_dir="$HOME_BASE/$name/.ssh"
    getent passwd "$name" >/dev/null || useradd --create-home --shell /bin/bash "$name"
    usermod --append --groups docker "$name"
    if [[ ! -s "$ssh_dir/authorized_keys" ]]; then
        install -d -m 700 -o "$name" -g "$name" "$ssh_dir"
        install -m 600 -o "$name" -g "$name" "$ROOT_AUTHORIZED_KEYS" "$ssh_dir/authorized_keys"
    fi
}

toolkit_installed() {
    command -v nvidia-ctk >/dev/null 2>&1 && command -v nvidia-container-runtime >/dev/null 2>&1
}

# Docker detects runtimes only when it starts, so restart after a fresh install
# even when daemon.json already named the runtime (as Vast's image does).
configure_docker_runtime() {
    local just_installed="$1" before="" after=""
    before="$(cksum "$DOCKER_DAEMON_JSON" 2>/dev/null || true)"
    nvidia-ctk runtime configure --runtime=docker
    after="$(cksum "$DOCKER_DAEMON_JSON")"
    if [[ "$just_installed" == "yes" || "$before" != "$after" ]]; then
        systemctl restart docker
    fi
}

# Ubuntu's unattended-upgrade once replaced the NVIDIA driver under a running box,
# so the loaded kernel module no longer matched the library and every GPU call failed
# until a reboot. Stop automatic upgrades, including one already running, which keeps
# the dpkg lock and would otherwise fail the installs below.
stop_automatic_upgrades() {
    local unit=""
    for unit in apt-daily.timer apt-daily-upgrade.timer unattended-upgrades.service; do
        systemctl disable --now "$unit" || printf 'warning: could not disable %s (absent on this image?)\n' "$unit" >&2
    done
    for unit in apt-daily.timer apt-daily-upgrade.timer; do
        systemctl mask "$unit" || printf 'warning: could not mask %s (absent on this image?)\n' "$unit" >&2
    done
    systemctl stop apt-daily.service apt-daily-upgrade.service || true
}

# snapd's periodic refresh runs `systemctl daemon-reload`, which under Docker's systemd
# cgroup driver resets GPU device permissions for the next new process inside a container
# ("Can't initialize NVML"). Stop and mask snapd before any container starts.
stop_and_mask_snapd() {
    local unit=""
    for unit in snapd.service snapd.socket snapd.seeded.service; do
        systemctl stop "$unit" || printf 'warning: could not stop %s (absent on this image?)\n' "$unit" >&2
        systemctl mask "$unit" || printf 'warning: could not mask %s (absent on this image?)\n' "$unit" >&2
    done
}

# Persistence mode keeps the NVIDIA kernel driver loaded between worker pools.
enable_gpu_persistence() {
    nvidia-smi -pm 1 >/dev/null
}

wait_for_dpkg_lock() {
    local waited=0
    command -v fuser >/dev/null 2>&1 || return 0
    while fuser "${APT_LOCKS[@]}" >/dev/null 2>&1; do
        (( waited < APT_LOCK_TIMEOUT )) || {
            fail "dpkg lock still held after ${APT_LOCK_TIMEOUT}s; wait for the running apt or dpkg process, then rerun"
            return 1
        }
        sleep "$APT_LOCK_POLL"
        waited=$((waited + APT_LOCK_POLL))
    done
}

# Hold the NVIDIA driver packages (everything matching *nvidia* except the container
# toolkit, which stays upgradeable by hand) and the running kernel's packages, so the
# loaded module and its library cannot drift apart. Other installed kernels are not held.
freeze_driver_and_kernel() {
    local held=() state="" package="" kernel="" current=""
    kernel="$(uname -r)"
    wait_for_dpkg_lock || return 1
    while IFS=' ' read -r state package; do
        [[ "$state" == "ii" || "$state" == "hi" ]] || continue  # hi: installed and already held
        case "$package" in
            nvidia-container-*|libnvidia-container*) continue ;;
        esac
        held+=("$package")
    done < <(dpkg-query -W -f='${db:Status-Abbrev} ${Package}\n' '*nvidia*' \
        "linux-image-$kernel" "linux-headers-$kernel" "linux-modules-$kernel" "linux-modules-extra-$kernel" 2>/dev/null || true)
    if (( ${#held[@]} == 0 )); then
        printf 'warning: no apt-managed NVIDIA driver or kernel package found to hold\n' >&2
        return 0
    fi
    apt-mark hold "${held[@]}" >/dev/null
    current="$(apt-mark showhold)"
    for package in "${held[@]}"; do
        grep -qx -- "$package" <<< "$current" || { fail "apt-mark did not hold $package"; return 1; }
    done
}

main() {
    local operator=""
    local packages=()
    local just_installed="no"
    while (( $# > 0 )); do
        case "$1" in
            --operator)
                (( $# >= 2 )) || { fail "--operator requires a name"; return 2; }
                operator="$2"
                shift 2
                ;;
            -h|--help) usage; return 0 ;;
            *) fail "unknown argument: $1"; return 2 ;;
        esac
    done
    if [[ ! "$operator" =~ ^[a-z_][a-z0-9_-]{0,31}$ || "$operator" == "root" ]]; then
        fail "--operator must be a lowercase non-root account name"
        return 2
    fi
    [[ "$(id -u)" == "0" ]] || { fail "run host prep as root; setup.sh then runs as the operator"; return 1; }
    check_platform || return 1
    local required=""
    for required in docker nvidia-smi; do
        command -v "$required" >/dev/null 2>&1 || {
            fail "$required is missing; it comes from the Vast VM image, so rent a VM template that provides it"
            return 1
        }
    done

    stop_automatic_upgrades
    stop_and_mask_snapd
    wait_for_dpkg_lock || return 1
    while IFS= read -r line; do
        [[ -n "$line" ]] && packages+=("$line")
    done < <(missing_host_packages)
    if ! toolkit_installed; then
        grep -rqs "libnvidia-container" "$APT_SOURCES" || {
            fail "NVIDIA container toolkit apt source not found in $APT_SOURCES"
            return 1
        }
        packages+=("${TOOLKIT_PACKAGES[@]}")
        just_installed="yes"
    fi
    if (( ${#packages[@]} > 0 )); then
        DEBIAN_FRONTEND=noninteractive apt-get update -o "DPkg::Lock::Timeout=$APT_LOCK_TIMEOUT"
        DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends -o "DPkg::Lock::Timeout=$APT_LOCK_TIMEOUT" "${packages[@]}"
    fi

    freeze_driver_and_kernel || return 1
    configure_docker_runtime "$just_installed"
    nvidia-container-cli info >/dev/null
    docker info --format '{{json .Runtimes}}' | grep -q '"nvidia"' || {
        fail "Docker does not list the nvidia runtime after configuration"
        return 1
    }
    enable_gpu_persistence
    ensure_operator "$operator"
    printf 'host prep complete: operator %s, NVIDIA Container Toolkit %s\n' "$operator" "$TOOLKIT_VERSION"
}

if [[ "${BASH_SOURCE[0]:-$0}" == "$0" ]]; then
    main "$@"
fi
