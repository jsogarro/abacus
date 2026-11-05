#!/usr/bin/env bash
set -euo pipefail

repo_url="https://github.com/jsogarro/abacus.git"
target_dir="${1:-./abacus}"

require_command() {
    if ! command -v "$1" >/dev/null 2>&1; then
        printf 'error: %s is required\n' "$1" >&2
        exit 1
    fi
}

require_command git
require_command docker

is_abacus_checkout() {
    local checkout_dir="$1"
    local origin_url

    origin_url=$(git -C "$checkout_dir" config --local --get remote.origin.url 2>/dev/null) || return 1
    case "$origin_url" in
        https://github.com/jsogarro/abacus|https://github.com/jsogarro/abacus.git|\
        git@github.com:jsogarro/abacus|git@github.com:jsogarro/abacus.git|\
        ssh://git@github.com/jsogarro/abacus|ssh://git@github.com/jsogarro/abacus.git)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

if repo_dir=$(git rev-parse --show-toplevel 2>/dev/null) && is_abacus_checkout "$repo_dir"; then
    :
elif [[ -e "$target_dir" || -L "$target_dir" ]]; then
    if ! repo_dir=$(git -C "$target_dir" rev-parse --show-toplevel 2>/dev/null); then
        printf 'error: %s exists but is not a Git repository\n' "$target_dir" >&2
        exit 1
    fi
else
    printf 'Cloning Abacus into %s\n' "$target_dir"
    git clone "$repo_url" "$target_dir"
    repo_dir=$(git -C "$target_dir" rev-parse --show-toplevel)
fi

if ! is_abacus_checkout "$repo_dir"; then
    printf 'error: %s is not the Abacus repository (expected origin %s)\n' "$repo_dir" "$repo_url" >&2
    exit 1
fi

repo_dir=$(cd "$repo_dir" && pwd)

# Pre-push gate (scripts/pre_push_check.py); see AGENTS.md "Before you push".
git -C "$repo_dir" config core.hooksPath .githooks
printf 'Enabled the pre-push gate (core.hooksPath=.githooks).\n'

if ! docker info >/dev/null 2>&1; then
    printf 'error: Docker is installed but its daemon is unavailable; start Docker and retry\n' >&2
    exit 1
fi

printf 'Building the abacus image...\n'
docker build -t abacus "$repo_dir"

printf 'Running the default container command...\n'
docker run --rm -v "$repo_dir:/work" abacus
