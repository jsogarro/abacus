#!/usr/bin/env bash
# Operator helpers for the team Vast GPU VM, run on the operator's computer.
set -euo pipefail

readonly SESSION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly REPO_ROOT="$(cd "$SESSION_DIR/../.." && pwd)"
readonly OPERATOR_LOCK="$REPO_ROOT/infra/vast/requirements-operator.lock"

usage() {
    cat >&2 <<'EOF'
Usage: scripts/vast/session.sh install

  install   Install the pinned Vast CLI into a private virtualenv
            (default .venv-vast/; override with ABACUS_VAST_VENV) from the
            hash-locked infra/vast/requirements-operator.lock, then print the
            VASTAI_BIN export for manage.py.
EOF
}

pinned_version() {
    sed -n 's/^PINNED_CLI_VERSION = "\(.*\)"$/\1/p' "$SESSION_DIR/manage.py"
}

install_cli() {
    local python="${ABACUS_VAST_PYTHON:-python3.12}"
    local venv="${ABACUS_VAST_VENV:-$REPO_ROOT/.venv-vast}"
    local expected actual
    expected="$(pinned_version)"
    command -v "$python" >/dev/null 2>&1 || {
        printf 'error: %s is required; set ABACUS_VAST_PYTHON to a Python 3.12 interpreter\n' "$python" >&2
        return 1
    }
    "$python" -m venv "$venv"
    "$venv/bin/python" -m pip install --quiet --disable-pip-version-check --require-hashes --only-binary=:all: -r "$OPERATOR_LOCK"
    actual="$("$venv/bin/vastai" --version)"
    if [[ "$actual" != "$expected" ]]; then
        printf 'error: expected vastai %s, installed %s\n' "$expected" "$actual" >&2
        return 1
    fi
    printf 'Installed vastai %s. Add this to your shell, then run "$VASTAI_BIN" set api-key once:\n' "$actual"
    printf 'export VASTAI_BIN="%s/bin/vastai"\n' "$venv"
}

case "${1:-}" in
    install) install_cli ;;
    *) usage; exit 2 ;;
esac
