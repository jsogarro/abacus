#!/usr/bin/env bash
# Build and verify the checked-out starter without writing into the checkout.
set -euo pipefail

if [[ $# -ne 0 ]]; then
    printf 'Usage: bash scripts/verify-local.sh\n' >&2
    exit 2
fi
if ! command -v docker >/dev/null 2>&1; then
    printf 'Docker is required. Install Docker and retry.\n' >&2
    exit 1
fi
if ! docker info >/dev/null 2>&1; then
    printf 'Docker is unavailable. Start Docker and check daemon access, then retry.\n' >&2
    exit 1
fi

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
printf '[1/5] Build the current Docker image\n'
docker build -t abacus "$repo_root"

docker run --rm -i --mount "type=bind,source=$repo_root,target=/work,readonly" \
    -w /work abacus bash -se <<'CHECKS'
set -euo pipefail
printf '[2/5] Check dependencies, run required tests, and typecheck\n'
python -m pip check
python -c 'import IPython, ipykernel, jupyterlab'
python -m abacus_core.materialize --project-root /work --check
suite_status=0
python scripts/run_required_suite.py tests/shared notebook/tests tests/tooling || suite_status=$?
typecheck_status=0
python -m mypy --cache-dir /tmp/abacus-mypy-cache || typecheck_status=$?
if (( suite_status != 0 || typecheck_status != 0 )); then
    exit 1
fi

printf '[3/5] Run the generated Python export\n'
python notebook/Abacus_Unified_STGNN_FINAL.py

printf '[4/5] Execute every notebook cell in a fresh Python kernel\n'
python -m nbconvert --to notebook --execute \
    --ExecutePreprocessor.kernel_name=python3 \
    --ExecutePreprocessor.timeout=240 --ExecutePreprocessor.startup_timeout=60 \
    --ExecutePreprocessor.allow_errors=False \
    --output=abacus-verified --output-dir=/tmp \
    notebook/Abacus_Unified_STGNN_FINAL.ipynb

printf '[5/5] Run CSV fixtures and the published-data gate in an isolated environment\n'
python -m venv /tmp/abacus-csv-env
PIP_CONFIG_FILE=/dev/null /tmp/abacus-csv-env/bin/python -I -B -m pip --isolated install \
    --index-url https://pypi.org/simple --require-hashes --only-binary=:all: \
    -r ci/requirements-csv-quality.lock
/tmp/abacus-csv-env/bin/python -I -B /work/ci/test_csv_quality.py \
    --notebook /work/notebook/Abacus_Unified_STGNN_FINAL.ipynb \
    --script /work/notebook/Abacus_Unified_STGNN_FINAL.py \
    --scratch-root /tmp/abacus-csv-fixtures
/tmp/abacus-csv-env/bin/python -I -B /work/ci/check_csv_quality.py \
    --notebook /work/notebook/Abacus_Unified_STGNN_FINAL.ipynb \
    --script /work/notebook/Abacus_Unified_STGNN_FINAL.py \
    --data-root /work/data --scratch-root /tmp/abacus-csv-data \
    --require-derived
CHECKS

printf 'PASS: image, test suites, Python export, notebook execution, and CSV validation.\n'
