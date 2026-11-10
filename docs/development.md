# Development

How to set up the environment, run the tests, and what CI checks on every
pull request. For what the repository is structured like, see
[docs/architecture.md](architecture.md). For the CSV/config contracts the
tests and gate check against, see [docs/data-contracts.md](data-contracts.md).

## Environment setup

`scripts/setup.sh` is the one-command bootstrap and can be run standalone,
without an existing checkout. It requires `git` and `docker` on `PATH`, and
checks:

1. If the current directory is already inside a git worktree whose
   `remote.origin.url` matches one of the accepted forms for
   `jsogarro/abacus` (https, `https://...git`, `git@` SSH, or `ssh://` SSH),
   it uses that checkout directly.
2. Otherwise, if the target directory (default `./abacus`, or the script's
   first argument) already exists, it must already be a git repository; if
   not, the script errors `error: <target_dir> exists but is not a Git
   repository` and exits 1.
3. Otherwise it clones fresh: `git clone
   https://github.com/jsogarro/abacus.git "$target_dir"`.

Whichever path resolved the checkout, the script re-checks the resolved
directory's origin matches the expected repository and errors if it doesn't
(catching the case where an unrelated repo already occupies the target path).
It then checks the Docker daemon is reachable (`docker info`), builds the
image tagged `abacus` from the resolved checkout, and runs the image's
default command with the checkout bind-mounted read-write at `/work`
(`docker run --rm -v "$repo_dir:/work" abacus`). Because no command override
is given, this runs the notebook test suite (see
[The Docker image](#the-docker-image) below), not JupyterLab, and since
there is no `-p` port-publish flag, a Jupyter server started this way would
not be reachable from the host. Rerunning the script is safe: the identity
checks succeed once a valid checkout exists, so it re-validates and rebuilds
(fast, via Docker's build cache) rather than re-cloning.

## The Docker image

`Dockerfile` is a single-stage build from `python:3.12.8-slim-bookworm`,
pinned by digest. It sets `PYTHONUNBUFFERED=1`, `PYTHONDONTWRITEBYTECODE=1`,
`PIP_NO_CACHE_DIR=1`, `MPLCONFIGDIR=/tmp/matplotlib`, and pins
`OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/`MKL_NUM_THREADS` to `1` so numeric
library thread pools don't oversubscribe CPU inside a container.

Only `requirements-ci.txt`, `requirements-typing.in`, and
`requirements-typing.lock` are copied into the image: the source repository
itself is not baked in; `.dockerignore` excludes everything else from the
build context. Dependency installation happens in a deliberate order (with a
comment explaining why): first `torch` is installed alone from PyTorch's CPU
wheel index (`--index-url
https://download.pytorch.org/whl/cpu`), because letting pip's default
resolver pick it up from `requirements-ci.txt` directly would pull the
multi-gigabyte CUDA build; then the rest of `requirements-ci.txt`; then
`requirements-typing.lock`, installed with `--constraint requirements-ci.txt`
so the typing/dev-tool lock cannot upgrade anything the runtime file already
pinned; then `pip check` to verify no conflicts. A non-root user
(`abacus`, uid 10001) is created and the image switches to it with `USER
10001:10001` before the final command.

Rather than baking `src/` into the image or setting `PYTHONPATH` (which
isolated subprocesses run with `python -I` ignore), the image writes a `.pth`
file into the interpreter's site-packages directory containing the single
line `/work/src`. This makes `abacus_core` resolve from whatever checkout is
bind-mounted at `/work` at container run time: the image expects the repo to
arrive by mount, not by copy.

`EXPOSE 8888` documents the Jupyter port but does not publish it; a `docker
run` invocation that wants a reachable JupyterLab server must add `-p
8888:8888` itself. The default `CMD` is `python -m unittest discover -s
notebook/tests`, so running `docker run abacus` with no override runs the
notebook test suite, not a Jupyter server. JupyterLab is installed
(`jupyterlab==4.4.10` in `requirements-ci.txt`) and can be launched
explicitly (see [Opening JupyterLab](#opening-jupyterlab) below).

## Running tests

`scripts/verify-local.sh` is the full local verification path. It takes no
arguments and requires Docker. Mypy runs even after a required suite fails;
either failure stops subsequent checks. Other checks stop at the first failure
under `set -euo pipefail`. It runs:

1. **Build**: `docker build -t abacus "$repo_root"`, rebuilding the image
   from the current checkout so any Dockerfile or requirements change is
   picked up.
2. **Image + test suites**: runs a container with the repository
   bind-mounted **read-only** at `/work` (the checkout is never written to
   during verification). Inside: `pip check`; a sanity import of `IPython`,
   `ipykernel`, `jupyterlab`; `python -m abacus_core.materialize
   --project-root /work --check` (verifies the published `data/derived-v5/`
   pair without writing anything); `python scripts/run_required_suite.py
   tests/shared notebook/tests tests/tooling`; `python -m mypy --cache-dir
   /tmp/abacus-mypy-cache`.
3. **Python export**: runs `notebook/Abacus_Unified_STGNN_FINAL.py`
   directly.
4. **Notebook execution**: executes every cell of
   `notebook/Abacus_Unified_STGNN_FINAL.ipynb` in a fresh kernel via
   `nbconvert --to notebook --execute` (`--ExecutePreprocessor.timeout=240`,
   `--ExecutePreprocessor.allow_errors=False`, so any cell error fails the
   run), writing the executed notebook to `/tmp/abacus-verified.ipynb`
   inside the container; nothing is written back into the committed
   notebook.
5. **CSV fixtures and gate**: creates a separate Python virtual environment
   inside the container, installs `ci/requirements-csv-quality.lock` with
   `--require-hashes --only-binary=:all:` under `pip --isolated` (a
   deliberately minimal environment, isolated from the image's main
   dependency set), then runs `ci/test_csv_quality.py` and
   `ci/check_csv_quality.py --data-root /work/data --require-derived` under
   `python -I -B` with a scratch root under `/tmp`.

A final line prints `PASS: image, test suites, Python export, notebook
execution, and CSV validation.`, reached only if every step above succeeded.

The required-suite runner discovers the three suites (`tests/shared/`,
`notebook/tests/`, and `tests/tooling/`) through standard-library unittest,
in a separate interpreter per directory. Each suite must discover and pass at
least one test; skips and expected failures fail the gate. The runner rejects
unawaited coroutine methods and uniterated generator methods and prints a JSON
summary. This does not prove that every counted test executed its body.
There is no
`[tool.pytest]` section in `pyproject.toml`. `tests/shared/test_verify_local.py`
independently tests `verify-local.sh`'s own orchestration logic (mount flags,
failure propagation, argument rejection) by substituting a fake `docker`
script on `PATH`, without needing a real Docker daemon.

`tests/gpu` is a fourth directory that none of the above runs: it exercises the
CUDA fit path on a real GPU and every test skips without one, so it passes
trivially on a laptop and in CI. Run it on the GPU box with
`python -m unittest discover -s tests/gpu`; the Vast preflight is meant to run
it before any benchmark or registered run and to refuse to start if it fails.
It does not compare CPU and CUDA forecasts: the registered run is CUDA-only (DU-008).

A handful of test files spawn mypy subprocesses as typing canaries and share
one on-disk incremental cache directory via `tests/shared/_mypy_cache.py`,
because a cold `mypy --strict` invocation costs roughly 14x a warm one against
the shared cache (12.8 s against 0.9 s, per that module's own measurement).
Three of the four (`test_csv_contracts.py`, `test_csv_snapshots.py`,
`test_csv_writes.py`) pass `--strict` explicitly; `test_delivery.py` passes
only `--config-file pyproject.toml`, which sets `strict = true` anyway.
`notebook/tests/test_csv_source.py` runs a fifth `--strict` canary but gives it
a private cache directory under its own temporary root rather than joining the
shared one.

## Typing

`pyproject.toml` configures mypy under `[tool.mypy]`: `python_version =
"3.12"`, `files = ["src/abacus_core", "scripts/run_required_suite.py"]`
(the shared package and required-suite runner), `strict = true`, plus `disallow_any_explicit`,
`disallow_any_unimported`, `warn_unused_ignores`, `warn_unused_configs`, and
the `pydantic.mypy` plugin (with `init_typed`, `init_forbid_extra`, and
`warn_required_dynamic_aliases` all enabled under `[tool.pydantic-mypy]`).

`requirements-typing.in` and `requirements-typing.lock` are a source/compiled
pair in the `pip-compile`/`uv pip compile` sense: `.in` lists the direct
typing/dev-tool packages (`mypy`, `pydantic`, `pydantic-core`, `pandas-stubs`,
`types-requests`, `coverage`, `build`, `setuptools`, `pip`, `nbconvert`), and
`.lock` is the fully resolved output including the full transitive closure,
pinned to exact versions but not to hashes: unlike
`ci/requirements-csv-quality.lock`, it carries no `--hash` entries and is not
installed under `--require-hashes`. The `.in` file's header comments document
the exact regeneration procedure: it must be resolved jointly with
`requirements-ci.txt` (using the existing lock as a constraint, producing a
joint lock, then re-resolving `.in` against that joint lock) specifically to
avoid upgrading existing runtime, tool, or transitive pins.
`requirements-ci.txt` states at its own top that it is the direct-pins file
for the runtime, not a full transitive lock; the actual resolved environment
is instead recorded by CI (see [CI workflows](#ci-workflows) below).

`src/abacus_core/py.typed` is a marker file holding a single newline,
declared as package data in `pyproject.toml`
(`[tool.setuptools.package-data]`). Per PEP 561, its presence in the
installed package tells type checkers that `abacus_core` ships inline
annotations and should be type-checked when a consumer imports it, rather
than treated as untyped.

## CI workflows

Both workflows under `.github/workflows/` trigger on `pull_request` against
`main`, `push` to `main`, and `merge_group`, with `permissions: contents:
read` only. `main`'s branch protection rule requires their specific check
names, so neither job may be renamed casually.

**`shared-tests.yml`** (`abacus-shared-tests`, `ubuntu-24.04`, 45-minute
timeout) builds the same `abacus` Docker image developers use locally (via
`docker/build-push-action@v6` with GitHub Actions layer caching), records the
resolved environment (`python --version`, `pip freeze`, `pip check`,
uploaded as an artifact), then runs `python scripts/run_required_suite.py
tests/shared notebook/tests tests/tooling` and mypy inside the
image with the checkout bind-mounted read-write at `/work`. Mypy runs even if
the required suite fails. Both workflows use `.github/scripts/gate-scope.sh`
to skip expensive steps when only documentation paths change or the pull
request is a draft (marking it ready for review re-runs the gate); each
required job still reports once. A new push to a pull request cancels that
PR's in-flight run. The CSV job goes one step further: `gate-scope.sh`
also reports whether any input of the full inventory gate changed (`data/`,
`src/abacus_core/`, `config/`, `resources/`, `ci/`, the CSV workflow and
`.github/scripts/`). When none did, the job runs
`check_csv_quality.py --parity-only`, which still checks notebook/export
parity but does not replay the data, because the inventory verdict cannot
differ from the one already required on `main`. The shared-tests job
likewise skips its expensive steps when every changed path is one it never
reads (`ci/`, `verification/`, the CSV workflow, the PR
template, `.gitignore`); the list lives in `gate-scope.sh` as
`SHARED_UNREAD`, and a new test that reads one of those paths must remove
it from that list.

The shared-tests job has two tiers. The fast tier (`tests/shared`,
`notebook/tests`, `tests/tooling`) runs on every non-draft pull request and
takes a few minutes. The heavy tier (`tests/heavy`) executes the whole
notebook once, end to end, and runs the 1,000-seed Granger sweeps; it takes
over an hour. It runs when a pull request changes one of its inputs
(`HEAVY_INPUTS` in `gate-scope.sh`: the notebook, `src/abacus_core/`,
`data/`, `config/`, `resources/`, the harness helpers, the image and the
shared workflow), nightly on `main`, and in the merge queue, but not on a
push to `main`. A test belongs in `tests/heavy` when it takes minutes and
what it proves cannot change unless one of those inputs does. Run it locally
with `python scripts/run_required_suite.py tests/heavy` inside the image. This covers most
of `verify-local.sh`'s steps 1–2, though it omits step 2's `python -m
abacus_core.materialize --project-root /work --check` and the
`IPython`/`ipykernel`/`jupyterlab` import probe, and it runs none of steps
3–5: there is currently no CI workflow that executes the notebook or its
Python export; only `verify-local.sh` does.

**`csv-quality.yml`** (`abacus-csv-quality`, `ubuntu-24.04`, 65-minute
timeout) deliberately does not use the project Docker image: its own
comment explains that running the CSV/data checks inside the full project
image "would silently discard" the property of proving they hold without the
full dependency surface. It installs `ci/requirements-csv-quality.lock` with
`--require-hashes --only-binary=:all:` under a minimal `python -I`
environment on a pinned Python 3.12.8 runner, then runs `ci/test_csv_quality.py`
and `ci/check_csv_quality.py --data-root ... --require-derived` directly on
the runner. This is functionally `verify-local.sh`'s step 5, run the same
way (isolated, hash-locked, `python -I -B`), just on bare metal instead of
inside a container's `bash -se`; `verify-local.sh` reproduces this
workflow's logic locally rather than folding these checks into the image's own
dependency set.

## Cloud GPU box

No instance has been rented yet, so every field below is unfilled. Replace
each placeholder when an instance exists.

| Field | Value |
|---|---|
| Instance type | `<TODO: instance type>` |
| Connection command | `<TODO: connection command>` |
| Workdir | `<TODO: workdir>` |
| Output location | `<TODO: output location>` |
| Billing and shutdown owner | `<TODO: billing and shutdown owner>` |
| Data retention | `<TODO: data retention>` |

Facts that hold regardless of the instance:

- The pinned image installs CPU-only Torch, so it does not use a GPU as built.
- Ordinary Vast instances are containers with no Docker-in-Docker (see
  [Vast.ai: manage instances](https://docs.vast.ai/guides/instances/manage-instances)),
  so the project image cannot be run inside one with `docker run`.
- Each person gets their own authorized access. No private keys go in the
  repository or in chat.

## Editor setup

[docs/vscode-setup.md](vscode-setup.md) recommends VS Code because it opens
`.ipynb` files directly, and covers installation and the four extensions
declared in `.vscode/extensions.json`'s `recommendations` array (which VS
Code offers to install automatically on opening the folder): `ms-python.python`
(Python/interpreter support), `ms-toolsai.jupyter` (the notebook editor),
`ms-toolsai.datawrangler` (a point-and-click DataFrame/CSV viewer), and
`mechatroner.rainbow-csv` (column-coloring and querying for the project's
wide CSV files). Connecting VS Code to a Jupyter kernel against the project's
pinned Docker environment is noted as documented separately, once that setup
lands. It is not covered by `vscode-setup.md` today. Because
`extensions.json` cannot pin extension versions, the doc suggests rolling
back a broken auto-update via the Extensions view's "Install Another
Version" or `code --install-extension <id>@<version>`.

## Opening JupyterLab

After running `scripts/verify-local.sh` successfully, launch the server
explicitly (this overrides the image's default `unittest` command and adds
the port publish the Dockerfile's `EXPOSE` alone doesn't provide):

```bash
docker run --rm -it -p 127.0.0.1:8888:8888 -v "$PWD":/work abacus \
    python -m jupyterlab --ip=0.0.0.0 --port=8888 --no-browser --ServerApp.root_dir=/work
```

`abacus` is the tag both `scripts/setup.sh` and `scripts/verify-local.sh`
build. If you followed `README.md`'s build step instead, it tags the same
image `abacus-v5-contract-check`; substitute that name.

Open the tokenized localhost URL printed in the terminal, open
`notebook/Abacus_Unified_STGNN_FINAL.ipynb`, and use "Restart Kernel and Run
All Cells." Edits save through the `/work` mount; no `ABACUS_*` environment
variables are required; the optional `ABACUS_GRAPH_WORKERS` (a positive integer) sets how many
forked workers build the Arm 1 graphs in Tasks 3.1.2 and 3.4.1; unset, it is the
usable CPUs minus one, capped by available memory. It changes no number (D-082). See `README.md`'s "Running the project" section for
the full walkthrough, including how to regenerate the notebook's Python
export after an edit.

## Contribution conventions

`.github/pull_request_template.md` requires three free-text sections in
every pull request: **Context** (why the change is needed, linking the plan,
discussion, or issue it comes from), **Changes** (what changed, at a level a
reviewer can follow file by file), and **Testing** (commands run and their
results, or an explicit statement of why testing doesn't apply). Changes
arrive by pull request from a branch, never a direct push to `main`, and
each pull request lands as a single commit (either kept to one commit on the
branch, or squash-merged), so a revert is always one step. At least one
teammate review is required before merge.
