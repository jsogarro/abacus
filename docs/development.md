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

## Vast GPU VM

The Vast tooling pins the [official Vast CLI](https://github.com/vast-ai/vast-cli)
to v1.11.0. Install it with one command; it creates the ignored virtualenv
`.venv-vast/` from the hash-locked `infra/vast/requirements-operator.lock`
(binary wheels only), checks the installed version, and prints the export
line to add to your shell:

```bash
bash scripts/vast/session.sh install
export VASTAI_BIN="$PWD/.venv-vast/bin/vastai"
```

The CLI is operator tooling only, so it is not in `requirements-ci.txt` or
the project image. To change its version, edit
`infra/vast/requirements-operator.in` and `PINNED_CLI_VERSION` in
`scripts/vast/manage.py` together, then regenerate the lock with the `uv pip
compile` command recorded in its header.

On first setup, configure and verify the CLI account key:

```bash
"$VASTAI_BIN" set api-key
"$VASTAI_BIN" show user
```

Enter the key at the CLI prompt. Vast stores it in the operator's local CLI
configuration; it is not stored in the Abacus instance or team config. Keep
`VASTAI_BIN` set in the shell used for the commands below; the management
script uses it to find the pinned CLI even when Python's user scripts
directory is not on `PATH`.

### Quick start: your own box in three commands

After the one-time setup above (CLI installed, API key set, and
`infra/vast/instance.json` filled in with your SSH key fingerprint and
`source_sha`), run these from your checkout. `source_sha` must be a commit your
checkout has; `up` refuses otherwise, before renting anything.

```bash
bash scripts/vast/session.sh up                  # rent, prepare, stage the exact source, set up, preflight
bash scripts/vast/session.sh costs               # spend so far against your caps
bash scripts/vast/session.sh fetch --run <name>  # copy a run back and verify it; the box keeps running
bash scripts/vast/session.sh down --run <name>   # copy a run back, verify it, then stop
```

`up` runs `manage.py plan`, prints the cheapest offer inside your caps with its
hourly price and the configured caps, and asks before it rents. `--yes` skips
only that question, and `--offer-id <id>` picks a different offer from the
plan. It then creates the VM (or starts your recorded stopped one, running
`reconcile` first when a stop is unconfirmed), waits for SSH, runs
`host_prep.sh` as root, sends the exact `source_sha` as a git bundle (no
GitHub credentials reach the VM) with `instance.json` at mode 600, and runs
`setup.sh` and `preflight.sh` as the `abacus` account. It ends by printing the
SSH and notebook tunnel commands. Rerunning it reuses a running or stopped box
instead of renting another.

Restarting a stopped box, or reusing a running one that is past its runtime
deadline or `max_total_usd` estimate, first prints the budget left and asks you
to confirm you reviewed it. `--yes` never answers that question, because the
review is the only place a person sees the spend so far; pass
`--budget-reviewed` to state, for an unattended run, that you did. If `up`
fails after it rented or resumed a box, the last thing it prints is the
instance ID and the commands that stop or destroy it, because the box bills
until one of them runs.

`down --run <name>` copies `~/abacus/outputs/<name>/` (plus
`~/abacus/provenance/<source_sha>.json` as `provenance.json`) into a temporary
sibling directory, checks file count, total bytes, and per-file SHA-256 against
the VM, writes a `VERIFIED` manifest, renames it into `vast-outputs/<name>/`
(git-ignored), and only then stops the box (re-issuing `stop` and polling until
`stopped`). Without `--run` it just stops. Run `down` at the end of the day,
not between runs: stopping releases the GPU to other renters, and `start` waits
until it is free again, which can take hours or never happen. A stopped box
still bills for its disk; `down --destroy --run <name>` (or `--destroy
--no-outputs` when there is nothing to keep) deletes it after a confirmation
prompt and ends all charges. `--yes` skips only prompts, never the output
check. `costs` shows hours, estimated spend, your caps and what is left under
`max_total_usd`. The steps below are what these commands run, kept as the
reference and as the fallback when one fails midway.

### Provision an instance

The versioned `infra/vast/instance.example.json` is the shared team default.
It selects the recommended Ubuntu 22.04 VM template observed on 7 November
2026, a 130 GB disk, one RTX 5090, a $1/hour offer ceiling, a six-hour
initial session, and a $100 overall planning budget. At the hourly ceiling,
the first active session estimates at most $6 before bandwidth or retained
storage. Offer availability and prices must be checked again before renting.

Copy this shared default into the ignored, operator-specific config. Register
your public SSH key in Vast and set its fingerprint in
`operator_ssh_key_fingerprint`. Set `source_sha` to the full commit you will
check out on the VM; that commit must contain these setup scripts. The commit
cannot be baked into its own versioned config, so each operator records it in
the ignored copy. Confirm the selected template hash and image identity at
planning time. The template name alone does not provide an immutable image
identity. The API key and SSH private key stay on the operator's machine.

The example's 32,000 MB GPU RAM and 64,000 MB system RAM minimums represent
nominal 32 GB VRAM and 64 GB system RAM. Vast may report usable capacity below
32,768 MB and 65,536 MB for hardware advertised at those sizes. The plan
checks advertised offer capacity; check the actual VM allocation after create.

```bash
cp infra/vast/instance.example.json infra/vast/instance.json
python3 scripts/vast/manage.py validate --config infra/vast/instance.json
python3 scripts/vast/manage.py plan --config infra/vast/instance.json
```

Review the plan's offer ID, resources, price, and runtime estimate. Only after
reviewing the exact offer, create the instance with its ID from the plan:

```bash
python3 scripts/vast/manage.py create --config infra/vast/instance.json \
    --offer-id <offer-id> --acknowledge-manual-runtime
```

`create` rents a paid instance. `manage.py` keeps the instance ID and billing clock in `~/.abacus/vast/`, a directory it creates with owner-only permissions, and refuses to use one that other users can write to. The configured runtime and total values are
pre-action checks; they are not provider-enforced limits or an automatic stop.
The $100 value does not cap the account balance or cumulative charges. The
operator must stop the instance manually, monitor actual spend, and destroy it
after preserving outputs to end retained-storage charges. `status` and `start`
report `cost_visibility`: hours since create, estimated spend at the recorded
hourly rate for the hours the box ran plus the disk rate for the hours it was
stopped (a state from before running time was tracked charges every hour at the
GPU rate), and
a warning once the runtime deadline or `max_total_usd` estimate is passed.
`start` is cumulative: it refuses unless the estimated spend so far plus this
start's worst case (hourly price times `max_runtime_hours`) fits under
`max_total_usd`, and refuses when the recorded state cannot say what was spent.
Running time is banked when `stop` or `reconcile` confirms the box stopped; if
that was never confirmed, the open interval keeps counting at the GPU rate, which
errs high. A box that ran an hour and then sat stopped for two days therefore
costs about an hour of GPU plus its disk in the estimate and can still start to
hand back its outputs. When the budget is genuinely used up, `start` says so: raise `max_total_usd`
(default ceiling $100, overridable per run with `--max-total-usd` /
`ABACUS_VAST_MAX_TOTAL_USD`, or `none` with `--no-price-ceiling`) only after
checking the Vast bill, or destroy the box and lose what is on it. Default
validation ceilings are $5/h (`max_hourly_usd`), 72 h (`max_runtime_hours`),
and $100 total (`max_total_usd`).

A fresh VM logs you in as root. Prepare the host once from your local checkout
before anything else:

```bash
ssh -p <port> root@<host> 'bash -s -- --operator abacus' < scripts/vast/host_prep.sh
```

It creates the unprivileged `abacus` account (docker group, root's SSH keys),
installs the host commands setup and preflight call, and installs the pinned
NVIDIA Container Toolkit, restarting Docker after a fresh install. Vast's
`cuda-12.9.1-auto` VM image configures Docker's `nvidia` runtime but ships
without the toolkit, so `docker run --gpus all` fails until this runs. Rerunning
it on a prepared host installs nothing. It never installs drivers or Docker.

It also stops automatic upgrades (the apt timers and `unattended-upgrades`,
including a run already in flight) and holds the installed NVIDIA driver
packages and the running kernel's packages, then checks `apt-mark showhold`
lists them. An unattended upgrade once replaced the driver under a running box,
so the loaded module no longer matched its library and every GPU call failed
until a reboot. The NVIDIA Container Toolkit is pinned to one version at install
but deliberately not held, so its security fixes stay installable by hand. With
upgrades off and the driver and kernel held, apt delivers no security fixes for
them: that is acceptable for a rental of hours or a day, not for a box kept for
weeks. To take updates, release the holds and reboot afterwards:

```bash
sudo apt-mark unhold $(apt-mark showhold)
sudo apt-get update && sudo apt-get upgrade
sudo reboot
```

Host prep waits up to 5 minutes for the dpkg lock before it installs anything.
If your SSH key has a passphrase, load it with `ssh-add` first. Log in as
`abacus` for every later step.

Run setup from a clean Abacus checkout at the configured source commit on the
VM. Transfer the ignored `infra/vast/instance.json` config to that checkout
over a protected channel, then prepare and check the runtime:

```bash
bash scripts/vast/setup.sh --root "$HOME/abacus"
bash scripts/vast/preflight.sh --root "$HOME/abacus"
```

Setup stages the source read-only and preserves `$HOME/abacus/outputs` across
reruns. If the runtime image is lost (`docker image prune`, say) and setup
rebuilds it for the same source, the new image has a new ID: setup moves the
old runtime manifest into `$HOME/abacus/provenance/superseded/` with a
timestamp (not deleted) and records the new one, so `serve_notebook.py` still
sees exactly one pinned image. A manifest for the same image ID whose contents
differ is never rewritten: setup stops and says to inspect it and move it into
`superseded/` yourself. The preflight checks host GPU and driver visibility, verifies the
runtime image against its provenance, and runs a small float32 matrix multiply
with networking disabled and source mounted read-only. It writes sanitized
evidence under `$HOME/abacus/provenance/gpu-preflight-*.json`, including host
architecture, GPU name and driver, compute capability, and pinned Torch/CUDA
versions. It does not record environment variables or credentials. A passing
preflight confirms CUDA execution inside the runtime; it does not show that an
Abacus fit uses the GPU. This setup has no supported Abacus training launcher,
so do not treat preflight success as a model run or GPU timing.

### Open the VM notebook from a local computer

After VM setup and preflight, the operator can start JupyterLab in the pinned
GPU runtime from an SSH session on the VM. The helper verifies the staged
source and image provenance, mounts source read-only and `/outputs` writable,
and publishes Jupyter only on VM localhost. Keep this SSH session open:

```bash
python3 scripts/vast/serve_notebook.py --root "$HOME/abacus" --port 8888
```

On the local Mac, use the VM host and mapped SSH port shown in the Vast
console. The operator's private key stays local:

```bash
ssh -i "$HOME/.ssh/abacus_vast_ed25519" -p <mapped-ssh-port> \
    -N -L 127.0.0.1:8888:127.0.0.1:8888 <vm-user>@<vm-host>
```

**Recommended: connect local VS Code to this server.** With the tunnel open,
open `notebook/Abacus_Unified_STGNN_FINAL.ipynb` in VS Code (Jupyter extension
`ms-toolsai.jupyter`), choose **Select Kernel → Existing Jupyter Server**, and
paste the tokenized `http://127.0.0.1:8888/...` URL printed on the VM. The
notebook file stays in your local checkout, so cell edits save and commit as
usual, while cells execute on the VM GPU. Paths inside cells resolve on the
VM (`/work` read-only, `/outputs` writable). The kernel imports
`src/abacus_core` and `notebook/*.py` from the staged commit, so a module edit
takes effect only after you commit and push it, set `source_sha` to that
commit, transfer it, and rerun `setup.sh`; a cached runtime image makes that a
few minutes.

Alternatively, open the same URL in a local browser. Its kernel runs on the VM with the pinned
GPU runtime; the browser runs locally. Open
`notebook/Abacus_Unified_STGNN_FINAL.ipynb` there. The staged source is
read-only, so save experimental outputs under `/outputs` and edit committed
notebook source in the local repository. This connection proves a remote
kernel can start; an actual Abacus fit still needs its separate GPU-use test.

To time a full headless run instead, execute every notebook cell in the same
pinned runtime from an SSH session on the VM:

```bash
python3 scripts/vast/serve_notebook.py --root "$HOME/abacus" \
    --execute "run-$(date -u +%Y%m%dT%H%M%SZ)"
```

A hung cell would otherwise bill until someone notices. `--max-hours <h>` (or
`ABACUS_RUN_MAX_HOURS`) stops the run after that long, and when neither is given
a headless run defaults to `rental.max_runtime_hours` from the staged
`infra/vast/instance.json` (with a warning and no limit if that file is missing).
Interactive JupyterLab has no limit at all, so stop the box when you finish. The
container gets SIGTERM, the runner saves the notebook as far as it got, and
`timing.json` records `timed_out: true` and exit code 124. Set it to the
runtime you have left. `execute_notebook.py` also saves on SIGTERM, so a plain
`docker stop` keeps the partial notebook.

Both containers drop all capabilities, forbid privilege escalation, run as your
user with a read-only root filesystem and a tmpfs `/tmp` (`HOME` is `/tmp`), and
mount the source read-only. The headless run also has no network: the notebook
reads only the staged source. JupyterLab keeps Docker's default bridge network,
because its port is published through it, and has a writable `/outputs`. There
is no memory or process limit, so an out-of-memory kernel can still take the
VM's memory.

Only `ABACUS_6A_*` variables and `serve_notebook.FORWARDED_VARS`
(`ABACUS_BENCH_ROOT`, `ABACUS_PHASE3_BUNDLE`, `ABACUS_WORKER_GPUS`,
`ABACUS_MPS_PIPE_PREFIX`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, with `OMP_NUM_THREADS` defaulting to `1`) set in that
shell reach the container (plus `ABACUS_CODE_COMMIT`, taken from the staged
commit marker when it is a 40-hex SHA), so a full-matrix run is, for example,
`ABACUS_6A_FULL=1 ABACUS_6A_WORKERS=30 python3 scripts/vast/serve_notebook.py ... --execute <run>`.
Passing `--mps` starts one per-GPU CUDA MPS daemon inside the container and
stops them on exit (`serve_notebook.py mps-check --container abacus-run-<run>`
verifies every GPU has an `nvidia-cuda-mps-server`).
The test period also needs `ABACUS_6A_FREEZE` and `ABACUS_6A_EXPECT`, a verified
freeze and its expected context as paths the container can read, and refuses to
start without them (D-087).
On the CPU (`ABACUS_6A_DEVICE` unset), the fit loop runs one-thread worker
processes, so wall time scales with vCPUs; size `ABACUS_6A_WORKERS` a little
below the vCPU count. `fit_workers` defaults to the smaller of 6 and the usable
CPUs, and caps the count by host RAM (an estimated 2 GiB per worker, not
measured), printing the cap. On CUDA, the registered path (DU-008), every
spawned worker also holds its own CUDA context, plus the inputs of the groups
in flight. We haven't measured GPU memory per worker; check `nvidia-smi` before
raising `ABACUS_6A_WORKERS`. The forwarded settings are recorded in
`timing.json`.

Everything a run produces lands in `$HOME/abacus/outputs/<run>/`, even when a
cell fails or the kernel dies: the executed notebook (saved after every cell,
with each cell's start and end time in its `metadata.execution`),
`notebook.log` (one line when each cell starts and ends, with its duration, and
the full traceback on failure; `tail -f` it to watch progress), `run.log` (the
container's own output, including kernel messages), `nvidia-smi.csv` and
`timing.json`.
`timing.json` records the source commit, runtime image ID, GPU names, GPU
driver version (null if unavailable), UTC start time, wall-clock seconds
(including container start), and the exit code; a failing cell gives a non-zero exit code. During the run a background
`nvidia-smi` sampler writes `nvidia-smi.csv` (1 s interval) next to it, and
`timing.json` adds `gpu_util_mean`, `gpu_util_max`, `gpu_mem_used_mib_max`
(null without samples), `gpu_sampler_error`, and `cpu_count`; the container
also sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `PYTORCH_NVML_BASED_CUDA_CHECK=1`.
`preflight.sh` additionally runs `python -m unittest discover -s tests/gpu` as the operator account
in the pinned runtime when the staged source has `tests/gpu`, and fails if
it fails or runs zero tests. The run name must not already
exist. Copy the run directory off the VM before destroying the instance.

### Watch a run unattended

`scripts/vast/watch_run.py` launches a headless run from your computer and watches it until it
succeeds or halts, so an overnight run does not need anyone to check in. Start it after
`session.sh up`, on a computer that stays awake (`caffeinate -i` on a Mac):

```bash
caffeinate -i python3.12 scripts/vast/watch_run.py --run "run-$(date -u +%Y%m%dT%H%M%SZ)" \
    --max-hours 8 --env ABACUS_6A_FULL=1 --env ABACUS_6A_DEVICE=cuda --env ABACUS_6A_WORKERS=4
```

`--env` accepts `ABACUS_6A_*` settings plus every variable in
`serve_notebook.FORWARDED_VARS` (`ABACUS_BENCH_ROOT`, `ABACUS_PHASE3_BUNDLE`,
`ABACUS_WORKER_GPUS`, `ABACUS_MPS_PIPE_PREFIX`, `OMP_NUM_THREADS`,
`MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`), matching what the container
receives. Every two minutes (`--interval`, default `120` s) it re-resolves the
VM's SSH address, reads `outputs/<run>/` on the VM, syncs outputs off-box via
rsync + `sha256sum` (`--sync-dir` / `--no-sync`), checks heartbeat freshness
and grace (`--heartbeat-file`, `--heartbeat-max-age-minutes` 10,
`--heartbeat-grace-minutes` 20), checks Vast credit against live burn (`< 3 h`
and `< 1 h` alarms), and checks spend with `manage.py status`. Under `--mps`,
it also runs `serve_notebook.py mps-check` 5 minutes after launch. When the
attempt writes `timing.json` it copies the run back with `session.sh fetch`
(retried with backoff) and decides:

| Outcome | Action |
|---|---|
| exit 0 | done; macOS notification (and `hc send` when `--hc-target` is set); the box stays up |
| CUDA out of memory, NVML/CUDA/MPS init loss, `BrokenProcessPool`, a dead kernel, `Killed`, a full disk, a CUDA launch or NCCL error, a launcher that died, or 45 minutes with neither a new `notebook.log` line nor a minute of container CPU time (the watcher stops that container; the CPU check keeps a long cell from looking stalled) | relaunch on the same commit as `<run>-retryN`, at most three times (`--infra-retries`, default `3`); out of memory halves `ABACUS_6A_WORKERS`; an MPS infra error under `--mps` disables MPS, drops `ABACUS_MPS_PIPE_PREFIX`, alerts, and relaunches without MPS unless `--no-mps-fallback` is set |
| the box stopped | `session.sh up --yes --budget-reviewed` (restart, restage, preflight), then relaunch; counts as a retry |
| SSH gone for six polls while the box reports running | halt: restaging would start a second run beside the first |
| a traceback or any other non-zero exit | one autofix (`--code-fixes`, default `1`): `claude -p` fixes it test-first in a new worktree on `autofix/<run>-1` and commits; the watcher pushes that branch through the pre-push gate; `set_source_sha` leaves `infra/vast/instance.json` untouched and writes a per-box (or per-run) config copy (`instance.<box-or-run>.json`, mode `600`, named in every later alert), restages the box with `session.sh up --provisional`, and relaunches as `<run>-autofix1` |
| the run hit `--max-hours`, a cap is used up, the spend is unknown, or the watcher itself fails | halt: notification, the box stays up |

The watcher never stops or destroys the box and never rents a new one. Before any relaunch it
requires the spend so far plus one more attempt's worst case (listed rate × `--max-hours`) to fit
under a ceiling fixed at the start: the spend then, one attempt's worst case, and `--extra-usd`
(default $50), capped at the effective `max_total_usd` (overridable via `--max-total-usd` /
`ABACUS_VAST_MAX_TOTAL_USD`, or uncapped with `--no-price-ceiling`). It checks again after an
autofix session and after a restage, since both bill while the box idles.

A run that went through an autofix is **provisional**: the success notification says so, and its
commit has had no human review. It is not the registered run. Because the fix changes the tree,
`run-validation` refuses a bundle built before it, so the registered run repeats from the merged
fix. The autofix session cannot push, run `ssh`, `scp`, `vastai`, `gh` or the `scripts/vast` tools,
and its environment carries no Vast key, SSH agent or GitHub token; it still runs with your
account's file access. Events are appended to `vast-outputs[/<box>]/<run>.watch.md` (`--log` moves
it); the autofix session's transcript and any diagnosis it wrote sit beside the run in
`vast-outputs[/<box>]/`.

The helper is operated by the VM account that built the Docker image. It is
not a per-teammate launcher: sharing one Jupyter token would share one server
and its output access. Team members need a separate managed runtime and output
path before using their own notebook server.

### Add or remove team keys

Copy the team example to its ignored operator-specific file. Add each
teammate's own public key; keep private keys on their owners' computers. Set
the connection host and port, a non-root SSH account with non-interactive sudo
access, the operator's local SSH identity and known-hosts file, and the remote
launcher/output paths.

```bash
cp infra/vast/team.example.json infra/vast/team.json
python3 scripts/vast/sync_access.py --config infra/vast/team.json
```

The default command reads the live host state and prints the access changes,
member SSH commands, and configured paths. Review that output, then apply it
by confirming the exact configured host:

```bash
python3 scripts/vast/sync_access.py --config infra/vast/team.json \
    --apply --confirm-host <configured-host>
```

The access tool preserves the operator recovery key and unmanaged keys.
Disabled or removed members cannot start new SSH sessions; existing sessions
are not terminated. The tool reports `paths.launcher` and `paths.outputs`, but
does not create those paths or provide a training launcher. Managed user
homes are root-owned; keep writable outputs in the configured separate output
directory.

### Stop, recover, and preserve output

Stop the recorded instance while retaining its disk, then confirm its status:

```bash
python3 scripts/vast/manage.py stop --config infra/vast/instance.json
python3 scripts/vast/manage.py status --config infra/vast/instance.json
```

If a create or lifecycle operation has an uncertain result, use
`python3 scripts/vast/manage.py reconcile --config infra/vast/instance.json`
and inspect the account before confirming an absent resource. Stopped disks
continue to incur storage charges until destruction.

A stopped instance keeps its disk but not its GPU. If `start` reports
"Required resources are currently unavailable, state change queued", another
renter holds the GPU and the instance stays stopped until they release it;
SSH and file copies are unavailable meanwhile. When
`vastai search offers machine_id=<id>` returns no offer, destroy the instance
and rent a new one with `session.sh up --offer-id <id>`. Keep the instance
running through a working session so this cannot happen mid-task. Copy results that must
survive instance removal to durable storage and verify the copy first; destroy
permanently removes the instance's local outputs and requires a separate
data-loss acknowledgement.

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

## The tuning CLI

`python -m abacus_core.tuning` inspects the Tasks 6a.1 hyperparameter search
and verifies a freeze document. No command fits a model, acquires data or
reads a stored outcome: a command that cannot run refuses instead of printing
a stand-in result.

```bash
python -m abacus_core.tuning --help
python -m abacus_core.tuning plan            # active record, its digest and the fit budget
python -m abacus_core.tuning registry        # the literal candidate tables and their digest
python -m abacus_core.tuning check-freeze path/to/freeze.json [--expect expect.json] [--require-real]
```

`plan` prints the active baseline record's name, digest, readiness, cells,
rounds and cross block, then the fit budget of all three approved records
(24,000 for the active baseline, 11,760 and 5,880 for the two inactive
de-escalation records). `registry` prints the head, neural, forecast-all, df
floor, bridge, SARIMA and XGBoost tables plus the fixed constants, and ends
with `registry_digest()`. `check-freeze` loads a document, verifies it against
the approved registry, policy and plan — plus the data-dependent manifests,
origin geometry and scoring masks when `--expect` supplies them — and exits 1
on a contradiction; `--require-real` additionally applies the real gate, which
refuses a test-only artefact, an incomplete result set and any expectation the
caller did not supply.

Outside Docker, run it through `uv run --no-sync python -m abacus_core.tuning`
so it uses the project environment. The commands are read-only; nothing here
authorises a real validation run.

## Phase 3 bundle and recorded benchmarks

The notebook computes Phase 3 (as-of histories, Arm 1 transforms, Granger
HAC-Wald tables, BH edge sets, and the D-033 edge cache) and fits all six
benchmarks inline by default, writing nothing. Two explicit switches let a
notebook run read verified pre-built or recorded artifacts instead; both fail
loudly on any missing, stale, or altered input and never fall back to
computing or fitting.

### Building and checking a Phase 3 bundle

`python -m abacus_core.phase3_build` builds or verifies an untracked Phase 3
store from the five frozen inputs (`data/derived-v5/master_events.csv`,
`data/derived-v5/master_features_source-preview-v5-monthly-native-level-v1.csv`,
`config/frozen_series_config_v1.json`, `config/alfred_series.json`, and
`config/series_config_metadata_v1.json`). Run it inside the pinned Docker
image with a writable output path outside tracked directories:

```bash
docker run --rm --mount "type=bind,source=$PWD,target=/work" -w /work abacus \
    python -m abacus_core.phase3_build build --project-root /work \
    --out /work/.phase3-bundle [--workers N] [--code-commit SHA]

docker run --rm --mount "type=bind,source=$PWD,target=/work,readonly" -w /work abacus \
    python -m abacus_core.phase3_build check --project-root /work \
    --out /work/.phase3-bundle [--workers N]
```

- `build` computes the 104-fold, 4-horizon build under `threadpool_limits(1)`,
  stages `.npy` arrays, canonical JSON edge sets, `layout.json`, and
  `manifest.json` beside `--out`, and publishes atomically via `os.replace`.
  It refuses an existing `--out` directory or symlink. `--workers` defaults to
  `graph_workers()` (`ABACUS_GRAPH_WORKERS`, or usable CPUs minus one capped
  by available memory). Fixed-b reference arrays are stored under `fixedb/`
  only when all `fixedb_keys` are present in `build.fixedb` and their total
  size is at most 256 MB (`FIXEDB_STORE_LIMIT_BYTES`); otherwise only their
  keys and `fixedb_digest` are stored (`"mode": "regenerate"`, which is also
  preserved if a loaded regenerate-mode build is re-written) and
  `Phase3Build.regenerate_fixedb` rebuilds and verifies them on demand.
- `check` validates the stored bundle's files and content digests, rebuilds
  the store's specification into a temporary directory, and compares every
  file digest plus `content_digest`, `tables_digest`, `edges_digest`, and
  `fixedb_digest` against the rebuild, exiting `0` with a JSON summary on
  match or `1` with the error on mismatch.

To read the bundle during a notebook run, pass `ABACUS_PHASE3_BUNDLE` pointing
at the store directory (inside the container):

```bash
docker run --rm -e ABACUS_PHASE3_BUNDLE=/work/.phase3-bundle \
    --mount "type=bind,source=$PWD,target=/work,readonly" -w /work abacus \
    python notebook/Abacus_Unified_STGNN_FINAL.py
```

When `ABACUS_PHASE3_BUNDLE` is set, the notebook calls
`abacus_core.phase3_build.load_phase3`, which verifies every file SHA-256,
`content_digest`, `code_digest` over `src/abacus_core`, all five frozen input
digests, and recomputed `tables_digest`, `edges_digest`, and (when stored)
`fixedb_digest`. Per fold, instead of recomputing as-of histories, the notebook
binds `abacus_core.phase3_build.load_phase3_fold` (via `functools.partial`),
which verifies cross-horizon and bundle `asof` alignment and runs
`abacus_core.phase3_build.audit_phase3_fold` — the same shared CPI
level-formula and first-disclosed target audit that the inline
`t312_fold_inputs` path imports and calls (neither helper is defined in the
notebook). The notebook then re-derives and checks the raw and final edge sets
via `raw_edges()` and `final_edges()` and runs the remaining checks on the
loaded data. Any store verification mismatch raises `Phase3BundleError`, and
any fold `asof` or CPI audit mismatch raises `AssertionError`.

### Reusing recorded benchmark panels

To read recorded SARIMA, full-pool XGBoost, and gasoline-oil bridge forecasts
instead of refitting them, set `ABACUS_BENCH_ROOT` to a recorded run root
containing `benchmarks/freeze.json` and `panels/benchmarks-<period>/` (for
example, the committed root `/work/verification/6a-arm1-oos/root`):

```bash
docker run --rm -e ABACUS_BENCH_ROOT=/work/verification/6a-arm1-oos/root \
    --mount "type=bind,source=$PWD,target=/work,readonly" -w /work abacus \
    python notebook/Abacus_Unified_STGNN_FINAL.py
```

When `ABACUS_BENCH_ROOT` is set:

- The notebook reads the benchmark freeze digest from
  `benchmarks/freeze.json` and calls
  `abacus_core.recorded_benchmarks.load_recorded_benchmarks` for
  `("validation",)` (or `("validation", "test")` when running the test period
  with `ABACUS_6A_FULL=1`, `ABACUS_6A_PERIOD=test` (default), and a verified
  tuning freeze via `ABACUS_6A_FREEZE` and `ABACUS_6A_EXPECT`). In test-period
  replay it passes `tuning_freeze=T6A_FREEZE_RECORD` (refusing to proceed if
  absent), verifying `benchmarks/freeze.json` against both `freeze_digest` and
  the tuning freeze's benchmark selections
  (`check_benchmark_freeze_matches_tuning`) before reading any panel, and after
  reading the `"test"` panel re-checks it with `panel=stored.panel` so every
  scored tuned benchmark/horizon row (`bridge`/`bridge_regression`,
  `sarima`/`sarima_univariate`, `xgboost`/`xgboost_full_pool`) has
  `status == "selected"` in the verified freeze (unscored test rows and
  validation panels are allowed).
- When `6b.2.1` inference runs (`ABACUS_6B_INFERENCE=1`), the model root is
  `ABACUS_6B_ROOT` when set and `ABACUS_6A_ROOT` otherwise. Use
  `ABACUS_6B_ROOT` for a recorded run: the 6a-root cell refuses an
  `ABACUS_6A_ROOT` that already exists. The cell reads
  `panels/benchmarks-<period>/` from `ABACUS_BENCH_ROOT` when set or the model
  root otherwise. Test-period runs perform the same
  `check_benchmark_freeze_matches_tuning` check before reading panels and again
  with `panel=t6b21_benchmark.panel` after `read_panel`. Before calling
  `inference.compare_panels` (for both validation and test periods), `6b.2.1`
  normalizes persisted harness `model_id` values on a copy of the benchmark
  panel (`matched_rw` -> `matched_random_walk`, `bridge_regression` ->
  `bridge`, `sarima_univariate` -> `sarima`, `xgboost_full_pool` -> `xgboost`;
  `atkeson_ohanian` and `seasonal_naive` are already canonical), leaving the
  verified `StoredPanel` unmutated and raising `ValueError` (`STOP-6B21-INPUT`)
  if the panel carries unexpected `model_id` values or mixes a persisted alias
  with its canonical catalogue ID.
- The `6b.ATTRIBUTION` cell (`ABACUS_6B_ATTRIBUTION=1`) reads the control root
  from `ABACUS_6B_ROOT` when set and `ABACUS_6A_ROOT` otherwise, and requires
  `ABACUS_6B_ATTRIBUTION_OUT`: a new JSON file in an existing directory outside
  the control root and every Arm 1 root. It raises `STOP-6B-ATTRIBUTION` for a
  path inside an input root and `FileExistsError` for an existing file.
- Each panel is verified once through `abacus_core.model.artefacts.read_panel`
  (checking `panel.csv`, `mase_reference.csv`, and manifest digests against its
  period and freeze digest) and retains its verified `mase_reference` table on
  `RecordedBenchmarks.mase_references`. Before `6a.2.4` scores each period,
  `RecordedBenchmarks.check_mase_denominators` verifies that all active
  `(fold_id, h)` local `mase_denominators` are finite, positive, and match the
  recorded `mase_reference.csv` scales within `1e-12` (`rtol=0.0`). Any absent,
  altered, or mismatched freeze, panel, or scale raises
  `RecordedBenchmarkError`.
- `bridge_regression`, `sarima_univariate`, and `xgboost_full_pool` rows are
  read from the verified panel rather than refitted, honoring the recorded
  `scored` mask across all six models and skipping `5-summary` and
  `6a.2.4-persist` so no benchmark files are written into the fresh run root.
- The three cheap benchmarks (`matched_rw`, `atkeson_ohanian`, and
  `seasonal_naive`) are still computed inline and checked against the recorded
  panel via `check_against_inline` within `1e-12` (`rtol=0.0`,
  `equal_nan=True`).

Both switches can be set together on a direct Docker or JupyterLab run. The
Vast runners (`scripts/vast/serve_notebook.py` and `scripts/vast/watch_run.py`)
forward only `ABACUS_6A_*` variables (plus `ABACUS_CODE_COMMIT`), so they do
not pass `ABACUS_PHASE3_BUNDLE` or `ABACUS_BENCH_ROOT` into the container.

## CI workflows

Both workflows under `.github/workflows/` trigger on `pull_request` against
`main`, `push` to `main`, and `merge_group`, with `permissions: contents:
read` only. `main`'s branch protection rule requires their specific check
names, so neither job may be renamed casually.

**`shared-tests.yml`** (`abacus-shared-tests`, `ubuntu-24.04`, 10-minute
`scope` timeout, 360-minute `core` and per-file `heavy` timeouts, 5-minute
`shared-tests` and `nightly-alert` timeouts) first runs `tests/tooling_git` on
the host, builds the same `abacus` Docker image developers use locally (via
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
template, `.gitignore` — listed in `gate-scope.sh` as `SHARED_UNREAD`),
except for `RECORDED_BENCHMARK_INPUTS`
(`verification/6a-arm1-oos/root/benchmarks/freeze.json` and
`verification/6a-arm1-oos/root/panels/benchmarks-{validation,test}/{panel.csv,panel_manifest.json,mase_reference.csv}`),
which is carved out of `SHARED_UNREAD` and included in `HEAVY_INPUTS` so a PR
touching the committed recorded benchmark files cannot skip shared or heavy
checks. Any other new test reading a `SHARED_UNREAD` path must remove it from
that list.

The shared-tests job has two tiers. The fast tier (`tests/tooling_git`,
`tests/shared`, `notebook/tests`, `tests/tooling`) runs on every non-draft pull
request and takes a few minutes. The heavy tier (`tests/heavy`) executes the
notebook's Python export end to end (`test_notebook_full_run.py`), runs
inference calibration (`test_inference_calibration.py`), and runs the
1,000-seed Granger sweeps plus full 104-fold Phase 3 build/store/serial-check
parity (`test_phase3_granger_sweeps.py`); it runs nightly on `main` and on a
manual dispatch, but not on a push to `main`. A pull request runs it only
when it carries the `run-heavy` label and changes one of its inputs
(`HEAVY_INPUTS` in `gate-scope.sh`: the notebook,
`notebook/tests/test_starter_notebook.py`, `src/abacus_core/`, `data/`,
`config/`, `resources/`, `RECORDED_BENCHMARK_INPUTS`, the harness helpers, the
image, and the shared workflow); adding the label re-runs the job. A nightly
run that fails, is cancelled or times out opens an issue, or comments on the
open one. While that issue is open, `abacus-shared-tests` fails on every pull
request (`nightly-block.sh`), so nothing merges to `main`; the pull request
that fixes the nightly run carries the `fixes-nightly` label, and closing the
issue lifts the block (re-run a blocked pull request's checks afterwards). A
pull request whose checks passed before the nightly run failed is not
re-checked.

`shared-tests.yml` is five jobs. `scope` runs `nightly-block.sh` and
`gate-scope.sh` once and publishes `run` and `heavy`. `core` runs the fast tier.
`heavy` is a matrix with one job per file in `tests/heavy`, each with its own
six-hour limit, because the three files together no longer fit in one job.
Adding a file to `tests/heavy` means adding it to the matrix; a test in
`tests/tooling/test_nightly_alert.py` fails otherwise. `abacus-shared-tests`
(the name `main` requires) is a short last job that waits for the others and
fails if any of them failed, so a pull request with the `run-heavy` label is
still gated on the heavy tier. `nightly-alert` names which of `scope`, `core`
and `heavy` failed; the matrix leg is in the linked run. Each heavy job's
duration is the per-file timing.

**Run the heavy tier yourself before merging.** A pull request that changes
the notebook or anything it reads (`HEAVY_INPUTS`) should pass the heavy tier
once before it merges, so a break is caught on the branch rather than by the
next nightly run. Do it after approval, on the commit you intend to merge,
because a later push leaves the run behind:

```bash
gh workflow run shared-tests.yml --ref <branch>
gh run list --workflow shared-tests.yml --branch <branch> --limit 1   # find the run
```

or Actions → Shared and notebook tests → Run workflow, choosing the branch.
A manual run always runs the heavy tier. Adding the `run-heavy` label does the
same from the pull request itself. Link the run in the PR's Testing section. The
manual run reports `abacus-shared-tests` on that commit, so a failure there
also shows on the pull request and blocks the merge. A docs-only or
tooling-only pull request doesn't need it.

A test belongs in `tests/heavy` when it takes minutes and
what it proves cannot change unless one of those inputs does. Run it locally
with `python scripts/run_required_suite.py tests/heavy` inside the image. Overall,
`shared-tests.yml` covers most of `verify-local.sh`'s steps 1–2, though it omits
step 2's `python -m abacus_core.materialize --project-root /work --check` and the
`IPython`/`ipykernel`/`jupyterlab` import probe, and leaves step 5 to
`csv-quality.yml`. For steps 3–4, `tests/heavy/test_notebook_full_run.py`
defaults to recorded validation benchmark replay
(`verification/6a-arm1-oos/root`) with independent SHA-256 provenance pins and
a lazy no-benchmark-fit import guard; CI's heavy `test_notebook_full_run.py`
leg sets `ABACUS_BENCH_ROOT=/work/verification/6a-arm1-oos/root` and builds a
temporary Phase 3 bundle at `ABACUS_PHASE3_BUNDLE=/tmp/abacus-phase3-store`
(`--workers 2`) before executing the Python export
(`notebook/Abacus_Unified_STGNN_FINAL.py`). By contrast, `verify-local.sh`
runs fresh benchmark fitting on the Python export (step 3; also available via
the explicit opt-in `python tests/heavy/test_notebook_full_run.py
--fresh-benchmarks`, which clears both replay switches and disables the fit
guard) and is the only path that executes the full `.ipynb` notebook via
`nbconvert --execute` (step 4).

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
variables are required. Optional switches include `ABACUS_GRAPH_WORKERS` (a
positive integer setting how many forked workers build the Arm 1 graphs in
Tasks 3.1.2 and 3.4.1; unset, it is the usable CPUs minus one, capped by
available memory, and changes no number, D-082), `ABACUS_PHASE3_BUNDLE`, and
`ABACUS_BENCH_ROOT` (see [Phase 3 bundle and recorded benchmarks](#phase-3-bundle-and-recorded-benchmarks)).
See `README.md`'s "Running the project" section for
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
