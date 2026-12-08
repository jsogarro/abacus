# Vast.ai: what it is and how we use it

This page explains Vast.ai for teammates who have not used it. The commands
live in [development.md](development.md#vast-gpu-vm), and the step-by-step
procedure for agents is `.claude/skills/running-on-vast/SKILL.md`. New to Vast?
Start with [Set up your Vast account](#set-up-your-vast-account-one-time),
then see [Using the skill](#using-the-skill).

## What Vast is

[Vast.ai](https://vast.ai) is a marketplace for renting GPU machines. The
machines belong to independent hosts, from data centres to individuals, who
list them on Vast. Each listing is an **offer**: a machine with a GPU model,
a number of vCPUs, RAM, disk, a location, a reliability score and an hourly
price. Renting an offer creates an **instance**, which is your box until you
destroy it.

We rent instances as full virtual machines (Vast's `cuda-12.9.1-auto` VM
image), not Vast's default containers, because our runtime needs its own
Docker with GPU access.

## How billing works

- **Running:** you pay the offer's hourly price, by the second. This covers
  the GPU, the CPUs and the disk.
- **Stopped:** the GPU is no longer billed, but the disk is (about $0.20 per
  GB per month). The data on the disk stays.
- **Destroyed:** billing ends, and everything on the box is deleted for good.

Vast charges against prepaid credit on the account. Our tooling also keeps its
own estimate and refuses to rent or start a box that would break the caps in
`infra/vast/instance.json` (`max_hourly_usd`, `max_runtime_hours`,
`max_total_usd`). The default ceilings are $5/h and $100 total (and 72 hours
max runtime). To override the price caps for a run, pass `--max-hourly-usd` /
`--max-total-usd` or set `ABACUS_VAST_MAX_HOURLY_USD` /
`ABACUS_VAST_MAX_TOTAL_USD` (flag beats environment beats default). Passing
`none` removes a price ceiling only when paired with `--no-price-ceiling`,
which is logged and recorded in state.

Before renting a new box, `manage.py create` (and `session.sh up` on the
create path) always runs a pre-launch credit gate against
`vastai show user --raw`: projected spend (the new box's hourly rate ×
`--planned-hours` × `--planned-boxes` + `--pilot-usd`, plus the remaining
worst-case burn of every other running, overdue, or uncertain tracked box in
`~/.abacus/vast/*.json`, using a conservative `max_runtime_hours` floor for
overdue or unreconciled uncertain states) must stay at or below 85% of the
account's prepaid credit (leaving a 15% reserve), and unreadable credit fails
closed. Restarting or reusing an existing box via `session.sh up`
(`manage.py start`) skips the credit gate and uses `manage.py start`'s
cumulative `max_total_usd` check instead.

Starting a stopped box counts the estimated spend so far against
`max_total_usd`, not just that start, and restarting or reusing a box past its
limits asks you to confirm the budget review (`--yes` does not answer it). The
caps are still checks before an action, not an automatic shutdown, so watch
`session.sh costs` during long runs. A headless run stops itself after
`max_runtime_hours` (or `--max-hours`); JupyterLab has no limit, and nothing
else ends a hung notebook.

## Stopping gives the GPU away

Stopping a box does not reserve its GPU. Other renters can take the GPU while
the box is stopped, and `start` then reports "Required resources are currently
unavailable, state change queued". The box stays stopped until that GPU is
free again, which can take hours or never happen, and while it is stopped you
cannot SSH in or copy files off it.

So keep the box running for the whole working session, including between runs,
and stop or destroy it only at the end of the day, after the outputs are copied
back. If a box is stuck this way, destroy it and rent a new offer; whatever was
not copied back is lost.

## Why we use it

The Task 6a fit matrix runs thousands of model fits, and the project has no GPU
of its own. Vast rents a single RTX 5090 by the hour, at prices that ranged
from about $0.67 to $1.74 per hour on 2026-11-08 depending on the CPUs and
RAM that came with it. We pay only for the hours we use, and each teammate can
rent a box with their own account.

The trade-off is that hosts vary. A machine can disappear from the market, and
prices change by the minute, so we always review the exact offer before
renting.

## How we use it

```mermaid
flowchart LR
  A["Your computer<br/>scripts/vast/"] -->|"rent offer, caps checked"| B["Vast instance (VM)"]
  A -->|"git bundle of source_sha"| B
  B --> C["host_prep.sh, setup.sh,<br/>preflight.sh (GPU tests)"]
  C --> D["Notebook in the pinned<br/>GPU Docker image"]
  D -->|"outputs copied back, sizes checked"| A
```

1. **Rent.** `bash scripts/vast/session.sh up` verifies on your computer that
   `source_sha` is an ancestor of `origin/main` (pass `--provisional` only for
   non-`main` autofix runs, which logs `PROVISIONAL` and records
   `"provisional": true` in provenance), checks the offer against your caps
   (and, when renting a new box, the always-on 15%-reserve credit gate;
   restarting an existing box skips the credit gate), shows the offer and caps,
   and asks before renting. To run multiple boxes concurrently without their
   state or outputs colliding, pass `--box LABEL` (uses
   `~/.abacus/vast/<LABEL>.json` and `vast-outputs/<LABEL>/`) or
   `--state-file PATH` (derives the Vast label from the filename stem) to any
   `manage.py` or `session.sh` subcommand.
2. **Prepare.** It installs what the VM image lacks (`host_prep.sh`), creates
   the `abacus` user, sends the exact commit in `source_sha` as a git bundle so
   no GitHub credentials reach the box, verifies `HEAD == source_sha` on the
   VM, writes `ABACUS_SOURCE_SHA` and `ABACUS_SOURCE_TREE` (plus
   `"provisional": true` under `--provisional`) to
   `~/abacus/provenance/<source_sha>.json` outside `outputs/`, and exports both
   to `setup.sh` and `preflight.sh` (the notebook container itself receives
   `ABACUS_CODE_COMMIT` from the staged commit marker, while `ABACUS_SOURCE_SHA`
   and `ABACUS_SOURCE_TREE` live in the provenance JSON).
3. **Check.** `setup.sh` builds the pinned GPU runtime and `preflight.sh` runs
   the GPU test tier. A failing preflight is fixed before any real run.
4. **Run.** Either attach VS Code to the box's Jupyter server over an SSH
   tunnel, or run the notebook headless with
   `serve_notebook.py --execute <run-name>` (optionally `--mps` for CUDA MPS;
   see [CUDA MPS and the watcher](#cuda-mps-and-the-watcher)). A headless run
   saves the executed notebook after every cell and writes `notebook.log`,
   `run.log`, `nvidia-smi.csv` and `timing.json` to
   `~/abacus/outputs/<run-name>/`. Exited `abacus-run-<attempt>` containers are
   kept on the VM (not run with `--rm`) so the watcher can probe their exit
   state and logs, and are removed when the box is destroyed.
5. **Copy back.** `session.sh down --run <run-name>` (or `session.sh fetch
   --run <run-name>`) copies the outputs (plus `provenance/<source_sha>.json`
   as `provenance.json`, using the SHA recorded in `timing.json` or `run.log`,
   or warning and stamping `# provenance: missing` in `VERIFIED` if absent)
   into a temporary sibling directory, checks file count, bytes, and per-file
   SHA-256 against the VM (`sha256sum`), writes a `VERIFIED` manifest stamped
   with the instance ID and run name, and only then renames the directory into
   `vast-outputs/<run-name>/` (or `vast-outputs/<box>/<run-name>/`). When
   stopping, `down` re-issues `stop` and polls status until the box reaches
   `stopped` (failing non-zero naming the instance if it stays running). Add
   `--destroy` when you will not reuse the box: `destroy` hashes every local
   file on disk against the target `--run` / `--output-dir` `VERIFIED` manifest
   (and `down --destroy --run` skips re-copying only after verifying both that
   local files match `VERIFIED` and that `VERIFIED` matches the VM's current
   SHA-256 manifest), or you explicitly pass `--force-unverified` (or
   `--no-outputs` in `session.sh`) in addition to `--ack-data-loss`.

Host prep also turns off automatic upgrades and holds the NVIDIA driver and
kernel, because an unattended upgrade once broke the GPU mid-session. That
suits a rental of hours or a day; for a longer-lived box, release the holds to
take security updates (see development.md).

The box runs the commit you staged, not your local edits. To try a change on
the GPU, commit it and stage that commit.

## CUDA MPS and the watcher

**CUDA MPS (off by default).** Passing `--mps` to `serve_notebook.py --execute`
(or `serve_notebook.py launch --mps --gpus N`, or `watch_run.py --mps`) starts
one `nvidia-cuda-mps-control` daemon per GPU inside the container
(`/tmp/nvidia-mps-<i>`, logs in `/tmp/nvidia-mps-log-<i>`), forwards
`ABACUS_MPS_PIPE_PREFIX` and `ABACUS_WORKER_GPUS`, and stops every daemon on
exit. `serve_notebook.py` also exposes `mps-start`, `mps-stop`, and
`mps-check --container <name>`, which verifies that an `nvidia-cuda-mps-server`
process is running on every visible GPU. Under `watch_run.py --mps`, once a job
or sentinel record exists (or after `--mps-check-delay-seconds`, default `300`),
the watcher polls `mps-check` each interval until it passes and raises an alarm
only if it has still not passed within `--mps-check-deadline-seconds` (default
`1800`) after the first record appears. If an attempt fails with an MPS infrastructure error
(`nvidia-cuda-mps`, `CUDA_ERROR_MPS`, `all CUDA-capable devices are busy`,
`MPS daemon failed to start`, `MPS control socket`, or under `--mps` any
CUDA/NVML/worker-setup infra error), the watcher automatically disables MPS,
removes `ABACUS_MPS_PIPE_PREFIX`, alerts, and relaunches without MPS unless
`--no-mps-fallback` is passed.

**D-111 proof gate.** Before any registered fit runs under MPS, each box must
pass two proofs recorded in the run's `proofs.log`: (1) **G2-MPS** under full
multi-GPU load for at least 5 minutes — every GPU's mean utilisation is at
least 50% and none is below 0.5× the box mean, one `nvidia-cuda-mps-server`
runs per GPU, workers report distinct evenly spread GPU UUIDs, and a worker
with a mismatched GPU/pipe pair is refused; and (2) the **sentinel** dev
subset run under MPS produces MPS-vs-no-MPS differences no larger than twice
(`MPS_TOLERANCE_FACTOR = 2`) the largest difference between no-MPS runs of the
same code on the same box — pooled per field (`predictions` across all records
and checkpoint items, and `train_loss`) across three no-MPS sentinel runs, all
three pairs (labels, masks, completeness, NaN/+Inf/-Inf positions, shapes,
dtypes, and keys exact), verified with:

```bash
python -m abacus_core.tuning.job_records compare <no-mps-1>/sentinel-records <mps>/sentinel-records \
  --tolerance-from <no-mps-1>/sentinel-records <no-mps-2>/sentinel-records \
  --tolerance-from <no-mps-1>/sentinel-records <no-mps-3>/sentinel-records \
  --tolerance-from <no-mps-2>/sentinel-records <no-mps-3>/sentinel-records \
  --require-mps-differ --require-gpus <N>
```

where `<N>` is the box's GPU count (`nvidia-smi -L | wc -l`). Each job record
carries `mps: true/false` (plus worker GPU and MPS pipe metadata) for the audit.

**Watcher flags (`scripts/vast/watch_run.py`).** Required: `--run NAME` and
`--max-hours H` (add `--allow-over-max-runtime` to exceed
`rental.max_runtime_hours`). Environment and runtime: `--env KEY=VALUE`
(repeatable; accepts `ABACUS_6A_*` plus `serve_notebook.FORWARDED_VARS`; `{run}`
in values expands per attempt so retries, MPS fallback, and autofix claim
distinct roots, e.g. `--env ABACUS_6A_ROOT=/outputs/{run}/root`), `--mps`,
`--no-mps-fallback`, `--mps-check-delay-seconds` (default `300`),
`--mps-check-deadline-seconds` (default `1800`). Multi-box and caps:
`--box LABEL`, `--max-hourly-usd`, `--max-total-usd`, `--no-price-ceiling`,
`--extra-usd` (default `$50`). Polling, sync, and alarms: `--interval` (default
`120` s), `--stall-minutes` (default `45`), `--heartbeat-file` (default none for
plain runs; defaults to `<ROOT>/sentinel-records/heartbeat.json` when
`ABACUS_6A_SENTINEL=1`), `--heartbeat-max-age-minutes` (default `10`),
`--heartbeat-grace-minutes` (default `20`), `--sync-dir` (default
`vast-outputs/sync[/<box>]`), `--no-sync`, `--hc-target`, `--log` (default
`vast-outputs[/<box>]/<run>.watch.md`). Retries and autofix:
`--infra-retries` (default `3`), `--code-fixes` (default `1`), `--fix-model`
(default `sonnet`). Full details are in
[Watch a run unattended](development.md#watch-a-run-unattended).

## Two ways to work

- **Your own box:** you rent, run and destroy it with your own Vast account
  and your own `infra/vast/instance.json`.
- **A shared team box:** one person rents it and owns the bill. Teammates get
  their own login through `scripts/vast/sync_access.py`. Only one person runs
  the notebook at a time, and the owner tells everyone before stopping it.

## Set up your Vast account (one time)

Do this once per person, before the commands in
[development.md](development.md#vast-gpu-vm). Vast's own pages are linked so
you can check the current screens; they change.

1. **Create the account.** Sign up at <https://cloud.vast.ai> and verify your
   email. Vast does not let you rent a machine until the email is verified. If
   the message does not arrive, check spam, then resend it from Settings
   ([quickstart](https://docs.vast.ai/quickstart)). Two-factor sign-in is
   optional and can be turned on in the account settings
   ([account settings](https://docs.vast.ai/guides/reference/account-settings.md)).
2. **Add credit.** Open the [billing page](https://cloud.vast.ai/billing/) and
   choose "Add Credits". Vast is prepaid and its stated minimum deposit is
   $5 ([billing](https://docs.vast.ai/guides/reference/billing.md)). The
   default caps in `infra/vast/instance.example.json` ($1 per hour, a
   six-hour first session, $100 in total) put a first session at about $6 at
   most, so a small deposit is enough to start. Credit cards go through Stripe; a card must be on file
   first. Automatic top-up charges your saved card when the balance falls
   below a threshold. Leave it off unless you want it: when the balance
   reaches zero, Vast stops your instances.
3. **Create an API key.** Open the [keys page](https://cloud.vast.ai/manage-keys/),
   choose "+New", and copy the key straight away. Vast shows it once
   ([keys](https://docs.vast.ai/guides/reference/keys.md)). Do not paste it into
   a file, a chat, or a commit. You will give it to the Vast command-line tool
   in step 5, which keeps it in its own local settings.
4. **Add your SSH public key.** If you have no key, run
   `ssh-keygen -t ed25519`. On the keys page, open the SSH Keys section,
   choose "+New", and paste the contents of the `.pub` file (one line, starting
   `ssh-ed25519`). Keys apply to instances created after you add them. Never
   upload the private key.
5. **Install the pinned command-line tool and store the key.** From your
   checkout, follow the first two code blocks of
   [development.md](development.md#vast-gpu-vm): `session.sh install`, then
   `"$VASTAI_BIN" set api-key`, then `"$VASTAI_BIN" show user` to confirm it
   works.
6. **Fill in your config.** Copy `infra/vast/instance.example.json` to
   `infra/vast/instance.json`. Set `operator_ssh_key_fingerprint` to the
   fingerprint of the key from step 4, printed by
   `ssh-keygen -lf ~/.ssh/id_ed25519.pub | awk '{print $2}'` (it looks like
   `SHA256:` followed by 43 characters). Set `source_sha` to the full commit
   to run. The file is git-ignored; never commit it.

Then run `bash scripts/vast/session.sh up`. It shows the offer and your caps
and asks before it rents anything.

## Using the skill

The repo includes a skill, `.claude/skills/running-on-vast/SKILL.md`, a
written procedure for a coding agent to follow when you ask it to use a Vast
GPU box. You do not need it to use Vast: everything it does can be done with
`scripts/vast/session.sh` yourself. It is useful when you want the agent to
drive the steps and tell you what it sees.

**How to use it.** Finish the account setup above first, because the agent
cannot create your Vast account, add your credit or hold your keys. Then, in
your checkout, ask the agent to use the `running-on-vast` skill and say what
you want, for example: "Use the running-on-vast skill to rent a box and run
the 6a fit matrix on commit `<sha>`." Give it the commit and the run name.

**What it does:**

- Checks the offer against your caps and shows you the offer ID, GPU, vCPUs
  and hourly price before it rents.
- Rents or restarts the box, prepares the host, sends the exact `source_sha`,
  and runs `setup.sh` and `preflight.sh`. A failing preflight is fixed before
  any real run.
- Starts the notebook run, headless or interactive, and reports progress and
  the spend so far against your caps.
- Copies the outputs back and checks file count, bytes, and per-file SHA-256
  (writing `VERIFIED`) before it stops or destroys anything.
- Tells you the instance ID and how to stop it if a step fails after the box
  was rented, because the box bills until then.

**What it will not do:**

- Go over `max_hourly_usd`, `max_runtime_hours` or `max_total_usd` (default
  ceilings $5/h, 72 h, $100 total; raised per run via `--max-hourly-usd` /
  `--max-total-usd`, env vars, or `none` with `--no-price-ceiling`), or rent
  when projected spend (including other running boxes) exceeds 85% of account
  credit. If an offer breaks a cap or credit check it stops before renting.
- Destroy a box without a matching local `VERIFIED` manifest unless you
  explicitly pass `--force-unverified` (or `--no-outputs`) in addition to
  `--ack-data-loss`.
- Restart a stopped box, or reuse one past its limits, without first showing
  you the budget left and getting your agreement.
- Stop or destroy the box between runs. It leaves the box up for the working
  session and stops or destroys it at the end of the day, after the copy is
  verified.
- Put your API key, SSH keys or `instance.json` in a commit.

**What you still do:** read the offer and the caps it shows you, say yes or
no, and tell teammates before stopping a shared box. The caps are checks made
before an action, not an automatic shutdown, so look at `session.sh costs`
during a long run.

## Worked example: the v2 validation and test runs

This walks through the v2 runs on one box. The commands are the ones on
`main`. The v1 commands are kept under [The v1 path](#the-v1-path). One piece
is still done by hand; it is in [Known gaps](#known-gaps).

**The order.** Validation comes before test. The test period refuses to start
without the freeze the validation command wrote. Both v1 and v2 are reported.
After the copies below are checked, stop and decide whether v1.1 or v2.1
proceeds. This page does not run that follow-up.

1. Build the validation bundle on the box.
2. v2 validation, Arm 1. The command writes the selection and the freeze.
3. v2 test, Arm 1, from that freeze.
4. v2 test, Arms 4 and 5, from the same freeze.
5. Copy the outputs back. Stop there and decide.

**Time and cost.** The current estimate for the v2 validation search is about
5 hours with 4 workers on one RTX 5090, anywhere from 3 to 13 hours depending
on how many epochs win. At the $1 per hour ceiling that is $3 to $13, and the
test run costs about 1.3 times what v1 did. These are estimates. The v2
launcher is built to time a pilot fit before it starts the search; trust that
measurement over this page.

### Before you start the box

1. Finish [Set up your Vast account](#set-up-your-vast-account-one-time).
2. Pick `source_sha`: the full commit on `main` that has the code you will run
   and the Vast scripts. The box runs that commit and nothing else.
3. Edit your ignored `infra/vast/instance.json`. The example allows a
   six-hour session, which is too short for a 13-hour search. Raise
   `max_runtime_hours` to cover the longest case you accept, and check that
   `max_hourly_usd` times that many hours stays under `max_total_usd`. The
   default ceilings are $5/h and $100 total; for larger multi-GPU runs pass
   `--max-hourly-usd` / `--max-total-usd` (or set
   `ABACUS_VAST_MAX_HOURLY_USD` / `ABACUS_VAST_MAX_TOTAL_USD`, or use `none`
   with `--no-price-ceiling`).
4. Pick a run name for each run, for example `arm1-bundle`. A name cannot be
   used twice.

### On the day

1. **Rent the box.** `bash scripts/vast/session.sh up`. Read the offer, price
   and caps it prints, then answer the question. With the skill, the agent
   shows you the same figures and waits for your yes. `up` ends with the GPU
   preflight; if it fails, stop and fix it before any real run.
2. **Build the validation bundle.** This is a headless notebook run. Do not
   set `ABACUS_6A_NETWORK` here. Set `ABACUS_6A_BUNDLE` to a path the container
   can write (under `/outputs/<run>/`), `ABACUS_6A_COMMIT` to `source_sha`, and
   `ABACUS_6A_WORKERS=4`, then on the box:
   `python3 scripts/vast/serve_notebook.py --root "$HOME/abacus" --execute <run>`.
   The 2026-11-23 bundle took about 51 minutes
   (`verification/6a-validation-run/README.md`). For anything over an hour,
   start it through `scripts/vast/watch_run.py`
   ([Watch a run unattended](development.md#watch-a-run-unattended)) so a
   dropped connection or a worker failure does not end it. It prints a
   spending ceiling first; show that figure to whoever is paying and get a yes.
3. **v2 validation, Arm 1.** Inside the pinned runtime image, with the bundle
   as input:
   `python -m abacus_core.tuning run-v2-validation --inputs <bundle> --v1-freeze <v1-freeze.json> --expect <expect.json> --mase-reference <mase.json> --selection <selection.json> --freeze-out <freeze.json> --freeze-id <id> --device cuda --workers 4`.
   `--device cuda` is the registered run. `--v1-freeze` is the v1 freeze whose
   head and df floor each v2 cell inherits. `<selection.json>` and
   `<freeze.json>` must not already exist; the command writes both and refuses
   an existing path. Nothing in `scripts/vast/` runs this step for you yet
   (see Known gaps). The current estimate is about 5 hours with 4 workers.
4. **Copy the bundle and the freeze back, and keep the box up.**
   `bash scripts/vast/session.sh fetch --run <run>` copies the outputs to
   `vast-outputs/<run>/`, verifies per-file SHA-256 against the VM, and writes
   `VERIFIED`. Do this after every run.
5. **v2 test, Arm 1.** Same box, new run name. Set `ABACUS_6A_FULL=1`,
   `ABACUS_6A_PERIOD=test`, `ABACUS_6A_NETWORK=v2`, `ABACUS_6A_DEVICE=cuda`,
   `ABACUS_6A_WORKERS=4`, `ABACUS_6A_ARMS=arm1`, and point `ABACUS_6A_FREEZE`,
   `ABACUS_6A_EXPECT` and `ABACUS_6A_V1_FREEZE` at the freeze from step 3, its
   expectation file, and the same v1 freeze, as paths the container can read.
   Start it the same way as step 2. This notebook cell calls `run_v2_test`.
   Repeat step 4.
6. **v2 test, Arms 4 and 5.** Same box, another new run name, same freeze and
   the same variables as step 5, with `ABACUS_6A_ARMS=arm4,arm5`. There is no
   second search. Repeat step 4. Then stop. The decision is whether v1.1 or
   v2.1 proceeds.
7. **Watch a long run.** From your computer, `bash scripts/vast/session.sh costs`
   shows spend against your caps. On the box,
   `tail -f ~/abacus/outputs/<run>/notebook.log` shows the cell in progress and
   `nvidia-smi` shows the GPU. The notebook run is done when `timing.json`
   exists; check its exit code is 0 and that `gpu_util_mean` is not near zero.
8. **Between runs, leave the box up.** Stopping hands the GPU to other renters,
   and getting it back can take hours or never happen.
9. **End of the day.** Make sure every run is copied back and checked, then
   `bash scripts/vast/session.sh down --run <last-run> --destroy`. Run
   `session.sh costs` once more and write down the total.

### The v1 path

The v1 Arm 1 search is a different command. It does not write the freeze.
Inside the same pinned image:

`python -m abacus_core.tuning run-validation --inputs <bundle> --device cuda --output <selection.json>`

Then:

`python -m abacus_core.tuning freeze --inputs <bundle> --selection <selection.json> --expect <expect.json> --mase-reference <mase.json> --benchmark-status <benchmarks.json> --freeze-id <id> --out <freeze.json>`

Then, on your computer or the box, this must exit 0:

`python -m abacus_core.tuning check-freeze <freeze.json> --expect <expect.json> --require-real`

The v1 test is the same notebook execute as step 5, without
`ABACUS_6A_NETWORK` and without `ABACUS_6A_V1_FREEZE`. `ABACUS_6A_ARMS=arm1`
is Arm 1. `ABACUS_6A_ARMS=arm4,arm5` reads that v1 freeze. The 2026-11-23 v1
search took about 3 hours on one RTX 5090.

### v1.1 or v2.1, after the decision

The decision picks one network. These commands are that network with
`screen=power`. v1.1 is the v1 search. v2.1 is the v2 validation and test.
Run one of them, in this order: validation Arm 1, then test Arm 1, then test
Arms 4 and 5. Do not run both.

Build the bundle with `ABACUS_6A_SCREEN=power` so it is a power-screen bundle.
Validation still uses the fold's own rows. The test screen is 240 months.

v1.1 validation, Arm 1:

`python -m abacus_core.tuning run-validation --screen power --inputs <bundle> --device cuda --output <selection.json> --v1-freeze <v1-freeze.json> --expect <expect.json> --mase-reference <mase.json> --freeze-out <freeze.json> --freeze-id <id> --seconds-per-fit <seconds> --workers 4`

v2.1 validation, Arm 1. Same files as the v2 command, plus the screen and the fit time:

`python -m abacus_core.tuning run-v2-validation --screen power --inputs <bundle> --v1-freeze <v1-freeze.json> --expect <expect.json> --mase-reference <mase.json> --selection <selection.json> --freeze-out <freeze.json> --freeze-id <id> --device cuda --workers 4 --seconds-per-fit <seconds>`

The test is the notebook execute from step 5, with `ABACUS_6A_SCREEN=power`.
v1.1 does not set `ABACUS_6A_NETWORK`. v2.1 sets `ABACUS_6A_NETWORK=v2`.
Both set `ABACUS_6A_V1_FREEZE`. `ABACUS_6A_ARMS=arm1` is test Arm 1.
`ABACUS_6A_ARMS=arm4,arm5` is test Arms 4 and 5 from the same freeze.

### Known gaps

- **No script runs the validation command on the box.** `serve_notebook.py
  --execute` runs the notebook only, with no network, so step 3 needs a
  `docker run` of the pinned runtime image by hand, with the staged source
  mounted read-only and an output directory mounted writable, the way
  `serve_notebook.py` mounts them. A small helper that reuses
  `serve_notebook.py`'s container settings would close this. The test steps
  use `serve_notebook.py` and do not need that helper.

### Afterwards

- Send the team the total from `costs`, plus any GitHub Actions charges, so the
  cost can be shared.
- Do not put anything from `vast-outputs/` in a commit. Results stay outside
  the repository.
- If the results lead to a rerun, start from "Before you start the box" again
  with a new run name.

## Keep out of Git

`infra/vast/instance.json`, `team.json`, SSH keys and the Vast API key never
go in a commit. The API key lives in the Vast CLI's own local config.
