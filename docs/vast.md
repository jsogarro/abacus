# Vast.ai: what it is and how we use it

This page explains Vast.ai for teammates who have not used it. The commands
live in [development.md](development.md#vast-gpu-vm), and the step-by-step
procedure for agents is `.claude/skills/running-on-vast/SKILL.md`.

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
`max_total_usd`, never above $100 per run). Starting a stopped box counts the
estimated spend so far against `max_total_usd`, not just that start, and
restarting or reusing a box past its limits asks you to confirm the budget
review (`--yes` does not answer it). The caps are still checks before an
action, not an automatic shutdown, so watch `session.sh costs` during long
runs. A headless run stops itself after `max_runtime_hours` (or `--max-hours`);
JupyterLab has no limit, and nothing else ends a hung notebook.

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

1. **Rent.** `bash scripts/vast/session.sh up` shows the offer, its price and
   your caps, and asks before renting.
2. **Prepare.** It installs what the VM image lacks (`host_prep.sh`), creates
   the `abacus` user, and sends the exact commit in `source_sha` as a git
   bundle, so no GitHub credentials reach the box.
3. **Check.** `setup.sh` builds the pinned GPU runtime and `preflight.sh` runs
   the GPU test tier. A failing preflight is fixed before any real run.
4. **Run.** Either attach VS Code to the box's Jupyter server over an SSH
   tunnel, or run the notebook headless with
   `serve_notebook.py --execute <run-name>`. A headless run saves the executed
   notebook after every cell and writes `notebook.log`, `run.log`,
   `nvidia-smi.csv` and `timing.json` to `~/abacus/outputs/<run-name>/`.
5. **Copy back.** `session.sh down --run <run-name>` copies the outputs to
   `vast-outputs/<run-name>/` and checks the file count and size before it
   stops the box. Add `--destroy` at the end of the day if you will not reuse
   the box.

Host prep also turns off automatic upgrades and holds the NVIDIA driver and
kernel, because an unattended upgrade once broke the GPU mid-session. That
suits a rental of hours or a day; for a longer-lived box, release the holds to
take security updates (see development.md).

The box runs the commit you staged, not your local edits. To try a change on
the GPU, commit it and stage that commit.

## Two ways to work

- **Your own box:** you rent, run and destroy it with your own Vast account
  and your own `infra/vast/instance.json`.
- **A shared team box:** one person rents it and owns the bill. Teammates get
  their own login through `scripts/vast/sync_access.py`. Only one person runs
  the notebook at a time, and the owner tells everyone before stopping it.

## Keep out of Git

`infra/vast/instance.json`, `team.json`, SSH keys and the Vast API key never
go in a commit. The API key lives in the Vast CLI's own local config.
