---
name: running-on-vast
description: Use when asked to rent, prepare, or use a Vast GPU VM for Abacus; to run the notebook or the Task 6a fit matrix on a GPU; to fetch results from the VM; or to stop, restart, or destroy the box and check what it is costing.
---

# Running on a Vast GPU VM

## Overview

This is the procedure and the judgment calls. The mechanism is in
`scripts/vast/`, and every command's full form lives in
[docs/development.md](../../../docs/development.md#vast-gpu-vm) (section
"Vast GPU VM"). Follow that section for exact flags; this skill says what to
decide, in what order, and what bites.

## Rules for paid actions

You may run `create` and `start` yourself, because the box costs money only
while it is up. Before each one:

1. Show the user the offer (ID, GPU, vCPUs, price per hour) from `plan`, and the
   helper's estimated spend so far (`status` prints `cost_visibility`).
2. Check the config caps. One run must stay within `max_total_usd` (never above
   $100), `max_hourly_usd` and `max_runtime_hours`. `manage.py` refuses configs
   above its ceilings, but its limits are pre-action checks, not an automatic
   stop and not a cap on the account.
3. Proceed only inside those caps. If the plan or an offer breaks one, stop and ask.

Keep the box running for the whole working session, including between runs and
between turns. Stopping releases the GPU to other renters, and `start` then waits
until that GPU is free again, which can be hours or never. Stop or destroy only at
the end of the day, after the work is copied back. Recheck `status` during long
runs so the spend stays inside the caps.

## Two modes

- **Own box (single operator):** each teammate rents, runs, and destroys their own
  VM with their own Vast account and `instance.json`. Nothing else to set up.
- **Shared team box:** one operator rents it and logs in as `abacus`. Teammates
  get their own accounts through `sync_access.py` (copy `team.example.json` to
  the ignored `team.json`, add each public key, review the dry run, then
  `--apply --confirm-host <host>`). Differences: the operator owns the bill and
  the stop/destroy decision; the notebook server and output path belong to the
  one `abacus` account, so two people must not run at once or share a Jupyter
  token; teammates cannot write to their root-owned homes, so results go in the
  configured output directory. Tell teammates when the box will be stopped.

## Fast path (own box)

After `install`, the API key, and a filled `infra/vast/instance.json`:

```bash
bash scripts/vast/session.sh up                  # plan, confirm, create/start, prepare, stage source_sha, setup, preflight
bash scripts/vast/session.sh costs               # status, spend, caps, budget left
bash scripts/vast/session.sh down --run <name>   # copy outputs back and verify, then stop
```

`up` prints the offer, price and caps before it rents and asks; `--yes` skips
only that question, so show the user those figures first. Restarting a stopped
box, or reusing a running one past its deadline or spend estimate, additionally
asks the user to confirm the remaining budget; `--yes` does not answer it. Pass
`--budget-reviewed` only after you have shown the user the budget left and they
agreed. If `up` fails after renting, it prints the instance ID and how to stop or
destroy it; relay that to the user at once, since the box bills until then. `down` never stops or
destroys before the copy is verified; `--destroy` needs `--run <name>` or
`--no-outputs`. Use the manual procedure below when a step fails midway or you
need a different path.

## Procedure (manual reference)

1. **Install the CLI.** `bash scripts/vast/session.sh install`, then export
   `VASTAI_BIN="$PWD/.venv-vast/bin/vastai"`. Check the account key once with
   `"$VASTAI_BIN" show user`. Never paste the key into a file or a commit.
2. **Plan and review the offer.** Copy `instance.example.json` to
   `infra/vast/instance.json` (mode 600, never committed). Set
   `operator_ssh_key_fingerprint` and `source_sha` (the full commit to run; it
   must contain `scripts/vast/`, and `origin` must be GitHub). Run `validate`,
   then `plan`, and show the user the offer.
3. **Create.** `manage.py create --offer-id <id> --acknowledge-manual-runtime`.
   It waits for readiness. Note the host and SSH port.
4. **Load your key.** If the private key has a passphrase, `ssh-add` it first;
   the scripts' SSH calls cannot prompt for one.
5. **Prepare the host, once, as root:**
   `ssh -p <port> root@<host> 'bash -s -- --operator abacus' < scripts/vast/host_prep.sh`.
   It adds the `abacus` user and the NVIDIA Container Toolkit. Log in as
   `abacus` from now on and never run `setup.sh` as root.
6. **Transfer the source.** Put a clean checkout at `source_sha` in
   `~abacus/abacus`, cloned from GitHub (not a dirty working tree), and copy the
   ignored `infra/vast/instance.json` into it over scp, mode 600.
7. **Set up and preflight.** `bash scripts/vast/setup.sh --root "$HOME/abacus"`,
   then `bash scripts/vast/preflight.sh --root "$HOME/abacus"`. Preflight must
   PASS, including the GPU test tier. A failure here is a fix-first problem, not
   something to skip.
8. **Run.** Pick one:
   - *Interactive:* `serve_notebook.py --root "$HOME/abacus" --port 8888`, open the
     SSH tunnel, and attach local VS Code as an existing Jupyter server (steps
     in the docs section "Open the VM notebook from a local computer").
   - *Headless full matrix:* launch detached so a dropped SSH session does not kill it:

     ```bash
     ABACUS_6A_FULL=1 ABACUS_6A_DEVICE=cuda ABACUS_6A_WORKERS=4 ABACUS_6A_PERIOD=test \
       ABACUS_6A_FREEZE=<freeze.json> ABACUS_6A_EXPECT=<expect.json> \
       nohup setsid python3 scripts/vast/serve_notebook.py --root "$HOME/abacus" \
       --execute "run-$(date -u +%Y%m%dT%H%M%SZ)" > "$HOME/run.log" 2>&1 < /dev/null &
     ```

     The test period refuses to start without a verified freeze and its expected
     context (D-087); give both paths as the container sees them.
     Only `ABACUS_6A_*` variables reach the container. A headless run stops
     itself after the config's `max_runtime_hours`; pass `--max-hours <h>` (or
     `ABACUS_RUN_MAX_HOURS`) for the runtime the caps actually leave, so a hung cell
     is stopped (SIGTERM, notebook saved, `timing.json` has `timed_out: true`)
     instead of billing until someone notices.
9. **Monitor.** For a long or overnight run, launch it with `scripts/vast/watch_run.py` instead of
   by hand (docs section "Watch a run unattended"). It relaunches after infrastructure failures,
   runs one test-first autofix for a code failure, copies every attempt back, and halts with the box
   up when a cap or its spend ceiling is reached. Before you start it, show the user the ceiling it
   will print (`--extra-usd`, default $50) and get a yes: that figure is the paid-action approval
   for its relaunches and restart. Tell the user a run that needed an autofix is provisional, never
   the registered run, until the fix is reviewed, merged and the run repeated. To watch by hand:
   `nvidia-smi` for GPU utilization, `tail -f ~/abacus/outputs/<run>/notebook.log`
   for the cell in progress (`run.log` beside it has the container output), and
   `status` for spend. The run is finished when `outputs/<run>/timing.json`
   exists; check its exit code is 0. Also read `gpu_util_mean`: near zero means
   the fits did not use the GPU, so do not report GPU timings from that run.
10. **Retrieve and verify.** `rsync -a` or `scp -r` `~/abacus/outputs/<run>/` to your
    machine. Confirm the executed notebook, `notebook.log`, `run.log` and `timing.json` are present and
    the sizes match before you stop or destroy anything.
11. **Stop or destroy, at the end of the day only.** Between runs, leave the box up.
    - `manage.py stop`, then `reconcile` once (see gotchas) when you will reuse the
      box tomorrow. A stopped box still bills for its disk and may not get its GPU
      back (see gotchas).
    - `manage.py destroy --instance-id <id> --ack-data-loss` when finished (`status` prints the ID). This deletes everything
      on the VM and ends storage billing; only do it after step 10.
12. **Confirm.** Run `manage.py status` and report the final state and estimated
    spend to the user.

## Gotchas (verified on a live RTX 5090 VM, 2026-11-08)

- Vast's `cuda-12.9.1-auto` VM image ships without the NVIDIA Container Toolkit;
  `host_prep.sh` fixes that. Without it `docker run --gpus all` fails.
- A stopped VM reports `exited`. After `stop`, run `reconcile` once before `start`.
  `start` also needs `--acknowledge-manual-runtime --confirm-remaining-budget-reviewed`,
  and refuses unless estimated spend so far plus this start's worst case fits
  under `max_total_usd` (running hours count at the GPU rate and stopped hours at the disk rate).
- `manage.py` state lives in `~/.abacus/vast/` on the operator's machine. Deleting
  it orphans a running box; check the Vast console if state and reality disagree.
- Passphrase-protected SSH keys need `ssh-add`; otherwise calls hang or fail.
- Stopped boxes still bill storage until destroyed.
- `host_prep.sh` stops automatic upgrades and holds the NVIDIA driver and the
  running kernel (not the container toolkit). Fine for a day; for a longer-lived
  box, `apt-mark unhold $(apt-mark showhold)`, upgrade, and reboot.
- If `setup.sh` rebuilds the runtime image (after `docker image prune`), it moves
  the old runtime manifest to `~/abacus/provenance/superseded/`. Do not delete
  manifests by hand.
- A stopped box does not hold its GPU. If `start` says "Required resources are
  currently unavailable, state change queued", someone else rented the GPU and the
  box stays stopped until they release it. You cannot SSH in or copy files while
  it is stopped. Check `vastai search offers machine_id=<id>`; if it returns
  nothing, ask the user, then destroy the box and rent a new offer with
  `session.sh up --offer-id <id>`. Anything not already copied back is lost.
- The notebook's setup before the fit cell is single-threaded and takes 30+
  minutes while the GPU sits idle. That wait is expected, not a stuck run.
  The GPU fits themselves are fast: about 10,000 fits per hour on the synthetic
  production-shape fixture at 2 to 4 workers.
- 2 to 4 CUDA workers saturate one GPU; more workers add nothing. (The docs'
  `ABACUS_6A_WORKERS=30` is for the CPU path.)
- Never commit `infra/vast/instance.json`, `team.json`, keys, or tokens, and do
  not bypass the pre-push hook.
