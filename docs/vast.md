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
- Copies the outputs back and checks the file count and size before it stops
  or destroys anything.
- Tells you the instance ID and how to stop it if a step fails after the box
  was rented, because the box bills until then.

**What it will not do:**

- Go over `max_hourly_usd`, `max_runtime_hours` or `max_total_usd` (never above
  $100 per run). If an offer breaks a cap it stops and asks you.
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

## Keep out of Git

`infra/vast/instance.json`, `team.json`, SSH keys and the Vast API key never
go in a commit. The API key lives in the Vast CLI's own local config.
