#!/usr/bin/env bash
# Operator helpers for the Vast GPU VM, run on the operator's computer.
set -euo pipefail

readonly SESSION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly REPO_ROOT="$(cd "$SESSION_DIR/../.." && pwd)"
readonly OPERATOR_LOCK="$REPO_ROOT/infra/vast/requirements-operator.lock"
readonly CONFIG="${ABACUS_VAST_CONFIG:-$REPO_ROOT/infra/vast/instance.json}"
readonly OPERATOR="${ABACUS_VAST_OPERATOR:-abacus}"
readonly SAFE_ACCOUNT='^[a-z_][a-z0-9_-]{0,31}$'
readonly FULL_SHA='^([0-9a-f]{40}|[0-9a-f]{64})$'
readonly OUTPUTS_DIR="${ABACUS_VAST_OUTPUTS:-$REPO_ROOT/vast-outputs}"
STATE_FILE="$HOME/.abacus/vast/vast-instance.json"
BOX_OUTPUTS_DIR="$OUTPUTS_DIR"
readonly SAFE_BOX_LABEL='^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$'
readonly SSH_ATTEMPTS="${ABACUS_VAST_SSH_ATTEMPTS:-60}"
readonly SSH_INTERVAL="${ABACUS_VAST_SSH_INTERVAL:-5}"
readonly STOP_ATTEMPTS="${ABACUS_VAST_STOP_ATTEMPTS:-60}"
readonly STOP_INTERVAL="${ABACUS_VAST_STOP_INTERVAL:-10}"
readonly ORIGIN_URL="https://github.com/jsogarro/abacus.git"
STAGE_REF=""
readonly SAFE_RUN_NAME='^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$'
# Prints "<regular files> <total bytes>" for a directory; runs here and on the VM.
readonly SUMMARY_PY='import os,sys
n=b=0
for r,_,fs in os.walk(sys.argv[-1]):
    for f in fs:
        p=os.path.join(r,f)
        if os.path.isfile(p) and not os.path.islink(p):
            n+=1; b+=os.path.getsize(p)
print(n,b)'
# Verifies every local file against a remote sha256sum manifest on stdin and writes VERIFIED atomically.
readonly VERIFY_SHA256_PY='import hashlib, os, re, sys
root = sys.argv[1]
line_re = re.compile(r"^([0-9a-fA-F]{64}) [ *](.+)$")
remote = {}
for raw in sys.stdin.read().splitlines():
    if not raw.strip():
        continue
    m = line_re.fullmatch(raw)
    if not m:
        print(f"malformed manifest line: {raw}", file=sys.stderr)
        sys.exit(1)
    digest, rel = m.group(1).lower(), m.group(2)
    if rel.startswith("./"):
        rel = rel[2:]
    if not rel or rel == "VERIFIED" or os.path.isabs(rel) or ".." in rel.split("/"):
        print(f"unsafe manifest path: {rel}", file=sys.stderr)
        sys.exit(1)
    if rel in remote:
        print(f"duplicate manifest path: {rel}", file=sys.stderr)
        sys.exit(1)
    remote[rel] = digest
if not remote:
    print("remote manifest is empty", file=sys.stderr)
    sys.exit(1)
local = {}
for dirpath, _, filenames in os.walk(root):
    for name in filenames:
        full = os.path.join(dirpath, name)
        if not os.path.isfile(full) or os.path.islink(full):
            continue
        rel = os.path.relpath(full, root).replace(os.sep, "/")
        if rel == "VERIFIED":
            continue
        h = hashlib.sha256()
        with open(full, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        local[rel] = h.hexdigest()
missing = sorted(set(remote) - set(local))
extra = sorted(set(local) - set(remote))
mismatched = sorted(k for k in set(remote) & set(local) if remote[k] != local[k])
if missing or extra or mismatched:
    print(f"sha256 mismatch: missing={missing} extra={extra} mismatched={mismatched}", file=sys.stderr)
    sys.exit(1)
prov_status = sys.argv[4] if len(sys.argv) > 4 else ""
extra_hdr = "# provenance: missing\n" if prov_status == "missing" else ""
canonical = f"# instance_id={sys.argv[2]}\n# run={sys.argv[3]}\n{extra_hdr}" + "".join(
    f"{local[k]}  ./{k}\n" for k in sorted(local)
)
tmp = os.path.join(root, ".VERIFIED.tmp")
with open(tmp, "w", encoding="utf-8") as out:
    out.write(canonical)
    out.flush()
    os.fsync(out.fileno())
os.replace(tmp, os.path.join(root, "VERIFIED"))'
# Exits 0 iff <dir>/VERIFIED is valid for <instance_id> and <run>, every local file matches
# its SHA-256 digest (shared with manage.py), and (with --with-remote) matches the VM manifest on stdin.
verify_local_outputs() {
    local dir="$1" inst="$2" run="$3" with_remote="${4:-}"
    python3 -B -c '
import pathlib, sys
sys.path.insert(0, sys.argv[1])
import manage
remote = sys.stdin.read() if sys.argv[5] == "--with-remote" else None
try:
    manage._verify_output_marker(
        pathlib.Path(sys.argv[2]),
        expected_instance_id=int(sys.argv[3]),
        expected_run=sys.argv[4],
        remote_manifest=remote,
    )
except (manage.PlanError, ValueError) as error:
    print(error, file=sys.stderr)
    sys.exit(1)
' "$SESSION_DIR" "$dir" "$inst" "$run" "$with_remote"
}

validate_config_for_vm() {
    python3 -B -c '
import pathlib, sys
sys.path.insert(0, sys.argv[1])
import manage
try:
    manage.validate_config(manage.load_config(pathlib.Path(sys.argv[2])))
except manage.PlanError as error:
    print(
        f"error: {sys.argv[2]} would fail VM setup/preflight validation: {error} "
        "(keep instance.json within default ceilings and pass --max-hourly-usd/--max-total-usd for per-run overrides)",
        file=sys.stderr,
    )
    sys.exit(1)
' "$SESSION_DIR" "$CONFIG"
}

extract_run_source_sha() {
    local dir="$1"
    python3 -B -c '
import json, re, sys
sha_re = re.compile(r"^([0-9a-f]{40}|[0-9a-f]{64})$")
log_re = re.compile(r"\b(?:ABACUS_SOURCE_SHA|ABACUS_CODE_COMMIT|source_sha)\s*[=:]\s*([0-9a-f]{40}|[0-9a-f]{64})\b")
timing_path, log_path = sys.argv[1], sys.argv[2]
try:
    val = json.loads(open(timing_path, encoding="utf-8").read()).get("source_sha", "")
except Exception:
    val = ""
if isinstance(val, str) and sha_re.fullmatch(val):
    print(val)
    sys.exit(0)
try:
    log_text = open(log_path, encoding="utf-8", errors="replace").read()
except OSError:
    log_text = ""
match = log_re.search(log_text)
if match is not None:
    print(match.group(1))
' "$dir/timing.json" "$dir/run.log" 2>/dev/null || true
}

YES=0
BUDGET_REVIEWED=0
PROVISIONAL=0
BILLING_INSTANCE=""
HOST=""
PORT=""
INSTANCE_ID=""
OFFER_ID=""
WORK_DIR=""
FETCH_STAGE_DIR=""
STATE_FILE_ARG=""
BOX_LABEL=""
MAX_HOURLY_ARG=""
MAX_TOTAL_ARG=""
NO_PRICE_CEILING=0
FORCE_UNVERIFIED=0
PLANNED_HOURS=""
PLANNED_BOXES=""
PILOT_USD=""
UP_RUN_NAME=""
SOURCE_TREE=""
MANAGE_EXTRA_ARGS=()
REMAINING_ARGS=()
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=10)
if [[ -n "${ABACUS_VAST_SSH_KEY:-}" ]]; then SSH_OPTS+=(-i "$ABACUS_VAST_SSH_KEY"); fi

usage() {
    cat >&2 <<'EOF'
Usage: scripts/vast/session.sh install
       scripts/vast/session.sh up [--offer-id ID] [--run NAME] [--provisional] [--yes] [--budget-reviewed] [COMMON]
       scripts/vast/session.sh down [--destroy] [--run NAME | --no-outputs | --force-unverified] [--yes] [COMMON]
       scripts/vast/session.sh fetch --run NAME [COMMON]
       scripts/vast/session.sh costs [COMMON]

  COMMON    [--box LABEL | --state-file PATH]
            [--max-hourly-usd USD|none] [--max-total-usd USD|none] [--no-price-ceiling]

  install   Install the pinned Vast CLI into a private virtualenv
            (default .venv-vast/; override with ABACUS_VAST_VENV) from the
            hash-locked infra/vast/requirements-operator.lock, then print the
            VASTAI_BIN export for manage.py.
  up        Rent (or restart) your VM, prepare the host, stage the exact
            source_sha from infra/vast/instance.json, and run setup and
            preflight. Prints the offer, hourly price and your configured caps
            first and asks to continue; --yes skips only that question.
            Restarting a stopped box, or reusing one past its runtime deadline or
            spend cap, also shows the budget left and asks you to confirm you
            reviewed it. --yes never answers that; pass --budget-reviewed to
            state, for an unattended run, that you reviewed it.
  down      Stop the VM (disk kept, storage still billed). --run NAME first
            copies ~/abacus/outputs/NAME from the VM to vast-outputs/NAME and
            checks file count and size. --destroy deletes the VM instead and
            needs --run NAME or --no-outputs (nothing worth keeping).
  fetch     Copy ~/abacus/outputs/NAME from the running VM to vast-outputs/NAME and
            check file count and size, leaving the VM running.
  costs     Show the instance, status, hours, estimated spend, your caps and
            the budget left under max_total_usd.

Environment: ABACUS_VAST_CONFIG (default infra/vast/instance.json),
ABACUS_VAST_OPERATOR (VM account, default abacus), ABACUS_VAST_OUTPUTS
(default vast-outputs/), ABACUS_VAST_SSH_KEY (identity file; otherwise your
ssh-agent), VASTAI_BIN.
EOF
}

die() {
    printf 'error: %s\n' "$1" >&2
    exit 1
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

cleanup() {
    local status=$?
    if [[ -n "$WORK_DIR" ]]; then rm -rf "$WORK_DIR"; fi
    if [[ -n "$FETCH_STAGE_DIR" ]]; then rm -rf "$FETCH_STAGE_DIR"; fi
    if [[ -n "$STAGE_REF" ]]; then
        git -C "$REPO_ROOT" update-ref -d "$STAGE_REF" >/dev/null 2>&1 || true
    fi
    if (( status != 0 )) && [[ -n "$BILLING_INSTANCE" ]]; then
        cat >&2 <<NOTICE

Instance $BILLING_INSTANCE may still be billing. Rerun "scripts/vast/session.sh up" to resume, or end the charges:
  scripts/vast/session.sh down                          stop it (disk kept, storage still billed)
  scripts/vast/session.sh down --destroy --no-outputs   destroy it and its disk
NOTICE
    fi
}

parse_common_args() {
    REMAINING_ARGS=()
    while (( $# )); do
        case "$1" in
            --box)
                [[ -n "${2:-}" ]] || die "--box needs a label"
                BOX_LABEL="$2"; shift 2 ;;
            --state-file)
                [[ -n "${2:-}" ]] || die "--state-file needs a path"
                STATE_FILE_ARG="$2"; shift 2 ;;
            --max-hourly-usd)
                [[ -n "${2:-}" ]] || die "--max-hourly-usd needs a value"
                MAX_HOURLY_ARG="$2"; shift 2 ;;
            --max-total-usd)
                [[ -n "${2:-}" ]] || die "--max-total-usd needs a value"
                MAX_TOTAL_ARG="$2"; shift 2 ;;
            --no-price-ceiling)
                NO_PRICE_CEILING=1; shift ;;
            *)
                REMAINING_ARGS+=("$1"); shift ;;
        esac
    done
}

finalize_box_and_caps() {
    local eff_hourly eff_total
    MANAGE_EXTRA_ARGS=()
    if [[ -n "$STATE_FILE_ARG" && -n "$BOX_LABEL" ]]; then
        die "use either --state-file or --box, not both"
    fi
    if [[ -n "$BOX_LABEL" ]]; then
        [[ "$BOX_LABEL" =~ $SAFE_BOX_LABEL ]] || die "--box must match $SAFE_BOX_LABEL"
        STATE_FILE="$HOME/.abacus/vast/$BOX_LABEL.json"
        BOX_OUTPUTS_DIR="$OUTPUTS_DIR/$BOX_LABEL"
        MANAGE_EXTRA_ARGS+=(--box "$BOX_LABEL")
    elif [[ -n "$STATE_FILE_ARG" ]]; then
        STATE_FILE="$STATE_FILE_ARG"
        BOX_OUTPUTS_DIR="$OUTPUTS_DIR"
        MANAGE_EXTRA_ARGS+=(--state-file "$STATE_FILE_ARG")
    else
        STATE_FILE="$HOME/.abacus/vast/vast-instance.json"
        BOX_OUTPUTS_DIR="$OUTPUTS_DIR"
    fi
    STAGE_REF="refs/abacus-vast/stage-${BOX_LABEL:-default}-$$"

    eff_hourly="${MAX_HOURLY_ARG:-${ABACUS_VAST_MAX_HOURLY_USD:-}}"
    eff_total="${MAX_TOTAL_ARG:-${ABACUS_VAST_MAX_TOTAL_USD:-}}"
    local hourly_lower total_lower
    hourly_lower="$(printf '%s' "$eff_hourly" | tr '[:upper:]' '[:lower:]')"
    total_lower="$(printf '%s' "$eff_total" | tr '[:upper:]' '[:lower:]')"
    if [[ "$hourly_lower" == "none" || "$total_lower" == "none" ]]; then
        if (( ! NO_PRICE_CEILING )); then
            die "price cap 'none' is only accepted together with --no-price-ceiling"
        fi
        printf 'WARNING: --no-price-ceiling active (max_hourly_usd=%s, max_total_usd=%s)\n' \
            "${eff_hourly:-config}" "${eff_total:-config}" >&2
    fi

    if [[ -n "$MAX_HOURLY_ARG" ]]; then
        MANAGE_EXTRA_ARGS+=(--max-hourly-usd "$MAX_HOURLY_ARG")
    fi
    if [[ -n "$MAX_TOTAL_ARG" ]]; then
        MANAGE_EXTRA_ARGS+=(--max-total-usd "$MAX_TOTAL_ARG")
    fi
    if (( NO_PRICE_CEILING )); then
        MANAGE_EXTRA_ARGS+=(--no-price-ceiling)
    fi
}

manage() {
    local command="$1"
    shift
    if [[ -n "${ABACUS_VAST_MANAGE:-}" ]]; then
        "$ABACUS_VAST_MANAGE" "$command" --config "$CONFIG" ${MANAGE_EXTRA_ARGS[@]+"${MANAGE_EXTRA_ARGS[@]}"} "$@"
    else
        python3 "$SESSION_DIR/manage.py" "$command" --config "$CONFIG" ${MANAGE_EXTRA_ARGS[@]+"${MANAGE_EXTRA_ARGS[@]}"} "$@"
    fi
}

# jget a.b.c < json  ->  the value, or nothing when absent or null.
jget() {
    python3 -c '
import json, sys
d = json.load(sys.stdin)
for k in sys.argv[1].split("."):
    d = d.get(k) if isinstance(d, dict) else None
print("" if d is None else d)' "$1"
}

state_field() {
    [[ -f "$STATE_FILE" ]] || return 0
    jget "$1" < "$STATE_FILE"
}

# ask ANSWERED PROMPT: succeeds when ANSWERED is 1 (a flag already said yes) or the user types yes.
ask() {
    local reply=""
    if [[ "$1" == 1 ]]; then return 0; fi
    printf '%s [y/N] ' "$2" >&2
    read -r reply || true
    [[ "$reply" == y || "$reply" == Y || "$reply" == yes ]]
}

confirm() { ask "$YES" "$1"; }

# --yes cannot answer this one: only --budget-reviewed or a typed yes can.
confirm_budget() { ask "$BUDGET_REVIEWED" "$1"; }

print_caps() {
    local hourly total runtime
    hourly="${MAX_HOURLY_ARG:-${ABACUS_VAST_MAX_HOURLY_USD:-$(jget rental.max_hourly_usd < "$CONFIG")}}"
    total="${MAX_TOTAL_ARG:-${ABACUS_VAST_MAX_TOTAL_USD:-$(jget rental.max_total_usd < "$CONFIG")}}"
    runtime="$(jget rental.max_runtime_hours < "$CONFIG")"
    printf 'Caps: %s/h, %s total, %s h max runtime.\n' \
        "$([[ "$(printf '%s' "$hourly" | tr '[:upper:]' '[:lower:]')" == none ]] && printf 'none (--no-price-ceiling)' || printf '$%s' "$hourly")" \
        "$([[ "$(printf '%s' "$total" | tr '[:upper:]' '[:lower:]')" == none ]] && printf 'none (--no-price-ceiling)' || printf '$%s' "$total")" \
        "$runtime"
    printf 'They are pre-action checks: nothing stops the VM for you, and a stopped VM still bills for its disk.\n'
}

# Summary of `manage.py status` against the configured caps.
print_costs() {
    local status_json
    status_json="$(manage status)" || return 1
    python3 -c '
import json, os, sys
s = json.loads(sys.argv[1])
c = json.load(open(sys.argv[2]))["rental"]
v = s.get("cost_visibility") or {}
spend = v.get("estimated_spend_usd")
hours = v.get("elapsed_hours")
rate = s.get("listed_hourly_usd")
def eff(arg, env_name, default):
    raw = arg or os.environ.get(env_name, "")
    if not raw.strip():
        return default
    return None if raw.strip().lower() == "none" else float(raw)
hourly_cap = eff(sys.argv[3], "ABACUS_VAST_MAX_HOURLY_USD", c["max_hourly_usd"])
total = eff(sys.argv[4], "ABACUS_VAST_MAX_TOTAL_USD", c["max_total_usd"])
money = lambda x: "unknown" if x is None else "$%.2f" % x
cap_money = lambda x: "none (--no-price-ceiling)" if x is None else "$%.2f" % x
print("Instance:           %s (%s)" % (s.get("instance_id"), s.get("actual_status")))
print("Hours since create: %s" % ("unknown" if hours is None else "%.2f" % hours))
print("Hourly rate:        %s/h" % money(rate))
print("Estimated spend:    %s (GPU rate while running, disk rate while stopped)" % money(spend))
print("Caps:               %s/h, %s total, %s h max runtime" % (cap_money(hourly_cap), cap_money(total), c["max_runtime_hours"]))
rem = "unbounded (--no-price-ceiling)" if total is None else money(None if spend is None else total - spend)
print("Budget remaining:   %s under max_total_usd" % rem)
if v.get("warning"):
    print("WARNING: %s" % v["warning"])
print("Reminder: a stopped box still bills for storage until destroyed; nothing stops it automatically.")
' "$status_json" "$CONFIG" "$MAX_HOURLY_ARG" "$MAX_TOTAL_ARG"
}

# Budget left under max_total_usd, and the most this start could add, from `manage.py status`.
print_budget() {
    python3 -c '
import json, os, sys
s = json.loads(sys.argv[1])
c = json.load(open(sys.argv[2]))["rental"]
spend = (s.get("cost_visibility") or {}).get("estimated_spend_usd")
rate = s.get("listed_hourly_usd")
raw_total = sys.argv[3] or os.environ.get("ABACUS_VAST_MAX_TOTAL_USD", "")
total = (None if raw_total.strip().lower() == "none" else float(raw_total)) if raw_total.strip() else c["max_total_usd"]
worst = None if rate is None else rate * c["max_runtime_hours"]
money = lambda x: "unknown" if x is None else "$%.2f" % x
if total is None:
    print("Budget remaining: unbounded (--no-price-ceiling; estimated spend so far %s)" % money(spend))
else:
    print("Budget remaining: %s of %s (estimated spend so far %s: GPU rate while running, disk rate while stopped)" % (
        money(None if spend is None else total - spend), money(total), money(spend)))
print("This start can add up to %s (%s h at the listed rate)." % (money(worst), c["max_runtime_hours"]))
' "$1" "$CONFIG" "$MAX_TOTAL_ARG"
}

resolve_ssh() {
    local url hostport
    url="$("${VASTAI_BIN:-vastai}" ssh-url "$1" | head -n 1)" || die "vastai ssh-url failed for instance $1"
    hostport="$(printf '%s' "$url" | sed -n 's#^ssh://[^@]*@\([A-Za-z0-9.-]*:[0-9]*\).*#\1#p')"
    [[ -n "$hostport" ]] || die "could not read host and port from: $url"
    HOST="${hostport%:*}"
    PORT="${hostport##*:}"
}

ssh_as() {
    local who="$1"
    shift
    ssh "${SSH_OPTS[@]}" -p "$PORT" "$who@$HOST" "$@"
}

wait_for_ssh() {
    local attempt=1
    while (( attempt <= SSH_ATTEMPTS )); do
        if ssh "${SSH_OPTS[@]}" -p "$PORT" "root@$HOST" true >/dev/null 2>&1 < /dev/null; then return 0; fi
        sleep "$SSH_INTERVAL"
        attempt=$((attempt + 1))
    done
    die "SSH to root@$HOST:$PORT never came up. If your key has a passphrase, run ssh-add first."
}

rent_new() {
    local plan line id gpu vcpus hourly total created
    plan="$(manage plan)" || die "manage.py plan failed"
    line="$(python3 -c '
import json, sys
want = sys.argv[2]
for o in json.loads(sys.argv[1])["offers"]:
    ok = str(o["offer_id"]) == want if want else o["active_period_estimate_within_caps"]
    if ok:
        print("\t".join(str(x) for x in (
            o["offer_id"], "%s x%s" % (o["gpu"]["name"], o["gpu"]["count"]),
            o["host_capacity"]["effective_vcpus"],
            o["rates"]["total_offer_usd_per_hour_for_requested_storage"],
            o["cost_projection"]["active_period_total_usd_at_max_runtime"])))
        break' "$plan" "$OFFER_ID")"
    [[ -n "$line" ]] || die "no offer${OFFER_ID:+ $OFFER_ID} inside your caps in the plan; nothing was rented"
    IFS=$'\t' read -r id gpu vcpus hourly total <<< "$line"
    printf 'Offer %s: %s, %s vCPUs, $%s/h, about $%s for a full max-runtime session.\n' "$id" "$gpu" "$vcpus" "$hourly" "$total"
    print_caps
    confirm "Rent offer $id now?" || die "aborted; nothing was rented"
    local planned_hours create_args
    planned_hours="${PLANNED_HOURS:-$(jget rental.max_runtime_hours < "$CONFIG")}"
    create_args=(
        --offer-id "$id"
        --acknowledge-manual-runtime
        --planned-hours "$planned_hours"
    )
    if [[ -n "$PLANNED_BOXES" ]]; then create_args+=(--planned-boxes "$PLANNED_BOXES"); fi
    if [[ -n "$PILOT_USD" ]]; then create_args+=(--pilot-usd "$PILOT_USD"); fi
    created="$(manage create "${create_args[@]}")" \
        || die "manage.py create failed; if the result is uncertain run manage.py reconcile"
    INSTANCE_ID="$(printf '%s' "$created" | jget instance_id)"
    [[ -n "$INSTANCE_ID" ]] || die "create returned no instance id; run manage.py reconcile"
    BILLING_INSTANCE="$INSTANCE_ID"
}

resume_existing() {
    local state_status="$1" status_json actual warning
    case "$state_status" in
        stop_requested)
            manage reconcile >/dev/null || die "reconcile failed" ;;
        start_requested|start_uncertain|stop_uncertain|destroy_requested|destroy_uncertain|create_uncertain|creating)
            die "a lifecycle outcome is unresolved ($state_status); review it, then run manage.py reconcile" ;;
    esac
    status_json="$(manage status)" || die "manage.py status failed"
    actual="$(printf '%s' "$status_json" | jget actual_status)"
    case "$actual" in
        running)
            printf 'Instance %s is already running; reusing it.\n' "$INSTANCE_ID"
            warning="$(printf '%s' "$status_json" | jget cost_visibility.warning)"
            if [[ -n "$warning" ]]; then
                printf 'WARNING: %s\n' "$warning"
                print_budget "$status_json"
                confirm_budget "Keep using instance $INSTANCE_ID anyway?" \
                    || die "aborted: $warning. Stop it with 'session.sh down', or pass --budget-reviewed to keep using it"
            fi ;;
        stopped)
            printf 'Instance %s is stopped. Starting it bills $%s/h again.\n' \
                "$INSTANCE_ID" "$(printf '%s' "$status_json" | jget listed_hourly_usd)"
            print_budget "$status_json"
            print_caps
            confirm "Start instance $INSTANCE_ID now?" || die "aborted; the instance stays stopped"
            confirm_budget "I have reviewed the remaining budget above. Start now?" \
                || die "aborted; the instance stays stopped. --yes does not confirm the budget review: answer y, or pass --budget-reviewed"
            manage start --acknowledge-manual-runtime --confirm-remaining-budget-reviewed >/dev/null \
                || die "manage.py start failed; see above" ;;
        *)
            die "instance $INSTANCE_ID is $actual; wait, or inspect it with manage.py status/reconcile" ;;
    esac
}

# Send the exact source_sha as a git bundle (no GitHub credentials reach the VM),
# then verify HEAD == source_sha and record provenance outside outputs/ before any container starts.
stage_source() {
    local sha="$1" provisional="$2"
    WORK_DIR="$(mktemp -d)"
    git -C "$REPO_ROOT" update-ref "$STAGE_REF" "$sha"
    git -C "$REPO_ROOT" bundle create "$WORK_DIR/abacus-src.bundle" "$STAGE_REF" >/dev/null 2>&1 \
        || die "could not bundle $sha"
    install -m 600 "$CONFIG" "$WORK_DIR/abacus-instance.json"
    scp "${SSH_OPTS[@]}" -P "$PORT" "$WORK_DIR/abacus-src.bundle" "$WORK_DIR/abacus-instance.json" "$OPERATOR@$HOST:" >/dev/null \
        || die "scp to $OPERATOR@$HOST failed"
    ssh_as "$OPERATOR" bash -s -- "$sha" "$ORIGIN_URL" "$STAGE_REF" "$provisional" <<'REMOTE' > "$WORK_DIR/source-tree" || die "staging the source on the VM failed"
set -euo pipefail
sha=$1
origin=$2
stage_ref=$3
provisional=$4
src=$HOME/abacus-src
trap 'rm -f "$HOME/abacus-src.bundle" "$HOME/abacus-instance.json"' EXIT
[ -d "$src/.git" ] || git init -q "$src"
git -C "$src" fetch -q "$HOME/abacus-src.bundle" "+${stage_ref}:${stage_ref}"
git -C "$src" checkout -q -f --detach "$sha"
git -C "$src" remote remove origin 2>/dev/null || true
git -C "$src" remote add origin "$origin"
actual_sha="$(git -C "$src" rev-parse HEAD)"
if [[ "$actual_sha" != "$sha" ]]; then
    echo "error: HEAD SHA mismatch (expected $sha, got $actual_sha)" >&2
    exit 1
fi
source_tree="$(git -C "$src" rev-parse 'HEAD^{tree}')"
if [[ ! "$source_tree" =~ ^([0-9a-f]{40}|[0-9a-f]{64})$ ]]; then
    echo "error: invalid HEAD tree hash: $source_tree" >&2
    exit 1
fi
mkdir -p "$src/infra/vast"
install -m 600 "$HOME/abacus-instance.json" "$src/infra/vast/instance.json"
prov_dir="$HOME/abacus/provenance"
mkdir -p "$prov_dir"
python3 -c '
import json, os, sys
path = sys.argv[3]
payload = {"ABACUS_SOURCE_SHA": sys.argv[1], "ABACUS_SOURCE_TREE": sys.argv[2]}
if sys.argv[4] == "1":
    payload["provisional"] = True
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as stream:
    json.dump(payload, stream, indent=2, sort_keys=True)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())
os.replace(tmp, path)
' "$sha" "$source_tree" "$prov_dir/${sha}.json" "$provisional"
printf '%s\n' "$source_tree"
REMOTE
    SOURCE_TREE="$(head -n 1 "$WORK_DIR/source-tree")"
    [[ "$SOURCE_TREE" =~ $FULL_SHA ]] || die "failed to read verified HEAD tree hash from VM"
}

up() {
    local sha state_status run_name
    while (( $# )); do
        case "$1" in
            --yes) YES=1 ;;
            --budget-reviewed) BUDGET_REVIEWED=1 ;;
            --provisional) PROVISIONAL=1 ;;
            --planned-hours)
                [[ -n "${2:-}" ]] || die "--planned-hours needs a number"
                PLANNED_HOURS="$2"; shift ;;
            --planned-boxes)
                [[ -n "${2:-}" ]] || die "--planned-boxes needs an integer"
                PLANNED_BOXES="$2"; shift ;;
            --pilot-usd)
                [[ -n "${2:-}" ]] || die "--pilot-usd needs a number"
                PILOT_USD="$2"; shift ;;
            --run)
                [[ -n "${2:-}" ]] || die "--run needs a name"
                UP_RUN_NAME="$2"; shift ;;
            --offer-id)
                [[ "${2:-}" =~ ^[0-9]+$ ]] || die "--offer-id needs a number"
                OFFER_ID="$2"
                shift ;;
            *) usage; exit 2 ;;
        esac
        shift
    done
    finalize_box_and_caps
    run_name="${UP_RUN_NAME:-${BOX_LABEL:-stage}}"
    [[ "$run_name" =~ $SAFE_RUN_NAME ]] || die "--run name must match $SAFE_RUN_NAME"
    [[ -f "$CONFIG" ]] || die "missing $CONFIG; copy infra/vast/instance.example.json and fill it in"
    [[ "$OPERATOR" =~ $SAFE_ACCOUNT && "$OPERATOR" != root ]] || die "ABACUS_VAST_OPERATOR must be a lowercase non-root account name"
    sha="$(jget source_sha < "$CONFIG")"
    [[ "$sha" =~ $FULL_SHA ]] || die "source_sha in $CONFIG must be a full lowercase commit hash"
    git -C "$REPO_ROOT" cat-file -e "$sha^{commit}" 2>/dev/null \
        || die "this checkout does not have source_sha $sha; fetch it (or fix source_sha) before renting"
    validate_config_for_vm || exit 1
    if (( PROVISIONAL )); then
        printf 'PROVISIONAL RUN: skipping origin/main ancestry check for source_sha %s; this run is NOT of record.\n' "$sha" >&2
    else
        git -C "$REPO_ROOT" fetch -q origin main \
            || die "could not fetch origin/main locally to verify source_sha $sha"
        git -C "$REPO_ROOT" merge-base --is-ancestor "$sha" origin/main \
            || die "source_sha $sha is not an ancestor of origin/main; refusing to rent"
    fi
    state_status="$(state_field status)"
    INSTANCE_ID="$(state_field instance_id)"
    if [[ -z "$state_status" || "$state_status" == destroyed ]]; then
        rent_new
    elif [[ -z "$INSTANCE_ID" ]]; then
        die "a create is unresolved ($state_status) with no instance id; run manage.py reconcile first"
    else
        BILLING_INSTANCE="$INSTANCE_ID"  # before the restart: a failed or uncertain start may still bill
        resume_existing "$state_status"
    fi
    resolve_ssh "$INSTANCE_ID"
    wait_for_ssh
    ssh_as root "bash -s -- --operator $OPERATOR" < "$SESSION_DIR/host_prep.sh" || die "host_prep.sh failed"
    stage_source "$sha" "$PROVISIONAL"
    ssh_as "$OPERATOR" bash -s -- "$sha" "$SOURCE_TREE" <<'REMOTE' || die "setup or preflight failed on the VM"
set -euo pipefail
export ABACUS_SOURCE_SHA=$1
export ABACUS_SOURCE_TREE=$2
cd "$HOME/abacus-src"
bash scripts/vast/setup.sh --root "$HOME/abacus"
bash scripts/vast/preflight.sh --root "$HOME/abacus"
REMOTE
    cat <<EOF

Box is ready: instance $INSTANCE_ID at $HOST:$PORT.
SSH:      ssh -p $PORT $OPERATOR@$HOST
Notebook: on the VM run  python3 scripts/vast/serve_notebook.py --root "\$HOME/abacus" --port 8888
Tunnel (on your computer, second terminal):
          ssh -p $PORT -N -L 127.0.0.1:8888:127.0.0.1:8888 $OPERATOR@$HOST
Then point VS Code at the tokenized http://127.0.0.1:8888/ URL the VM prints.
JupyterLab has no time limit: stop the box when you are done. A headless --execute run stops itself
after rental.max_runtime_hours (override with --max-hours).
When done: scripts/vast/session.sh down --run <name>
EOF
}

fetch_outputs() {
    local run="$1" allow_verified="${2:-0}" remote local_summary actual remote_manifest prov_sha prov_line prov_status="present" stage_run dest_dir="$BOX_OUTPUTS_DIR/$1"
    if [[ -e "$dest_dir" ]]; then
        if [[ "$allow_verified" != 1 ]] || [[ ! -d "$dest_dir" || -L "$dest_dir" ]] \
            || ! verify_local_outputs "$dest_dir" "$INSTANCE_ID" "$run"; then
            die "$dest_dir already exists; move it or pick another --run"
        fi
        actual="$(manage status | jget actual_status)" || die "manage.py status failed"
        [[ "$actual" == running ]] || die "cannot verify $dest_dir against the VM because instance $INSTANCE_ID is $actual; start it or pass --force-unverified"
        resolve_ssh "$INSTANCE_ID"
        wait_for_ssh
        # shellcheck disable=SC2016  # $HOME must expand on the remote VM, not locally
        remote_manifest="$(ssh_as "$OPERATOR" 'cd "$HOME/abacus/outputs/'"$run"'" && find . -type f ! -name VERIFIED -exec sha256sum {} + | LC_ALL=C sort -k 2')" \
            || die "could not compute SHA-256 manifest for outputs/$run on the VM"
        if [[ -f "$dest_dir/provenance.json" ]] && ! grep -q '  \./provenance\.json$' <<< "$remote_manifest"; then
            prov_sha="$(extract_run_source_sha "$dest_dir")"
            if [[ -n "$prov_sha" ]]; then
                # shellcheck disable=SC2016  # $HOME must expand on the remote VM, not locally
                prov_line="$(ssh_as "$OPERATOR" 'p="$HOME/abacus/provenance/'"$prov_sha"'.json"; if [ -f "$p" ]; then set -- $(sha256sum "$p"); printf "%s  ./provenance.json\n" "$1"; fi')" \
                    || die "could not inspect provenance/$prov_sha.json on the VM"
                if [[ -n "$prov_line" ]]; then
                    remote_manifest="${remote_manifest}"$'\n'"${prov_line}"
                fi
            fi
        fi
        if ! printf '%s\n' "$remote_manifest" | verify_local_outputs "$dest_dir" "$INSTANCE_ID" "$run" --with-remote; then
            die "$dest_dir does not match current outputs/$run on the VM; move $dest_dir and refetch before destroying"
        fi
        printf 'Outputs for %s in %s match the VM and are already verified for instance %s; skipping copy.\n' \
            "$run" "$dest_dir" "$INSTANCE_ID"
        return 0
    fi
    actual="$(manage status | jget actual_status)" || die "manage.py status failed"
    [[ "$actual" == running ]] || die "the instance is $actual, so its outputs cannot be copied; run 'session.sh up' first"
    resolve_ssh "$INSTANCE_ID"
    wait_for_ssh
    remote="$(ssh_as "$OPERATOR" 'python3 - "$HOME/abacus/outputs/'"$run"'"' <<< "$SUMMARY_PY")" \
        || die "could not inspect outputs/$run on the VM"
    [[ "${remote%% *}" != 0 ]] || die "outputs/$run on the VM has no files; nothing was copied or stopped"
    mkdir -p "$BOX_OUTPUTS_DIR"
    FETCH_STAGE_DIR="$(mktemp -d "$BOX_OUTPUTS_DIR/.${run}.fetching.XXXXXX")"
    stage_run="$FETCH_STAGE_DIR/$run"
    if ! scp -r "${SSH_OPTS[@]}" -P "$PORT" "$OPERATOR@$HOST:abacus/outputs/$run" "$FETCH_STAGE_DIR/" >/dev/null; then
        die "copying outputs/$run failed; the VM was left as it is"
    fi
    local_summary="$(python3 -c "$SUMMARY_PY" "$stage_run")"
    if [[ "$local_summary" != "$remote" ]]; then
        die "copy mismatch for $run (VM: $remote files/bytes, local: $local_summary); nothing was stopped or destroyed"
    fi
    # shellcheck disable=SC2016  # $HOME must expand on the remote VM, not locally
    remote_manifest="$(ssh_as "$OPERATOR" 'cd "$HOME/abacus/outputs/'"$run"'" && find . -type f ! -name VERIFIED -exec sha256sum {} + | LC_ALL=C sort -k 2')" \
        || die "could not compute SHA-256 manifest for outputs/$run on the VM"
    prov_sha="$(extract_run_source_sha "$stage_run")"
    if [[ ! -e "$stage_run/provenance.json" ]]; then
        if [[ -z "$prov_sha" ]]; then
            printf 'warning: no source_sha in timing.json or run.log for %s; provenance is missing\n' "$run" >&2
            prov_status="missing"
        else
            # shellcheck disable=SC2016  # $HOME must expand on the remote VM, not locally
            prov_line="$(ssh_as "$OPERATOR" 'p="$HOME/abacus/provenance/'"$prov_sha"'.json"; if [ -f "$p" ]; then set -- $(sha256sum "$p"); printf "%s  ./provenance.json\n" "$1"; fi')" \
                || die "could not inspect provenance/$prov_sha.json on the VM"
            if [[ -n "$prov_line" ]]; then
                scp "${SSH_OPTS[@]}" -P "$PORT" "$OPERATOR@$HOST:abacus/provenance/$prov_sha.json" "$stage_run/provenance.json" >/dev/null \
                    || die "copying provenance/$prov_sha.json failed; the VM was left as it is"
                remote_manifest="${remote_manifest}"$'\n'"${prov_line}"
            else
                printf 'warning: provenance/%s.json is missing on the VM for %s; continuing without provenance\n' "$prov_sha" "$run" >&2
                prov_status="missing"
            fi
        fi
    fi
    if ! printf '%s\n' "$remote_manifest" | python3 -c "$VERIFY_SHA256_PY" "$stage_run" "$INSTANCE_ID" "$run" "$prov_status"; then
        die "SHA-256 verification failed for $run; no VERIFIED marker written; nothing was stopped or destroyed"
    fi
    mv "$stage_run" "$dest_dir"
    rm -rf "$FETCH_STAGE_DIR"
    FETCH_STAGE_DIR=""
    printf 'Copied %s to %s: %s files, %s bytes, SHA-256 verified against the VM.\n' \
        "$run" "$dest_dir" "${remote%% *}" "${remote##* }"
}

fetch() {
    local run=""
    while (( $# )); do
        case "$1" in
            --run)
                [[ -n "${2:-}" ]] || { usage; exit 2; }
                run="$2"; shift ;;
            *) usage; exit 2 ;;
        esac
        shift
    done
    [[ -n "$run" ]] || { usage; exit 2; }
    [[ "$run" =~ $SAFE_RUN_NAME ]] || die "--run name must match $SAFE_RUN_NAME"
    finalize_box_and_caps
    INSTANCE_ID="$(state_field instance_id)"
    [[ -n "$INSTANCE_ID" ]] || die "no recorded instance in $STATE_FILE"
    fetch_outputs "$run"
}

down() {
    local destroy=0 run="" nothing=0 stop_out="" stop_actual="" actual="" attempt=1
    while (( $# )); do
        case "$1" in
            --yes) YES=1 ;;
            --destroy) destroy=1 ;;
            --no-outputs) nothing=1 ;;
            --force-unverified) FORCE_UNVERIFIED=1 ;;
            --run)
                [[ -n "${2:-}" ]] || die "--run needs a name"
                run="$2"
                shift ;;
            *) usage; exit 2 ;;
        esac
        shift
    done
    finalize_box_and_caps
    [[ -z "$run" || "$run" =~ $SAFE_RUN_NAME ]] || die "--run name must match $SAFE_RUN_NAME"
    [[ -z "$run" || "$nothing" == 0 ]] || die "use either --run NAME or --no-outputs, not both"
    if (( destroy )) && [[ -z "$run" && "$nothing" == 0 && "$FORCE_UNVERIFIED" == 0 ]]; then
        die "--destroy deletes the VM's disk; pass --run NAME to keep a run, or --no-outputs if there is nothing to keep"
    fi
    INSTANCE_ID="$(state_field instance_id)"
    [[ -n "$INSTANCE_ID" ]] || die "no recorded instance in $STATE_FILE"
    if [[ -n "$run" ]]; then fetch_outputs "$run" 1; fi
    if (( destroy )); then
        print_costs || true
        confirm "Destroy instance $INSTANCE_ID and everything on its disk?" || die "aborted; nothing was destroyed"
        local destroy_args=(--instance-id "$INSTANCE_ID" --ack-data-loss)
        if [[ -n "$run" ]]; then
            destroy_args+=(--run "$run" --output-dir "$BOX_OUTPUTS_DIR/$run")
        fi
        if (( nothing || FORCE_UNVERIFIED )); then
            destroy_args+=(--force-unverified)
        fi
        manage destroy "${destroy_args[@]}" >/dev/null || die "manage.py destroy failed; see above"
        printf 'Instance %s destroyed; billing ended.\n' "$INSTANCE_ID"
        return 0
    fi
    while (( attempt <= STOP_ATTEMPTS )); do
        if stop_out="$(manage stop)"; then
            stop_actual="$(printf '%s' "$stop_out" | jget actual_status || true)"
            if [[ "$stop_actual" == stopped ]]; then
                print_costs
                return 0
            fi
        fi
        manage reconcile >/dev/null 2>&1 || true
        actual="$(manage status 2>/dev/null | jget actual_status || true)"
        if [[ "$actual" == stopped ]]; then
            print_costs
            return 0
        fi
        if (( attempt < STOP_ATTEMPTS )); then
            sleep "$STOP_INTERVAL"
        fi
        attempt=$((attempt + 1))
    done
    die "instance $INSTANCE_ID did not stop (status: ${actual:-unknown}); it may still be billing — check the Vast console"
}

costs() {
    (( $# == 0 )) || { usage; exit 2; }
    finalize_box_and_caps
    print_costs
}

# bash skips the EXIT trap's $? for a signal death, so turn signals into exits that carry a status.
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 129' HUP
trap 'exit 143' TERM

parse_common_args "$@"
set -- ${REMAINING_ARGS[@]+"${REMAINING_ARGS[@]}"}

case "${1:-}" in
    install) install_cli ;;
    up) shift; up "$@" ;;
    down) shift; down "$@" ;;
    fetch) shift; fetch "$@" ;;
    costs) shift; costs "$@" ;;
    *) usage; exit 2 ;;
esac
