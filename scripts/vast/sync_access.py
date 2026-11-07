#!/usr/bin/env python3
"""Preview and explicitly synchronize per-user SSH access on an Abacus VM."""

from __future__ import annotations

import argparse
import base64
import binascii
import ipaddress
import json
from pathlib import Path
import re
import stat
import subprocess
import sys
from typing import Any, Callable


DEFAULT_CONFIG = Path("infra/vast/team.json")
COMMAND_TIMEOUT_SECONDS = 30
APPLY_TIMEOUT_SECONDS = 300
MIN_RSA_BITS = 2048
PARTIAL_APPLY_HINT = "; the remote may be partially applied, so re-run --apply to converge"
USERNAME = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")
HOSTNAME = re.compile(r"^(?=.{1,253}$)(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)(?:\.(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?))*\.?$")
KEY_TYPES = {
    "ssh-ed25519",
    "ssh-rsa",
    "ecdsa-sha2-nistp256",
    "ecdsa-sha2-nistp384",
    "ecdsa-sha2-nistp521",
    "sk-ssh-ed25519@openssh.com",
    "sk-ecdsa-sha2-nistp256@openssh.com",
}
RESERVED_USERS = {"root", "daemon", "bin", "sys", "sync", "games", "nobody", "nogroup"}
TEAM_BEGIN = "# BEGIN ABACUS MANAGED TEAM KEYS"
TEAM_END = "# END ABACUS MANAGED TEAM KEYS"
OPERATOR_BEGIN = "# BEGIN ABACUS OPERATOR RECOVERY KEYS"
OPERATOR_END = "# END ABACUS OPERATOR RECOVERY KEYS"


class AccessError(ValueError):
    """Raised when access intent or target evidence is incomplete or unsafe."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, child in pairs:
        if key in value:
            raise AccessError(f"duplicate JSON field: {key}")
        value[key] = child
    return value


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise AccessError(f"cannot read valid JSON from {path}") from error


def validate_username(value: object, field: str) -> str:
    if not isinstance(value, str) or not USERNAME.fullmatch(value) or value in RESERVED_USERS:
        raise AccessError(f"{field} must be a safe non-system Linux username")
    return value


def validate_public_key(value: object, field: str) -> str:
    if not isinstance(value, str) or "PRIVATE KEY" in value or "-----BEGIN" in value:
        raise AccessError(f"{field} must be an OpenSSH public key; private keys are not accepted")
    if "\n" in value or "\r" in value or "\x00" in value:
        raise AccessError(f"{field} must contain exactly one public key line")
    # OpenSSH key comments may contain spaces; retain the full comment as one
    # optional field while validating only the algorithm and encoded key data.
    parts = value.strip().split(maxsplit=2)
    if len(parts) < 2 or len(parts) > 3 or parts[0] not in KEY_TYPES:
        raise AccessError(f"{field} must contain one supported OpenSSH public key")
    try:
        blob = base64.b64decode(parts[1], validate=True)
        fields: list[bytes] = []
        offset = 0
        while offset < len(blob):
            if offset + 4 > len(blob):
                raise ValueError("truncated SSH field length")
            length = int.from_bytes(blob[offset:offset + 4], "big")
            offset += 4
            if length > len(blob) - offset:
                raise ValueError("truncated SSH field")
            fields.append(blob[offset:offset + length])
            offset += length
        embedded_algorithm = fields[0].decode("ascii")
    except (binascii.Error, UnicodeDecodeError, ValueError, IndexError) as error:
        raise AccessError(f"{field} has an invalid OpenSSH key encoding") from error
    if embedded_algorithm != parts[0]:
        raise AccessError(f"{field} key type does not match its encoded key data")
    if parts[0] == "ssh-ed25519":
        if len(fields) != 2 or len(fields[1]) != 32:
            raise AccessError(f"{field} contains an invalid Ed25519 key length")
    elif parts[0] == "ssh-rsa":
        if len(fields) != 3 or not fields[1] or not fields[2]:
            raise AccessError(f"{field} contains invalid RSA key data")
        if int.from_bytes(fields[2], "big").bit_length() < MIN_RSA_BITS:
            raise AccessError(f"{field} RSA key must be at least {MIN_RSA_BITS} bits")
    elif parts[0].startswith("ecdsa-"):
        curve = parts[0].split("-")[2].split("@")[0]
        point_length = {"nistp256": 65, "nistp384": 97, "nistp521": 133}.get(curve)
        if len(fields) != 3 or fields[1] != curve.encode() or point_length is None or len(fields[2]) != point_length or fields[2][:1] != b"\x04":
            raise AccessError(f"{field} contains invalid ECDSA key data")
    elif parts[0] == "sk-ssh-ed25519@openssh.com":
        if len(fields) != 3 or len(fields[1]) != 32 or not fields[2]:
            raise AccessError(f"{field} contains invalid security-key data")
    elif parts[0] == "sk-ecdsa-sha2-nistp256@openssh.com":
        if len(fields) != 4 or fields[1] != b"nistp256" or len(fields[2]) != 65 or fields[2][:1] != b"\x04" or not fields[3]:
            raise AccessError(f"{field} contains invalid security-key data")
    return f"{parts[0]} {parts[1]}"


def _valid_host(value: object) -> bool:
    if not isinstance(value, str) or not value or any(character.isspace() for character in value):
        return False
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return HOSTNAME.fullmatch(value) is not None


def validate_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise AccessError("team config must use schema_version 1")
    if set(value) - {"schema_version", "connection", "operator", "members", "paths"}:
        raise AccessError("team config contains unknown fields")
    connection = value.get("connection")
    operator = value.get("operator")
    members = value.get("members")
    paths = value.get("paths", {})
    if not isinstance(connection, dict) or not isinstance(operator, dict) or not isinstance(members, list):
        raise AccessError("team config requires connection, operator, and members")
    if not isinstance(paths, dict):
        raise AccessError("paths must be an object")
    if set(connection) - {"host", "port", "ssh_user", "identity_file", "known_hosts_file"}:
        raise AccessError("connection contains unknown fields")
    if set(operator) - {"username", "public_key"}:
        raise AccessError("operator contains unknown fields")
    if set(paths) - {"launcher", "outputs"}:
        raise AccessError("paths contains unknown fields")

    checked_connection = dict(connection)
    host = checked_connection.get("host")
    if host is not None and not _valid_host(host):
        raise AccessError("connection.host must be a DNS name or IP address")
    port = checked_connection.get("port")
    if port is not None and (isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535):
        raise AccessError("connection.port must be an integer from 1 to 65535")
    ssh_user = checked_connection.get("ssh_user")
    if ssh_user is not None and ssh_user != "root":
        validate_username(ssh_user, "connection.ssh_user")
    for field in ("identity_file", "known_hosts_file"):
        path = checked_connection.get(field)
        if path is not None and (not isinstance(path, str) or not path or "\n" in path or "\x00" in path):
            raise AccessError(f"connection.{field} must be a local file path")
    for field, path in paths.items():
        if path is not None and (not isinstance(path, str) or not Path(path).is_absolute() or ".." in Path(path).parts):
            raise AccessError(f"paths.{field} must be an absolute path or null")

    operator_username = validate_username(operator.get("username"), "operator.username")
    operator_key = validate_public_key(operator.get("public_key"), "operator.public_key")
    if ssh_user == operator_username:
        raise AccessError("connection.ssh_user must remain separate from the managed recovery account")
    checked_members: list[dict[str, Any]] = []
    usernames = {operator_username}
    keys = {operator_key}
    for index, member in enumerate(members):
        field = f"members[{index}]"
        if not isinstance(member, dict) or set(member) - {"username", "public_key", "enabled"}:
            raise AccessError(f"{field} must contain username, public_key, and enabled only")
        username = validate_username(member.get("username"), f"{field}.username")
        key = validate_public_key(member.get("public_key"), f"{field}.public_key")
        enabled = member.get("enabled", True)
        if not isinstance(enabled, bool):
            raise AccessError(f"{field}.enabled must be a boolean")
        if username in usernames:
            raise AccessError(f"duplicate team username: {username}")
        if key in keys:
            raise AccessError(f"public key is assigned to more than one account: {username}")
        usernames.add(username)
        keys.add(key)
        checked_members.append({"username": username, "public_key": key, "enabled": enabled})

    return {
        "schema_version": 1,
        "connection": checked_connection,
        "operator": {"username": operator_username, "public_key": operator_key},
        "members": checked_members,
        "paths": dict(paths),
    }


def validate_snapshot(value: object, host: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema_version") != 1 or value.get("host") != host:
        raise AccessError("snapshot schema or host does not match the configured target")
    accounts = value.get("accounts")
    if not isinstance(accounts, dict):
        raise AccessError("snapshot accounts must be an object")
    checked: dict[str, Any] = {}
    for username, account in accounts.items():
        validate_username(username, "snapshot username")
        if not isinstance(account, dict) or not isinstance(account.get("managed_keys"), list):
            raise AccessError(f"snapshot entry for {username} is malformed")
        if not isinstance(account.get("enabled"), bool) or not isinstance(account.get("managed"), bool):
            raise AccessError(f"snapshot entry for {username} is malformed")
        keys = [validate_public_key(key, f"snapshot.{username}.managed_keys") for key in account["managed_keys"]]
        checked[username] = {"enabled": account["enabled"], "managed": account["managed"], "managed_keys": keys}
    return {"schema_version": 1, "host": host, "accounts": checked}


def build_plan(config: dict[str, Any], snapshot_value: object) -> dict[str, Any]:
    host = config["connection"].get("host")
    if not isinstance(host, str):
        raise AccessError("connection.host is required for preview")
    snapshot = validate_snapshot(snapshot_value, host)
    current = snapshot["accounts"]
    desired = {member["username"]: member for member in config["members"]}
    operator = config["operator"]
    actions: list[dict[str, Any]] = []

    operator_state = current.get(operator["username"])
    if operator_state is not None and not operator_state["managed"]:
        raise AccessError("operator account exists but is unmanaged; refusing to take it over")
    if operator_state is None:
        actions.append({"action": "create_operator_account", "username": operator["username"]})
    elif not operator_state["enabled"]:
        actions.append({"action": "enable_account", "username": operator["username"]})
    if operator_state is None or operator["public_key"] not in operator_state["managed_keys"]:
        actions.append({"action": "preserve_operator_recovery_key", "username": operator["username"]})

    old_members = {name for name, state in current.items() if state["managed"] and name != operator["username"]}
    for username, member in sorted(desired.items()):
        state = current.get(username)
        if state is not None and not state["managed"]:
            raise AccessError(f"account {username} exists but is unmanaged; refusing to take it over")
        if member["enabled"]:
            if state is None:
                actions.append({"action": "create_account", "username": username})
            if state is None or not state["enabled"]:
                actions.append({"action": "enable_account", "username": username})
            previous = set(state["managed_keys"] if state else [])
            if member["public_key"] not in previous:
                actions.append({"action": "add_key", "username": username, "public_key": member["public_key"]})
            for key in sorted(previous - {member["public_key"]}):
                actions.append({"action": "remove_key", "username": username, "public_key": key})
        elif state is not None:
            if state["enabled"]:
                actions.append({"action": "disable_account", "username": username})
            for key in state["managed_keys"]:
                actions.append({"action": "remove_key", "username": username, "public_key": key})

    for username in sorted(old_members - set(desired)):
        state = current[username]
        if state["enabled"]:
            actions.append({"action": "disable_account", "username": username})
        for key in state["managed_keys"]:
            actions.append({"action": "remove_key", "username": username, "public_key": key})

    port = config["connection"].get("port")
    login_commands = {
        username: f"ssh -p {port} {username}@{host}"
        for username, member in sorted(desired.items())
        if member["enabled"] and isinstance(port, int) and not isinstance(port, bool)
    }

    return {
        "host": host,
        "actions": actions,
        "member_login_commands": login_commands,
        "paths": config["paths"],
        "preserves": ["operator recovery access", "unmanaged authorized_keys entries", "user home and output data"],
        "notes": [
            "Managed homes become root-owned (0755), with root-owned .ssh directories (0755) and authorized_keys files (0644), so sshd can read keys while members cannot replace them; provide separate writable work and output directories.",
            "Disabling a member blocks new SSH authentication but does not terminate existing sessions.",
        ],
        "applied": False,
    }


REMOTE_CORE = r'''import fcntl, json, os, pwd, re, secrets, stat, subprocess, sys, time
TEAM_BEGIN = "# BEGIN ABACUS MANAGED TEAM KEYS"
TEAM_END = "# END ABACUS MANAGED TEAM KEYS"
OPERATOR_BEGIN = "# BEGIN ABACUS OPERATOR RECOVERY KEYS"
OPERATOR_END = "# END ABACUS OPERATOR RECOVERY KEYS"
ROOT_UID = 0
STATE_DIR = "/var/lib/abacus"
STATE_NAME = "team-access.json"
LOCK_NAME = "team-access.lock"
OPEN_DIRECTORY = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
OPEN_READONLY = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
OPEN_CREATE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)

def merge_block(text, begin, end, keys, append_existing=False):
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line == begin]
    ends = [i for i, line in enumerate(lines) if line == end]
    if len(starts) != len(ends) or len(starts) > 1 or (starts and starts[0] >= ends[0]):
        raise ValueError("managed authorized_keys block is malformed")
    if starts:
        old = lines[starts[0] + 1:ends[0]]
        if append_existing:
            keys = list(dict.fromkeys(old + list(keys)))
        lines = lines[:starts[0]] + [begin] + list(keys) + [end] + lines[ends[0] + 1:]
    else:
        if append_existing:
            keys = list(dict.fromkeys(keys))
        block = [begin] + list(keys) + [end]
        lines = lines + ([""] if lines and lines[-1] else []) + block
    return "\n".join(lines) + "\n"

def run(args):
    subprocess.run(args, check=True, timeout=15, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def account(username):
    try:
        return pwd.getpwnam(username)
    except KeyError:
        return None

def valid_username(username):
    return isinstance(username, str) and re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", username) is not None

def managed_member_ledger(previous, desired):
    return sorted(set(previous) | set(desired))

def ensure_account(username):
    info = account(username)
    if info is None:
        run(["useradd", "--create-home", "--shell", "/bin/bash", username])
        info = account(username)
    if info is None:
        raise RuntimeError("user account creation did not become visible")
    return info

def account_enabled(shell, expiry, today=None):
    if today is None:
        today = int(time.time() // 86400)
    if isinstance(expiry, bool) or not isinstance(expiry, int):
        raise ValueError("account expiration could not be verified")
    return shell not in ("/usr/sbin/nologin", "/sbin/nologin") and (expiry == -1 or expiry > today)

def shadow_expiry(username, shadow_text):
    matches = []
    for line in shadow_text.splitlines():
        fields = line.split(":")
        if fields and fields[0] == username:
            matches.append(fields)
    if len(matches) != 1 or len(matches[0]) < 8:
        raise ValueError("account expiration could not be verified")
    value = matches[0][7]
    if value in ("", "-1"):
        return -1
    if not value.isdecimal():
        raise ValueError("account expiration could not be verified")
    return int(value)

def account_expiry(username):
    try:
        with open("/etc/shadow", encoding="utf-8") as shadow_file:
            return shadow_expiry(username, shadow_file.read())
    except (OSError, UnicodeError) as error:
        raise ValueError("account expiration could not be verified") from error

def secure_home(info):
    home_fd = os.open(info.pw_dir, OPEN_DIRECTORY)
    try:
        home_stat = os.fstat(home_fd)
        if not stat.S_ISDIR(home_stat.st_mode) or home_stat.st_uid not in (ROOT_UID, info.pw_uid):
            raise ValueError("managed user home has unsafe ownership")
        # Remove the account's ability to replace .ssh before opening it by name.
        os.fchmod(home_fd, 0o555)
        os.fchown(home_fd, ROOT_UID, ROOT_UID)
        os.fchmod(home_fd, 0o755)
        return home_fd
    except BaseException:
        os.close(home_fd)
        raise

def open_ssh_directory(info, secure=False, create=False):
    home_fd = secure_home(info) if secure else os.open(info.pw_dir, OPEN_DIRECTORY)
    ssh_fd = None
    try:
        home_stat = os.fstat(home_fd)
        if not stat.S_ISDIR(home_stat.st_mode) or home_stat.st_uid not in (ROOT_UID, info.pw_uid):
            raise ValueError("managed user home has unsafe ownership")
        if create:
            try:
                os.mkdir(".ssh", 0o700, dir_fd=home_fd)
            except FileExistsError:
                pass
        try:
            ssh_fd = os.open(".ssh", OPEN_DIRECTORY, dir_fd=home_fd)
        except FileNotFoundError:
            os.close(home_fd)
            return None, None
        ssh_stat = os.fstat(ssh_fd)
        if not stat.S_ISDIR(ssh_stat.st_mode) or ssh_stat.st_uid not in (ROOT_UID, info.pw_uid):
            raise ValueError(".ssh directory has unsafe ownership")
        if secure:
            os.fchown(ssh_fd, ROOT_UID, ROOT_UID)
            # OpenSSH temporarily switches to the target uid while reading keys.
            # The member needs read/traverse access, while root ownership prevents writes.
            os.fchmod(ssh_fd, 0o755)
        return home_fd, ssh_fd
    except BaseException:
        if ssh_fd is not None:
            os.close(ssh_fd)
        os.close(home_fd)
        raise

def read_authorized_keys(info, ssh_fd):
    try:
        fd = os.open("authorized_keys", OPEN_READONLY, dir_fd=ssh_fd)
    except FileNotFoundError:
        return ""
    try:
        file_stat = os.fstat(fd)
        if (
            not stat.S_ISREG(file_stat.st_mode)
            or file_stat.st_nlink != 1
            or file_stat.st_uid not in (ROOT_UID, info.pw_uid)
            or stat.S_IMODE(file_stat.st_mode) & 0o022
        ):
            raise ValueError("authorized_keys is not a safe regular file")
        chunks = []
        size = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            size += len(chunk)
            if size > 1048576:
                raise ValueError("authorized_keys exceeds the supported size")
            chunks.append(chunk)
        return b"".join(chunks).decode("utf-8")
    finally:
        os.close(fd)

def publish_authorized_keys(ssh_fd, content):
    temporary_name = ".authorized_keys." + str(os.getpid()) + "." + secrets.token_hex(8)
    fd = os.open(temporary_name, OPEN_CREATE, 0o600, dir_fd=ssh_fd)
    try:
        os.fchown(fd, ROOT_UID, ROOT_UID)
        os.fchmod(fd, 0o644)
        data = content.encode("utf-8")
        offset = 0
        while offset < len(data):
            written = os.write(fd, data[offset:])
            if written <= 0:
                raise OSError("authorized_keys write made no progress")
            offset += written
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.replace(temporary_name, "authorized_keys", src_dir_fd=ssh_fd, dst_dir_fd=ssh_fd)
        os.fsync(ssh_fd)
    finally:
        if fd is not None:
            os.close(fd)
        try:
            os.unlink(temporary_name, dir_fd=ssh_fd)
        except FileNotFoundError:
            pass

def set_account_enabled(username):
    run(["usermod", "--expiredate", "", "--shell", "/bin/bash", "--unlock", username])

def disable_account(username):
    run(["usermod", "--expiredate", "1", "--lock", "--shell", "/usr/sbin/nologin", username])

def marked_keys(username, begin, end):
    info = account(username)
    if info is None:
        return []
    home_fd, ssh_fd = open_ssh_directory(info)
    if ssh_fd is None:
        return []
    try:
        text = read_authorized_keys(info, ssh_fd)
    finally:
        os.close(ssh_fd)
        os.close(home_fd)
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line == begin]
    ends = [i for i, line in enumerate(lines) if line == end]
    if len(starts) != len(ends) or len(starts) > 1 or (starts and starts[0] >= ends[0]):
        raise ValueError("managed authorized_keys block is malformed")
    return lines[starts[0] + 1:ends[0]] if starts else []

def set_block(username, begin, end, keys, append_existing=False):
    info = ensure_account(username)
    home_fd, ssh_fd = open_ssh_directory(info, secure=True, create=True)
    if ssh_fd is None:
        raise ValueError("managed .ssh directory could not be created")
    try:
        old = read_authorized_keys(info, ssh_fd)
        content = merge_block(old, begin, end, keys, append_existing)
        publish_authorized_keys(ssh_fd, content)
    finally:
        os.close(ssh_fd)
        os.close(home_fd)

def snapshot(state, requested):
    managed = set(state.get("managed_members", []))
    operator = state.get("operator_username", "")
    names = managed | set(requested.get("member_usernames", [])) | {operator, requested.get("operator_username", "")}
    accounts = {}
    for username in sorted(name for name in names if name):
        info = account(username)
        if info is None:
            continue
        is_operator = username == operator
        is_managed = is_operator or username in managed
        begin, end = (OPERATOR_BEGIN, OPERATOR_END) if is_operator else (TEAM_BEGIN, TEAM_END)
        keys = marked_keys(username, begin, end) if is_managed else []
        accounts[username] = {"enabled": account_enabled(info.pw_shell, account_expiry(username)), "managed": is_managed, "managed_keys": keys}
    return {"schema_version": 1, "accounts": accounts}

def open_state_directory():
    try:
        os.mkdir(STATE_DIR, 0o700)
    except FileExistsError:
        pass
    directory_fd = os.open(STATE_DIR, OPEN_DIRECTORY)
    directory_stat = os.fstat(directory_fd)
    if not stat.S_ISDIR(directory_stat.st_mode) or directory_stat.st_uid != ROOT_UID or stat.S_IMODE(directory_stat.st_mode) & 0o077:
        os.close(directory_fd)
        raise ValueError("managed access state directory permissions are unsafe")
    return directory_fd

def open_state_lock(directory_fd):
    lock_fd = os.open(LOCK_NAME, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0), 0o600, dir_fd=directory_fd)
    lock_stat = os.fstat(lock_fd)
    if not stat.S_ISREG(lock_stat.st_mode) or lock_stat.st_uid != ROOT_UID or lock_stat.st_nlink != 1 or stat.S_IMODE(lock_stat.st_mode) & 0o077:
        os.close(lock_fd)
        raise ValueError("managed access lock permissions are unsafe")
    return lock_fd

def load_state(directory_fd):
    try:
        fd = os.open(STATE_NAME, OPEN_READONLY, dir_fd=directory_fd)
    except FileNotFoundError:
        return {"operator_username": "", "managed_members": []}
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != ROOT_UID or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) & 0o077:
            raise ValueError("managed access state permissions are unsafe")
        chunks = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        state = json.loads(b"".join(chunks).decode("utf-8"))
    finally:
        os.close(fd)
    if not isinstance(state, dict):
        raise ValueError("managed access state is malformed")
    operator = state.get("operator_username", "")
    members = state.get("managed_members", [])
    if (operator and not valid_username(operator)) or not isinstance(members, list) or any(not valid_username(item) for item in members):
        raise ValueError("managed access state is malformed")
    if len(set(members)) != len(members):
        raise ValueError("managed access state has duplicate accounts")
    return state

def save_state(state, directory_fd):
    temporary_name = ".team-access." + str(os.getpid()) + "." + secrets.token_hex(8)
    fd = os.open(temporary_name, OPEN_CREATE, 0o600, dir_fd=directory_fd)
    try:
        os.fchown(fd, ROOT_UID, ROOT_UID)
        os.fchmod(fd, 0o600)
        data = (json.dumps(state, sort_keys=True) + "\n").encode("utf-8")
        offset = 0
        while offset < len(data):
            written = os.write(fd, data[offset:])
            if written <= 0:
                raise OSError("managed access state write made no progress")
            offset += written
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.replace(temporary_name, STATE_NAME, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
        os.fsync(directory_fd)
    finally:
        if fd is not None:
            os.close(fd)
        try:
            os.unlink(temporary_name, dir_fd=directory_fd)
        except FileNotFoundError:
            pass

def apply(payload, state, directory_fd):
    operator = payload["operator"]
    previous_operator = state.get("operator_username", "")
    if previous_operator and previous_operator != operator["username"]:
        raise ValueError("operator recovery account cannot be changed automatically")
    previous_members = set(state.get("managed_members", []))
    desired = {item["username"]: item for item in payload["members"]}
    if account(operator["username"]) is not None and not previous_operator:
        raise ValueError("refusing to adopt an existing untracked operator account")
    for username in desired:
        if account(username) is not None and username not in previous_members:
            raise ValueError("refusing to manage an existing untracked account")
    state["operator_username"] = operator["username"]
    state["managed_members"] = sorted(previous_members | set(desired))
    save_state(state, directory_fd)
    ensure_account(operator["username"])
    set_block(operator["username"], OPERATOR_BEGIN, OPERATOR_END, [operator["public_key"]], append_existing=True)
    set_account_enabled(operator["username"])
    for username, item in desired.items():
        if item["enabled"]:
            ensure_account(username)
            set_block(username, TEAM_BEGIN, TEAM_END, [item["public_key"]])
            set_account_enabled(username)
        elif account(username) is not None:
            set_block(username, TEAM_BEGIN, TEAM_END, [])
            disable_account(username)
    for username in sorted(previous_members - set(desired)):
        if account(username) is not None:
            set_block(username, TEAM_BEGIN, TEAM_END, [])
            disable_account(username)
    state["managed_members"] = managed_member_ledger(previous_members, desired)
    save_state(state, directory_fd)
    return snapshot(state, {"operator_username": operator["username"], "member_usernames": sorted(desired)})

def remote_dispatch(payload):
    directory_fd = open_state_directory()
    lock_fd = None
    try:
        lock_fd = open_state_lock(directory_fd)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        state = load_state(directory_fd)
        if payload.get("mode") == "snapshot":
            return snapshot(state, payload)
        if payload.get("mode") == "apply":
            return apply(payload, state, directory_fd)
        raise ValueError("unsupported helper mode")
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
        os.close(directory_fd)
'''

REMOTE_HELPER = REMOTE_CORE + r'''
payload = json.load(sys.stdin)
print(json.dumps(remote_dispatch(payload), sort_keys=True))
'''
REMOTE_COMMAND = (
    "sudo -n python3 -c 'exec(__import__(\"base64\").b64decode(\""
    + base64.b64encode(REMOTE_HELPER.encode()).decode("ascii")
    + "\"))'"
)


def build_ssh_command(config: dict[str, Any]) -> list[str]:
    connection = config["connection"]
    host = connection.get("host")
    port = connection.get("port")
    ssh_user = connection.get("ssh_user")
    identity = connection.get("identity_file")
    known_hosts = connection.get("known_hosts_file")
    if not _valid_host(host):
        raise AccessError("connection.host is required")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise AccessError("connection.port is required")
    if ssh_user != "root":
        validate_username(ssh_user, "connection.ssh_user")
    if ssh_user == "root":
        raise AccessError("connection.ssh_user must be a non-root account with preconfigured sudo access")
    if not isinstance(identity, str) or not Path(identity).expanduser().is_file():
        raise AccessError("connection.identity_file must name an existing private key file")
    if not isinstance(known_hosts, str) or not Path(known_hosts).expanduser().is_file():
        raise AccessError("connection.known_hosts_file must name an existing file")
    identity_path = Path(identity).expanduser()
    known_hosts_path = Path(known_hosts).expanduser()
    if identity_path.is_symlink() or known_hosts_path.is_symlink():
        raise AccessError("connection identity and known_hosts files must not be symbolic links")
    if stat.S_IMODE(identity_path.stat().st_mode) & 0o077:
        raise AccessError("connection.identity_file permissions must exclude group and other access")
    return [
        "ssh", "-T", "-p", str(port), "-i", str(identity_path),
        "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
        "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={known_hosts_path}",
        "-o", "ConnectTimeout=10", f"{ssh_user}@{host}", REMOTE_COMMAND,
    ]


def run_remote(
    config: dict[str, Any], payload: dict[str, Any], *, runner: Callable[..., Any] = subprocess.run
) -> dict[str, Any]:
    command = build_ssh_command(config)
    applying = payload.get("mode") == "apply"
    hint = PARTIAL_APPLY_HINT if applying else ""
    try:
        result = runner(
            command,
            input=json.dumps(payload, sort_keys=True),
            capture_output=True,
            text=True,
            timeout=APPLY_TIMEOUT_SECONDS if applying else COMMAND_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise AccessError("SSH access synchronization failed or timed out" + hint) from error
    if result.returncode != 0:
        raise AccessError("SSH access synchronization failed; inspect host reachability and permissions" + hint)
    try:
        output = json.loads(result.stdout, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, AccessError) as error:
        raise AccessError("remote access helper returned malformed JSON" + hint) from error
    if not isinstance(output, dict):
        raise AccessError("remote access helper returned an invalid result")
    output["host"] = config["connection"]["host"]
    return output


def load_team_config(path: Path) -> dict[str, Any]:
    return validate_config(_read_json(path))


def main(argv: list[str] | None = None, *, runner: Callable[..., Any] = subprocess.run) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--snapshot", type=Path, help="preview against a saved host-state JSON file")
    parser.add_argument("--apply", action="store_true", help="apply changes through the configured SSH host")
    parser.add_argument("--confirm-host", help="must exactly match connection.host with --apply")
    args = parser.parse_args(argv)
    try:
        config = load_team_config(args.config)
        host = config["connection"].get("host")
        if args.apply:
            if args.confirm_host != host or not isinstance(host, str):
                raise AccessError("--apply requires --confirm-host to exactly match the configured host")
            if args.snapshot is not None:
                raise AccessError("--snapshot cannot be used with --apply; live state must be checked")
            requested = {
                "mode": "snapshot",
                "operator_username": config["operator"]["username"],
                "member_usernames": [item["username"] for item in config["members"]],
            }
            snapshot = validate_snapshot(run_remote(config, requested, runner=runner), host)
            plan = build_plan(config, snapshot)
            print(json.dumps(plan, indent=2, sort_keys=True))
            payload = {"mode": "apply", "operator": config["operator"], "members": config["members"]}
            result = validate_snapshot(run_remote(config, payload, runner=runner), host)
            remaining_actions = build_plan(config, result)["actions"]
            if remaining_actions:
                raise AccessError("remote sync completed without satisfying the requested access state")
            print(json.dumps({"applied": True, "snapshot": result}, indent=2, sort_keys=True))
        else:
            if args.confirm_host is not None:
                raise AccessError("--confirm-host is only valid with --apply")
            if args.snapshot is not None:
                snapshot_value = _read_json(args.snapshot)
            else:
                if not isinstance(host, str):
                    raise AccessError("connection.host is required for a live preview")
                payload = {
                    "mode": "snapshot",
                    "operator_username": config["operator"]["username"],
                    "member_usernames": [item["username"] for item in config["members"]],
                }
                snapshot_value = run_remote(config, payload, runner=runner)
            print(json.dumps(build_plan(config, snapshot_value), indent=2, sort_keys=True))
    except AccessError as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
