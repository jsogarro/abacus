#!/usr/bin/env bash
# PreToolUse hook: agents may not skip the pre-push gate. Reads the tool call
# JSON on stdin; exit 2 blocks the call and shows the message to the agent.
if grep -qE 'git[^"]*(push|commit)[^"]*--no-verify'; then
    echo "Blocked: --no-verify skips the pre-push gate. Fix what it reports instead (AGENTS.md, Before you push)." >&2
    exit 2
fi
exit 0
