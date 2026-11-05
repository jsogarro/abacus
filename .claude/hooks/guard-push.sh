#!/usr/bin/env bash
# PreToolUse hook: a speed bump that stops agents skipping the git hooks. Reads
# the tool call JSON on stdin; exit 2 blocks the call and shows the message.
# Git accepts any unique prefix of an option, so match the prefix, and catch
# pointing core.hooksPath anywhere but .githooks, and the gate's own bypass
# (ABACUS_SKIP_PUSH_GATE is for a person in a jam). Not a security boundary.
call=$(cat)
if grep -qE -- '--no-ver|ABACUS_SKIP_PUSH_GATE=' <<<"$call" \
    || { grep -q 'core\.hooksPath' <<<"$call" && ! grep -qE 'core\.hooksPath[= ]+\.githooks' <<<"$call"; }; then
    echo "Blocked: this skips the repo's git hooks (the pre-push gate). Fix what the gate reports instead (AGENTS.md, Before you push)." >&2
    exit 2
fi
exit 0
