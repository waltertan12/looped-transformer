#!/usr/bin/env bash
# SessionStart hook (matcher "compact"): right after a context compaction, tell Claude to bring the
# active project's HANDOFF.md up to date. Registered in ~/.claude/settings.json (docs/README.md, "Context compaction").
cat >/dev/null
REPO=/mnt/data/walter/loop-transformer
h=$(ls -t "$REPO"/docs/*/HANDOFF.md 2>/dev/null | head -1)
msg="The conversation was just compacted. Do this first, briefly, then continue the task without a recap: 1. Read $h, including its automatic 'Machine state before the last context compaction' block. 2. Update the human sections of that HANDOFF.md from the summary: running state, open decisions waiting on Walter, next step. 3. If the state changed, add a dated status snapshot entry to the same project's research-log.md. 4. Commit those files by explicit path and push."
jq -n --arg m "$msg" '{hookSpecificOutput:{hookEventName:"SessionStart",additionalContext:$m}}'
