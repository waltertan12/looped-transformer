#!/usr/bin/env python3
"""PreCompact hook: write machine state into the active project's HANDOFF.md before a context compaction.

Claude Code runs this with the hook JSON on stdin. The script replaces the block between the
AUTO markers in the most recently changed docs/<project>/HANDOFF.md (it inserts the block after
the first section if it is missing). It does not commit. Its stdout becomes extra instructions
for the compaction summary. Registered in ~/.claude/settings.json (see docs/README.md, "Context compaction").
"""
import json, subprocess, sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
START, END = "<!-- AUTO-COMPACT-SNAPSHOT:START -->", "<!-- AUTO-COMPACT-SNAPSHOT:END -->"


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, cwd=REPO, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # never block compaction
        return f"(failed: {e})"


def main():
    try:
        trigger = json.load(sys.stdin).get("trigger", "unknown")
    except Exception:
        trigger = "unknown"
    handoffs = sorted(REPO.glob("docs/*/HANDOFF.md"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not handoffs:
        return
    target = handoffs[0]
    now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    logs = sh("ls -t results/*/*.log results/*/*/*.log 2>/dev/null | head -2")
    tails = "\n".join(f"{f}:\n" + sh(f"tr '\\r' '\\n' < {f} | grep -v -i -e warn -e Fetching -e '^  ' -e '^$' | tail -3")
                      for f in logs.splitlines())
    block = f"""{START}
## Machine state before the last context compaction (automatic, {now}, {trigger})

Written by `scripts/hooks/precompact_handoff.py`. Facts only. The sections above and below are the real handoff.

```
registered jobs (scripts/lock.py show):
{sh('.venv/bin/python scripts/lock.py show')}

GPU: {sh('nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader')}
python jobs: {sh("pgrep -af 'python.*(train|protein|toy|bench|score)' | grep -v pgrep | cut -c1-160") or 'none'}

last commits:
{sh('git log --oneline -3')}
uncommitted files:
{sh('git status --short | head -15') or 'none'}

newest logs:
{tails or 'none'}
```
{END}"""
    text = target.read_text()
    if START in text and END in text:
        text = text[: text.index(START)] + block + text[text.index(END) + len(END):]
    else:
        parts = text.split("\n## ", 2)  # title + first section, then the rest
        text = parts[0] + "\n## " + parts[1] + "\n" + block + "\n\n## " + parts[2] if len(parts) == 3 else text + "\n\n" + block + "\n"
    target.write_text(text)
    rel = target.relative_to(REPO)
    print(f"""Machine state was written to {REPO}/{rel} (automatic block) before this compaction.
In the summary, keep verbatim: every open question and decision waiting on the user, every running or queued job with its PID and log path, the user's standing rules, and the next concrete step.
State in the summary: after compaction, update {rel} from this summary (running state, open decisions, next step), add a status snapshot to the project's research-log.md if the state changed, and commit both by explicit path.""")


if __name__ == "__main__":
    main()
