#!/bin/bash
# Refresh the protein dashboard on GitHub Pages every N minutes while trainings run.
# Commits only docs/protein/visual/{training.html,dashboard.json}. Stops when no protein training is running.
# usage: scripts/protein_dashboard_loop.sh [MINUTES]   (default 10)
cd "$(dirname "$0")/.." || exit 1
MIN=${1:-10}
F="docs/protein/visual/training.html docs/protein/visual/dashboard.json"
while pgrep -f "protein_train.py --run" >/dev/null; do
  nice -n 10 .venv/bin/python scripts/protein_dashboard_export.py >/dev/null 2>&1
  if ! git diff --quiet -- $F; then
    for i in 1 2 3; do
      git add $F && git commit -qm "Protein dashboard: auto refresh $(date '+%Y-%m-%d %H:%M %Z')" && break
      sleep 5
    done
    for i in 1 2 3 4; do git pull -q --rebase origin main && git push -q origin main && break; sleep $((i*10)); done
  fi
  sleep $((MIN*60))
done
