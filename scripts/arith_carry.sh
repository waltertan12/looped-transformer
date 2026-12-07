#!/usr/bin/env bash
# H26 / D-016: carry-heavy training data. 40k-step bal recipe (width 256, no tags, depths 1-8, lr 3e-4).
# Two runs at a time, 40% GPU memory each. Scoring runs on the CPU (scripts/carry_eval.py).
#   Pilot  shallow at 0 / 10 / 25 / 50% of depth-1 rows carry-heavy, seed 0. Pick the share S (rule in D-016).
#   Main   looped and deep at 0 and S, seeds 0 and 1. Shallow at 0 and S, seed 1.
#   scripts/arith_carry.sh            (resumable: finished runs are skipped)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/toy/carry
PY=.venv/bin/python
run() {  # model share seed
  local m=$1 s=$2 seed=$3 c k data
  case $m in c2k1) c=2 k=1;; c2k8) c=2 k=8;; c16k1) c=16 k=1;; esac
  data=data/nested_carry$s; [ "$s" = 0 ] && data=data/nested_bal
  local name=carry/$m-c$s-s$seed
  if [ -f "checkpoints/toy/$name.pt" ] && [ -f "results/toy/$name/per_example.npz" ]; then echo "skip $name"; return; fi
  $PY -m looptf.toy.train --name "$name" --data "$data" --n_core "$c" --train_loops "$k" \
    --train_depth 1-8 --lr 3e-4 --steps 40000 --seed "$seed" --mem_fraction 0.4 \
    > "results/toy/$name.out" 2>&1 && echo "done $name $(date +%H:%M)" || echo "FAILED $name $(date +%H:%M)"
}
score() { nice -n 10 $PY scripts/carry_eval.py "$@" >> results/toy/carry/scores.log 2>&1 || echo "SCORE FAILED $*"; }

echo "start $(date)"
run c2k1 0 0 & run c2k1 10 0 & wait
run c2k1 25 0 & run c2k1 50 0 & wait
score carry/c2k1-c0-s0 carry/c2k1-c10-s0 carry/c2k1-c25-s0 carry/c2k1-c50-s0
S=$($PY - <<'EOF'
import json
r = json.load(open("results/toy/carry/scores.json"))
base = r["carry/c2k1-c0-s0"]
ok = [s for s in (10, 25, 50) if r[f"carry/c2k1-c{s}-s0"]["d1_8"] >= base["d1_8"] - 0.02]
if not ok:
    print(10)
else:
    best = max(r[f"carry/c2k1-c{s}-s0"]["carry_exact"] for s in ok)
    print(min(s for s in ok if r[f"carry/c2k1-c{s}-s0"]["carry_exact"] >= best - 0.01))
EOF
)
echo "chosen share $S" | tee results/toy/carry/share.txt
run c2k8 0 0 & run c16k1 0 0 & wait
score carry/c2k8-c0-s0 carry/c16k1-c0-s0 &
run c2k8 "$S" 0 & run c16k1 "$S" 0 & wait
score carry/c2k8-c$S-s0 carry/c16k1-c$S-s0 &
run c2k1 0 1 & run c2k1 "$S" 1 & wait
score carry/c2k1-c0-s1 carry/c2k1-c$S-s1 &
run c2k8 0 1 & run c16k1 0 1 & wait
score carry/c2k8-c0-s1 carry/c16k1-c0-s1 &
run c2k8 "$S" 1 & run c16k1 "$S" 1 & wait
score carry/c2k8-c$S-s1 carry/c16k1-c$S-s1
wait
echo "all done $(date)"
