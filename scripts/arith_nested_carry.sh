#!/usr/bin/env bash
# H27 / D-017: carry-heavy problems added to depths 2-8 (data/nested_ncarry50; depth 1 as nested_carry50).
# 40k-step bal recipe as D-016. 6 runs, two at a time. Baselines are the D-016 runs (c0, c50).
# Scoring on the CPU: carry_eval.py (a±b set, H16 measures) and nested_carry_eval.py (nested, primary).
#   scripts/arith_nested_carry.sh      (resumable: finished runs are skipped)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=results/toy/carry
run() {  # model seed
  local m=$1 seed=$2 c k
  case $m in c2k1) c=2 k=1;; c2k8) c=2 k=8;; c16k1) c=16 k=1;; esac
  local name=carry/$m-n50-s$seed
  if [ -f "checkpoints/toy/$name.pt" ] && [ -f "results/toy/$name/per_example.npz" ]; then echo "skip $name"; return; fi
  $PY -m looptf.toy.train --name "$name" --data data/nested_ncarry50 --n_core "$c" --train_loops "$k" \
    --train_depth 1-8 --lr 3e-4 --steps 40000 --seed "$seed" --mem_fraction 0.4 \
    > "results/toy/$name.out" 2>&1 && echo "done $name $(date +%H:%M)" || echo "FAILED $name $(date +%H:%M)"
}
score() {
  nice -n 10 $PY scripts/carry_eval.py "$@" >> $LOG/scores.log 2>&1 || echo "SCORE FAILED carry $*"
  nice -n 10 $PY scripts/nested_carry_eval.py "$@" >> $LOG/nested_scores.log 2>&1 || echo "SCORE FAILED nested $*"
}

echo "start $(date)"
B=""; for m in c2k1 c2k8 c16k1; do for s in c0 c50; do for seed in 0 1; do B="$B carry/$m-$s-s$seed"; done; done; done
nice -n 10 $PY scripts/nested_carry_eval.py $B >> $LOG/nested_scores.log 2>&1 || echo "SCORE FAILED baselines" &
run c2k8 0 & run c16k1 0 & wait
score carry/c2k8-n50-s0 carry/c16k1-n50-s0 &
run c2k1 0 & run c2k1 1 & wait
score carry/c2k1-n50-s0 carry/c2k1-n50-s1 &
run c2k8 1 & run c16k1 1 & wait
score carry/c2k8-n50-s1 carry/c16k1-n50-s1
wait
echo "all done $(date)"
