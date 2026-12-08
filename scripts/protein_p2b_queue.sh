#!/bin/bash
# P2b queue: one lane per seed (2 trainings at a time). Order: looped, shallow, deep, all 2.5B letters.
# usage: scripts/protein_p2b_queue.sh SEED
cd "$(dirname "$0")/.." || exit 1
S=$1
run() {  # name n_blocks n_loops
  OMP_NUM_THREADS=6 nice -n 10 .venv/bin/python scripts/protein_train.py --run "$1-s$S" --seed "$S" \
    --n_blocks "$2" --n_loops "$3" --letters_total 2500000000 --hours 8 --ckpt_every 250000000 \
    > "/tmp/claude-1001/$1-s$S.log" 2>&1
}
run p2b-looped 3 2
run p2b-shallow 3 1
run p2b-deep 6 1
