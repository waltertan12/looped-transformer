#!/bin/bash
# P2c (PD-007): same as P2b (shallow 3x1, looped 3x2, deep 6x1, 2 seeds, 2.5B letters, same code and
# schedule) but trained on the UniRef90 store: pick a UniRef50 cluster, then a UniRef90 member in it.
# Only the data sampling changes, so any score change against P2b comes from it.
#
# Steps (each one is skipped when already done, so rerunning the script resumes where it stopped):
#   1. wait for the UniRef90 download   2. build the store   3. two lanes (one per seed): deep, looped, shallow
#   4. full scoreboard on each final checkpoint
# usage: nohup scripts/protein_p2c_queue.sh > results/protein/p2c-queue.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
LOG=results/protein/p2c-logs
mkdir -p "$LOG"
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# 1. download: done when the download log says both files are done
until grep -q "done uniref50.xml.gz" data/protein/raw/uniref90-download.log 2>/dev/null; do
  pgrep -f "uniref90-dl.sh" >/dev/null || { say "download script not running and not done: stop"; exit 2; }
  sleep 60
done
say "download done"

# 2. build
if [ ! -s data/protein/uniref90/train.cptr.i64 ]; then
  say "build start"
  if [ ! -s data/protein/uniref90/map.npz ]; then
    nice -n 10 .venv/bin/python scripts/protein_build_uniref90.py --stage map > "$LOG/build-map.log" 2>&1 || { say "map failed, see $LOG/build-map.log"; exit 3; }
  fi
  nice -n 10 .venv/bin/python scripts/protein_build_uniref90.py --stage store > "$LOG/build-store.log" 2>&1 || { say "store failed, see $LOG/build-store.log"; exit 3; }
  say "build done: $(tr -d '\n' < data/protein/uniref90/build.json)"
fi

# 3. training lanes
lane() {  # seed
  local S=$1
  for spec in "deep 6 1" "looped 3 2" "shallow 3 1"; do
    set -- $spec
    local name="p2c-u90-$1-s$S" dir="results/protein/runs/p2c-u90-$1-s$S"
    if ls "$dir"/ckpt_0025*.pt >/dev/null 2>&1; then say "$name already done"; continue; fi
    local res=""
    [ -f "$dir/last.pt" ] && res="--resume"
    say "$name start $res"
    OMP_NUM_THREADS=6 nice -n 10 .venv/bin/python scripts/protein_train.py --run "$name" --seed "$S" \
      --n_blocks "$2" --n_loops "$3" --letters_total 2500000000 --hours 8 --ckpt_every 250000000 \
      --data data/protein/uniref90/train $res >> "$LOG/$name.log" 2>&1
    local rc=$?
    if ls "$dir"/ckpt_0025*.pt >/dev/null 2>&1; then say "$name done"; else say "$name FAILED (exit $rc), see $LOG/$name.log"; return 4; fi
  done
}
lane 0 & P0=$!
lane 1 & P1=$!
.venv/bin/python scripts/lock.py add --name p2c-lane-s0 --pid $P0 --track protein --gpu --log "$LOG" --note "PD-007 UniRef90 runs, seed 0" || true
.venv/bin/python scripts/lock.py add --name p2c-lane-s1 --pid $P1 --track protein --gpu --log "$LOG" --note "PD-007 UniRef90 runs, seed 1" || true
(pgrep -f protein_dashboard_loop.sh >/dev/null) || (sleep 600; nohup scripts/protein_dashboard_loop.sh 15 > "$LOG/dashboard-loop.log" 2>&1 &) &
wait $P0; R0=$?
wait $P1; R1=$?
[ $R0 -ne 0 ] || [ $R1 -ne 0 ] && { say "a lane failed (s0 $R0, s1 $R1): stop before scoreboards"; exit 4; }

# 4. full scoreboards
for d in results/protein/runs/p2c-u90-*; do
  n=$(basename "$d")
  ls results/protein/reference/"$n"/full_*.json >/dev/null 2>&1 && continue
  ck=$(ls "$d"/ckpt_0025*.pt | tail -1)
  say "scoreboard $n"
  nice -n 10 .venv/bin/python scripts/protein_scoreboard.py --model ckpt --ckpt "$ck" > "$LOG/score-$n.log" 2>&1 || say "scoreboard $n failed"
done
say "ALL DONE"
