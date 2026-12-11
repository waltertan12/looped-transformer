#!/bin/bash
# E2 (PD-010): continue all six E1 runs from 11.8B to 23.6B letters (a second pass) with a fresh warm-up
# (strategy A: --init_from, the rate warms up from 4e-5 to about 2.2e-4 over 2000 steps, then falls to 4e-5).
# Lanes (at most 2 trainings at once), balanced to about 28 h each, seed 0 finishes first:
#   lane A = deep s0, looped s1, shallow s1. Lane B = shallow s0, looped s0, deep s1.
# Rerunning the script resumes: finished runs are skipped, unfinished runs restart from their own last.pt.
# --hours counts time from the start of E1 too, so it is set high (E1 deep used 12.6 h of it).
# usage: nohup scripts/protein_e2_queue.sh >> results/protein/e2-queue.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
LOG=results/protein/e2-logs
mkdir -p "$LOG"
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
TOTAL=23600000000

run() {  # shape n_blocks n_loops seed
  local name="e2-u90-$1-s$4" dir="results/protein/runs/e2-u90-$1-s$4"
  local parent="results/protein/runs/e1-u90-$1-s$4/last.pt"
  if [ -f "$dir/DONE" ]; then say "$name already done"; return 0; fi
  [ -f "$parent" ] || { say "$name: parent $parent missing"; return 4; }
  local res=""
  [ -f "$dir/last.pt" ] && res="--resume"
  say "$name start $res"
  OMP_NUM_THREADS=6 nice -n 10 .venv/bin/python scripts/protein_train.py --run "$name" --seed "$4" \
    --n_blocks "$2" --n_loops "$3" --letters_total $TOTAL --hours 60 --ckpt_every 500000000 \
    --data data/protein/uniref90/train --attn flex --init_from "$parent" $res >> "$LOG/$name.log" 2>&1
  local rc=$?
  local got
  got=$(tail -1 "$dir/metrics.jsonl" 2>/dev/null | .venv/bin/python -c "import sys,json; print(json.loads(sys.stdin.read() or '{}').get('letters',0))" 2>/dev/null)
  if [ "${got:-0}" -ge $TOTAL ]; then touch "$dir/DONE"; say "$name done"; else say "$name FAILED (exit $rc, letters ${got:-0}), see $LOG/$name.log"; return 4; fi
}
laneA() { run deep 6 1 0 && run looped 3 2 1 && run shallow 3 1 1; }
laneB() { run shallow 3 1 0 && run looped 3 2 0 && run deep 6 1 1; }
laneA & PA=$!
laneB & PB=$!
.venv/bin/python scripts/lock.py add --name e2-lane-a --pid $PA --track protein --gpu --log "$LOG" --note "PD-010 second pass: deep s0, looped s1, shallow s1" || true
.venv/bin/python scripts/lock.py add --name e2-lane-b --pid $PB --track protein --gpu --log "$LOG" --note "PD-010 second pass: shallow s0, looped s0, deep s1" || true
(pgrep -f protein_dashboard_loop.sh >/dev/null) || (sleep 600; nohup scripts/protein_dashboard_loop.sh 15 > "$LOG/dashboard-loop.log" 2>&1 &) &
wait $PA; RA=$?
wait $PB; RB=$?
.venv/bin/python scripts/lock.py remove --name e2-lane-a || true
.venv/bin/python scripts/lock.py remove --name e2-lane-b || true
[ $RA -ne 0 ] || [ $RB -ne 0 ] && { say "a lane failed (A $RA, B $RB): stop before scoreboards"; exit 4; }
for s in deep shallow looped; do for sd in 0 1; do
  d=results/protein/runs/e2-u90-$s-s$sd
  ls results/protein/reference/e2-u90-$s-s$sd/full_*.json >/dev/null 2>&1 && continue
  ck=$(ls "$d"/ckpt_*.pt | tail -1)
  say "scoreboard e2-u90-$s-s$sd ($ck)"
  nice -n 10 .venv/bin/python scripts/protein_scoreboard.py --model ckpt --ckpt "$ck" > "$LOG/score-e2-u90-$s-s$sd.log" 2>&1 || say "scoreboard e2-u90-$s-s$sd failed"
done; done
say "ALL DONE"
