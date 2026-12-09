#!/bin/bash
# E1 seed 1 (PD-008): waits for the seed-0 queue to end, then repeats it with seed 1. one full pass over UniRef50 families (11.8B letters) with UniRef90 sampling, FlexAttention,
# seed 1, for deep 6x1, shallow 3x1 and looped 3x2. Question: how close do we get to ESM-2 8M?
# Lanes (at most 2 trainings at once): lane A = deep. Lane B = shallow, then looped.
# Rerunning the script resumes: finished runs are skipped, unfinished runs restart from last.pt.
# usage: nohup scripts/protein_e1_seed1_queue.sh >> results/protein/e1-queue.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
LOG=results/protein/e1-logs
mkdir -p "$LOG"
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
TOTAL=11800000000

# wait for the seed-0 queue (scripts/protein_e1_queue.sh) to end
while pgrep -f "^/bin/bash scripts/protein_e1_queue.sh" >/dev/null; do sleep 120; done
grep -q "ALL DONE" results/protein/e1-queue.log || { say "seed-0 queue ended without ALL DONE: stop, do not start seed 1"; exit 5; }
say "seed 0 finished, starting seed 1"

run() {  # shape n_blocks n_loops
  local name="e1-u90-$1-s1" dir="results/protein/runs/e1-u90-$1-s1"
  if [ -f "$dir/DONE" ]; then say "$name already done"; return 0; fi
  local res=""
  [ -f "$dir/last.pt" ] && res="--resume"
  say "$name start $res"
  OMP_NUM_THREADS=6 nice -n 10 .venv/bin/python scripts/protein_train.py --run "$name" --seed 1 \
    --n_blocks "$2" --n_loops "$3" --letters_total $TOTAL --hours 24 --ckpt_every 500000000 \
    --data data/protein/uniref90/train --attn flex $res >> "$LOG/$name.log" 2>&1
  local rc=$?
  local got
  got=$(tail -1 "$dir/metrics.jsonl" 2>/dev/null | .venv/bin/python -c "import sys,json; print(json.loads(sys.stdin.read() or '{}').get('letters',0))" 2>/dev/null)
  if [ "${got:-0}" -ge $TOTAL ]; then touch "$dir/DONE"; say "$name done"; else say "$name FAILED (exit $rc, letters ${got:-0}), see $LOG/$name.log"; return 4; fi
}
laneA() { run deep 6 1; }
laneB() { run shallow 3 1 && run looped 3 2; }
laneA & PA=$!
laneB & PB=$!
.venv/bin/python scripts/lock.py add --name e1s1-lane-deep --pid $PA --track protein --gpu --log "$LOG" --note "PD-008 one pass seed 1, deep" || true
.venv/bin/python scripts/lock.py add --name e1s1-lane-shallow-looped --pid $PB --track protein --gpu --log "$LOG" --note "PD-008 one pass seed 1, shallow then looped" || true
(pgrep -f protein_dashboard_loop.sh >/dev/null) || (sleep 600; nohup scripts/protein_dashboard_loop.sh 15 > "$LOG/dashboard-loop.log" 2>&1 &) &
wait $PA; RA=$?
wait $PB; RB=$?
.venv/bin/python scripts/lock.py remove --name e1s1-lane-deep || true
.venv/bin/python scripts/lock.py remove --name e1s1-lane-shallow-looped || true
[ $RA -ne 0 ] || [ $RB -ne 0 ] && { say "a lane failed (deep $RA, shallow/looped $RB): stop before scoreboards"; exit 4; }
for s in deep shallow looped; do
  d=results/protein/runs/e1-u90-$s-s1
  ls results/protein/reference/e1-u90-$s-s1/full_*.json >/dev/null 2>&1 && continue
  ck=$(ls "$d"/ckpt_*.pt | tail -1)
  say "scoreboard e1-u90-$s-s1 ($ck)"
  nice -n 10 .venv/bin/python scripts/protein_scoreboard.py --model ckpt --ckpt "$ck" > "$LOG/score-e1-u90-$s-s1.log" 2>&1 || say "scoreboard e1-u90-$s-s1 failed"
done
say "ALL DONE"
