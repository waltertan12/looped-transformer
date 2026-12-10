# Handoff: read this first in a new protein session

_Rewritten 2026-12-07 23:30 EST. Update it whenever the running state changes._

## What this project is
Walter wants to learn protein modeling and ML research. Target (PD-001): train ESM-2-style protein models from scratch on the RTX 5090, score them on a fixed scoreboard against ESM-2 8M, then compare shallow / looped / deep versions and iterate on biology levers. Loops are one thread, not the whole point. Walter decides every open card. In a brainstorm, list options and stop: do not write plans around one option.

<!-- AUTO-COMPACT-SNAPSHOT:START -->
## Machine state before the last context compaction (automatic, 2026-12-09 17:43 EST, manual)

Written by `scripts/hooks/precompact_handoff.py`. Facts only. The sections above and below are the real handoff.

```
registered jobs (scripts/lock.py show):
e1-lane-deep   pid 849038   track protein  GPU  since 2026-12-09 17:30
    PD-008 one pass, deep
    log: results/protein/e1-logs
e1-lane-shallow-looped pid 849039   track protein  GPU  since 2026-12-09 17:30
    PD-008 one pass, shallow then looped
    log: results/protein/e1-logs
e1s1-waiting   pid 851181   track protein  CPU  since 2026-12-09 17:39
    PD-008 seed 1: waits for the seed-0 queue, then runs deep/shallow/looped seed 1 (registers its own GPU lanes)
    log: results/protein/e1-queue.log

GPU: 99 %, 15997 MiB, 32607 MiB
python jobs: 849029 /bin/bash -c source /home/walter/.claude/shell-snapshots/snapshot-bash-1796695486805-bi5ppg.sh 2>/dev/null || true && \builtin shopt -u extglob failglob 
849043 .venv/bin/python scripts/protein_train.py --run e1-u90-deep-s0 --seed 0 --n_blocks 6 --n_loops 1 --letters_total 11800000000 --hours 24 --ckpt_every 5000
849044 .venv/bin/python scripts/protein_train.py --run e1-u90-shallow-s0 --seed 0 --n_blocks 3 --n_loops 1 --letters_total 11800000000 --hours 24 --ckpt_every 5

last commits:
3147f6a Protein dashboard: auto refresh 2026-12-09 17:40 EST
5547b04 PD-008: queue E1 seed 1 after seed 0 (Walter chose option B)
1bfe476 Protein dashboard: multi-select run dropdown grouped by experiment; E1 and PD-005 experiment labels
uncommitted files:
?? scripts/protein_e1_queue_seed.sh

newest logs:
results/protein/e1-logs/dashboard-loop.log:

results/protein/e1-logs/e1-u90-deep-s0.log:

```
<!-- AUTO-COMPACT-SNAPSHOT:END -->

## E1 running (2026-12-09, read this first)

- **What:** one full pass (11.8B letters) for deep 6x1, shallow 3x1, looped 3x2, seed 0, UniRef90 sampling, `--attn flex`. Card [PD-008](decisions.md#pd-008). Runs `e1-u90-<shape>-s0`.
- **How:** `scripts/protein_e1_queue.sh` (lane A deep, lane B shallow then looped). Log `results/protein/e1-queue.log`, per-run logs `results/protein/e1-logs/`. Dashboard loop refreshes `visual/training.html` every 15 min.
- **Launched 2026-12-09 17:30 EST. Expected finish, revised 01:05 on 2026-12-10 from measured speeds:** shallow done 00:22, deep about 05:30, looped about 13:00, then the full scoreboards for all three at about 13:10. About 19 h 40 min in total.
- **Seed 1 (added 17:50, Walter chose option B):** `scripts/protein_e1_seed1_queue.sh` (lock entry `e1s1-waiting`) waits for the seed-0 queue to print "ALL DONE", then runs `e1-u90-<shape>-s1` the same way. Expected finish about 01:30 EST 2026-12-11. If the seed-0 queue fails, seed 1 does not start (by design). Restart seed 1 alone with `nohup scripts/protein_e1_seed1_queue.sh >> results/protein/e1-queue.log 2>&1 &` after seed 0 has "ALL DONE".
- **If a lane died:** read `results/protein/e1-logs/<run>.log`. Fix the cause. Rerun `nohup scripts/protein_e1_queue.sh >> results/protein/e1-queue.log 2>&1 &` (it skips runs with a `DONE` file and resumes others from `last.pt`).
- **After both seeds finish:** compare (seed means) with ESM-2 8M, with P2a (deep 5B) and P2b/P2c (2.5B), and compute the loop gap share. Then Walter decides the next step (F, distillation, is still open in PD-007).

## Update 2026-12-09 late morning

- **PD-005 done.** FlexAttention is in (`--attn flex`), all 8 checks pass, 1.26x faster alone, 1.31x side by side, results comparable with P2b/P2c. Use it for every new run. [log](research-log.md#log-flex-done)
- **Compaction hooks:** before a context compaction, `scripts/hooks/precompact_handoff.py` writes machine state into this file (automatic block). Right after, `scripts/hooks/postcompact_handoff.sh` tells Claude to update this file from the summary and commit. See `docs/README.md`, "Context compaction".
- **Next decision (Walter):** F, distillation from ESM-2 (PD-007): teacher size (35M recommended) and pilot length (0.5B recommended). PD-005 is now done, so F runs on the faster code. GPU free, nothing running.

## Morning report, 2026-12-09

1. **Everything finished, nothing failed.** UniRef90 download (54 GB) 22:57, store build 10 min (23:06), six P2c trainings 23:06 to 08:07, full scoreboards 08:10. No crash, no restart, no fix needed overnight.
2. **Result: UniRef90 sampling makes no clear difference at 2.5B letters.** Against P2b, every score on every shape moved by less than the seed noise (perplexity within 0.03, Q3 within 0.003, long contacts within 0.007). This matches the prediction written before the runs (we never repeat a cluster at this budget). The loop result reproduces on the new data: looped closes 44% of the shallow-to-deep perplexity gap (51% in P2b) and ties deep on structure. Table: `research-log.md#log-p2c-done`.
3. **Calls Claude made alone:** the held-out rule for UniRef90 (drop clusters holding a test protein, written before the runs, PD-007); the last check-in moved from 30 to 40 min to land after the scoreboards. On Walter's request mid-night: the training dashboard now uses Plotly with zoom and run filters (`visual/training.html`).
4. **Blocked:** nothing.
5. **Next decision (Walter):** F, distillation from ESM-2 (PD-007): teacher size (35M recommended), pilot length (0.5B first recommended), and whether to do the PD-005 speed-up first. GPU is free.
6. **Where:** queue log `results/protein/p2c-queue.log`, per-run logs `results/protein/p2c-logs/`, full scoreboards `results/protein/reference/p2c-u90-*/`, store `data/protein/uniref90/` (49 GB, kept for longer runs).

## Running now (updated 2026-12-10 05:50 EST)

- **05:50 check-in:** healthy, no errors, both lanes alive. Deep at 11.56B letters with 0.24B left, so it finishes about 06:05. Looped at 5.08B, 259k letters/s. GPU 99%, 21.6 GB. Disk 3.3 TB free. Deep 11.5B quick scoreboard: perplexity 14.19, Q3 0.719, long contacts 0.123. Deep's last four checkpoints read 14.29, 14.24, 14.21, 14.19, so it is flat and will land near 14.18. Looped still due about 13:00, and the estimate gets recomputed once deep exits and looped has the GPU to itself.
- **05:18 check-in:** healthy, no errors, both lanes alive. Deep at 11.06B letters with 0.74B left, so it finishes about 06:08, about 40 min later than the 05:25 I estimated from the earlier rate. Looped at 4.58B, 259k letters/s. GPU 99%, 21.6 GB. Disk 3.3 TB free. Deep 11.0B quick scoreboard: perplexity 14.21, Q3 0.717, long contacts 0.128, medium 0.104, short 0.113. Looped 4.0B was 15.20, 0.704, 0.081. Looped still due about 13:00, and it may speed up once deep exits.
- **04:47 check-in:** healthy, no errors, both lanes alive. Deep at 10.59B letters with 1.2B left, looped at 4.10B. GPU 99%, 21.6 GB. Disk 3.3 TB free. Deep 10.5B quick scoreboard: perplexity 14.24, Q3 0.717, long contacts 0.129, a new best on contacts. Looped 4.0B: 15.20, 0.704, 0.081. Deep due about 05:25, looped about 13:00.
- **04:16 check-in:** healthy, no errors, both lanes alive. Deep at 10.11B letters, looped at 3.60B. GPU 99%, 21.6 GB. Disk 3.3 TB free. Deep 10.0B quick scoreboard: perplexity 14.27, Q3 0.718, long contacts 0.122. Deep's perplexity gain has slowed to about 0.02 per 0.5B, which is the flat end of the curve. Looped 3.5B: 15.28, 0.703, 0.076. Deep due about 05:30 with 1.7B letters left, looped about 13:00.
- **03:45 check-in:** healthy, no errors, both lanes alive. Deep at 9.63B letters, looped at 3.13B. GPU 99%, 21.6 GB. Disk 3.3 TB free. Deep 9.5B quick scoreboard: perplexity 14.29, Q3 0.718, long contacts 0.124, its best long-contact reading so far. Looped 3.0B: 15.37, 0.700, 0.081. Looped's perplexity is now below every earlier looped final (P2b 15.55, P2c 15.60) with its learning rate still at 3.2e-4. Deep due about 05:30 with 2.2B letters left, looped about 13:00.
- **03:13 check-in:** healthy, no errors, both lanes alive. Deep at 9.13B letters, looped at 2.63B. GPU 99%, 21.6 GB. Disk 3.3 TB free. Deep 9.0B quick scoreboard: perplexity 14.33, Q3 0.716, long contacts 0.116. **Looped passed 2.5B, its whole budget in P2b and P2c.** Looped 2.5B quick: 15.51, 0.701, 0.097, against P2b looped's final 15.55, 0.699, 0.080 and P2c looped's final 15.60, 0.696, 0.081. E1 looped is level or a little ahead on all three while its learning rate is still at 3.3e-4 and theirs had decayed to nothing, so it has its whole decay and 9.2B letters still to come. Neither running shape has a comparison point from here on. Deep due about 05:30, looped about 13:00.
- **02:41 check-in:** healthy, no errors, both lanes alive. Deep at 8.66B letters, looped at 2.15B. GPU 98%, 21.6 GB. Disk 3.3 TB free. Deep 8.5B quick scoreboard: perplexity 14.37, Q3 0.716, long contacts 0.116. Looped 2.0B: 15.66, 0.697, 0.074, matching P2b looped at 2.0B (15.65, 0.697, 0.080) and P2c looped (15.68, 0.694, 0.084) on perplexity and Q3, with contacts a little lower and inside the earlier spread. Deep due about 05:30 with 3.1B letters left, looped about 13:00. Looped passes 2.5B, its old full budget, at about 03:15.
- **02:09 check-in:** healthy, no errors, both lanes alive. Deep at 8.16B letters, looped at 1.65B. GPU 96%, 21.6 GB. Disk 3.3 TB free. Deep 8.0B quick scoreboard: perplexity 14.41, Q3 0.716, long contacts 0.122, the best long-contact number any of our models has reached. Looped 1.5B: 15.82, 0.687, 0.068, matching P2b looped at 1.5B (15.82, 0.691, 0.069) and P2c looped (15.83, 0.685, 0.062) on all three. Deep due about 05:30 with 3.6B letters left, looped about 13:00.
- **01:37 check-in:** healthy, no errors, both lanes alive. Deep at 7.66B letters, looped at 1.15B. GPU 98%, 21.1 GB. Disk 3.3 TB free. Deep 7.5B quick scoreboard: perplexity 14.47, Q3 0.714, long contacts 0.113. Looped 1.0B: 16.04, 0.674, 0.031, matching P2b looped at 1.0B (16.04, 0.678, 0.046) and P2c looped (16.02, 0.675, 0.025) on perplexity and Q3. The long-contact number sits between the two earlier seeds, which spanned 0.025 to 0.046 at this point, so there is nothing to read into it yet. Deep due about 05:30, looped about 13:00.
- **01:05 check-in:** healthy, no errors, both lanes alive. Deep at 7.18B letters, looped at 0.65B (258k letters/s). GPU 99%, 21.1 GB. Disk 3.3 TB free. Deep 7.0B quick scoreboard: perplexity 14.53, Q3 0.717, long contacts 0.118, with no earlier run to compare against past P2a's 5.0B. Looped 0.5B: 16.49, 0.627, 0.028, matching P2c looped at 0.5B (16.49, 0.625, 0.032) and P2b looped (16.55, 0.616, 0.027). At 258k letters/s, looped takes about 12.7 h for the full pass, so it is due about 13:00 rather than the 09:30 first estimated. Deep is still due about 05:30. That pushes the seed-0 full scoreboards to about 13:10 and seed 1 to about 05:00 on 2026-12-11.
- **00:33 check-in: MILESTONE, shallow seed 0 is done.** It finished at 00:22 with 11.8B letters in 6 h 52 min, no crash and no intervention, and lane B started `e1-u90-looped-s0` in the same minute. Shallow's final quick scoreboard: perplexity 15.09, Q3 0.693, long contacts 0.069, against a mean of 15.73 for the four 2.5B shallow runs. So 4.7 times the data bought 0.66 perplexity and left the contact score inside the old seed range. Written up at [log](research-log.md#log-e1-shallow-s0). Now running: deep at 6.4B letters (due about 05:30) and looped at 0.15B, 258k letters/s (due about 09:30). GPU 99%, 20.5 GB for the two. Disk 3.3 TB free. **Note on the full scoreboards:** the queue runs them for all three shapes only after every lane finishes, so E1 has no full numbers yet. That is by design, not a fault.
- **00:01 check-in (2026-12-10):** healthy, no errors, all PIDs alive. Deep at 6.18B letters, shallow at 11.19B with 0.6B left, so shallow finishes about 00:20 and the full scoreboard and looped start after that. Not yet done at this check-in. GPU 99%, 18.2 GB. Disk 3.3 TB free, each run directory about 1 GB. Deep 6.0B quick scoreboard: perplexity 14.63, Q3 0.714, long contacts 0.109. Shallow 11.0B: 15.11, 0.694, 0.068, learning rate down to 6.0e-5.
- **23:30 check-in:** healthy, no errors, all PIDs alive. Deep at 5.68B letters, shallow at 10.29B. GPU 99%, 18.2 GB. Deep 5.5B quick scoreboard: perplexity 14.70, Q3 0.713, long contacts 0.116. This is past every earlier run, so there is no comparison point. For scale, P2a deep's final result at 5.0B was 14.77 quick and 14.95 full, and deep is already below both with 6.1B letters still to go. Shallow 10.0B: 15.15, 0.691, 0.067, with 1.5B left and its learning rate down to 8.9e-5. Shallow done about 00:30, then looped starts in lane B.
- **22:58 check-in:** healthy, no errors, all PIDs alive. Deep at 5.18B letters, shallow at 9.38B. GPU 99%, 18.2 GB. **Deep passed 5.0B, P2a's whole budget, and is now training on letters no run of ours has seen.** Deep 5.0B quick scoreboard: perplexity 14.76, Q3 0.715, long contacts 0.111. P2a deep's final 5.0B quick scoreboard: 14.77, 0.711, 0.104. Level, as it has been at every point. Deep still has 6.8B letters and its learning-rate decay ahead of it, so this is where E1 starts to answer its question. Shallow 9.0B: 15.18, 0.690, 0.064, with 2.8B left. Shallow done about 00:30, then looped starts in lane B.
- **22:27 check-in:** healthy, no errors, all PIDs alive. Deep at 4.68B letters, shallow at 8.48B. GPU 99%, 18.2 GB. Deep 4.5B quick scoreboard: perplexity 14.82, Q3 0.711, long contacts 0.102 (P2a deep at 4.5B: 14.84, 0.710, 0.099, level). Shallow 8.0B: 15.23, 0.689, 0.061. On the shallow long-contact question, the full checkpoint series settles it: 0.081, 0.065, 0.072, 0.070, 0.062, 0.074, 0.074, 0.061 from 4.5B to 8.0B. That is a flat bounce of about 0.02 with no trend, so the fall reported at 21:25 was an artifact of quoting only every second checkpoint. Perplexity and Q3 improve steadily throughout. Shallow has 3.3B letters left, done about 00:30, and then looped starts in lane B.
- **21:56 check-in:** healthy, no errors, all PIDs alive. Deep at 4.20B letters, shallow at 7.58B. GPU 98%, 18.2 GB. Deep 4.0B quick scoreboard: perplexity 14.91, Q3 0.709, long contacts 0.102 (P2a deep at 4.0B: 14.90, 0.710, 0.103, level). Shallow 7.5B: 15.25, 0.691, 0.074. **The shallow long-contact watch item is resolved as noise:** the score went back up from 0.062 at 6.5B to 0.074 at 7.5B, so the three-checkpoint fall was the quick scoreboard's 90-protein sample moving around, not the model losing structure. Still worth a look in the full scoreboard at the end. Shallow done about 00:30.
- **21:25 check-in:** healthy, no errors, all PIDs alive. Deep at 3.70B letters, shallow at 6.71B. GPU 99%, 18.2 GB. Deep 3.5B quick scoreboard: perplexity 14.98, Q3 0.708, long contacts 0.100 (P2a deep at 3.5B: 14.97, 0.712, 0.096, level). Shallow 6.5B: 15.30, 0.688, 0.062. Shallow's long contacts have drifted down over the last three checkpoints (0.081, 0.072, 0.062) while perplexity and Q3 keep improving. The quick scoreboard uses only 90 proteins, and P2b and P2c shallow seeds also wandered by about 0.02, so this is being watched and not acted on. The full scoreboard at the end settles it. Shallow done about 00:30.
- **20:53 check-in:** healthy, no errors, all PIDs alive. Deep at 3.20B letters, shallow at 5.78B. GPU 99%, 18.2 GB. Deep 3.0B quick scoreboard: perplexity 15.09, Q3 0.707, long contacts 0.104 (P2a deep at 3.0B, the only run that went past 2.5B: 15.07, 0.709, 0.102, level). Shallow 5.5B: 15.38, 0.689, 0.072. Shallow done about 00:30.
- **20:22 check-in:** healthy, no errors, all PIDs alive. Deep at 2.73B letters, shallow at 4.88B. GPU 99%, 18.2 GB. Deep passed 2.5B, the budget P2a/P2b/P2c stopped at. Deep 2.5B quick scoreboard: perplexity 15.20, Q3 0.705, long contacts 0.108. At the same letters: P2c deep 15.24 / 0.701 / 0.100, P2b deep 15.27 / 0.700 / 0.092, P2a deep (5B schedule) 15.18 / 0.706 / 0.098. E1 deep matches the others and has the best long contacts so far, which is expected since its learning rate is still high and has 9.3B letters left to decay over. Shallow 4.5B: 15.45, 0.687, 0.081. Shallow done about 00:30.
- **19:51 check-in:** healthy, no errors, all PIDs alive. Deep at 2.23B letters, shallow at 4.00B. Quick scoreboard: deep 2.0B perplexity 15.38, Q3 0.703, long contacts 0.095 (P2c deep at 2.0B: 15.36, 0.699, 0.095, level). Shallow 4.0B: 15.52, 0.685, 0.081 (P2c shallow final at 2.5B: 15.78, 0.677, 0.059). Shallow done about 00:30.
- **19:20 check-in:** healthy, no errors, all PIDs alive. Deep at 1.73B letters, shallow at 3.10B. GPU 99%, 18.2 GB. Quick scoreboard: deep 1.5B perplexity 15.65, Q3 0.696, long contacts 0.089 (P2c deep at 1.5B: 15.61, 0.695, 0.093, level). Shallow 3.0B: 15.69, 0.683, 0.084, already better than P2c shallow's final 2.5B score (15.78, 0.677, 0.059). Shallow done about 00:30.
- **18:49 check-in:** healthy, no errors, all PIDs alive. Deep at 1.25B letters (265k letters/s), shallow at 2.23B (478k letters/s). Quick scoreboard: deep 1.0B perplexity 15.87, Q3 0.689, long contacts 0.082 (P2c deep at 1.0B: 15.88, 0.689, 0.085). Shallow 2.0B: 15.87, 0.677, 0.073 (P2c: 15.85, 0.674, 0.059). Level. Note that P2c shallow was near the end of its learning-rate decay at 2.0B and E1 is not, so E1 should pull ahead later. Shallow done about 00:30.
- **18:18 check-in:** healthy, no errors, all PIDs alive. Deep at 0.75B letters (265k letters/s), shallow at 1.35B (478k letters/s). GPU 99%, 17.6 GB. Quick scoreboard: deep 0.5B perplexity 16.39, Q3 0.650, long contacts 0.032 (P2c deep at 0.5B: 16.40, 0.652, 0.035). Shallow 1.0B: 16.15, 0.665, 0.036 (P2c: 16.15, 0.665, 0.044). Level. Shallow done about 00:30.
- **17:50 check-in (E1 seed 0, overnight watcher armed, every 30 min):** healthy, no errors. Deep at 0.25B letters (268k letters/s), shallow at 0.45B (474k letters/s). GPU 99%, 16 GB. Disk 3.3 TB free. Jobs: seed-0 queue PID 849035 (lanes 849038 deep, 849039 shallow then looped), trainings 849043 deep and 849044 shallow, seed-1 waiter PID 851181, dashboard loop PID 851501. The compaction hooks fired correctly (automatic block above).
- **Waiting on Walter (not urgent, after E1):** PD-008 next step, PD-007 F (teacher size, pilot length). PD-006 on hold. Longer term, Walter's next direction is a folding head on top of the encoder (`ideas.md#folding-head`), not yet a card. A second direction, also only an idea: whether a protein model can learn a hidden signal from innocent-looking data, and whether our probes can detect it (`ideas.md#hidden-signal`). A third: physics energies as a verifiable reward for RL on a folding head (`ideas.md#physics-rl`, paper read in `prior-art/pifold-physics-rl.md`).
- `scripts/protein_e1_queue_seed.sh` is an unused draft (seed as argument). It is not running and not committed. The running seed-1 script is `scripts/protein_e1_seed1_queue.sh`.
- **Earlier today:** PD-005 checks finished (two 15-minute runs `pd005-flex-deep-s0/s1`, kept as evidence).
- **08:16:** P2c done (see the morning report above). The watcher stopped after writing this.
- **07:35 check-in:** shallow pair at 1.78B letters, healthy, no errors. 1.75B checkpoint (seed 0 / seed 1): perplexity 15.91 / 15.84, Q3 0.675 / 0.684, long contacts 0.052 / 0.063. Level with P2b shallow. Shallow done about 08:05, then full scoreboards.
- **07:04 check-in:** shallow pair at 1.05B letters, healthy, no errors. 1.0B checkpoint (seed 0 / seed 1): perplexity 16.15 / 16.11, Q3 0.665 / 0.668, long contacts 0.044 / 0.050. P2b shallow at 1.0B: 16.16 / 16.11, 0.658 / 0.669, 0.036 / 0.049. Level. Shallow done about 08:05, then full scoreboards.
- **06:33 check-in: looped pair DONE at 06:17, shallow pair started.** Looped final quick scoreboard (seed 0 / seed 1): perplexity 15.60 / 15.53, Q3 0.696 / 0.698, long contacts 0.081 / 0.095. P2b looped final quick: 15.55 / 15.49, 0.699 / 0.696, 0.080 / 0.100. Looped is about 0.05 worse on perplexity with UniRef90, while deep was about 0.03 better: full scoreboards will decide. Shallow pair at 0.35B letters, 380k letters/s each, no errors, done about 08:05, then full scoreboards (about 5 min).
- **06:02 check-in:** looped pair at 2.30B letters, healthy, no errors. 2.25B checkpoint (seed 0 / seed 1): perplexity 15.63 / 15.57, Q3 0.696 / 0.697, long contacts 0.083 / 0.092. P2b looped at 2.25B: 15.58 / 15.55, 0.699 / 0.694, 0.076 / 0.101. Level. Looped done about 06:20, then shallow (about 08:15).
- **05:31 check-in:** looped pair at 1.95B letters, healthy, no errors. 1.75B checkpoint (seed 0 / seed 1): perplexity 15.76 / 15.68, Q3 0.690 / 0.695, long contacts 0.082 / 0.086. P2b looped at 1.75B: 15.71 / 15.67, 0.694 / 0.693, 0.076 / 0.083. Level. Looped done about 06:20, then shallow.
- **05:00 check-in:** looped pair at 1.58B letters, healthy, no errors. 1.5B checkpoint (seed 0 / seed 1): perplexity 15.83 / 15.76, Q3 0.685 / 0.691, long contacts 0.062 / 0.085. P2b looped at 1.5B: 15.82 / 15.74, 0.691 / 0.690, 0.069 / 0.086. Level. Seed 0's contacts caught up (0.025 at 1.0B to 0.062). Looped done about 06:20.
- **04:29 check-in:** looped pair at 1.23B letters, healthy, no errors. 1.0B checkpoint (seed 0 / seed 1): perplexity 16.02 / 16.00, Q3 0.675 / 0.679, long contacts 0.025 / 0.059. P2b looped at 1.0B: 16.04 / 15.98, 0.678 / 0.678, 0.046 / 0.047. Perplexity and Q3 level. Seed 0's long contacts are lagging (0.025, flat since 0.5B); P2b looped seeds also found contacts at different times, so watching, not acting. Looped done about 06:20.
- **03:58 check-in:** looped pair at 0.88B letters, healthy, no errors. 0.75B checkpoint (seed 0 / seed 1): perplexity 16.21 / 16.18, Q3 0.662 / 0.666, long contacts 0.026 / 0.036. P2b looped at 0.75B: 16.24 / 16.15, 0.663 / 0.667, 0.043 / 0.044. Level on perplexity and Q3, contacts a bit lower (quick scoreboard, 100 proteins, noisy this early). Looped done about 06:20.
- **03:27 check-in:** looped pair at 0.50B letters, healthy, no errors. 0.5B checkpoint (seed 0 / seed 1): perplexity 16.49 / 16.45, Q3 0.625 / 0.633, long contacts 0.032 / 0.030. P2b looped at 0.5B: 16.55 / 16.47, 0.616 / 0.635, 0.027 / 0.040. Level. Looped done about 06:20.
- **02:56 check-in: deep pair DONE at 02:43, looped pair started.** Deep final quick scoreboard (seed 0 / seed 1): perplexity 15.24 / 15.29, Q3 0.701 / 0.700, long contacts 0.100 / 0.079. Full scoreboards run after all six finish (no GPU evals during training). Looped pair at 0.15B letters, 195k letters/s each, no errors. Looped done about 06:20, then shallow (about 08:15).
- **02:25 check-in:** deep pair at 2.28B letters, healthy, no errors. 2.25B checkpoint (seed 0 / seed 1): perplexity 15.29 / 15.35, Q3 0.699 / 0.699, long contacts 0.095 / 0.082. P2b deep at 2.25B: 15.33 / 15.37, 0.700 / 0.702, 0.086 / 0.091. About 0.03 better on perplexity, level elsewhere. Deep done about 02:45, then looped starts.
- **01:54 check-in:** deep pair at 1.93B letters, healthy, no errors. 1.75B checkpoint (seed 0 / seed 1): perplexity 15.50 / 15.55, Q3 0.697 / 0.698, long contacts 0.102 / 0.076. P2b deep at 1.75B: 15.55 / 15.55, 0.697 / 0.699, 0.076 / 0.077. Seed 0 slightly ahead on perplexity, seed 1 level. Deep done about 02:40.
- **01:23 check-in:** deep pair at 1.58B letters, healthy, no errors. 1.5B checkpoint (seed 0 / seed 1): perplexity 15.61 / 15.69, Q3 0.695 / 0.693, long contacts 0.093 / 0.068. P2b deep at 1.5B: 15.67 / 15.68, 0.693 / 0.693, 0.083 / 0.085. Level with P2b. Deep done about 02:40.
- **00:52 check-in:** deep pair at 1.20B letters, healthy, no errors. 1.0B checkpoint (seed 0 / seed 1): perplexity 15.88 / 15.96, Q3 0.689 / 0.682, long contacts 0.085 / 0.055. P2b deep at 1.0B: 15.92 / 15.96, 0.683 / 0.682, 0.067 / 0.070. Still level (quick scoreboard on 100 contact proteins is noisy). Deep done about 02:40.
- **00:21 check-in:** deep pair at 0.85B letters, 195k letters/s each, no errors. 0.75B checkpoint (seed 0 / seed 1): perplexity 16.10 / 16.15, Q3 0.678 / 0.672, long contacts 0.053 / 0.053. P2b deep at 0.75B: 16.12 / 16.12, 0.669 / 0.677, 0.055 / 0.049. Level with P2b so far. Deep done about 02:40.
- **23:50 check-in:** deep pair at 0.48B letters, 194k letters/s each, no errors, GPU 99% at 73 C. 0.25B checkpoint (quick scoreboard, seed 0 / seed 1): perplexity 16.80 / 16.83, Q3 0.591 / 0.582, long contacts 0.027 / 0.030. P2b deep seed 0 at 0.25B: 16.75, 0.594, 0.023. Too early to read. Deep done about 02:40.
- **23:19 check-in: P2c training started 23:06.** The build took 10 min (map 4 min, store 5 min). Sanity checks pass: 41,242,630 UniRef50 clusters with members (of 41,243,524), 125.7M UniRef90 sequences, 46.8B letters (3.7x the UniRef50 store), 0 unmapped, about 3.05 UniRef90 members per cluster. Held-out drops: 7,431 UniRef90 clusters holding a held-out accession and 9,274 sequences exactly equal to a held-out one. Deep 6x1 pair (seeds 0, 1) at 0.13B letters, 196k letters/s each (same as P2b deep), loss 2.64 at step 500, GPU 100%, no errors. Expected: deep done about 02:40, looped about 06:15, shallow about 08:10, then scoreboards. Dashboard loop running (15 min).
- **22:48 check-in:** UniRef90 FASTA download complete (32.7 GB, full size). uniref50.xml.gz at 7.1 of 21.3 GB, about 10 min left. Queue waiting for it, then the build starts. GPU idle. Disk 3.3 TB free.
- **P2c overnight (PD-007), shepherded by Claude with a 30-min watcher (send_later, first trigger trig_01B9bmpgw88iiBqo7xGvFPZt, reschedules itself).** `scripts/protein_p2c_queue.sh` (log `results/protein/p2c-queue.log`, per-step logs `results/protein/p2c-logs/`) waits for the UniRef90 download, builds `data/protein/uniref90/` (about 1 h CPU), then trains deep, looped, shallow at 2.5B letters with 2 seeds side by side on UniRef90 sampling (runs `p2c-u90-<shape>-s<seed>`), then runs the full scoreboards. About 9 h of GPU, so done around late morning 2026-12-09. Rerunning the queue script resumes from where it stopped (finished steps are skipped, trainings resume from `last.pt`). Rule for "UniRef90 helps" is in PD-007.
- **UniRef90 download running (no GPU).** `/tmp/claude-1001/uniref90-dl.sh` fetches `uniref90.fasta.gz` (32.7 GB) then `uniref50.xml.gz` (21.3 GB) into `data/protein/raw/`, resumable with `curl -C -`. Log `data/protein/raw/uniref90-download.log`. Walter chose to build UniRef90 sampling (PD-007). The build script is not written yet.
- **Depth checks done** (eval only, 3 min): looped closes about half the perplexity gap on every kind of protein, the second pass helps every score. `research-log.md#log-depth-probe`, page `visual/depth-probe.html` (claude.ai copy https://claude.ai/artifact/7m2n4z1eVTyw5r857rpRNa, slug 36bca729-ecc8-40aa-81d6-efc6444242eb, rebuild with `scripts/protein_depth_probe_export.py`).
- **Direction:** Walter chose D (biology levers) then F (distillation). Design and open choices in PD-007. No GPU training is launched until Walter answers PD-007's open choices.

- **Nothing is running. The GPU is free.** P2b is DONE (all six runs ended about 15:15 EST; full scoreboards done 15:24). Verdict: PH1 holds for Q3 and long contacts (looped 3x2 within seed noise of deep 6x1, well above shallow) and fails for perplexity (looped 15.57, deep 15.39, shallow 15.77). Table and reasoning: `research-log.md#log-p2b-done`. Next step is open: PD-004 in `decisions.md` (my recommendation: a third seed for looped and deep, then PD-002 option B). No GPU work is queued; wait for Walter.
- **P2a is DONE (finished 06:13 EST, 5B letters each, 7.1 h).** Full scoreboard on the last checkpoints (seed 0 / seed 1): perplexity 14.95 / 14.97, Q3 0.717 / 0.713, strand recall 0.587 / 0.586, long-range contacts 0.094 / 0.099 (medium 0.105 / 0.086, short 0.137 / 0.104). ESM-2 8M reference: 12.86 / 0.742 / 0.204 long; random weights: 35-37 / 0.511 / 0.0175. All PD-003 rules held. Seed gap at the end (the noise floor, rule 4): perplexity 0.02, Q3 0.004, long contacts 0.005; differences smaller than those are noise. Gap to ESM-2 8M (rule 5): perplexity +2.1, Q3 -0.027, long contacts about half.
- **P2b budget (rule 2): 2.5B letters.** Both seeds reached 80% of their final gain on Q3 by 750M and on long contacts by 2.0-2.5B. **My call, flagged for Walter:** the learning rate decays over each run's own length, so deep's mid-run 2.5B checkpoint is not comparable to a run that finishes at 2.5B. So P2b also reruns deep 6x1 at 2.5B (2 seeds), and deep, shallow and looped all share the same schedule. That adds one pair of runs (about 3.5 h).
- **P2b progress (14:34 EST):** deep 6x1 pair at 2.03B letters, healthy, finishing about 15:15 EST. 2.0B checkpoint, deep / looped / shallow (seed 0, seed 1): ppl 15.44, 15.47 / 15.65, 15.64 / 15.84, 15.81; Q3 0.700, 0.698 / 0.697, 0.691 / 0.678, 0.684; long contacts 0.084, 0.078 / 0.080, 0.087 / 0.050, 0.060. Next check-in at about 15:20 to run the full scoreboards.
- **Earlier P2b progress (14:02 EST):** deep 6x1 pair at 1.65B letters, about 195k letters/s each, healthy, finishing about 15:13 EST. 1.5B checkpoint, deep / looped / shallow (seed 0, seed 1): ppl 15.67, 15.68 / 15.82, 15.74 / 15.97, 15.91; Q3 0.693, 0.693 / 0.691, 0.690 / 0.671, 0.680; long contacts 0.083, 0.085 / 0.069, 0.086 / 0.042, 0.051.
- **Earlier P2b progress (13:31 EST):** deep 6x1 pair at 1.3B letters, about 195k letters/s each, healthy, finishing about 15:13 EST. 1.25B checkpoint, deep / looped / shallow (seed 0, seed 1): ppl 15.77, 15.79 / 15.90, 15.85 / 16.04, 16.00; Q3 0.688, 0.689 / 0.686, 0.684 / 0.664, 0.676; long contacts 0.077, 0.084 / 0.057, 0.069 / 0.038, 0.047. Looped sits about halfway between shallow and deep on perplexity, near deep on Q3, between on contacts.
- **Earlier P2b progress (13:00 EST):** deep 6x1 pair at 0.93B letters, about 195k letters/s each, healthy, finishing about 15:13 EST. 0.75B checkpoint: ppl 16.12 / 16.12, Q3 0.669 / 0.677, long contacts 0.055 / 0.049 (looped at 0.75B: 16.24 / 16.15, 0.663 / 0.667, 0.043 / 0.044; shallow: 16.28 / 16.25, 0.649 / 0.653, 0.036 / 0.045).
- **Earlier P2b progress (12:29 EST):** deep 6x1 pair at 0.58B letters, about 195k letters/s each, healthy, finishing about 15:13 EST. 0.5B checkpoint: ppl 16.40 / 16.43, Q3 0.648 / 0.648, long contacts 0.041 / 0.036 (looped at 0.5B: 16.55 / 16.47, 0.616 / 0.635, 0.027 / 0.040). Walter asked why rerun deep; answer given (P2a deep was mid-schedule at 2.5B, so not a fair comparison) with the option to stop it early; no answer yet, so it keeps running.
- **Earlier P2b progress (11:58 EST):** shallow 3x1 pair DONE at 2.5B letters (about 11:40 EST); quick scores at the end: ppl 15.75 / 15.70, Q3 0.680 / 0.687, long contacts 0.057 / 0.070 (looped at the end: 15.55 / 15.48, 0.699 / 0.696, 0.080 / 0.100). Deep 6x1 pair started 11:40 EST, at 0.2B letters, about 195k letters/s each, healthy; finishes about 15:15 EST. Then: full scoreboards on all six, PH1 write-up, PD-004 card.
- **Earlier P2b progress (11:27 EST):** shallow 3x1 pair at 2.2B letters, about 380k letters/s each, healthy, finishing about 11:41 EST; then deep 6x1 (ends about 15:20 EST). 2.0B checkpoint, shallow vs looped: ppl 15.84 / 15.81 vs 15.65 / 15.64, Q3 0.678 / 0.684 vs 0.697 / 0.691, long contacts 0.050 / 0.060 vs 0.080 / 0.087. Looped leads shallow by about 0.18 ppl, 0.013 Q3, 0.03 long contacts, all above seed noise.
- **Earlier P2b progress (10:56 EST):** shallow 3x1 pair at 1.5B letters, about 355-370k letters/s each, healthy, finishing about 11:45 EST; then deep 6x1 (ends about 15:25 EST). 1.5B checkpoint, shallow vs looped (same schedule): ppl 15.97 / 15.91 vs 15.82 / 15.74, Q3 0.671 / 0.680 vs 0.691 / 0.690, long contacts 0.042 / 0.051 vs 0.069 / 0.086. Looped's lead over shallow is growing (about 0.07 ppl at 0.75B, 0.16 at 1.5B) and is now well above seed noise on every score. Early, not a verdict.
- **Earlier P2b progress (10:25 EST):** shallow 3x1 pair at 0.78B / 0.80B letters, about 380k letters/s each, healthy, finishing about 11:40 EST; then the lanes start deep 6x1 (ends about 15:20 EST). 750M checkpoint, shallow vs looped at the same letters and same schedule: ppl 16.28 / 16.25 vs 16.24 / 16.15, Q3 0.649 / 0.653 vs 0.663 / 0.667, long contacts 0.036 / 0.045 vs 0.043 / 0.044. So far looped is only slightly ahead of shallow (about 0.07 ppl, 0.014 Q3); early, not a verdict.
- **Earlier P2b progress (09:54 EST):** looped 3x2 pair DONE at 2.5B letters (09:50 EST); quick scores at the end: ppl 15.55 / 15.48, Q3 0.699 / 0.696, long contacts 0.080 / 0.100. Full scoreboard on them is deferred until all P2b trainings end (no GPU evals while trainings run; CPU is at the 12-thread cap). Shallow 3x1 pair started 09:50 at about 380k letters/s each (half the block passes), finishing about 11:45 EST; then deep 6x1 pair, about 3.6 h, so P2b ends about 15:20 EST.
- **Earlier P2b progress (09:23 EST):** looped 3x2 at 2.18B letters; 2.0B checkpoint: ppl 15.65 / 15.64, Q3 0.697 / 0.691, long contacts 0.080 / 0.087. Healthy. Finishing about 09:50 EST, then the lanes start shallow.
- **Earlier P2b progress (08:52 EST):** looped 3x2 at 1.8B letters; 1.75B checkpoint: ppl 15.71 / 15.67, Q3 0.694 / 0.693, long contacts 0.076 / 0.083 (deep P2a at 1.75B: 15.49 / 15.56, 0.699 / 0.698, 0.082 / 0.082). Healthy; looped is within about 0.15 perplexity of deep at the same letters (different schedule).
- **Earlier P2b progress (08:21 EST):** looped 3x2 at 1.45B letters; 1.25B checkpoint: ppl 15.90 / 15.85, Q3 0.686 / 0.684, long contacts 0.057 / 0.069. Healthy. Looped pair finishes about 09:45 EST, then shallow starts.
- **Earlier P2b progress (07:50 EST):** looped 3x2 at 1.1B letters; 1.0B checkpoint: ppl 16.04 / 15.98, Q3 0.678 / 0.678, long contacts 0.046 / 0.047 (deep at 1.0B in P2a: 15.92 / 15.97, 0.684 / 0.684, 0.081 / 0.042). Healthy, close to deep so far.
- **Earlier P2b progress (07:19 EST):** looped 3x2 at 725M letters; 500M checkpoint: ppl 16.55 / 16.47, Q3 0.616 / 0.635, long contacts 0.027 / 0.040. Deep at its 500M checkpoint: 16.41 / 16.43, 0.647 / 0.644, 0.039 / 0.029 (different schedule, rough comparison): looped is slightly behind on perplexity and Q3 so far. Healthy.
- **Earlier P2b progress (06:48 EST):** looped 3x2 seeds 0 and 1 at 375M letters (about 195k letters/s each), 250M checkpoint: ppl 16.89 / 16.83, Q3 0.584 / 0.585, long contacts 0.033 on both. For scale, deep at its 250M checkpoint was 16.75 / 16.81 (different learning-rate schedule, so only a rough comparison). Healthy.
- **P2b is running (started 06:14 EST), two at a time:** one lane per seed via `scripts/protein_p2b_queue.sh SEED`; each lane runs looped 3x2, then shallow 3x1, then deep 6x1, 2.5B letters each. Runs: `p2b-looped-s0/s1`, `p2b-shallow-s0/s1`, `p2b-deep-s0/s1`. Logs `/tmp/claude-1001/p2b-*.log`. Expected finish about 15:00 EST (looped and deep about 3.5 h per pair, shallow about half). Registered as `p2b-lane-s0/s1` in lock.py. A lane that dies mid-run: restart that run with `--resume` and the same flags, then re-launch the later steps by hand.
- **Earlier P2a progress (05:35 EST, 4.55B letters):** 4.5B checkpoint: ppl 14.84 / 14.87, Q3 0.710 / 0.708, strand recall 0.588 / 0.594, long-range contacts 0.099 / 0.103. Rules 1 and 3 hold. Dashboard: the training-loss chart is now zoomed (2.4–2.8) and smoothed, with a second chart for the first 0.3B letters, because the loss looked flat (most of its drop happens in the first 100M letters). Finishing about 06:15 EST.
- **Earlier (05:04 EST, 4.2B letters):** 4.0B checkpoint: ppl 14.90 / 14.92, Q3 0.710 / 0.707, strand recall 0.587 / 0.591, long-range contacts 0.103 / 0.099. Rules 1 and 3 hold. Finishing about 06:15 EST.
- **Earlier (04:33 EST, 3.8B letters):** 3.75B checkpoint: ppl 14.94 / 14.96, Q3 0.710 / 0.708, strand recall 0.585 / 0.587, long-range contacts 0.100 / 0.101. Rules 1 and 3 hold. Finishing about 06:15 EST.
- **Earlier (04:02 EST, 3.45B letters):** 3.25B checkpoint: ppl 15.04 / 15.05, Q3 0.708 / 0.706, strand recall 0.590 / 0.585, long-range contacts 0.090 / 0.096. Scores are flattening; the learning rate is still decaying (now 1.6e-4), which usually gives a late gain. Rules 1 and 3 hold.
- **Earlier (03:31 EST, 3.1B letters):** 3.0B checkpoint: ppl 15.07 / 15.12, Q3 0.709 / 0.704, strand recall 0.590 / 0.586, long-range contacts 0.102 / 0.097. Rules 1 and 3 hold.
- **Earlier (03:00 EST, 2.7B letters):** 2.5B checkpoint: ppl 15.18 / 15.24, Q3 0.706 / 0.703, strand recall 0.585 / 0.579, long-range contacts 0.098 / 0.093. Rules 1 and 3 hold. Both runs on pace to finish about 06:15 EST.
- **Earlier (02:29 EST, 2.4B letters):** 2.25B checkpoint: ppl 15.27 / 15.32, Q3 0.704 / 0.700, strand recall 0.584 / 0.571, long-range contacts 0.086 / 0.083. Q3 and contacts are flattening while perplexity keeps creeping down. Rules 1 and 3 hold.
- **Earlier (01:58 EST, 2.0B letters):** 2.0B checkpoint: ppl 15.38 / 15.43, Q3 0.703 / 0.699, strand recall 0.585 / 0.576, long-range contacts 0.089 / 0.074. Gains are slowing (ppl -0.1 per 250M). Rules 1 and 3 hold.
- **Earlier (01:27 EST, 1.65B letters):** 1.5B checkpoint: ppl 15.65 / 15.70, Q3 0.698 / 0.691, strand recall 0.57 / 0.56, long-range contacts 0.084 / 0.075. Both seeds are now above the rule-3 line (random 0.0175 + 0.05 = 0.0675), so contacts do appear at this compute. Rule 1 holds.
- **Earlier (00:56 EST, 1.28B letters):** 1.25B checkpoint: ppl 15.8 on both seeds, Q3 0.69, strand recall 0.57, long-range contacts 0.084 (seed 0) and 0.065 (seed 1), rising from 0.03 at 500M. Rule 3 is nearly met (random 0.0175 + 0.05 = 0.0675), so contacts are appearing. Rule 1 holds.
- **Earlier (00:25 EST, 900M letters):** third checkpoint (750M): ppl 16.1 on both seeds, Q3 0.67, strand recall 0.54–0.55, long-range contacts 0.06 (seed 0) and 0.02 (seed 1), so contacts are noisy and not yet clearly above random 0.0175. Rule 1 holds. Rule 3 is still open.
- **Earlier (23:54 EST):** both seeds at 550M letters, checkpoints at 250M and 500M. Perplexity 16.8 → 16.4 (letter-frequency baseline about 17–18; reference ESM-2 8M 12.9), Q3 0.58 → 0.65 (random 0.51), long-range contacts still about 0.03 (random 0.0175; rule 3 needs +0.05 eventually, so keep watching). Seeds agree closely so far.
- **P2a ran 23:06-06:13 EST** (deep 6×1, seeds 0 and 1 side by side, 5 billion letters each at about 195k letters/s each, checkpoint and quick scoreboard every 250M letters). Runs: `results/protein/runs/p2a-deep-s0` and `-s1`. Started with `OMP_NUM_THREADS=6` each (CPU cap 12 total).
- **Dashboard:** GitHub Pages https://waltertan12.github.io/looped-transformer/protein/visual/training.html and claude.ai artifact https://claude.ai/artifact/JKmMHbLQuGLWaJbdgrvLhA (slug 8c4a139b-6da9-4b38-a5a0-aa69d9eec57d; republish with publish_files from a copy of the page that has a `claude:search` meta tag, placed in the scratchpad dir). Refresh: `nice -n 10 .venv/bin/python scripts/protein_dashboard_export.py`, then commit `docs/protein/visual/training.html` and `dashboard.json`). Charts have not been checked in a browser yet.
- P1 gates passed: ESM-2 8M beats random weights on all three checks, ESM-2 35M beats 8M, speed test sane. Reference scores (ppl / Q3 / long-range contacts): ESM-2 8M 12.86 / 0.742 / 0.204; ESM-2 35M 10.23 / 0.785 / 0.333; random 35-37 / 0.511 / 0.0175.
- **Overnight watcher.** One-shot check-in at 22:52 EST, then every 30 minutes (each check-in schedules the next). It reviews finished tasks, starts the next one, refreshes the dashboard, commits the latest updates, and starts P2a when P1 passes its gates.

## Progress on P1

| Task | What | State |
|---|---|---|
| 1 | ESM-2-compatible model, deep / shallow / looped | Done, `685394e`. Matches HuggingFace ESM-2 8M exactly. 7,512,353 weights (deep), 3,813,473 (shallow and looped) |
| 2 | Data store and held-out set | Done, `f70f47b`. 41,236,271 proteins, 12,724,687,645 letters. 10,326 held-out proteins, 7,253 of them removed from training |
| 3 | Training script, checkpoint logging, speed test | Done, `1fc0606`. Length-sorted batches cut padding from ~70% to 23%: 410k letters/s for deep and for looped 3×2 (same block passes), about 11.8 billion letters per 8 h |
| 4–5 | Scoreboard checks: perplexity and helix/strand/coil (4), contacts (5) | Done: 4 `6867f17`, 5 `f34d959` |
| 6 | Reference scores: ESM-2 8M, ESM-2 35M, random weights | Done, `66947b5`. Both gates hold; full table in the research log |
| 7 | Dashboard page: committed to the repo (public at https://waltertan12.github.io/looped-transformer/protein/visual/training.html) and published as a claude.ai artifact | Done, `01024f1` (page in repo; claude.ai artifact next) |
| 8 | Docs | Done (P1 is finished) |

Fixes to the build plan found so far (the plan is the first draft, the code wins):
- The padding test's tolerance was tighter than float32 rounding. It is now `atol=1e-4`, with a check that a real padding bug still fails it.
- ESM-2's checkpoint stores its rotary position numbers rounded. `load_esm2` copies them instead of recomputing them.
- HuggingFace must load ESM-2 with `attn_implementation="eager"` to return attention maps.
- Fresh models need small starting weights (normal, std 0.02) as in ESM and BERT. PyTorch's defaults gave a starting loss far too high. Added in Task 3.

## Next

1. P1, P2a and P2b are done (2026-12-08). Three decisions are open, listed at the top of `decisions.md`: PD-004 (next experiment), PD-005 (speed up training first), PD-006 (shared-machine setup with fchow). Walter is discussing them with fchow using the snapshot page (`visual/snapshot.html`). Do not launch GPU work or apply the setup before they decide.
2. The GPU is free, so this is the window for the staged multi-person setup (`docs/proposals/2026-12-08-collaboration.md`). Apply it only on Walter's go.
3. The ESM-2 paper is parked (Walter, 2026-12-07). Parked ideas (late payoff, strong lottery tickets) are in `ideas.md`; the late-payoff question is answered in `research-log.md#log-p2b-done` (no late payoff for perplexity).

## Commands

Start a run (example: P2a seed 0). Check `scripts/lock.py show` first. At most 2 trainings at a time.
```
OMP_NUM_THREADS=6 nice -n 10 .venv/bin/python scripts/protein_train.py --run NAME --seed S --letters_total N --hours H --ckpt_every 250000000 > /tmp/claude-1001/NAME.log 2>&1 &
```
- P2a used `--letters_total 5000000000 --hours 8.5`. Default shape is deep 6x1. Use `--n_blocks` and `--n_loops` for other shapes.
- The learning-rate schedule is tied to `--letters_total`. A run stopped early has not finished decaying.
- Register the run right after the start: `.venv/bin/python scripts/lock.py add --name NAME --pid PID --track protein --gpu --log /tmp/claude-1001/NAME.log --note "short note"`. Remove it with `lock.py remove --name NAME` when it ends.
- Resume a stopped run: the same command with `--resume`.
- Output: `results/protein/runs/NAME/` holds `config.json`, `metrics.jsonl`, `ckpt_<letters>.pt` and `last.pt`. The quick scoreboard runs inside the process at every checkpoint.

Score a checkpoint (full scoreboard, about 20-30 minutes, GPU). Do this only when no training is running, or with Walter's agreement:
```
nice -n 10 .venv/bin/python scripts/protein_scoreboard.py --model ckpt --ckpt results/protein/runs/NAME/last.pt
```
Add `--quick` for the quick scoreboard. Reference models: `--model esm2_8m`, `esm2_35m`, `random_deep`, `random_shallow`, `random_looped`. Reference results are in `results/protein/reference/*.json`.

Refresh the dashboard, then commit it by explicit path:
```
nice -n 10 .venv/bin/python scripts/protein_dashboard_export.py
git add docs/protein/visual/training.html docs/protein/visual/dashboard.json
```

## For the orchestrating session (read after a context reset)

- **State at the end of 2026-12-08 (read this first after a context reset).** Nothing is running and nothing is scheduled. All results, decisions and ideas are committed and pushed. Walter is discussing the three open decisions with fchow (PD-004 next experiment, PD-005 speed up training, PD-006 shared-machine setup) using `visual/snapshot.html` (claude.ai copy https://claude.ai/artifact/NUfsYbJ1zTRN2Hmc19VM4X). **Do not launch GPU work or apply the shared-machine setup until Walter decides.** Pages built this session, all in `docs/protein/visual/` and on GitHub Pages: `snapshot.html` (`scripts/protein_snapshot_export.py`, prose lives in the template), `results.html` (`protein_results_export.py`), `amino-acids-ours.html` (`protein_p0_ours.py`, `--page-only` rebuilds from json), `training.html` (`protein_dashboard_export.py`). claude.ai artifact slugs: dashboard 8c4a139b-6da9-4b38-a5a0-aa69d9eec57d, results 56e95003-62e4-48af-9d02-3cece28c5aed, our amino-acid map cffec376-dc9c-4364-aa90-3da28bddfcd3, snapshot adecf2f4-2967-46b3-9264-35641e2bd33c. Parked ideas in `ideas.md`: retrieval / MSA, strong lottery tickets with loops, ways to improve the models (speed, distillation, UniRef90 sampling, ...), DNA-level modeling (out of scope). Where ESM-2 sits among protein models: `prior-art/protein-models.md` (from memory, unverified). Claude's recommendation on the table: speed first (PD-005), then a third seed (PD-004 A), then choose between more loop passes (B) and distillation (F).
- **Watcher: stopped** (2026-12-08 15:45 EST, P2b done and written up). The dashboard auto-refresh loop exited on its own when training ended. No scheduled check-ins remain.
- **Staged, waiting for Walter's go after P2b:** the multi-person setup with fchow, `docs/proposals/2026-12-08-collaboration.md` (also listed in `docs/housekeeping.md`). Onboarding page for fchow: https://claude.ai/artifact/Xvg3GEyQNyx8qpyEpsDFK5. Walter must first run `sudo usermod -aG shareddata walter` and add fchow on GitHub. GPU rule Walter chose: no overlap with the other person's running jobs; a free GPU may be fully used.
- **Open questions for Walter:** the extra deep 6x1 rerun at 2.5B in P2b was my call (fair learning-rate schedule); training-loss charts were zoomed/smoothed at his request; the legend swatch fix is unverified in a browser.
- **How P1 runs:** one Sonnet sub-agent per task, in the background, told to read `CLAUDE.md`, the spec and only its own task's section of the build plan. Then review its work against the plan, commit what is reviewed, and dispatch the next task. Order: 3 → 4 and 5 in parallel → 6 → 7 → 8. Agents stage files by explicit path, because two can commit at once.
- **If a sub-agent is stopped** (this happens when Walter sends a message mid-task): check `git status` for its partial work, then dispatch a new agent that continues from it.
- **Walter's standing instructions (2026-12-07):** make decisions to keep things going. Commit and push the latest updates each check-in (not an agent's half-finished code). HTML pages go in the repo and on GitHub Pages, and are published as claude.ai artifacts. Stop and leave a note here only if a sanity gate fails, a test can only pass by weakening it, or a permission block stops a needed step.
- **Decisions already made tonight** are in `research-log.md#log-overnight-setup`.

## How to build P1
- Put code in `src/looptf/protein/`. Put scripts in `scripts/protein_*.py`. Put tests in `tests/test_protein_*.py`.
- Write the model to match ESM-2: pre-norm blocks, rotary positions, GELU feed-forward, final LayerNorm, ESM's letter-guessing head, token dropout (`token_dropout: true` in the HF config). Test: load `facebook/esm2_t6_8M_UR50D` weights into it and match HF `EsmForMaskedLM` logits.
- Support `n_blocks` and `n_loops` so deep = 6×1, shallow = 3×1, looped = 3×2.
- Use the ESM-2 tokenizer (33 tokens) for all models.
- Write data as one uint8 token file plus an offsets file under `data/protein/`. Read it memory-mapped.
- Write `metrics.jsonl`, `config.json` and checkpoints to `results/protein/runs/<run>/`.

## How to get the data
- Set `HF_HOME=/mnt/data/walter/huggingface`. ESM-2 8M and 35M are cached there.
- Secondary structure: `hf_hub_download('proteinea/secondary_structure_prediction', '<file>', repo_type='dataset')`. Files: `training_hhblits.csv`, `CB513.csv`, `TS115.csv`, `CASP12.csv`. Columns: `input`, `dssp3`, `dssp8`, `disorder`, `cb513_mask`. Check the meaning of `disorder` and `cb513_mask` before scoring.
- Contacts: `proteinea/contact_prediction` (`train.pickle` 570 MB, `valid.pickle`, `test.pickle`).
- Training sequences: `https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz` (9.2 GB, release of 2026-11-04).
- Held-out set: Swiss-Prot entries created after 2021-04-30, from the UniProt REST API.

## Rules for this project
- Run `scripts/lock.py show` before any GPU work. Register every GPU queue with `scripts/lock.py add`.
- Cap CPU work at 12 threads and run it with `nice -n 10`.
- Write a decision card in `decisions.md` before any run that changes what a result means or uses more than 30 GPU minutes.
- The quick scoreboard runs inside the training process at checkpoints. Do not start separate GPU evaluations while trainings run.
- Number protein hypotheses PH1, PH2… and decisions PD-001, PD-002…. Do not reuse numbers. A hypothesis is a claim that can be wrong. A number we simply measure is a question (Q1, Q2…), not a hypothesis.
- Read `docs/ui-guidelines.md` before any HTML page.

## Where things are

| what | file |
|---|---|
| Intent, status, results, file map | `README.md` |
| Brainstorm backlog, plus background: protein basics, data sources, ready-made models | `ideas.md` |
| Scoreboard, logging, steps | `plan.md` |
| P1 design / step-by-step build plan | `plans/specs/2026-12-07-p1-scoreboard.md`, `plans/impl/2026-12-07-p1-scoreboard.md` |
| The hypothesis (PH1) and the questions we measure | `hypotheses.md` |
| Decision cards PD-001… | `decisions.md` |
| Reasoning and results in time order | `research-log.md` |
| Status snapshots | entries in `research-log.md` (older: `history/status-log.md`) |
| ESM-2 reference note (partial: the paper itself was not readable) | `prior-art/esm2.md` |
| P0 script / page | `scripts/protein_p0.py`, `visual/p0-amino-acids.html` |
