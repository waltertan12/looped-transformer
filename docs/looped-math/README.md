# Looped math: do looped transformers add reasoning depth?

**Intent.** Find out, with evidence, whether running the same transformer layers several times
(a looped transformer) adds reasoning depth. Goal: a mini paper with an evidence-backed opinion.

**How.** Tiny transformers trained from scratch on synthetic nested PEMDAS arithmetic, where the
number of reasoning steps (depth) and the number size are separate, exact dials. Three models:
shallow 2×1 (4.4M), looped 2×8 (4.4M, 8 passes), deep 16×1 (19M, same compute as looped).

**Status.** Active. Current question: H16, do wider blocks fix number size (D-015)? What is
running now: `HANDOFF.md`. Main results so far: `hypotheses.md` (Done table).

## Files

| file | holds |
|---|---|
| `HANDOFF.md` | start here: what is running, how to resume, next actions |
| `hypotheses.md` | every hypothesis, its test and verdict |
| `plan.md` | next steps with decision rules written before the results |
| `decisions.md` | decision cards D-001 onward |
| `ideas.md` | idea backlog |
| `research-log.md` | reasoning and results in time order, from 22 Nov 2026 |
| `history/status-log.md` | status snapshots up to 2026-12-07 (newer ones are in `research-log.md`) |
| `results/` | `bal.md` (D-007/D-010), `grid.md` (first grid), `ops.md` (H13/H14), `tags.md` (H18), `h19.md` (H19 probes) |
| `plans/specs/`, `plans/impl/` | experiment designs (human) and build plans (agent), from the superpowers skills |
| `prior-art/related-work.md` | the closest papers, compared with our results |
| `history/` | how the direction changed; `qwen-retrofit/` is the first, stopped approach |

Visual pages live in `docs/visual/` (results page, attention viewer, training curves) and are
published as claude.ai artifacts. Links are in `HANDOFF.md`.

## Code and data (not under docs/)

Code `src/looptf/toy/`, scripts `scripts/arith_*.sh` and friends, tests `tests/test_toy_*.py`.
Run outputs `results/toy/`, checkpoints `checkpoints/toy/`, data `data/` (all gitignored).

## The task

Problems are written as characters and answered one character at a time, ending with `#`:

```
7*8=56#
(8-3)*(4-6)+7=-3#
352+47=399#
```

Two independent difficulty dials: **depth** (operations that must happen in sequence) and
**number size** (digits in the inputs and answer). Answers are exact integers, unbounded.

## Reproduce (moved here from the root README on 2026-12-08)

```bash
# Build the frozen datasets (deterministic) and check every answer independently
.venv/bin/python scripts/build_data.py --which nested_bal --out data     # ~6 min, 2.6 GB
.venv/bin/python scripts/verify_data.py --root data/nested_bal
.venv/bin/python scripts/build_ops.py --kind add --out data/nested_add  # test-only sets
.venv/bin/python scripts/build_ops.py --kind sub --out data/nested_sub

# Train one model (looped 2x8, place-value tags, 120k steps)
.venv/bin/python -m looptf.toy.train --name long/c2k8-s0 --data data/nested_bal --place_emb \
  --n_core 2 --train_loops 8 --train_depth 1-8 --lr 3e-4 --steps 120000 --seed 0

# The main experiment: shallow / looped / deep x 2 seeds
scripts/arith_long.sh "--place_emb"

# Score saved models on the add-only / sub-only sets, then write the report
scripts/eval_ops.sh && .venv/bin/python scripts/ops_report.py --out docs/looped-math/results/ops.md

.venv/bin/python -m pytest tests -q -k toy
```

Each run writes `results/toy/<name>/` (config, training log, per-example correctness) and a
checkpoint in `checkpoints/toy/`.

## Known path debt

Some report scripts still write to the old flat docs paths, and `docs/visual/` has not moved yet.
Details and fixes: `../housekeeping.md`. Until then, pass `--out docs/looped-math/results/<name>.md`
to the report scripts.
