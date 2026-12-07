# Handoff: read this first in a new session

_Rewritten 2026-12-07 00:00 EST (H26 chain running, results page pending). Update it whenever the running state changes.
Older updates are in `status.md` and the git history._

## What this project is
Walter (software engineer, newer to ML research) is testing whether **looped transformers**
(the same layers run several times) add reasoning depth. Goal: a **mini paper** with an
evidence-backed opinion about loops. One RTX 5090 (32 GB, 450 W cap) at home.
Tiny transformers trained from scratch on synthetic PEMDAS arithmetic (`src/looptf/toy/`).
The first approach (Qwen retrofit) is stopped: `history/qwen-retrofit/`.

## Running now: H26 / D-016 carry-data chain (started 2026-12-06 23:04, done about 03:00–03:30 on 7 Dec)
- Script `scripts/arith_carry.sh` (pid in `scripts/lock.py show`, name `h26-carry`). Log `results/toy/carry/chain.log`.
  Scores (CPU, `scripts/carry_eval.py`) append to `results/toy/carry/scores.log` and `results/toy/carry/scores.json`.
- Pilot done: shallow at 0 / 10 / 25 / 50% carry-heavy depth-1 rows, seed 0. Carry-problem exact
  0.23 / 0.47 / 0.64 / 0.76, depths 1–8 guard not hurt. Chain chose share 50 (`results/toy/carry/share.txt`).
- Main stages run: looped + deep at 0 and 50, seed 0. Shallow at 0 and 50, seed 1. Looped + deep at 0 and 50, seed 1.
  Run names `carry/<c2k1|c2k8|c16k1>-c<0|50>-s<0|1>`. The chain is resumable: rerun the script, finished runs are skipped.
- **Flag:** the rerun shallow baseline (`carry/c2k1-c0-s0`) scores 0.23 on carry problems. The older run with the same recipe
  (`bal/c2k1-normal-s0`) scores 0.36. The carry metric may swing a lot between runs. Check the seed-1 baselines.

## When the chain finishes (Claude, in this order)
1. Check `chain.log` ends with `all done` and has no `FAILED` or `SCORE FAILED`. Check that `scores.json` has all 16 runs
   (4 pilot + 12 main). Score any missing one with `scripts/carry_eval.py <run> ...` (CPU, safe).
2. Apply the D-016 rules (in `decisions.md`): mean over seeds 0 and 1 of (c50 − c0) on `carry_exact` for looped and deep
   (both ≥ +0.05 → supported) and on `d1_8` (drop ≤ 0.02). Loop-specific: looped gain − shallow gain ≥ +0.03.
   Report `slip_share`, `multi`, `big`, `d8` too. Write `research-log.md#log-h26`, the H26 row in `hypotheses.md`
   (move to Done), the D-016 outcome, and a status snapshot.
3. Finish the results page. `docs/visual/loop-depth-results.html` is edited but **not committed** (it has TODO
   placeholders, and docs/ is the public site). Backup: `results/drafts/loop-depth-results.draft-2026-12-07.html`.
   Fill every `TODO-` marker (`grep -n TODO docs/visual/loop-depth-results.html`): TODO-ANSWER (headline end),
   TODO-H26-ROW (summary row; also change its pill), TODO-H26 and TODO-H26-MEANING (section f8 "More carry problems
   in training"), TODO-H26-RUNS-ROW (runs table), TODO-NEXT-NUMBERS and TODO-NEXT-NUMBERS-DETAIL (roadmap).
   Follow `docs/ui-guidelines.md`. Check JS still parses only if scripts were touched (they were not).
4. Publish once: copy the page to the scratchpad as `index.html` (publish_files refuses repo paths), republish to
   artifact slug `52821c26-6b97-4d21-996b-d78f952fe2fa` (https://claude.ai/artifact/BBw1f6Y9HGTgb75UBM1Nfj) with the
   live version from get_artifact. Then commit and push the page. Walter asked for one update covering H22, H23 and H26.
5. Optionally add the H26 runs to the training curves page (`scripts/curves_export.py` needs a "carry" group).

## Done this session (6–7 Dec)
- UI pass on all four pages (gist "LLM UI Smells"), rules in `docs/ui-guidelines.md`, linked from `CLAUDE.md`.
  Text runs to the column edge (no 68ch caps, no balanced headings). Protein page template updated to match.
- Carry probe (`scripts/probe_carries.py`, `research-log.md#log-carry-probe`): carry slips are 48–69% of first wrong
  digits, but the state usually holds the right carry at the slip. Rule said H26 goes ahead.
- H22 (`scripts/h22_settle.py`, `#log-h22`): drifts. Pass 8 is a trained stop. Possible 2-step cycle after pass 8.
- H23 (`scripts/h23_knows.py`, `#log-h23`): the state predicts failure (AUC 0.94–0.95), mostly already before the core.
- Lottery tickets: discussed, not logged. Cheap test if wanted: magnitude-prune looped vs deep at 50 / 70 / 90%, no
  retraining, see which breaks first (shared weights are used 8 times, so looped may break sooner).

## Next, waiting for Walter
1. Review H26 and the D-016 design (Claude chose the details: 40k recipe, share pick rule, rerun baselines).
2. Seed 1 for H16, looped and deep at widths 256 and 512 (4 runs, about 8 GPU hours). Needs a card.
3. H9 (variable loop count). H22 says it must train at several loop counts. H23 says a stop signal is readable.

## Where things are

| what | file |
|---|---|
| Code on GitHub (public, branch `main`) | https://github.com/waltertan12/looped-transformer |
| Public docs site (GitHub Pages from `main:/docs`, updates on push) | https://waltertan12.github.io/looped-transformer/ |
| Forward plan, with decision rules written **before** results | `docs/looped-math/plan.md` |
| Hypotheses (status + Walter's ranking) | `docs/looped-math/hypotheses.md` |
| Idea backlog (short / medium / long) | `docs/looped-math/ideas.md` |
| Closest papers, compared with ours | `docs/looped-math/prior-art/related-work.md` |
| Every decision (cards D-001…D-015), who made it, outcome | `docs/looped-math/decisions.md` |
| Reasoning and results, chronological | `docs/looped-math/research-log.md` |
| State snapshots (newest first) | `docs/looped-math/status.md` |
| Glossary: plain (for Walter) / terse (for agents) | `docs/glossary.md`, `docs/glossary-agent.md` |
| Visual results page (claude.ai artifact, private to Walter; republish to keep the URL) | https://claude.ai/artifact/BBw1f6Y9HGTgb75UBM1Nfj, source `docs/visual/loop-depth-results.html` |
| Attention viewer (artifact, private; publish from a scratchpad copy with `attn/*.json` as files) | https://claude.ai/artifact/BrSUsELtTfMcQZrj6rLxbp, source `docs/visual/attention.html`, data `scripts/attn_export.py` |
| Training curves page (artifact, private) | https://claude.ai/artifact/3gsN2gCjago7zG2AQs1eFA, source `docs/visual/training-curves.html`, data `scripts/curves_export.py` and `scripts/breakdown_export.py` (add/sub scores: `scripts/wide_ops.sh 40k|80k|120k`) → `docs/visual/curves/` (re-run to refresh H16). Local only: the JSON is gitignored |
| Skills | `.claude/skills/status-update`, `.claude/skills/decision-brief` (has a pre-launch checklist) |
| Working rules | `CLAUDE.md`. How the docs work: `docs/README.md` |

## Main results (full list in `hypotheses.md`)
Shallow 2×1 (4.4M), looped 2×8 (4.4M, 8 passes), deep 16×1 (19M, same compute as looped).
120k steps, 2 seeds, place-value tags, normal answer order (D-012).
- **Loops buy steps:** looped beats shallow by +0.11 (depth 4) to +0.25 (depth 8) and matches
  deep within ±0.03, also past training depth (13).
- **Weights buy number size:** deep beats looped by +0.05…+0.15 on big numbers, with or without `*` (H13).
- **Operator mix doesn't matter** at fixed depth and number size (H14).
- **Tags break longer numbers** (H18): the random tag offset turns nonsense into near-misses
  (`results/tags.md`). Exact 4-digit accuracy is still ~0.
- **H19 not shown:** probes read only levels 1–3; no one-level-per-pass staircase (`results/h19.md`).
- Fixed-K models fail at other loop counts. Reversed order: fails the rule, helps only deep.
- **H16 so far (one seed, unfinished):** held-out accuracy at 78k, looped vs deep: width 256
  0.328 vs 0.419, 384 0.358 vs 0.414, 512 0.435 vs 0.431. Looped closes the gap as width grows.
- **Carries (6 Dec probe):** most number errors are carry slips, yet the state usually holds the right carry.
- **H22:** the looped state never settles. Pass 8 is a trained stop. **H23:** the state predicts failure, mostly from the prompt.
- Prior work: Saunshi et al. ICLR 2025, McLeish et al. NeurIPS 2024 (`prior-art/related-work.md`).

## Next actions after H16, in order
1. **Walter decides:** adopt `--tag_offset 8` as the tag default? (The D-014 rule says "approximate
   only, don't adopt", but offset matches plain tags in range and fixes out-of-range nonsense.)
   If yes: card for the long probe set with it (`scripts/arith_long_arm.sh "--place_emb --tag_offset 8" offset`).
2. (In progress 7 Dec, see "When the chain finishes") Update the results page with H19, H18 and H16. Style: what / why / result / meaning, no semicolons, no H-codes in the body.
3. Then H9 (variable loop count, plan step 5).

## Practical notes
- Run Python as `/mnt/data/walter/loop-transformer/.venv/bin/python`. Tests: `pytest tests -q -k toy`.
- **Leave CPU headroom** for ssh and other work (Walter, 2026-11-23; not a strict half): cap CPU-heavy
  analysis (`threadpoolctl` + `torch.set_num_threads`, e.g. `--threads 6`–`12` of 24) and `nice -n 10`.
  sklearn/numpy otherwise grab every core.
- Run at most **2 trainings at a time**, each with `--mem_fraction 0.4`. GPU at ~94% use is normal.
- Don't use `pkill -f <pattern>`: it kills the calling shell. Get PIDs from
  `nvidia-smi --query-compute-apps=pid --format=csv,noheader` or `ps -eo pid,args | grep "[p]attern"`.
- `rm -rf` on globbed paths is blocked by a safety check; move things to `results/toy/stopped/` instead.
- Headless Firefox screenshots hang on this machine; there's no node/playwright. Publish without a preview.
- `results/`, `checkpoints/`, `data/` are gitignored. Data rebuilds deterministically:
  `scripts/build_data.py --which nested_bal --out data` (~6 min), verify with `scripts/verify_data.py`.
- Push after committing: `git push` (origin = GitHub, SSH). Commit docs/code changes as you go; end commit messages with the attribution line in use.
