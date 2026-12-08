# Status log

_Archived 2026-12-07. This file holds every status snapshot written before that date, unchanged. New snapshots go into `HANDOFF.md` (the current state) and as "Status snapshot" entries in `research-log.md` (the history). Walter chose this on 2026-12-07 to remove overlap between status, handoff and log._

Structured snapshots of where the project is. Newest first. Written with the `status-update`
skill (`.claude/skills/status-update/SKILL.md`); the research log (`research-log.md`) holds
the reasoning, this file holds the state.

---

## 2026-12-07 12:30 EST

**Aim.** H27 / D-017: does carry practice inside nested problems help there?

**Done**
- 6 runs. Nested carry problems +0.02 (shallow), +0.03 (looped), +0.02 (deep) over one-step practice. Not supported,
  not loop-specific. Other measures drop 0.01–0.05. Log `#log-h27`. Curves page updated.

**Doing.** Nothing. GPU idle.

**Next decisions.** Width test on `nested_carry50`, fresh set, 2 seeds (card needed, Walter to approve).

---

## 2026-12-07 03:00 EST

**Aim.** Close H26 / D-016 and publish the results page once.

**Done**
- H26: 14 runs. Carry exact +0.44 / +0.32 / +0.42 (shallow / looped / deep), depths 1–8 unchanged. Rule 2 supported,
  rule 3 not met (looped gains least). Nested problems +0.01–0.04 only. Research log `#log-h26`.
- Results page filled and republished (H22, H23, H26 in one update), committed and pushed.

**Doing.** Nothing. GPU idle.

**Blocked / problems.** Carry measure noisy at baseline: shallow 0% seeds score 0.23 and 0.44.

**Next decisions.** Walter reviews H26. Options: carry practice inside nested problems, H16 seed 1, H9.

---

## 2026-12-07 00:00 EST

**Aim.** Number errors: are they carries, and does carry-heavy data fix them (H26 / D-016)? Plus H22 and H23 probes.

**Done**
- Carry probe: carry slips are 48–69% of first wrong digits. H22: state drifts, pass 8 is a trained stop. H23: state
  predicts failure (AUC 0.94–0.95), mostly before the core. All in the research log.
- UI guidelines adopted, four pages restyled and pushed.
- H26 pilot: shallow carry-problem exact 0.23 / 0.47 / 0.64 / 0.76 at 0 / 10 / 25 / 50%. Share 50 chosen.

**Doing.** H26 main runs (12), `scripts/arith_carry.sh`, done about 03:00–03:30.

**Blocked / problems.** Rerun shallow baseline scores 0.23 on carry problems against 0.36 for the older run of the
same recipe. The metric may be noisy between runs.

**Next decisions.** Walter reviews H26 and the D-016 design. Results page goes out once, after H26 (HANDOFF step list).

---

## 2026-11-24 15:30 EST

**Aim.** H16 / D-015: do wider models change the looped-vs-deep picture? 9 runs (shallow, looped, deep x width 256/384/512), one seed, paused at 40k of 120k steps.

**Done**
- All 9 runs reached the 40k pause and have `@40k.pt` snapshots. The deep 512 run needed a second restart after an out-of-memory crash (finished at acc 0.354 train, step 40000).
- Not yet scored against the D-015 rules (`scripts/wide_report.py 40k`, `scripts/wide_ops.sh 40k`).

**Doing.** Nothing is training; GPU is idle (0%, 15 MiB). It has been idle since about 13:45.

**Blocked / problems.** `scripts/arith_wide_chain.sh` (pid 630224, log empty) is stuck in its wait loop. Its `pgrep -f "pause_at 40000"` matches the old launcher shell (pid 630222), whose command line contains that text, so it thinks a 40k run is still going. Cost: about 1.75 h of GPU lost so far, and the 80k ETA (21:00) and 120k ETA (00:30) in the handoff are now late.

**Update 15:35.** Walter said go: killed 630222, chain resumed both 512 runs to 80k at 15:29 (step 40200, no errors). One add/sub scoring job failed (`c2k8-w512-s0@40k-sub`), rerun later with the GPU free.

**Next decisions**
1. (Done 15:29) Kill the stale launcher shell 630222 so the chain proceeds (scores add/sub at 40k, then resumes to 80k). Recommended. Needs a yes from Walter, since it is not a process from this session.
2. Fix the pgrep pattern in the chain script so it cannot match itself again.

## 2026-11-22 21:45 EST

**Done:** D-011 place-value screen (4 runs). Looped 2×8 + tags (normal order) vs no tags: big
answers +0.055, small +0.006, multi-digit inputs +0.035 → tags adopted. Reversed + tags loses
−0.110 on 1-digit-input problems → normal order kept. Shallow barely uses the tags; looped does.
**Running:** D-012 long probe set (6 runs, 120k steps, 2 seeds, tags on), launched 21:40, done
~03:30–04:00. **Next:** D-012 report with seed spread → update visual page.
**Risk:** big answers are still at 0.26 at best; tags help a little and don't fix number size.

## 2026-11-22 19:57 EST

**Aim.** Unchanged (see 18:30): stage 2, does looping add reasoning depth.

**Done** (since 18:30)
- Sliced the D-007 probe-set results by depth × answer size × input size and published a
  visual report: https://claude.ai/artifact/BBw1f6Y9HGTgb75UBM1Nfj (source:
  `docs/visual/loop-depth-results.html`). New slices beyond 18:30:
  - Depth 1 → 8, 1-digit answers: shallow loses 0.53, looped 0.26, deep 0.28.
  - Deep − looped gain is concentrated on 3-digit answers at depths 3–6 (+0.08 to +0.30);
    near zero on 1–2 digit answers. Looped − shallow gain is on 1–2 digit answers, growing
    with depth.
  - Fixed-8-loop model at other test-time loop counts: ≤ 0.11 on small answers (vs 0.78 at
    8 loops, depth 4). Extra test-time loops need random-loop training.
  - Depth 1, 3-digit inputs (`639*53`): ≤ ~0.38 for every model on any answer size.

**Doing.** Nothing; GPU idle.

**Blocked / problems.** Same as 18:30 (big-number arithmetic; one seed).

**Next decisions.** D-011 (place-value embeddings; recommended option b, 4 runs ≈ 1.6 h), then a
second seed.

---

## 2026-11-22 18:30 EST

**Aim.** Stage 2: does looping add reasoning depth? Separate "many steps" from "big numbers",
then test whether a looped model matches a deeper one with fewer weights. Plan and decision
rules: `docs/looped-math/plan.md`.

**Done** (since 14:15)
- Grid seed 0 finished (`docs/looped-math/results/grid.md`): at depth 3, looped 2×8 (4.4M) 0.86 vs
  deep 16×1 (19M) 0.88; errors dominated by answer size, not depth.
- Built `data/nested_bal` (2.6 GB): balanced answer sizes, multi-digit inputs at depth 1–3,
  ~1,000 test problems per (depth × input size × answer size) cell, zero overlap.
- Workflow: decision cards (`docs/looped-math/decisions.md`, D-001…D-011), plan with pre-registered rules,
  glossary (plain + agent), pre-launch checklist; place-value embeddings implemented (off).
- **D-007 probe set finished** (shallow / looped / deep × normal / reversed, mixed depths 1–8,
  seed 0; `docs/looped-math/results/bal.md`). Normal order, 1-digit inputs:

  | model | weights | small answers, depth 2–6 | big (3–5 digit), depth 2–6 | multi-digit inputs | 1-digit ans @ depth 8 / 10* / 13* |
  |---|---|---|---|---|---|
  | shallow 2×1 | 4.4M | 0.66 | 0.17 | 0.21 | 0.47 / 0.42 / 0.35 |
  | looped 2×8 | 4.4M | 0.82 | 0.20 | 0.28 | 0.74 / 0.62 / 0.44 |
  | deep 16×1 | 19.0M | 0.84 | 0.29 | 0.34 | 0.72 / 0.61 / 0.45 |

  (*never trained on.) **Looping matches depth, weights buy arithmetic:** on many-step
  problems the looped model equals the deep one with 4× fewer weights (and beats shallow by up
  to +0.27); on big answers the deep model's extra weights help (+0.09 over looped) and loops
  barely do (+0.03 over shallow).
- Digit order decided: reversed worse for all three on the primary metric → keep normal (D-007).

**Doing**
- Nothing on the GPU (idle). Waiting on D-011.

**Blocked / problems**
- Big-number arithmetic is the remaining bottleneck (3–5 digit answers ≤ 0.29 for every model).
- One seed for everything; the looped ≈ deep result needs a second seed before it's a claim.
- Small cost from balanced data on easy cases (depth 3, 2-digit answers 0.88 vs 0.94 on grid).

**Next decisions**
1. **D-011 (needs Walter):** place-value embeddings: (a) normal on probe set, 3 runs ≈ 1.3 h;
   (b) (a) + looped reversed, 4 runs ≈ 1.6 h (recommended); (c) both orders, 6 runs ≈ 2.5 h.
2. Second seed of the normal-order probe set (≈ 1 h) to confirm looped ≈ deep on depth.

---

## 2026-11-22 14:15 EST

**Aim.** Find the smallest setting where looping clearly helps. Stage 1: can a tiny transformer
learn arithmetic from scratch? Stage 2: does looping add reasoning depth: does a looped model
with fewer weights match a deeper one, and do extra loops solve longer problems? Stage 3
(later): does that carry over to middle-school algebra?

**Done**
- Qwen track (exp1–3) closed: retrofitting a loop onto pretrained Qwen3-0.6B didn't help.
  Lessons logged (opt-out dials, bf16 bug, no input injection, data didn't reward depth).
- From-scratch setup in `src/looptf/toy/`: tiny transformer with a loopable core and input
  injection; frozen datasets `data/nested` (2.3 GB, 20M problems) and `data/chain` (2.0 GB,
  7M); exact real-valued answers written as digits + `#`; zero test/train overlap at every
  depth; independent verifier passes; 52 tests pass.
- Learning-rate sweep: 3e-4 best or near-best for shallow, looped and deep.
- Mod-7 and generate-on-the-fly runs: superseded; showed a curriculum and lower lr are needed.

**Doing**
- Grid seed 0 (12 runs, ~75% through the first 6): core blocks {2,4,8,16} × loops, plus
  random-loop runs. Early read at depth 3 (unseen problems, at each run's training loops):

  | run | weights | eff. depth | depth 3 | depth 4 |
  |---|---|---|---|---|
  | 16×1 deep | 19.0M | 16 | 0.83 | 0.07 |
  | 2×8 looped | 4.4M | 16 | 0.81 | 0.12 |
  | 4×4 looped | 6.5M | 16 | 0.81 | 0.10 |
  | 8×2 looped | 10.7M | 16 | 0.78 | 0.09 |
  | 2×(1–8) random | 4.4M | ≤16 | 0.76 (best K) | 0.08 |
  | 4×(1–4) random | 6.5M | ≤16 | 0.74 (best K) | 0.06 |

  → On the depth-16 diagonal, the 4.4M looped model matches the 19M deep one. One seed;
  not yet final.

**Blocked / problems**
- **Curriculum stalls at depth 3 in every run.** No run reaches 90% exact match on depth-3
  training problems (they plateau ~0.85–0.9), so none ever trains on depth 4+. Depth ≥ 4
  scores (~0.1) therefore measure "never-seen depth", not looping. The grid can only compare
  models at depth ≤ 3 this round.
- Fixed-loop models only work at their training loop count (e.g. 2×8 scores ~0 at K=4);
  random-loop models are stable across K, but extra loops don't help yet (flat at depth 3).

**Next decisions**
1. Let the remaining 6 grid cells finish (~1.5 h) so the depth-3 comparison is complete, or
   stop now and fix the curriculum first.
2. Curriculum fix: lower the threshold (e.g. 0.8) or advance after a plateau; then rerun the
   grid so models actually train on depths 4–8.
3. Check `per_example.npz` at the end: are depth-3 failures the big-number problems
   (answer length) rather than step count?
