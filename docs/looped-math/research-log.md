# Research log

How I'm thinking about this project, in my own words where possible. Each entry records the
reasoning at the time, so it can be explained and revisited later.

Entries from 22 Nov 2026 on (the from-scratch arithmetic models). The earlier Qwen retrofit
entries are in `history/qwen-retrofit/log-2026-11-21.md`.

---

## 2026-11-22 — New direction: tiny models from scratch, staged goals

**My thinking.** Reset to the smallest problem that can answer the question, then climb:
1. **Can I build an arithmetic model at all?** A tiny transformer (~4–20M params) trained
   from scratch on mod-10 PEMDAS expressions, answering directly (no written-out steps).
2. **Does looping help on long step chains?** Train on depth ≤ 8, test on depth 9–16. Does
   a looped model match a deeper one with fewer weights, and do extra loops at test time solve
   deeper problems?
3. **Do "steps" give it the power to do algebra?** Middle-school algebra (e.g. solve
   `3x+5=20`). This is a change of goal, not just more of the same: algebra needs undoing
   operations and choosing what to do next, not only evaluating left to right. It may need a
   new model or tokenizer (variables, `=` on both sides), but the data can still be
   generated and checked automatically.

Each stage only starts if the one before says yes. This is the step-wise path from
"can it compute" to "does looping add reasoning power".

**Why small.** It's a wind tunnel, not a plane: minutes per run, a clean ~10% → ~100%
signal instead of ±0.03 benchmark noise, and the design rules learned (input injection,
random loop counts, test-time extra loops) carry back to Qwen later.

**Setup (stage 1–2).** Code in `src/looptf/toy/`: `data.py` (generator: exact op count and
exact depth, minimal PEMDAS parens, answer mod 10), `model.py` (prelude / looped core with
concat input injection / coda, RoPE, fp32 weights + bf16 compute), `train.py`. Depth, not
length, is the controlled variable, so train and test cover the same range of lengths.
Comparison: shallow (4 layers), looped (same 4.3M params, core run 1–8× in training), deep
(19M params, 18 layers).

---

## 2026-11-22 — Arithmetic stage, first runs (mod 7, generated on the fly)

**Setup.** Mod-7 PEMDAS (digits 1–6, answer 0–6, chance ≈ 0.14), single answer token read at
'='. Shallow = 4 layers (4.3M); looped = same weights, core run 1–8×; deep18 = 18 layers (19M).

**Without a curriculum, nothing learns past depth 2.** 20k steps on depths 1–8 mixed:
shallow 1.00 / 0.69 / chance from depth 3; looped 1.00 / 0.22 / chance. Most of each batch was
unlearnable, so no foothold.

**With a depth curriculum** (start at depth ≤ 2, add a level at 90% on the top depth):

| run (lr) | depth 2 mastered | depth 3 mastered | stopped at |
|---|---|---|---|
| shallow (1e-3) | 6,000 | never (0.61 at 40k) | 40k |
| looped 1–8 (1e-3) | 5,000 | never (0.29 at 31k; same at every K) | 40k |
| deep18 (1e-3) | not by 14.4k | — | stopped |
| looped fixed K=4 (1e-3) | 6,250 | not by 16k | stopped |
| **looped 1–8 (3e-4)** | **3,500** | **12,250** | stopped at 15k, on depth 4 |

**Read.** The learning rate was likely the main blocker, not depth: at 1e-3 even the 18-layer
deep model could not master depth 2, a classic sign of lr too high for a deep net (a looped
model at K=8 is ~20 layers deep). One seed, so to be confirmed. At lr 1e-3, the looped model
scored identically at every K, i.e. it was not using its extra passes.

**Why stopped.** Switched away from mod 7: answers that aren't normal arithmetic are hard to
read and reason about. Next datasets use real values.

## 2026-11-22 — Switch to real values

**My thinking.** Mod 7 is weird. Just use the real result: we're training the model to
actually do math, so large answers are fair. (Considered a ±1000 bound; decided against it.)

**Design.** Exact integer answers, no bound and no modulus. Leaves 1–9 (no 0). Measured answer
sizes: nested median 4 chars, max 10; chain-16 median 6, max 12. Answers are written digit by
digit with a stop token (`(8-3)*(4-6)+7=-3#`), so the output layer stays the vocabulary size
(46) rather than one class per number. Scored by exact match on the whole answer
(teacher-forced argmax at every answer position, which equals greedy decoding). Chance is ~0,
so the signal is cleaner than mod 7's 1/7 floor. Dropped the "deepest step must matter" check:
without mod 7 and zeros, shortcuts are rare. Train all models at lr 3e-4 on the frozen data.

---

## 2026-11-22 — Review fixes and learning-rate sweep, before the grid

**Review fixes.** (1) Depth 1–2 test problems all appeared in training (only 243 distinct
depth-1 problems). Now 20% of the distinct depth-1/2 problems are held out of training and the
test set uses only those: depth 1 tests 49 unseen problems, depth 2 tests 1,000; overlap is 0
at every depth. (2) Scoring uses all 1,000 test problems per depth. (3) Every test problem's
result is saved (`per_example.npz`) so accuracy can be split by answer length ("too many
steps" vs "numbers too big"). (4) Checked: hidden state stays stable over 16 passes at init;
all depth-16 cells (2×8, 4×4, 8×2, 16×1) cost ~31 ms/step, so the diagonal is compute-matched.

**LR sweep** (10k steps, curriculum, test accuracy on unseen depth-3 problems):

| model | 1e-4 | 3e-4 | 1e-3 |
|---|---|---|---|
| 2×1 shallow (4.4M) | 0.32 | **0.35** | 0.30 |
| 2×8 looped (4.4M) | 0.37 | **0.57** | 0.62 |
| 16×1 deep (19M) | 0.48 | **0.61** | 0.51 |

3e-4 is best or near-best everywhere, so the grid uses 3e-4 for all. Early hint (one seed,
short): the looped 4.4M model matches the 19M deep one at depth 3, and both beat shallow.

**Grid launched** (seed 0): core ∈ {2,4,8,16} × fixed loops (effective depth ≤ 16), plus
random-K runs 2×(1–8) and 4×(1–4). 40k steps, lr 3e-4, `data/nested`. Script:
`scripts/arith_grid.sh`; report: `scripts/arith_report.py` → `docs/looped-math/results/grid.md`.

---

<a id="log-grid"></a>

## 2026-11-22 — Grid results, seed 0 (curriculum, real-valued nested data)

Full tables: `docs/looped-math/results/grid.md`. Depth-3 test accuracy (unseen problems, 1,000 per
depth, ±0.02 at 95%), at each run's training loop count:

| core \ loops | ×1 | ×2 | ×4 | ×8 |
|---|---|---|---|---|
| 2 (4.4M) | 0.80 | 0.84 | 0.86 | 0.86 |
| 4 (6.4M) | 0.83 | 0.86 | 0.88 | |
| 8 (10.6M) | 0.81 | 0.88 | | |
| 16 (19.0M) | 0.88 | | | |

- **Same weights, more loops helps:** 2-core 0.80 → 0.86, saturating after ~4 loops.
- **Same compute, fewer weights is about as good:** effective depth 16: 2×8 0.86 vs 4×4 / 8×2 /
  16×1 0.88. Looped gets within ~0.02 of deep with 4× fewer weights. One seed.
- **Number size dominates errors:** depth 3, deep model: 1-digit answers 0.99, 2-digit 0.95,
  3-digit 0.75, 4-digit 0.40. The curriculum "stall at depth 3" was mostly big answers, which
  were only ~1% of training at depth ≤ 3.
- **Random loop counts hurt at this scale:** 2×(1–8) 0.83, 4×(1–4) 0.79; slower to master
  depth 2 (~7.5k vs ~5k steps). Fixed-K models only work at their training K.
- **Depth 4+ uninterpretable:** most runs reached depth 4 only in the last ~5k steps.
- Bug: checkpoints for these 12 runs weren't saved (subdirectory not created); fixed.

**Read.** First positive looping result: looping buys depth without weights, but the gain is
small because this task's bottleneck is mental arithmetic on big numbers, not step count.
Next: separate the two (D-007 digit order, D-008 balanced answer sizes + input-size dial),
mixed-depth training (D-006).

---

## 2026-11-22 — Separating "big numbers" from "many steps"

**Problem.** The grid showed errors are driven by answer size more than depth. In this data
big answers only appear with depth (depth 1 maxes out at 81), and were rare in training
(4-digit ≈ 1% of the depth ≤ 3 mix). So the loop's effect on depth is hidden behind a
number-size problem.

**Decisions.**
- D-006 (Walter): no curriculum gate. Train on depths 1–8 mixed; judge per-depth test accuracy
  with 95% confidence intervals.
- D-008 (Walter): new dataset `data/nested_bal`: balanced answer sizes, multi-digit inputs at
  depth 1–3 (`347*28`) as a separate difficulty dial, test cells of up to 1,000 per
  (input size × answer size).
- D-007 (open): answers written normal (`258`) or reversed (`852`). Both are next-digit
  prediction, but in normal order the first digit needs every carry worked out in advance
  (mental arithmetic, no paper); reversed lets each digit be a small local step, with written
  digits acting as scratch paper. Plan: run both.

**Related work (checked 2026-11-22).**
- Lee et al., *Teaching Arithmetic to Small Transformers* (ICLR 2024,
  https://arxiv.org/abs/2307.03381): reversed output significantly improves small-transformer
  arithmetic, because normal order makes the model emit the most significant digit before the
  sum is known.
- McLeish et al., *Transformers Can Do Arithmetic with the Right Embeddings* (NeurIPS 2024,
  https://arxiv.org/abs/2405.17399): arithmetic failures stem largely from losing track of each
  digit's position within a long number. "Abacus" embeddings (a digit's place within its
  number) let 20-digit training generalize to 120 digits. They used **looped transformers with
  input injection** (our design); adding those raised out-of-distribution accuracy from 92.9%
  to 99.1%.
- Large math LLMs (Qwen-Math, DeepSeekMath) solve arithmetic by writing their working as text
  and calling tools, the visible-token alternative to looping; not the question here.

**Read.** These fixes target number representation; the loop targets step count. Borrowing
them removes the confound rather than replacing the loop. Model is d_model 256, 4 heads × 64.

---

## 2026-11-22 — D-007 wave 1: looped 2×8, normal vs reversed (balanced data, mixed depths)

**Rule check (pre-registered in plan.md).** Primary metric (1-digit inputs, 3–5 digit answers,
depths 2–6): normal 0.20, reversed 0.16 (−0.04; adopt needed ≥ +0.05). Small answers (1–2
digits, depths 2–6): normal 0.82, reversed 0.71 (−0.11; allowed ≥ −0.03). **Keep normal order**
for the looped model. One seed; shallow/deep pending. Contrary to Lee et al.; guess: their gain
relied on aligned digits in simple addition, which nested expressions lack. Reversal may only
help together with place-value embeddings (untested hypothesis).

**Clean depth effect, separated from number size** (looped, normal, 1-digit inputs):

| depth | 1-digit ans | 2-digit | 3-digit | 4-digit |
|---|---|---|---|---|
| 2 | 1.00 | 1.00 | 0.98 | |
| 3 | 0.99 | 0.88 | 0.47 | 0.23 |
| 4 | 0.90 | 0.66 | 0.22 | 0.05 |
| 6 | 0.84 | 0.54 | 0.15 | 0.04 |
| 8 | 0.74 | 0.39 | 0.12 | 0.03 |
| 10 (untrained) | 0.62 | 0.25 | 0.09 | 0.01 |
| 13 (untrained) | 0.44 | 0.09 | 0.03 | 0.01 |

- At fixed answer size, accuracy falls steadily with depth (step-count effect now visible).
- At fixed depth, accuracy collapses with answer size (number size still dominates).
- Graceful extrapolation past training depth on small answers (0.62 at depth 10).
- Like-for-like vs the grid: depth 3, 2-digit answers 0.88 vs 0.94; balanced data has fewer
  easy examples.
- 3-digit × 3-digit multiplication (depth 1): 0.17–0.32.

---

## 2026-11-22 — D-007 wave 2: shallow baseline. Looping buys depth, not arithmetic

Same 4.4M weights, normal order, 1-digit inputs (seed 0):

| answer size | depth | shallow 2×1 | looped 2×8 | loop gain |
|---|---|---|---|---|
| 1 digit | 4 | 0.74 | 0.90 | +0.16 |
| 1 digit | 6 | 0.58 | 0.84 | +0.26 |
| 1 digit | 8 | 0.47 | 0.74 | +0.27 |
| 1 digit | 10 (untrained) | 0.42 | 0.62 | +0.20 |
| 2 digits | 6 | 0.25 | 0.54 | +0.29 |
| 2 digits | 8 | 0.14 | 0.39 | +0.25 |
| 3–5 digits (depths 2–6) | | 0.17 | 0.20 | +0.03 |

**Read.** The clearest looping result so far: with the same weights, 8 passes add 16–29 points
on problems that need many steps but have small answers; the gain grows with depth to ~8 and
carries past the training depth. On big answers looping adds ~3 points. Loops buy sequential
depth, not arithmetic capacity: the project's hypothesis, visible now that the balanced data
separates the two. One seed; deep 16×1 (same compute, 4× weights) pending.

**Digit order settled:** reversed also hurts shallow (primary −0.04, small −0.08), so it is a
general effect, not loop-specific. Keep normal order (D-007).

---

## 2026-11-22 — D-007 wave 3: deep 16×1. Loops match depth; weights buy arithmetic

Normal order, 1-digit inputs, seed 0 (full tables: `docs/looped-math/results/bal.md`):

| model | weights | small ans, depth 2–6 | big (3–5d), depth 2–6 | multi-digit inputs | 1-digit ans @ depth 4 / 6 / 8 / 10 / 13 |
|---|---|---|---|---|---|
| shallow 2×1 | 4.4M | 0.66 | 0.17 | 0.21 | 0.74 / 0.58 / 0.47 / 0.42 / 0.35 |
| looped 2×8 | 4.4M | 0.82 | 0.20 | 0.28 | 0.90 / 0.84 / 0.74 / 0.62 / 0.44 |
| deep 16×1 | 19.0M | 0.84 | 0.29 | 0.34 | 0.91 / 0.83 / 0.72 / 0.61 / 0.45 |

**Read.** At equal compute, the looped model matches the deep one on many-step problems
(depth curves within ±0.02 at every depth, including untrained depths 10 and 13) with 4× fewer
weights. On big answers and multi-digit inputs, deep's extra weights help (+0.09 / +0.06 over
looped) while loops barely do (+0.03 over shallow). Interpretation: **loops supply sequential
depth; unique weights supply arithmetic capacity** (facts and procedures for big numbers). One
seed; needs confirmation. Reversed order: worse on the primary metric for all three (deep
0.22 vs 0.29), though deep-reversed is better on multi-digit inputs (0.40 vs 0.34) and depth 13
(0.52 vs 0.45): a hint that reversal + capacity interact, worth seeing under D-011.

---

## 2026-11-22 — D-011 screen, shallow pair: place-value tags

**Pre-registered rule (1-digit-input problems):** tags vs no tags (normal order): big answers
−0.01, small +0.02 → no clear effect, don't adopt. **Metric mistake (Claude):** with 1-digit
inputs every input digit is a "ones" digit, so the tags carry almost no information there; the
rule could not detect the effect it was testing. Should have used multi-digit inputs.

**Exploratory (found after the rule said no; needs a second seed):**

| shallow 2×1 | no tags, normal | no tags, rev | tags, normal | tags, rev |
|---|---|---|---|---|
| depth 1, 3-digit inputs (all) | 0.14 | 0.26 | 0.18 | **0.43** |
| … 3-digit answers | 0.38 | 0.28 | 0.42 | **0.89** |
| … 4-digit answers | 0.16 | 0.15 | 0.17 | **0.69** |
| depth 2, 2-digit inputs | 0.35 | 0.30 | **0.43** | 0.33 |
| depth 3, 2-digit inputs | 0.16 | 0.13 | 0.17 | 0.14 |

- Tags + reversed together nearly solve a single big multiplication (neither alone does): the
  pairing reported in the literature.
- Only for one step: at depth ≥ 2 reversed loses again; tags + normal is best at depth 2.
- Read: shallow can use tags on big inputs only for short problems; carrying big-number work
  through several steps is where the looped model should help (looped pair running).

**Rule amended before the looped results:** for D-011, multi-digit-input problems (depths 1–3,
by input size) are a co-primary metric with the same ≥ 0.05 bar.

---

<a id="log-tags"></a>

## 2026-11-22 — D-011 screen, looped pair: tags on, normal order (→ D-012 launched)

Looped 2×8 at K=8, seed 0, 40k steps. Differences with 95% bootstrap intervals (test-set noise
only; seed noise still unmeasured).

| looped 2×8 | no tags | tags, normal | tags, rev |
|---|---|---|---|
| big answers (3–5 d), 1-digit inputs, depths 2–6 | 0.20 | **0.26** | 0.17 |
| small answers (1–2 d), 1-digit inputs, depths 2–6 | 0.82 | **0.83** | 0.77 |
| all 1-digit-input problems, depths 1–3 | 0.79 | **0.85** | 0.74 |
| multi-digit-input problems, depths 1–3 | 0.28 | 0.31 | **0.35** |
| depth 1, 3-digit inputs | 0.16 | 0.19 | **0.48** |
| depth 2, 2-digit inputs | 0.46 | **0.53** | 0.45 |
| 1-digit answers, depth 13 | 0.44 | **0.51** | 0.50 |

- **Tags, normal vs no tags:** big +0.055 [+0.044, +0.065], small +0.006, multi-digit inputs
  +0.035 [+0.028, +0.043]. Passes the pre-registered rule (≥ 0.05 big, ≤ 0.03 cost) → **adopt tags.**
  Unlike shallow (−0.01), the looped model can use the tags on big answers.
- **Tags, reversed vs tags, normal:** multi-digit inputs +0.033 (< 0.05 bar), 1-digit inputs
  −0.110 (> 0.03 cost). Fails both halves of D-012's rule → **normal order.** Same pattern as
  shallow: reversed + tags nearly solves a single big multiplication (depth 1, 3-digit inputs
  0.16 → 0.48) and loses everywhere with more steps.
- Looped − shallow with tags (normal): big +0.09, small +0.15, multi-digit inputs +0.06
  (without tags: +0.03 / +0.16 / +0.06). With tags the loop starts to help on big answers;
  elsewhere the gap is unchanged.
- Still weak: big answers are at 0.26 at best. Tags help a little; they don't fix number size.

**D-012 launched 21:40** with `--place_emb` (normal order): `results/toy/long/`, queue log
`results/toy/long.queue.log`. Analysis script: `scripts/d011_compare.py`.

<a id="log-long-shallow"></a>

## 2026-11-22 — D-012 shallow pair (120k steps, tags, normal): training longer helps a lot

| shallow 2×1 + tags | 40k s0 | 120k s0 | 120k s1 |
|---|---|---|---|
| big answers, 1-digit inputs, depths 2–6 | 0.16 | 0.25 | 0.26 |
| small answers, 1-digit inputs, depths 2–6 | 0.68 | 0.78 | 0.79 |
| multi-digit inputs, depths 1–3 | 0.25 | 0.40 | 0.38 |
| depth 1, 3-digit inputs | 0.18 | 0.44 | 0.41 |
| 1-digit answers, depth 8 / 10 / 13 | 0.49 / 0.44 / 0.35 | 0.62 / 0.55 / 0.42 | 0.63 / 0.56 / 0.43 |

- **First seed-to-seed spread:** 0.01–0.03 on these slices. The 0.05 bar was about right.
- 3× training lifts the shallow model by +0.08 to +0.26. The 40k runs were well short of done.
- **Caution for the loop claim:** shallow at 120k (big 0.25, small 0.78) ≈ looped at 40k
  (0.26, 0.83). The 40k loop gap may be partly "learns faster", not "can do more". The looped
  120k pair decides this. If looped at 120k doesn't stay clearly ahead, the headline changes.
- Train accuracy at the end is still 0.42 (loss 0.68): not converged.

<a id="log-long-looped"></a>

## 2026-11-23 00:30 — D-012 looped pair (120k): the loop gap is real, and grows with depth

| tags, normal order | shallow 120k s0 / s1 | looped 120k s0 / s1 | looped − shallow (s0 / s1) |
|---|---|---|---|
| big answers, 1-digit inputs, depths 2–6 | 0.25 / 0.26 | 0.37 / 0.41 | +0.13 / +0.15 |
| small answers, 1-digit inputs, depths 2–6 | 0.78 / 0.79 | 0.91 / 0.93 | +0.13 / +0.15 |
| multi-digit inputs, depths 1–3 | 0.40 / 0.38 | 0.43 / 0.45 | +0.03 / +0.07 |
| 1-digit answers, depth 4 | 0.84 / 0.85 | 0.96 / 0.96 | +0.12 / +0.11 |
| … depth 8 | 0.62 / 0.63 | 0.86 / 0.87 | +0.24 / +0.25 |
| … depth 13 (past training depth 8) | 0.42 / 0.43 | 0.62 / 0.60 | +0.21 / +0.17 |

- **Answers the worry from the shallow pair:** shallow at 120k ≈ looped at 40k, but looped also
  improves with training and stays far ahead. The gap is "can do more", not just "learns faster".
- **The gap grows with step count:** +0.11 at depth 4 → +0.25 at depth 8, on both seeds.
- **New: loops now help big answers too** (+0.13/+0.15, was +0.03 at 40k without tags).
- Multi-digit inputs: small, noisy gain (+0.03/+0.07); input size is still mostly a weights issue.
- Seed spread for looped is wider on multi-digit-input slices (up to 0.07 at depth 1, 3-digit
  inputs); 0.01–0.04 elsewhere.
- Still undertrained? Train accuracy 0.50 at the end. Deep pair (same compute, 4× weights) next.

<a id="log-long-normal"></a>

## 2026-11-23 02:55 — D-012 normal arm complete: loops match depth on steps; weights win on number size

120k steps, tags, normal order, seeds 0 / 1. Shallow 2×1 (4.4M), looped 2×8 (4.4M), deep 16×1 (19M, same compute as looped).

| slice | shallow | looped | deep | deep − looped |
|---|---|---|---|---|
| 1-digit answers, depth 4 | 0.84 / 0.85 | 0.96 / 0.96 | 0.98 / 0.96 | +0.02 / +0.00 |
| … depth 8 | 0.62 / 0.63 | 0.86 / 0.87 | 0.88 / 0.86 | +0.02 / −0.02 |
| … depth 13 (past training) | 0.42 / 0.43 | 0.62 / 0.60 | 0.65 / 0.60 | +0.03 / −0.00 |
| small answers, depths 2–6 | 0.78 / 0.79 | 0.91 / 0.93 | 0.94 / 0.93 | +0.03 / −0.01 |
| 3-digit answers, depths 3–6 | 0.32 / 0.33 | 0.52 / 0.59 | 0.65 / 0.62 | +0.13 / +0.03 |
| 4-digit answers, depths 3–6 | 0.15 / 0.18 | 0.29 / 0.32 | 0.41 / 0.40 | +0.12 / +0.08 |
| multi-digit inputs, depths 1–3 | 0.40 / 0.38 | 0.43 / 0.45 | 0.51 / 0.54 | +0.09 / +0.09 |
| depth 1, 3-digit inputs | 0.44 / 0.41 | 0.46 / 0.53 | 0.61 / 0.66 | +0.15 / +0.14 |

- **Step count: looped = deep** within ±0.03 at every depth, both seeds, with 4× fewer weights.
  Meets plan step 4's success bar (within 0.03 at depths 4–8) on the probe set.
- **Number size: deep > looped** by +0.05…+0.15 (big answers, multi-digit inputs), both seeds.
  Loops do help here over shallow (+0.13), but unique weights help more. Same split as at 40k,
  now on 2 seeds and 3× training: **loops buy steps, weights buy arithmetic.**
- Seed spread is largest on 3-digit answers for looped and deep (up to 0.10): the 0.05 bar is
  too tight for that slice; use both seeds.
- Reversed arm started 02:55 (shallow pair first).

## 2026-11-23 03:35 — D-012 reversed arm, shallow pair: reversed still loses

Shallow 2×1, tags, 120k, normal vs reversed, seeds 0 / 1 (reversed − normal):
- **Rule:** multi-digit inputs (depths 1–3) +0.01 / +0.03 (needs ≥ +0.05); 1-digit inputs
  (depths 1–3, same slice as the 40k screen) −0.10 / −0.10 (allowed ≤ −0.03). **Fails both.**
- Big answers −0.07 / −0.08; small answers −0.07 / −0.08.
- Reversed still wins only a single big multiplication: depth 1, 3-digit inputs +0.12 / +0.15.
- Longer training didn't change the 40k picture. Looped and deep reversed pairs still to come.

## 2026-11-23 05:50 — D-012 reversed arm, looped pair: closer call, still fails the rule

Looped 2×8, tags, 120k, reversed − normal, seeds 0 / 1:
- **Rule:** multi-digit inputs (depths 1–3) +0.038 / +0.062 (needs ≥ +0.05 on both: seed 0
  misses); 1-digit inputs (depths 1–3) −0.014 / −0.012 (allowed ≤ −0.03: passes). **Fails**,
  narrowly, on seed 0's gain.
- Very different from 40k (cost −0.110) and from shallow at 120k (cost −0.10): with loops and
  long training, reversed no longer breaks multi-step problems. Big answers −0.03 / −0.03;
  depth 1, 3-digit inputs +0.07 / +0.11; 1-digit answers at depth 8 +0.02 / +0.04.
- Read: for the looped model, order is close to a wash, a slight edge to reversed on big
  inputs. Not a reason to switch the default; noted as "order matters less with loops".

<a id="log-reversed"></a>

## 2026-11-23 08:15 — D-012 reversed arm, deep pair: rule says normal, but the trend flips with capacity

Deep 16×1, tags, 120k, reversed − normal, seeds 0 / 1:
- **Rule:** multi-digit inputs (depths 1–3) +0.025 / −0.006 (needs ≥ +0.05) → **fails; keep
  normal order** (all three models now fail the rule).
- But reversed **helps** deep elsewhere: 1-digit inputs depths 1–3 +0.02 / +0.02; big answers
  (3–5 digits, depths 2–6) **+0.13 / +0.10**; small answers +0.05 / +0.05; depth-8 1-digit
  answers +0.06 / +0.04. Odd one out: depth 1 with 3-digit inputs −0.08 / −0.14 (opposite of
  shallow, where reversed won that cell by +0.12…+0.15).
- **Pattern across the probe set (reversed − normal, big answers):** shallow −0.07/−0.08,
  looped −0.03/−0.03, deep +0.13/+0.10. On 1-digit inputs: −0.10, −0.01, +0.02. Reversed order
  pays off only with enough capacity; it costs the small models. Not covered by the rule's
  metric, so noted as a finding, not a recipe change. Possible follow-up: does looped catch up
  with more training?

<a id="log-h13-h14"></a>

## 2026-11-23 08:40 — H13 / H14 on the D-012 checkpoints (no training): weights buy number size, not lookup; operator mix doesn't matter

Full tables: `docs/looped-math/results/ops.md`. New test-only sets `data/nested_add` (depth 1–15) and
`data/nested_sub` (depth 1–8), exactly 1–4-digit inputs, verified. Normal-order models, seeds 0 / 1.

**H13 (do loops match deep on pure add/sub?).** Pre-registered rule: deep − looped on 2–4-digit
inputs over all depths = add +0.024 / +0.033, sub +0.018 / +0.017 → "unclear". **That verdict is
a floor effect (Claude's rule-design mistake, same kind as D-011):** most cells are at ~0 for every
model, so averaging them in shrinks every gap. Where models are off the floor and in distribution
(depths 1–3, where training had multi-digit inputs):

| depths 1–3 | looped | deep | deep − looped |
|---|---|---|---|
| add, 2-digit inputs | 0.76 / 0.77 | 0.80 / 0.88 | +0.04 / +0.11 |
| add, 3-digit inputs | 0.30 / 0.28 | 0.35 / 0.42 | +0.05 / +0.14 |
| sub, 2-digit inputs | 0.77 / 0.83 | 0.81 / 0.84 | +0.04 / +0.01 |
| sub, 3-digit inputs | 0.21 / 0.29 | 0.36 / 0.41 | +0.15 / +0.12 |
| mixed data, same region | | | +0.07…+0.10 |

**Corrected after code review (depth-1 2-digit prompts are ~97% training items, so the table
above mixes recall with held-out problems).** Unseen prompts only, same region (depths 1–3,
2–3-digit inputs): add looped 0.44 / 0.43 vs deep 0.49 / 0.58 (**+0.05 / +0.15**); sub 0.39 / 0.48
vs 0.51 / 0.55 (**+0.11 / +0.08**). Conclusion unchanged. (Reversed-order arm, unseen: add
deep − looped −0.10 / −0.13, i.e. looped wins; sub +0.15 / +0.02. Noted, not explained.)

→ **H13 rejected in practice:** deep's edge on big numbers is as large without `*` as with it.
"Weights buy arithmetic" is about **number size**, not multiplication lookup. (Contrast McLeish:
their looped models matched depth on addition with far more training and length-generalizing tricks.)

**Out-of-distribution findings (all models):**
- **4-digit inputs: 0% everywhere, even a single `a+b`.** Training never had 4-digit inputs; no
  input-length generalization at all. Motivates McLeish's random tag offset (H18 / I-M2).
- Multi-digit inputs beyond depth 3 (never in training) collapse: add 2–4-digit inputs at depth 5:
  looped 0.04–0.05, deep 0.08–0.12. Depth generalization does not carry over to bigger numbers.
- 1-digit sub (in distribution): looped ≈ deep (0.81/0.82 vs 0.82/0.83), %Gap 0.97 — the
  step-count result again.

**H14 (operator mix).** Within cells matched on depth, answer digits and input digits, low − high
`*`-share third: shallow −0.006 / −0.011, looped +0.001 / +0.015, deep +0.008 / +0.009 →
**not supported.** Unmatched, high-`*` problems look much harder (looped 0.50 → 0.19), but that is
entirely answer size and depth. Operator type adds nothing once those are fixed.

<a id="log-4digit"></a>

## 2026-11-23 09:10 — Why 4-digit inputs score 0%: the place-value tags break out-of-range numbers

Greedy decoding of 300 random `a+b` with 4-digit a, b (`scripts/diag_4digit.py`; no training run).

| model | 3-digit `a+b` exact | 4-digit exact | right length | first 2 digits right | within 5% |
|---|---|---|---|---|---|
| looped, **no tags** (bal, 40k) | 0.20 | 0.00 | 0.98 | 0.54 | **0.92** |
| deep, **no tags** (bal, 40k) | 0.24 | 0.01 | 0.98 | 0.55 | **0.93** |
| looped, tags (long, 120k) | – | 0.00 | 0.16 | 0.05 | 0.01 |
| deep, tags (long, 120k) | 0.74 | 0.00 | 0.63 | 0.07 | 0.10 |

- Without tags, 4-digit sums come out **approximately right** (e.g. 6268+9071=15339 → 15765):
  right length, right leading digits, wrong low digits. Exactness fails, magnitude generalizes.
- With tags, the answer is **garbage** (15339 → 7539): wrong length, wrong digits.
- So tags trade robustness for exactness: they lift in-range 3-digit sums 0.24 → 0.74 but wreck
  anything longer than seen. (Confound: no-tag models had 40k steps, tag models 120k. The gap is
  too large for training length to explain, but a clean no-tag 120k model would settle it.)
- **Likely mechanism (untested):** the tags are *absolute*: a question digit gets id 1 + its place
  from the end, and one embedding table serves question and answer digits. In training, question
  digits only ever had ids 1–3; id 4 appeared only on the 4th *answer* digit. A thousands digit in
  the question therefore arrives labelled "4th answer digit". This is the known weakness of
  absolute position embeddings (McLeish §3.1); their fix is a random offset during training.
- Fix candidates (I-M2 / H18): (a) random offset on tags; (b) separate tag tables for question and
  answer; (c) a few 4–5-digit inputs in training (tests interpolation, not extrapolation).

<a id="log-h19"></a>

## 2026-11-23 14:20 — H19 probes: no one-level-per-pass staircase; only levels 1–3 are readable

Linear probes (D-013 option b) read the last digit of every sub-expression's value from the hidden
state at the token right after it ends, after each pass (looped) or layer (deep, shallow).
~5,600 test problems (1-digit inputs, depths 2–8), 20% held out by problem.
`scripts/probe_levels.py`, results `results/toy/probe/levels.json`.

| level (height) | best accuracy: looped s0 / s1 | deep s0 / s1 | shallow | guessing |
|---|---|---|---|---|
| 1 | 0.70 / 0.67 | 0.67 / 0.57 | 0.70 | 0.14 |
| 2 | 0.33 / 0.38 | 0.47 / 0.33 | 0.28 | 0.16 |
| 3 | 0.27 / 0.31 | 0.33 / 0.25 | 0.23 | 0.18 |
| 4–7 | ≤ +0.05 over guessing everywhere | | | 0.16–0.19 |

- **Rule (pre-registered): not supported.** Looped "ready pass" for levels 1–5: 0, 2, 4, 2, 4
  (s0, Spearman 0.74) and 0, 6, 7, 4, 3 (s1, 0.10). But levels 4–5 are never readable, so their
  ready pass is noise: the rule again included floor cells (same mistake as H13).
- **Where readable (levels 1–3):** level 1 is readable *before* the first pass (the prelude layer
  does it) and fades over passes; levels 2 and 3 rise together and slowly (looped s0 peaks ~pass 4,
  s1 still rising at pass 8). Deep shows the same order over layers (level 1 by ~layer 7, levels 2–3
  by ~9–12). An ordering, not one level per pass.
- **Read:** the models don't hold intermediate values as linearly readable digits where each
  sub-expression ends, yet they answer depth-4 problems at 0.96. The work is elsewhere (later
  positions, e.g. at '='), or in a non-linear form, or the last digit of big intermediates is the
  wrong target. This probe can't answer H19 beyond level 3.
- Possible next probes (not planned): read every sub-expression value at the '=' token; non-linear
  (small MLP) probes; sign / small-value targets; the per-pass attention maps already saved in
  `results/toy/probe/attn_*.json`.
- Practical: with a 6-thread cap the probes took ~45 s per model vs ~8 min uncapped (thread
  oversubscription with sklearn's BLAS).

<a id="log-h18"></a>

## 2026-11-23 15:20 — H18 screen: the random offset fixes the nonsense, separate tags don't

40k steps, seed 0, normal order. Full tables: `docs/looped-math/results/tags.md` (`scripts/tags_report.py`).

| looped 2×8 | 4-digit `a+b` within 5% | 4-digit exact | in-range 3-digit `a+b` exact | trained sizes: multi-digit inputs / big answers |
|---|---|---|---|---|
| **tags + random offset** | **0.97** | 0.01 | 0.21 | 0.29 / 0.25 |
| tags, separate tables | 0.00 | 0.00 | 0.15 | 0.30 / 0.26 |
| tags, no fix | 0.03 | 0.00 | 0.14 | 0.31 / 0.26 |
| no tags | 0.90 | 0.00 | 0.16 | 0.28 / 0.20 |

Shallow: offset 0.23, separate 0.01, tags 0.07, no tags 0.78 (within 5%).

- **Mechanism confirmed:** training the question-digit tags on ids beyond 3 (offset) turns nonsense
  into near-misses (0.03 → 0.97 within 5%, better than no tags). Separating question and answer
  tables does nothing (0.00). The failure was *untrained labels*, not the question/answer collision.
- **No cost on trained sizes:** offset is within 0.02 of plain tags on multi-digit inputs and big answers.
- **Exact 4-digit stays ~0 for every variant, but the bar was out of reach:** these 40k models get
  only 0.14–0.21 of *in-range* 3-digit sums exactly right. The D-014 rule (≥ 0.5 exact) couldn't be
  met at 40k by any extrapolation fix; it should have been relative to in-range accuracy (rule-design
  mistake, Claude). By the rule as written: offset "approximate only", separate "fail".
- Card says "approximate only → report, don't adopt". Offset nonetheless dominates plain tags
  (same in-range, 0.97 vs 0.03 out of range). Whether to make it the default is Walter's call.

<a id="log-attn-viewer"></a>

## 2026-11-23 16:30 — Attention viewer: look first, no hypothesis built in

Walter wanted to *see* where the models look, not test an expected pattern (H19 tested one).
`scripts/attn_export.py` runs 9 problems through looped, deep and shallow (120k, seed 0), using
each model's own greedy answer (all 27 correct). It records every attention call in order:
prelude, each core block on each pass, coda. Page: `docs/visual/attention.html`, data
`docs/visual/attn/*.json` (weights stored as one base-36 digit each, about 3% resolution).
Artifact: https://claude.ai/artifact/BrSUsELtTfMcQZrj6rLxbp.

First look, one problem `(8-3)*(4-6)+7=` (anecdote, not a result):
- The `=` that writes the first answer digit looks mostly at itself, the `7` and the `+`, not into
  the brackets. Bracket work probably happens earlier, at the `)` tokens.
- Looped heads keep one job across passes (block 2 head 4 fixes on the `7` every pass). Deep's
  heads change from layer to layer. Expected: looped reuses the same weights.

How the loop feeds itself (asked by Walter): concat injection. Each pass starts from
`adapter([h, e])`: `h` is the previous pass's output (after core block 2) and `e` is the
prelude output (the embedded problem), the same on every pass. So the model sees both its
running state and the original problem each pass. This led to H20
([idea](ideas.md#idea-intermediate)).

<a id="log-curves"></a>

## 2026-11-24 — Training curves: nothing has converged

Walter asked whether we ever trained to convergence. No. `scripts/curves_export.py` reads every
`log.jsonl`. Page: `docs/visual/training-curves.html`. On the 120k runs, held-out accuracy
(depths 1–8, at the training loop count) was still climbing almost linearly at the end. From 78k
to 120k: deep +0.12 / +0.11, looped +0.08 / +0.13, shallow +0.08 / +0.09 (seeds 0 / 1). Loss still
falling with the learning rate at a tenth of peak. Train vs test accuracy close (looped 0.52 vs
0.45), so it isn't memorizing. 120k × 256 is about 3 passes over the 10M training problems.
Consequence: every comparison so far is at a fixed budget. "Deep beats looped on numbers" may be
partly "deep learns faster". A run to convergence (one model of each kind) would separate the two.
H16 still compares at the same budget, so its rules stand, but read its result the same way.

<a id="log-h16"></a>

## 2026-11-24 — H16 started: wider blocks (D-015)

Widths 256 / 384 / 512 (feed-forward 4× width, 4 heads) × shallow 2×1, looped 2×8, deep 16×1. No
place-value tags, normal order, `data/nested_bal`, lr 3e-4, 120k schedule, seed 0. Width 256 is
rerun because no existing run matches (old 40k runs had a 40k schedule, old 120k runs had tags).
New `--pause_at` / `--resume` in `train.py` (test: paused + resumed = unbroken run). Each run
pauses at 40k and writes `checkpoints/toy/wide/<run>@40k.pt` and
`results/toy/wide/<run>/per_example@40k.npz`. Queue: `scripts/arith_wide.sh pause`, log
`results/toy/wide-pause.queue.log`. Speed at 512: about 0.17 s/step (2.4× width 256), so the 40k
stage takes about 5 h and the rest to 120k about 10 h. Continue with `scripts/arith_wide.sh resume`.

**Crash at the 40k pause (24 Nov, about 09:40).** Both width-512 runs reached 40k, then failed
to save: the pause code didn't create `checkpoints/toy/wide/` (run names contain `/`, and the test
used a name without one). About 2 h of GPU lost. Fix: create the folder (done by hand at once, so
the running 384 runs save fine) and in `train.py`. The test now uses a nested name. The 512 runs
rerun from scratch after the queue (`scripts/arith_wide_rerun512.sh`). Their first logs are kept in
`results/toy/wide-crash1/` (valid to 40k). Early read at 36k, exact accuracy depths 1–8: looped
512 0.33, deep 512 0.23, looped 256 (old, tags) 0.23. One seed, mid-training, and the no-tag 256
baseline isn't run yet, so this is a hint only.

**Second crash (12:15).** The deep 512 rerun ran out of GPU memory at step 1,400: the resume tests
ran on the GPU next to two width-512 trainings (each allowed 45% of memory). Claude's mistake. Lost
about 4 minutes. Restarted with `--save_every 10000`. Rule from now on: no tests or evals on the GPU
while trainings run. The chain now scores the add/sub sets itself, only between stages.

**Plan change (24 Nov, Walter).** Continue all 9 to a second pause at 80k, then to 120k, without
waiting at each step. Added `--save_every 10000` (atomic state saves, resume drops log lines from a
crashed attempt) and tests for two pauses and for resuming from a periodic save. Scoring script
`scripts/wide_report.py`. Note on rule 2: at 40k, shallow at depth 8 is below 0.1 (floor), so read
rule 2 at 80k and 120k.

The 120k target from the old runs (tags on), exact: multi-digit inputs 0.40 / 0.44 / 0.52, big
answers 0.25 / 0.39 / 0.47 (shallow / looped / deep).

---

## Open questions / ideas to come back to

- **Number base as a difficulty dial.** Same problems written in base 2 / 10 / 16. Base 2 makes
  every digit step trivial but numbers ~3.3× longer with long carry chains (many easy steps in
  sequence); base 16 the opposite. Question: does looping help more for "many easy steps" than
  "few hard steps"? Needs place-value embeddings (base-agnostic) and a renderer change.

- **Loop placement (which blocks recur).** Intuition: early blocks read, middle blocks think,
  late blocks write, so loop the middle (prelude / core / coda, as Huginn does). Test at fixed
  4 unique blocks and fixed compute: 0+4+0 (loop everything, Universal-Transformer style),
  1+2+1 (current), 2+1+1, 1+1+2, 3+1+0. Cheap: `--n_prelude/--n_core/--n_coda` already exist.
  (Playbook's original exp4.) Priority 1 of the future-architecture ideas.
- **Adaptive depth / early exit.** Learn when to stop looping per problem or per token (ACT,
  PonderNet, Ouro's learned exit; Mixture-of-Recursions for per-token loop counts). Priority 2,
  once looping clearly helps.
- **Routing / branching.** Skip blocks per token (Mixture-of-Depths), route to experts (MoE),
  or build a per-problem network shaped like the expression tree (Neural Module Networks).
  Looped transformers ≈ iterated message passing (cf. recurrent GNNs in neural algorithmic
  reasoning / CLRS). Likely problem-specific (arithmetic has a clean tree); bigger build.
  Priority 3.

- **Side quest: look at the embedding / hidden-state space of these models, including per loop
  pass.** Curiosity, not on the critical path; unclear what it will teach. Possible angles: PCA /
  UMAP of the hidden state at the '=' token, coloured by answer, depth or loop pass; whether
  states converge to a fixed point as K grows; a "logit lens" (decode the answer from each
  pass's state) to see at which pass the answer appears, and whether harder problems need more
  passes before it does; how the digit embeddings arrange themselves (a number line?).

## 2026-11-24 19:55 — Docs reorganized into projects

Walter asked for clearer structure. The docs are the project's memory, so the layout should show
how they work. Changes: `docs/README.md` now explains the harness (which file holds what, how an
idea moves to a verdict, human vs agent writing styles). Each project has its own folder with a
README: `looped-math/` (active), `protein/` and `virtual-cell/` (ideas). The Qwen retrofit is now
history (`history/qwen-retrofit/`), with its log entries split out of this log, unchanged. The
ESM-2 notes moved from virtual-cell to protein, marked unverified. Paths inside old entries were
updated to the new locations; nothing else in old entries changed. No code or scripts changed.

## 2026-11-24 20:00 — H16 at 80k (interim, one seed)

All 9 wide runs reached the 80k pause. `scripts/wide_report.py 80k`, exact accuracy
(multi-digit inputs / big answers / depth 8):

| model | width 256 | width 384 | width 512 |
|---|---|---|---|
| shallow | 0.25 / 0.19 / 0.14 | 0.29 / 0.23 / 0.15 | 0.31 / 0.27 / 0.17 |
| looped | 0.31 / 0.29 / 0.23 | 0.35 / 0.32 / 0.27 | 0.40 / 0.43 / 0.33 |
| deep | 0.39 / 0.44 / 0.32 | 0.38 / 0.41 / 0.30 | 0.41 / 0.44 / 0.30 |

Against the D-015 rules (they apply at 120k, so this is a preview): rule 1 (width helps looped
with numbers, needs +0.10) +0.09, just short. Rule 2 (loops add steps at every width, +0.10 each)
+0.10 / +0.12 / +0.16, the script marks it FAIL because width 256 is just under +0.10. Rule 3
(deep's lead shrinks with width) passes: +0.08 at 256, +0.01 at 512.

What it means so far: width helps looped (+0.09 multi-digit) far more than deep (+0.02). At 512,
looped matches deep on numbers and beats it at depth 8 (0.33 vs 0.30). Not shown yet: whether it
holds at 120k, and with a second seed. The chain continues to 120k.

<a id="log-h16-final"></a>
## 2026-11-25 00:25 — H16 final (120k, one seed): width helps loops, not depth; rule 1 misses by 0.02

All 9 runs finished. Exact accuracy, multi-digit / big answers / depth 8:

| model | width 256 | width 384 | width 512 |
|---|---|---|---|
| shallow | 0.34 / 0.26 / 0.19 | 0.40 / 0.30 / 0.20 | 0.42 / 0.34 / 0.24 |
| looped | 0.45 / 0.37 / 0.33 | 0.46 / 0.42 / 0.36 | 0.53 / 0.57 / 0.43 |
| deep | 0.55 / 0.62 / 0.43 | 0.53 / 0.56 / 0.42 | 0.57 / 0.62 / 0.42 |

Rules: (1) width helps looped's numbers by +0.08, needed +0.10: fail. (2) loops beat shallow at
depth 8 by +0.14 / +0.15 / +0.20: pass. (3) deep's lead on numbers shrinks +0.10 → +0.04: pass.
So H16 is not supported as written. I keep the rule as registered, even though big answers moved
more (+0.20), because that measure wasn't the one we chose in advance.

What I take from it: width is something loops can use and deep mostly can't. Deep already has 16
distinct blocks at width 256, so making each wider adds little. Looped has only 2 distinct blocks,
so width is where its extra weights can go. At equal weights and compute (looped 512 vs deep 256)
the two are even on steps and deep is a little ahead on numbers. Numbers stay weak everywhere
(best multi-digit 0.57), so width is not the fix for number size: that needs a method (I-M9).

Not shown: one seed (spread up to 0.07–0.10 on number slices, so rule 1's miss is inside it), not
converged, learning rate not retuned per width. Next: seed 1 for looped and deep at 256 and 512
(needs a card), then the number-size techniques.

The 40k look said "stop" under the card's stop check; Walter chose to continue. The runs to 120k
changed the picture a lot (looped at 512 went from 0.27 to 0.53 multi-digit), which supports
continuing past early looks on unconverged runs.

### 2026-12-02 addendum: scoring cleanup for H16

`c2k8-w512-s0` had failed the subtract-only scoring at 40k, 80k and 120k. Cause: out of memory at the
25% GPU share (`--mem_fraction 0.25`, 7.84 GiB). With the GPU free and `--mem_fraction 0.8` all three
pass. All 54 add/sub scoring files now exist. The breakdown charts on the curves page now include them.
The rule scores did not change (they do not use these sets). Also fixed: the chain's wait loop
(`pgrep` self-match) and `scripts/wide_ops.sh` (new `MEMFRAC` variable).

<a id="log-places-probe"></a>
## 2026-12-02 — Place-value probe (I-M10 d, no training): the models already know places

`scripts/probe_places.py` on the H16 width-256/512 checkpoints (120k, seed 0). 9,000 held-out
problems at depths 1–3 with multi-digit inputs. Linear probes, split by problem; output
`results/toy/probe/places.json`. Readout at the last stage (chance in brackets):

| | shallow 512 | looped 512 | deep 512 |
|---|---|---|---|
| number length at the token after it (0.44) | 0.99 | 0.95 | 0.98 |
| ones / tens / hundreds digit there (0.11) | 0.97 / 0.82 / 0.92 | 0.97 / 0.57 / 0.85 | 0.92 / 0.76 / 0.89 |
| place of the next answer digit (0.25) | 0.97 | 0.96 | 0.99 |
| same, on problems answered right / wrong | 0.97 / 0.97 | 0.98 / 0.95 | 0.99 / 0.99 |

What it means: the models know each number's length and its digits by place, and they know which
place they are writing, also on problems they get wrong. So wrong answers are not lost places; the
digit values (carries, combining) go wrong. Place-teaching side tasks (I-M10 a–c) target something
the model already has; computation fixes (H26 carry data, internalized steps, more loops) look
better. Looped's tens digit fades over passes at the number's end token (0.93 → 0.57), probably
overwritten as it computes. Not shown: whether the model uses this information, or whether it lines
up digits across the two numbers. Next probe: the carry into each answer digit.

<a id="log-carry-probe"></a>
## 2026-12-06 — Carry probe (no training): carries are mostly known but misapplied

`scripts/probe_carries.py` on the H16 width-256/512 checkpoints (120k, seed 0). 14,105 problems `a+b` and `a-b`
with 2–3 digit inputs: 2,105 from the held-out test set plus 12,000 new ones not in training. Linear probes,
split by problem, output `results/toy/probe/carries.json`. Target: the carry (or borrow) into each answer
digit from place 2 up, read where the model is about to write that digit. Chance 0.52 (add) / 0.59 (sub).

Reading rule, written before the run: "carries known" if the probe on wrong problems is within 0.05 of
right problems and carry slips are under half of first wrong digits (drop H26). "Carries missed" if the gap
is 0.10+ or slips are most first wrong digits (H26 goes ahead).

| | shallow 256 | looped 256 | deep 256 | shallow 512 | looped 512 | deep 512 |
|---|---|---|---|---|---|---|
| exact (these problems) | 0.63 | 0.77 | 0.87 | 0.70 | 0.84 | 0.82 |
| carry probe, add: right / wrong problems | 0.94 / 0.91 | 0.87 / 0.84 | 0.89 / 0.85 | 0.95 / 0.92 | 0.91 / 0.90 | 0.92 / 0.91 |
| borrow probe, sub: right / wrong problems | 0.93 / 0.89 | 0.87 / 0.80 | 0.88 / 0.85 | 0.94 / 0.92 | 0.89 / 0.86 | 0.90 / 0.88 |
| first wrong digit is a carry slip (random ≈ 0.11) | 0.56 | 0.69 | 0.60 | 0.48 | 0.59 | 0.59 |
| probe right at the slip, add / sub | 0.89 / 0.85 | 0.71 / 0.69 | 0.79 / 0.79 | 0.88 / 0.90 | 0.85 / 0.81 | 0.83 / 0.80 |
| probe right at other first errors, add / sub | 0.95 / 0.92 | 0.95 / 0.89 | 0.86 / 0.98 | 0.97 / 0.94 | 0.99 / 0.95 | 0.95 / 0.97 |

A carry slip: the wrong digit is exactly what that column gives with the carry flipped. The "at the slip"
rows were added after the first run, to settle the split verdict below. They are not pre-registered.

**Verdict by the rule: carries missed, so H26 goes ahead.** Slips are most first errors in 5 of 6 models
(0.48–0.69, against 0.11 by chance). The probe gap on wrong problems is small (0.01–0.07), so only the
second condition fires.

**What the extra check adds.** At the digit where the model slips, the probe still reads the right carry
69–90% of the time. So most slips happen with the carry present in the state: the model fails to apply
it to the column, more than it fails to compute it. Looped 256 is the exception that leans toward
"not computed" (0.69–0.71 at the slip). Long carry chains (through a 9-column) are only 2–9% of first errors.

**What it means for H26.** Carry training data still targets the main error. Aim it at carries in
general, not at long chains, which are rare in the errors. A linear probe reading the carry does not prove
the model uses it in that form, so "present but not applied" is a lead, not a finding.

<a id="log-h22"></a>
## 2026-12-07 — H22 (no training): the looped state does not settle, pass 8 is a trained stop

`scripts/h22_settle.py` on looped 2×8 at widths 256 / 384 / 512 (H16, no tags) and the 120k tagged run
(`long/c2k8-s0`). 2,400 held-out problems, 1-digit inputs, depths 1–8. Each model run out to 16 passes.
Output `results/toy/probe/h22_settle.json`. "Step" = how much the state moves in one pass, relative to its
size, at the positions that write the answer.

| | w256 | w384 | w512 | 120k tags |
|---|---|---|---|---|
| step at pass 2 / 8 / 12 / 16 | 1.04 / 0.87 / 0.51 / 0.39 | 1.30 / 1.00 / 0.66 / 0.50 | 1.28 / 1.10 / 0.94 / 0.76 | 1.08 / 0.88 / 0.62 / 0.55 |
| exact at pass 7 / 8 / 9 | 0.05 / 0.56 / 0.05 | 0.02 / 0.58 / 0.02 | 0.02 / 0.67 / 0.03 | 0.02 / 0.55 / 0.03 |
| exact at passes 10 / 12 / 14 / 16 | 0.14 / 0.12 / 0.14 / 0.13 | 0.09 / 0.07 / 0.07 / 0.06 | 0.04 / 0.11 / 0.03 / 0.06 | 0.18 / 0.18 / 0.18 / 0.18 |

**Verdict by the rule written before the run: drifts.** The state moves about its own size every pass and
never comes near the 0.05 "settled" line, at any depth. Accuracy exists only at pass 8. So pass 8 is a
trained stopping point, not a resting state. This explains H5 (fixed-K models fail at other loop counts):
the model never learned a state that stays correct when looped further.

**Side finding.** After pass 8 the 120k tagged model is right 0.18 of the time on every even pass and about
0.03 on odd passes. Width 256 shows the same pattern more weakly. That looks like a 2-step cycle, not a drift.
Not tested further. The step size also shrinks after pass 8 (0.87 → 0.39 at width 256), so the state may be
heading for a cycle or a rest point it never reaches by 16.

**What it means.** Variable loop counts (H9) need training at several counts. The equilibrium framing (deep
equilibrium models) would need a training change that rewards a fixed point. Today's models have none.

<a id="log-h23"></a>
## 2026-12-07 — H23 (no training): the state predicts failure, mostly from reading the prompt

`scripts/h23_knows.py` on the H16 width-256 / 512 models. 12,000 held-out problems (1,500 per depth 1–8,
all input sizes). Linear probe at the `=` token: will the whole answer be exactly right? Score: AUC (0.5 = no
idea). Baselines: "surface", a probe on depth, operator count, input digits and prompt length, and "conf",
the model's own top probability for its first answer digit. Output `results/toy/probe/h23_knows.json`.

| | shallow 256 | looped 256 | deep 256 | shallow 512 | looped 512 | deep 512 |
|---|---|---|---|---|---|---|
| exact on these problems | 0.33 | 0.46 | 0.59 | 0.40 | 0.57 | 0.59 |
| AUC, state before the core | 0.89 | 0.90 | 0.88 | 0.91 | 0.88 | 0.88 |
| AUC, state at the end | 0.94 | 0.95 | 0.94 | 0.95 | 0.95 | 0.94 |
| AUC, surface features | 0.83 | 0.79 | 0.79 | 0.84 | 0.78 | 0.80 |
| AUC, first-digit confidence | 0.56 | 0.52 | 0.54 | 0.55 | 0.60 | 0.57 |

**Verdict by the rule: knows.** The final state beats both baselines by 0.10 or more in every model.

**But mostly from the start.** Before the core runs, the state already reaches 0.88–0.91. That state comes
from one layer reading the prompt, so much of the signal is a finer reading of the problem (which digits, which
carries) than our four surface features, not the model working out that it is failing. The loop adds +0.05 to
+0.07 over passes (looped 0.88 → 0.95), about the same as deep adds over its layers.

**What it means.** A stop signal for H9 / H10 can be read from the state, and it will be accurate. Whether it
reflects the model's own progress, or only problem difficulty, is not settled. A sharper test: compare problems
of equal difficulty that the model gets right and wrong.

<a id="log-h26"></a>
## 2026-12-07 — H26 (D-016): carry practice fixes slips in every model, looped gains least

`scripts/arith_carry.sh`, 40k-step bal recipe (width 256, no tags, depths 1–8). Carry-heavy `a+b` / `a-b`
problems (2+ carries or borrows) replace a share of depth-1 training rows (`scripts/build_carry.py`). Scored by
`scripts/carry_eval.py` on 14,105 unseen 2–3 digit problems. Output `results/toy/carry/scores.json`.
14 runs, not the 16 the card estimated: the pilot's 0% run doubles as shallow seed 0.

**Pilot (shallow, seed 0).** Carry-problem exact 0.231 / 0.474 / 0.640 / 0.760 at 0 / 10 / 25 / 50%. Depths 1–8
0.219 / 0.231 / 0.239 / 0.235. Rule 1 picked 50%.

**Main (mean of seeds 0 and 1, per-seed in brackets).**

| | shallow | looped | deep |
|---|---|---|---|
| carry exact, 0% | 0.334 (0.231, 0.437) | 0.472 (0.457, 0.487) | 0.406 (0.379, 0.433) |
| carry exact, 50% | 0.772 (0.760, 0.783) | 0.795 (0.789, 0.800) | 0.825 (0.844, 0.805) |
| gain | +0.44 | +0.32 | +0.42 |
| depths 1–8, 0% → 50% | 0.221 → 0.229 | 0.350 → 0.350 | 0.348 → 0.376 |
| multi-digit inputs d1–3 | 0.220 → 0.244 | 0.320 → 0.333 | 0.335 → 0.369 |
| big answers d2–6 | 0.165 → 0.158 | 0.263 → 0.241 | 0.287 → 0.283 |
| depth 8 | 0.107 → 0.106 | 0.236 → 0.222 | 0.213 → 0.231 |
| slip share of first wrong digits | 0.38 → 0.54 | 0.41 → 0.51 | 0.33 → 0.65 |

**Verdict by the rules written before the runs.**
- Rule 2, **supported**: gain +0.32 (looped) and +0.42 (deep), both far above +0.05. Depths 1–8 do not drop.
- Rule 3, **not loop-specific**: looped gain minus shallow gain is −0.12. Looped gains least in both seeds
  (+0.33 / +0.31 against deep +0.47 / +0.37 and shallow +0.53 / +0.35).

**What it means.** Slips on `a±b` came largely from too few examples. It is a data fix, and loops do not use
it better. The fix stays where it was practiced: multi-digit inputs inside nested problems gain only
+0.01–0.04, big answers and depth 8 do not move. Errors left are more often slips (share up), so the
other error kinds shrank faster.

**Caveats.** Shallow's two 0% runs differ by 0.21 on the carry set (old bal run: 0.36), so this measure is
noisy at baseline. 40k steps only. Not tested: carry practice inside nested problems.

<a id="log-h27"></a>
## 2026-12-07 — H27 (D-017): nested carry practice barely helps nested problems

`scripts/arith_nested_carry.sh`, 6 runs, data `data/nested_ncarry50`: depth 1 as `nested_carry50`, depths 2–8 with
40–48% carry-heavy problems added (same size cells). 47–55% of training at depths 2–8 now has a step with 2+
carries, against 7–14% before. Scored by `scripts/nested_carry_eval.py` (7,197 held-out depth 2–8 problems with a
carry-heavy step, 6,000 without) and `scripts/carry_eval.py`. Baselines: the D-016 runs. Mean of seeds 0 and 1.

| | shallow | looped | deep |
|---|---|---|---|
| nested carry problems: usual / one-step / + nested | 0.053 / 0.046 / 0.068 | 0.103 / 0.090 / 0.124 | 0.118 / 0.119 / 0.143 |
| gain of nested practice over one-step only | +0.02 | +0.03 | +0.02 |
| nested problems without such a step (guard) | 0.284 → 0.275 | 0.411 → 0.394 | 0.445 → 0.425 |
| depths 1–8, one-step → + nested | 0.229 → 0.226 | 0.350 → 0.332 | 0.376 → 0.356 |
| big answers d2–6 | 0.158 → 0.144 | 0.241 → 0.212 | 0.283 → 0.264 |
| one-step carry problems (`a±b`) | 0.772 → 0.720 | 0.794 → 0.764 | 0.824 → 0.774 |

Seeds agree within 0.01 on the primary measure (looped 0.127 / 0.122, deep 0.148 / 0.138).

**Verdict by the rules written before the runs.**
- Rule 1, **not supported**: gain +0.03 (looped) and +0.02 (deep), under the +0.05 bar. The guard drops 0.02
  for both (deep −0.021, just over the 0.02 limit).
- Rule 2, **not loop-specific**: looped gain minus shallow gain is +0.01.
- Rule 3 applies: nested failures are not mainly about too few carries. Next suspect: holding intermediate
  values across steps.

**What else moved.** Everything else drops 0.01–0.05, including the `a±b` problems that depth-1 practice had
fixed, though depth 1 got the same practice as before. Each training problem is seen less often (the slices
roughly doubled at fixed steps), which may explain part of it.

**What it means.** On nested problems, carries are not the bottleneck. Nested carry problems are hard for every
model (0.05–0.14 exact) and stay hard. For the next width test, use the one-step carry data (`nested_carry50`):
it fixed `a±b` at no cost, and the nested additions cost a little everywhere.
