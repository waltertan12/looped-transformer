# Research log

Reasoning and results in time order. Append only: correct an old entry with a dated note below it. P0 (24 Nov) is written up in `README.md#results`.

---

## 2026-12-07 21:10 EST · Protein track made active; looking at data {#log-setup}

Walter wants the protein track to be a place to learn protein modeling and ML research. He wants to start from something small to iterate on, like nested arithmetic for looped-math.

What is ready on this machine:
- ESM-2 8M and 35M are cached (`/mnt/data/walter/huggingface`, from P0).
- Secondary-structure set (`proteinea/secondary_structure_prediction`, NetSurfP-2.0 training set plus CB513 / TS115 / CASP12–14). Training: 10,792 proteins, 2,760,553 residues, median length 218, coil 42.5% / helix 36.3% / strand 21.2%. CB513: 511 proteins, 144,011 residues, coil 43.8% / helix 34.0% / strand 22.2%. Always guessing coil scores Q3 = 0.44.
- ProteinNet contacts (`proteinea/contact_prediction`), ProteinGym (`OATML-Markslab/ProteinGym_v1`), UniRef50 (9.2 GB compressed, release 2026-11-04), Swiss-Prot (94 MB compressed).

Claude first drafted a plan around secondary structure before Walter had chosen. Walter stopped that. In the brainstorm phase, Claude lists options and Walter decides. The draft was replaced.

## 2026-12-07 22:00 EST · Direction chosen: an ESM-style model from scratch {#log-direction}

Brainstorm (`ideas.md`) covered eight target tasks and four ways to use ESM-2. Walter's direction (PD-001) is to build an ESM-2-style model from scratch, with ESM-2 8M as the yardstick, not a teacher. The scoreboard is perplexity, helix/strand/coil probe and contacts from attention (`plan.md#scoreboard`).

Things settled in discussion:
- Honest prior from Claude: loops probably help contacts (step-like) more than perplexity (capacity-like), and looped may land near shallow on perplexity. Recorded in PD-002.
- The main risk is signal per run: contacts may not move within 1–3 hours. So the first runs are overnight with checkpoint curves (PD-003). The per-try budget comes from those curves.
- Memory is not a constraint: an 8M model uses a small part of 32 GB, the data is read from disk, the probes fit in 60 GB RAM one layer at a time.
- arXiv 2611.21885 ("Language Models Can Rewrite Their Own Weights") was checked: it is self-editing at 27B with no teacher, not a way to move knowledge into a small model.
- A claim Claude made from memory ("cramming" gets close to ESM-2 8M in one GPU-day) is not established. The abstract compares a 67M model with ESM-2 3B. Treat the claim as unknown.
- The ESM-2 paper could not be downloaded here (403 errors). `prior-art/esm2.md` is partial. The contact method (Rao) and the 8M shape are verified. The training recipe is not.

## 2026-12-07 22:40 EST · PH numbers corrected; P1 starts, P2a and P2b approved {#log-ph1}

Walter read the first `hypotheses.md` and said PH1–PH4 were not hypotheses: "our hypothesis is that loops can match performance of larger models with fewer weights and more passes". He is right. All four were things we planned to measure, not claims that could turn out false. The file now has one hypothesis, PH1, in his words, and the other three are questions Q1–Q3. Nothing had been tested, so no verdict changed.

Decisions: PD-002 option C starting with A, and PD-003 option A, both approved. P1 is built first, then P2a (deep, 2 seeds, overnight), then P2b (shallow and looped, option A).

The ESM-2 paper is parked (Walter, 2026-12-07): every download route from this machine hits a bot check. PD-003 keeps the generic training defaults. Walter will supply the paper later if he wants the real recipe.

2026-12-07: P1 task 2. Held-out set built: 10,326 unique Swiss-Prot proteins (created 2021-05-01 or later, length 30-1022). They are removed from the UniRef50 training store.

## 2026-12-07 22:45 EST · Tonight's build decisions, in one place {#log-overnight-setup}

Walter handed the overnight run to Claude (2026-12-07 ~22:20 EST): "ferry this through. If anything comes up, make decisions to keep things going." He asked for a 30-minute watcher, durable docs, the latest updates committed as they come, and the HTML pages in the repo by morning.

**Plan fixes found while building (the build plan was the first draft; the code wins):**
- Task 1: the padding test's tolerance (1e-5) was tighter than float32 rounding. Logits are about 40, and batching changes matrix shapes, so the honest difference is up to about 1e-4 (relative 1e-6). A real padding bug gives differences around 0.1 to 1. Now `atol=1e-4`, plus a check that a leaked pad token still fails the test.
- Task 1: ESM-2's checkpoint stores its rotary position numbers rounded (0.31616, not 0.31623). Recomputing them gave logit errors around 2e-3. `load_esm2` copies the stored values, as HuggingFace does.
- Task 1: HuggingFace only returns attention maps with `attn_implementation="eager"`.
- Task 3: PyTorch's default starting weights made a fresh model's logits about 40, so the starting loss was far too high. Now `init_weights` uses normal(0, 0.02) as in ESM and BERT. Starting loss with it: 3.61, near ln(33) = 3.50, the "knows nothing" value.

**Speed and the padding fix (Claude's call).** The first deep speed test ran at 128k letters/s (36.8M letters in 288 s; loss 3.61 → 2.72). The cause is padding: each 250k-letter batch holds about 800 random proteins with a mean length of 309, all padded to the longest (usually 1,024), so about 70% of the GPU's work was padding. At that speed 8 hours is only about 3.7B letters. The fix: sort each batch's proteins by length and split them into micro-batches that pad only to their own longest protein. Expected about 3× faster, so about 11B letters in 8 hours, roughly one pass over UniRef50.

Why this does not change learning: sorting happens inside one batch. Each step still uses the same random batch, and gradients from all micro-batches add up before one weight update. Nothing in the model mixes rows (LayerNorm per letter, token dropout per protein, no BatchNorm). The one trap is averaging the loss per micro-batch, which would overweight short proteins. The loss is therefore divided by the total hidden letters of the whole step, and `test_microbatch_same_gradient` checks that split and unsplit batches give the same gradient. Not done: bucketing across batches (whole steps of only short or only long proteins), which would change training noise.

**Sub-agents get stopped when Walter sends a message mid-task** (3 times tonight: Task 2 after its commit, Task 3 twice). Each restart continues from the partial work in the repo. The watcher restarts any stopped task.

**Other changes tonight:**
- Docs trim (Walter chose option b): `status.md` moved unchanged to `history/status-log.md` in both projects. Protein `notes.md` merged unchanged into `ideas.md` as "Background". Snapshots now go to HANDOFF (now) and this log (history).
- One table of every HTML page with its public link: `docs/README.md#pages-every-html-page-public-on-github-pages`.
- Looped-math training-curves page: its data folder `docs/visual/curves/` was gitignored, so the public page never had charts. Now committed.
- The protein dashboard (Task 7) will be committed to the repo as a standalone page, public at https://waltertan12.github.io/looped-transformer/protein/visual/training.html, with a progress table (letters, percent, elapsed, ETA per run).

## 2026-12-07 22:41 EST · UniRef50 store and speed test

**Data store built.** 41,236,271 proteins and 12,724,687,645 letters in the training store. 7,253 sequences that also sit in the held-out set were excluded. 0 unknown letters. The held-out set has 10,326 proteins.

**First speed test (deep model, 6 blocks).** 128,000 letters per second. Cause: each 250,000-letter batch was padded to its longest row (usually 1,024 tokens), but the average UniRef50 protein has about 309 letters. About 70% of the compute went to padding.

**Fix.** After a batch is drawn, the rows are sorted by length and split into micro-batches of at most 65,536 padded tokens. Each micro-batch is padded only to its own longest row. Gradients add up over all micro-batches, and the loss is divided by the masked letters of the whole step. One step is still one gradient over the full batch (test `test_microbatch_same_gradient`).

**Speed test again (5 minutes each, same GPU, nothing else running).**

| Model | letters per second | padding (`pad_frac`) | letters per 8 hours |
|---|---|---|---|
| Deep, 6 blocks | 410,000 (last line 409,811) | 0.23 | about 11.8 billion |
| Looped, 3 blocks x 2 loops | 411,000 (last line 411,082) | 0.23 | about 11.8 billion |

Padding fell from about 70% to 23%, and speed rose 3.2 times. The looped model costs the same compute as the deep one (same number of block passes), so equal speed is expected. 8 hours at this speed covers about 11.8 billion letters, close to the planned 10 billion.

## 2026-12-07 · Contact labels checked against TAPE (P1 task 5)

**TAPE rule.** TAPE's `ProteinnetDataset.__getitem__` (`tape/datasets.py`) builds the contact map as `np.less(squareform(pdist(item['tertiary'])), 8.0)`. It marks a pair as invalid if either letter has `valid_mask` false or if `|i-j| < 6`. Our rule is the same: distance below 8.0 on `tertiary`, then pairs with separation under 6 and invalid letters are left out.

**What `tertiary` holds.** The TAPE code does not name the atom. The pickles from `proteinea/contact_prediction` give shape `(L, 3)` for every protein (valid: 224 proteins, test: 40, none over 1,022 letters). The distance between neighbouring letters averages 3.81 Angstrom, which is the C-alpha to C-alpha spacing. So `tertiary` is one atom per letter, the C-alpha, in Angstrom. Letters with no structure have all-zero coordinates, and `valid_mask` hides them. The rule matches TAPE, so no change is needed.

**Note.** Only `valid.pickle` and `test.pickle` are in the local cache. There is no `train.pickle` for the contact reader, so the 20 reader-fit proteins come from `valid` (as Task 6 plans).

## 2026-12-07 · Scoreboard S1 and S2 code (P1 task 4)

Perplexity (S1) hides 15% of letters per protein with a fixed seed, so every model sees the same hidden positions. The helix / strand / coil probe (S2) fits a logistic regression on per-letter vectors. Sanity check: the pre-trained ESM-2 8M, last layer, fit on 20,000 letters of the training set and scored on the first 50 CB513 proteins, gets q3 = 0.736 (helix recall 0.72, strand 0.63, coil 0.81). Always-coil is 0.44, so the probe works. Code: `src/looptf/protein/score.py`.

## 2026-12-07 · Reference scores (P1 task 6)

Full scoreboard on five untrained-by-us models. Perplexity (ppl) is lower-is-better; Q3 is helix/strand/coil accuracy of the probe on CB513 (best layer); contact precision is the top L/5 predicted pairs on ProteinNet valid + test, split by distance along the chain. 228 proteins scored, 16 skipped (too long or too short). The 20 proteins that fit the contact reader come from `valid`. Random models use seed 0 and the small start weights (std 0.02). Files: `results/protein/reference/*.json`.

| Model | ppl | Q3 | best layer | contacts long | medium | short | proteins |
|---|---|---|---|---|---|---|---|
| ESM-2 8M | 12.86 | 0.742 | 6 | 0.204 | 0.211 | 0.256 | 228 |
| ESM-2 35M | 10.23 | 0.785 | 11 | 0.333 | 0.305 | 0.349 | 228 |
| Random deep (6x1) | 36.86 | 0.511 | 2 | 0.017 | 0.028 | 0.030 | 228 |
| Random shallow (3x1) | 35.69 | 0.511 | 2 | 0.017 | 0.028 | 0.030 | 228 |
| Random looped (3x2) | 34.94 | 0.511 | 2 | 0.017 | 0.028 | 0.030 | 228 |

Gates hold: ESM-2 8M beats every random model on all three checks, and 35M beats 8M on all three. The three random models have identical contact numbers because small random weights give uniform attention, so every model hands the reader the same features; the contact check cannot tell random models apart. Random perplexity (35 to 37) is worse than guessing uniformly among the 20 letters (20), because the untrained head spreads probability over all 33 tokens; read it as "untrained". A quick score (2,000 held-out proteins, last layer only, 100 contact proteins) takes about 9 seconds on the GPU for ESM-2 8M.

## 2026-12-07 · Status snapshot

**P1 is done.** We built an ESM-2-compatible model (deep, shallow and looped layouts; it matches HuggingFace ESM-2 8M exactly), a UniRef50 data store (41.2 million proteins, 12.7 billion letters, held-out set removed), a training script with length-sorted batches, a three-check scoreboard (perplexity, helix/strand/coil probe, contacts from attention), and a dashboard page.

**Reference scores** (perplexity / Q3 / long-range contact precision):
- ESM-2 8M: 12.86 / 0.742 / 0.204
- ESM-2 35M: 10.23 / 0.785 / 0.333
- Random weights: 35 to 37 / 0.511 / 0.017 (contact numbers identical across random layouts)

Both gates hold: ESM-2 8M beats random on all three checks, and 35M beats 8M.

**Speed test.** One deep run alone gets 410,000 letters per second (about 11.8 billion letters per 8 hours). With two runs side by side each gets about 197,000, so a 5 billion letter run takes about 7 hours.

**Now.** P2a (PD-003, decided) is running: deep 6x1, seeds 0 and 1, 5 billion letters each, started 23:06 EST, finishing around 06:00 EST. **Next decision:** after P2a, read the seed noise and the contact curve against the PD-003 rules, then start P2b (shallow and looped, PD-002 option A).

## 2026-12-08 06:30 EST · P2a finished, P2b started {#log-p2a-done}

P2a (deep 6×1, seeds 0 and 1, 5B letters each, 7.1 h) finished. Full scoreboard on the last checkpoints, seed 0 / seed 1: perplexity 14.95 / 14.97, helix-strand-coil Q3 0.717 / 0.713 (strand recall 0.587 / 0.586), long-range contacts 0.094 / 0.099. For comparison, ESM-2 8M scores 12.86 / 0.742 / 0.204 and random weights 35-37 / 0.511 / 0.0175. PD-003 rules 1 and 3 held; the seed gap (rule 4, the noise floor) is 0.02 in perplexity, 0.004 in Q3 and 0.005 in long contacts. Training loss fell from 3.6 to 2.49; most of that happens in the first 100M letters, which is why the raw curve looks flat (the dashboard now zooms and smooths it).

Budget by rule 2: 2.5B letters (both seeds at 80% of final gain on Q3 by 750M, on long contacts by 2.0-2.5B). Decision made while ferrying: P2b also reruns deep 6×1 at 2.5B, because the learning rate schedule is tied to a run's own length, so deep's mid-run checkpoint at 2.5B is not a fair comparison with runs that finish at 2.5B. P2b is six runs (looped 3×2, shallow 3×1, deep 6×1, two seeds each), two at a time, finishing about 15:00 EST.

## 2026-12-08 11:58 EST · P2b shallow finished, deep started {#log-p2b-shallow-done}

Shallow 3x1 pair finished at 2.5B letters. Quick scores at the end (seed 0 / 1): perplexity 15.75 / 15.70, Q3 0.680 / 0.687, long contacts 0.057 / 0.070. Looped 3x2 at the same letters and schedule: 15.55 / 15.48, 0.699 / 0.696, 0.080 / 0.100. Looped beats shallow on every score by well over the seed noise (ppl 0.02, Q3 0.004, contacts 0.005): the first half of PH1 holds on quick scores. For a rough look at the second half: the P2a deep runs at their 2.5B checkpoint (mid-schedule, so they underrate a deep run that finishes at 2.5B) were 15.18 / 15.24, 0.706 / 0.703, 0.098 / 0.093, so looped probably falls short of deep on perplexity. The P2b deep pair (started 11:40 EST, ends about 15:15) settles it; full scoreboards follow.

## 2026-12-08 15:45 EST · P2b finished: PH1 holds for structure, fails for perplexity {#log-p2b-done}

All six P2b runs finished at 2.5B letters each (same data, same learning-rate schedule ending at 2.5B, 2 seeds per shape). Full scoreboard on each last checkpoint (`results/protein/reference/p2b-*/full_*.json`, about 35 s each, after all trainings ended):

| Model (unique weights, layers of compute) | perplexity | Q3 | long contacts | medium | short |
|---|---|---|---|---|---|
| Shallow 3x1 (about 4M, 3) | 15.79 / 15.74 | 0.688 / 0.693 | 0.056 / 0.062 | 0.050 / 0.061 | 0.064 / 0.081 |
| Looped 3x2 (about 4M, 6) | 15.60 / 15.55 | 0.704 / 0.702 | 0.081 / 0.093 | 0.082 / 0.083 | 0.101 / 0.083 |
| Deep 6x1 (7.5M, 6) | 15.39 / 15.40 | 0.705 / 0.707 | 0.089 / 0.090 | 0.083 / 0.083 | 0.133 / 0.105 |
| Deep 6x1 at 5B letters (P2a) | 14.95 / 14.97 | 0.717 / 0.713 | 0.094 / 0.099 | 0.105 / 0.086 | 0.137 / 0.104 |
| ESM-2 8M | 12.86 | 0.742 | 0.204 | 0.210 | 0.256 |

Seed noise (P2a): perplexity 0.02, Q3 0.004, long contacts 0.005.

**PH1 verdict, score by score (means of 2 seeds).**
- Perplexity: looped 15.57 beats shallow 15.77 by 0.19 (10x noise), but trails deep 15.39 by 0.18 (9x noise). Fails "match". Loops recover about half the shallow-to-deep gap.
- Q3: looped 0.703 beats shallow 0.691 by 0.013 (3x noise) and is 0.003 behind deep 0.706, inside noise. Holds.
- Long contacts: looped 0.087 beats shallow 0.059 by 0.028 (5x noise) and is 0.002 behind deep 0.090, inside noise. Holds, with a caveat: the two looped seeds differ by 0.012, more than the 0.005 noise floor from P2a, so the floor may be too tight for looped models. A third seed would settle it.
- Medium contacts match deep (0.083 vs 0.083); short contacts trail deep (0.092 vs 0.119).

This is the split `hypotheses.md` predicted: perplexity leans on capacity (remembering many protein families), which needs distinct weights; structure and long contacts lean on steps, which loops supply. Same pattern as the looped-math track (loops buy steps, weights buy capacity).

**Late payoff (parked question in `ideas.md`).** No sign of it for perplexity: looped's gap to deep at the same letters and schedule grew from about 0.08 at 0.75B to 0.18 at 2.5B. On long contacts looped caught up with deep by 2.0B and stayed level. Doubling deep's letters (P2a, 5B) gains 0.43 perplexity, more than the whole looped-to-deep gap: for perplexity, more data beats more passes at this size.

Next: decision card PD-004 (`decisions.md`). No GPU work is queued.

## 2026-12-08 · Amino-acid map on our own models {#log-p0-ours}

Reran the P0 embedding test (`scripts/protein_p0.py` functions) on the input embedding table of all 8 trained models, an untrained model (init_weights, seed 0) and ESM-2 8M, plus every checkpoint of the two P2a deep runs. CPU only, a few minutes. Script `scripts/protein_p0_ours.py`, output `results/protein/p0/p0_ours.json`.

| Model | nearest in group | r(PC1, hydropathy) | k-means ARI |
|---|---|---|---|
| ESM-2 8M | 0.70 | 0.80 | 0.62 |
| Deep 5B s0 / s1 | 0.70 / 0.60 | 0.82 / 0.77 | 0.42 / 0.39 |
| Deep 2.5B s0 / s1 | 0.65 / 0.65 | 0.74 / 0.71 | 0.51 / 0.45 |
| Looped 2.5B s0 / s1 | 0.65 / 0.65 | 0.71 / 0.72 | 0.32 / 0.52 |
| Shallow 2.5B s0 / s1 | 0.70 / 0.60 | 0.72 / 0.65 | 0.38 / 0.42 |
| Untrained | 0.10 | 0.28 | -0.03 |

Chance for nearest-in-group is 0.14 (95th percentile 0.30); no label shuffle reached any trained model. Our models match ESM-2 on nearest neighbours and hydropathy and trail it on unlabeled clustering. Shape makes no difference beyond seed spread, as expected: all shapes share the same embedding table. Over training (P2a deep), nearest-in-group reaches 0.50–0.55 by 0.75B letters, while hydropathy r rises steadily from about 0.5 at 0.75B to 0.77–0.82 at 5B. k-means puts cysteine (7 of 8) and histidine (6 of 8) with the aromatics, VLIM is always one cluster; ESM-2 puts histidine with the bases. PC1 signs are flipped to point toward greasy (signs are arbitrary). Page: `docs/protein/visual/amino-acids-ours.html`.

## 2026-12-08 night · Why loops lag on perplexity: two eval-only checks {#log-depth-probe}

Walter asked why looping closes only half the perplexity gap when it matches deep on structure. Our working story: perplexity needs stored family knowledge (weights), structure needs reusable computation (passes). Two checks on the six P2b checkpoints, no training, under 3 minutes of GPU. Predictions were written in chat before the run. Script `scripts/protein_depth_probe.py`, summary `results/protein/depth_probe/summary.json`, page `docs/protein/visual/depth-probe.html`.

**Check 1, every score read after each block** (final layer norm and output head applied to middle blocks, contact reader refit on the first k blocks' attention). Means of 2 seeds. Looped's second pass gains 1.29 perplexity, 0.026 Q3, 0.040 long contacts. Deep's last three blocks gain 2.74, 0.037, 0.040. So the second pass matches deep's second half on long contacts, gets 69% of its Q3 gain and 47% of its perplexity gain. Rough: middle blocks were never trained to be read, and deep's block 3 starts worse (18.1) than looped's (16.9). Prediction 1 (second pass helps structure much more than perplexity): partly.

**Check 2, where the perplexity gap lives.** Held-out proteins split into fifths by ESM-2 35M perplexity, by ESM-2 35M's gain over 8M (a "needs more weights" proxy), and by length. In every fifth of every split looped closes 46-59% of the shallow-to-deep gap. Per protein, the looped-minus-deep gap does not correlate with the 35M-over-8M gain (r = -0.02). The absolute gap is biggest on easy proteins (0.67 shallow-to-deep) and smallest on the hardest (0.11). Prediction 2 (gap concentrated on hard or capacity-hungry proteins): not seen.

**Meaning.** The simple storage story is weaker: the shortfall is spread evenly, not piled up where storage matters most. Two explanations remain: storage spread thinly over everything, or slower learning per letter. The gap growing over training (0.08 to 0.18) leans toward storage. Distillation (PD-004 F) separates them: if a teacher lets looped catch deep, it was slow learning.

## 2026-12-08 23:06 · P2c started: UniRef90 store built {#log-p2c-build}

`scripts/protein_build_uniref90.py` built `data/protein/uniref90/` in 10 minutes (CPU). From `build.json`: 41,243,524 UniRef50 clusters in the XML, 125,724,408 UniRef90 sequences (all mapped to a UniRef50 cluster, 0 unmapped), 46.8B letters. Left out of training: 7,431 UniRef90 clusters that contain a held-out protein's UniProt accession, and 9,274 sequences identical to a held-out sequence (the two sets overlap). Kept: 125,715,107 sequences in 41,242,630 clusters, 3.05 per cluster on average. Training picks a cluster uniformly, then a member uniformly. P2c deep 6x1 pair started 23:06 at 196k letters/s each, same speed as P2b.

## 2026-12-09 08:10 · P2c done: UniRef90 sampling makes no clear difference at 2.5B letters {#log-p2c-done}

Six runs (shallow 3x1, looped 3x2, deep 6x1, 2 seeds each, 2.5B letters, same code and schedule as P2b), trained on the UniRef90 store: pick a UniRef50 cluster, then a UniRef90 member inside it. Full scoreboard on the final checkpoints, against P2b (UniRef50 representatives only). Seed 0 / seed 1, then the difference of the means (P2c minus P2b).

| Shape | Score | P2b | P2c | Diff | Rule (PD-007) |
|---|---|---|---|---|---|
| Shallow | perplexity | 15.79 / 15.74 | 15.82 / 15.75 | +0.02 | no clear change |
| Shallow | Q3 | 0.688 / 0.693 | 0.684 / 0.691 | -0.003 | no clear change |
| Shallow | long contacts | 0.056 / 0.062 | 0.062 / 0.069 | +0.007 | no clear change |
| Looped | perplexity | 15.60 / 15.55 | 15.64 / 15.57 | +0.03 | no clear change |
| Looped | Q3 | 0.704 / 0.702 | 0.702 / 0.705 | 0.000 | no clear change |
| Looped | long contacts | 0.081 / 0.093 | 0.079 / 0.096 | 0.000 | no clear change |
| Deep | perplexity | 15.39 / 15.40 | 15.36 / 15.40 | -0.01 | no clear change |
| Deep | Q3 | 0.705 / 0.707 | 0.708 / 0.705 | 0.000 | no clear change |
| Deep | long contacts | 0.089 / 0.090 | 0.095 / 0.078 | -0.003 | no clear change |

Rule: a change counts only if both P2c seeds beat (or trail) both P2b seeds by more than the P2a seed noise (perplexity 0.02, Q3 0.004, long contacts 0.005). No score on any shape passes in either direction. Strand recall and medium and short contacts also move by less than their seed spread.

**Meaning.** At our budget, showing each family as varied UniRef90 members instead of one fixed representative changes nothing measurable. This matches the expectation written before the runs: at 2.5B letters we see each cluster about 0.2 times and never repeat a sequence, so the main job of UniRef90 sampling in ESM-2 (avoiding many repeats over about 60 passes) does not arise. The store stays useful for longer runs (option H), where repeats would start. The loop result also reproduces on new data: looped closes 44% of the shallow-to-deep perplexity gap (P2b: 51%) and matches deep on Q3 and long contacts. Note: P2c used a slightly stricter held-out rule (UniRef90 clusters holding a test protein removed), so a tiny perplexity penalty from that cannot be ruled out, but none shows.

## 2026-12-09 · Attention speed test (PD-005, no training) {#log-attn-bench}

Walter asked for a small test of FlashAttention. Scripts `scripts/protein_attn_bench.py` and `scripts/protein_attn_flex_bench.py`, one real 250k-letter batch (905 proteins, 5 length-sorted micro-batches, 22.4% padding), RTX 5090, PyTorch 2.11.

- **FlashAttention refuses our current call.** With the padding mask (`attn_mask=bias`), PyTorch's flash kernel reports "no available kernel". Without a mask it runs. With the mask, PyTorch falls back to its slower "efficient" or cuDNN kernels.
- **Attention alone, forward and backward over the batch, one layer:** current 34 ms. Flash without a mask (wrong, attends to padding, timing only) 14 ms. **FlexAttention with the padding mask, compiled: 7.6 ms (4.5x faster), correct:** outputs match the current path within bf16 rounding (max difference 0.016 on random inputs). It is faster than flash-without-mask because it skips the padded blocks entirely.
- **Whole training step (deep 6x1):** current 585 ms (about 427k letters/s alone). Dropping the mask (flash) gives 465 ms, a 1.26x ceiling for flash. FlexAttention should do better, about 1.35-1.4x by arithmetic (6 layers x 34 ms down to 6 x 7.6 ms), not yet measured end to end.
- **Engineering catch before using it:** compiled FlexAttention recompiles for every new micro-batch width. Training needs widths rounded up to a few fixed sizes (for example multiples of 128), or packing to one fixed row length, which also removes the 22% padding in the rest of the model.

## 2026-12-09 · FlexAttention passes all 8 checks (PD-005 option A) {#log-flex-done}

Walter chose option A and asked for the tests. Code: `ProteinConfig.attn` / `--attn flex` (default stays `sdpa`), `flex_attn` and `padding_block_mask` in `src/looptf/protein/model.py`. Eval code (scoreboard, contact readers) still uses the explicit-table path. Scripts `scripts/protein_flex_check.py` (tests 1-5, 8 alone) and `scripts/protein_flex_compare.py` (tests 7-8 paired). Outputs `results/protein/flex_check.json`, `results/protein/flex_compare.json`.

- **Design change from the brief: dynamic shapes, no width rounding.** With fixed shapes and widths rounded to 128, the compiled kernel hit PyTorch's recompile limit (the last chunk's row count changes every step), fell back to the unfused path and ran out of GPU memory. With `dynamic=True` it compiles twice, then never again (3 graphs over 300 steps, one 2.2 s step after warm-up). No width rounding needed, so no extra padding.
- **Tests 1-3, same gradients on all three shapes.** Against a full-precision (fp32) reference, per-weight gradient error: today's bf16 path median 0.6% / 2.4% / 0.9% (deep / shallow / looped), flex 0.6% / 2.4% / 0.9%. Flex vs today: median 0.1%. Loss equal to 3-4 decimals. Flex is as close to exact as today's code.
- **Test 4, odd lengths** (2, 50, 127, 128, 129, 300, 1,024 tokens in one batch): same as above, no NaN.
- **Test 5, no recompile storm:** passes (see the first bullet).
- **Test 6, old checkpoint scores unchanged:** P2b deep s0 rescored on the new code. Perplexity and Q3 identical to the last digit. Contacts moved by up to 0.0007, but a second rescore moved them by up to 0.001 again: the contact score has its own small run-to-run noise (well under the 0.005 seed noise), unrelated to this change. Stored scores were restored, not overwritten.
- **Test 7, loss tracks P2b:** two 15-minute deep runs (seeds 0 and 1, side by side, same data order as P2b deep). Mean loss difference from the matching P2b seed over steps 200-900: 0.0007 / 0.0008. The gap between P2b's two seeds over the same steps: 0.0084. So flex tracks P2b about 10x closer than seed noise.
- **Test 8, speed:** one run alone 423k to 535k letters/s (1.26x, step 590 to 456 ms). Two runs side by side 196k to 257k letters/s each (1.31x). Peak memory unchanged (8.0 GB). A 2.5B-letter deep pair drops from about 3.6 h to about 2.7 h. Below the 1.35-1.4x guessed from attention alone: the rest of the step (feed-forward, 22% padding there too) now dominates.
- **Verdict:** use `--attn flex` for new runs. Results stay comparable with P2b/P2c. Packing (option B) would be the next speed step and is parked until long runs.

## 2026-12-09 · E1 planned and launched: one full pass for all three shapes (PD-008) {#log-e1-start}

Walter asked how long one full pass over the data takes and chose to run it for deep, shallow and looped. Measured: one pass is 11.8B letters (41.2M families, 286 letters each after cropping). Before that he asked whether 5B would show a UniRef90 effect. The ESM-2 paper (now read, `prior-art/esm2.md` section 0) tested UniRef90 sampling at about 200B tokens on a 150M model and found no gain (slightly worse). So E1 is about how close we get to ESM-2 8M and about the loop gap at more data, not about UniRef90. Plan, estimates and the readouts written before the runs: [PD-008](decisions.md#pd-008). Queue `scripts/protein_e1_queue.sh`, log `results/protein/e1-queue.log`, per-run logs `results/protein/e1-logs/`.

## 2026-12-10 00:22 · E1 shallow seed 0 done: 11.8B letters buys 0.66 perplexity over 2.5B {#log-e1-shallow-s0}

First of the six E1 runs to finish. `e1-u90-shallow-s0`, shape 3x1, one full pass over the UniRef50 families with UniRef90 member sampling and FlexAttention, 11.8B letters in 6 h 52 min at about 478k letters/s. No crash, no restart, no intervention. Lane B moved straight on to `e1-u90-looped-s0` at 00:22.

**Quick scoreboard, final checkpoint, against the same shape at 2.5B.** All four rows are quick scoreboards (90 proteins), so they compare like with like. The full scoreboards for E1 run at the end of the queue, after all three shapes finish, so E1's full numbers are not available yet.

| Run | Letters | Perplexity | Q3 | Long contacts |
|---|---|---|---|---|
| **E1 shallow seed 0** | **11.8B** | **15.09** | **0.693** | **0.069** |
| P2b shallow seed 0 | 2.5B | 15.75 | 0.680 | 0.057 |
| P2b shallow seed 1 | 2.5B | 15.70 | 0.687 | 0.070 |
| P2c shallow seed 0 (UniRef90) | 2.5B | 15.78 | 0.677 | 0.059 |
| P2c shallow seed 1 (UniRef90) | 2.5B | 15.70 | 0.687 | 0.073 |

**What 4.7 times the data bought on this shape.** Perplexity fell 0.66 against the mean of the four 2.5B runs (15.73). Q3 rose 0.010, which is about the size of the seed gap, so it is suggestive and not yet solid. Long contacts did not move: 0.069 sits inside the 0.057 to 0.073 range the 2.5B seeds already covered.

**Reading it.** The 2.5B-to-5B step on deep (P2a) bought 0.44 perplexity. This 2.5B-to-11.8B step on shallow bought 0.66, so the gain per doubling keeps shrinking as expected and nothing has broken. The honest headline is that more data moves perplexity and leaves our structure scores where they were. Against ESM-2 8M's full scoreboard (perplexity 12.86, Q3 0.742, long contacts 0.204) the contact gap is still the wide one, and one full pass has not narrowed it.

**Caution.** This is one seed, on the quick scoreboard, for one shape. Seed 1 and the full scoreboards come later, and the shape comparison needs deep and looped, which are still running.

**Still to run:** deep seed 0 (at 6.4B, due about 05:30), looped seed 0 (just started, due about 09:30), then all three seed-1 runs, due about 01:30 on 2026-12-11. The full scoreboards for the seed-0 runs follow once all three lanes are finished.

## 2026-12-10 06:05 · E1 deep seed 0 done: the deep-to-shallow gap widens with more data {#log-e1-deep-s0}

`e1-u90-deep-s0`, shape 6x1, one full pass of 11.8B letters in 12 h 35 min at about 265k letters/s while sharing the GPU. No crash, no restart, no intervention. Lane A exited cleanly and released its lock entry, leaving looped alone on the GPU, where it immediately sped up from 259k to 538k letters/s.

**Quick scoreboards, final checkpoints.** Every row is a quick scoreboard on 90 proteins except the ESM-2 row, which is a full scoreboard. E1's own full scoreboards run after looped finishes, so they do not exist yet.

| Run | Shape | Letters | Perplexity | Q3 | Long contacts |
|---|---|---|---|---|---|
| **E1 deep seed 0** | 6x1 | **11.8B** | **14.17** | **0.717** | **0.130** |
| **E1 shallow seed 0** | 3x1 | **11.8B** | **15.09** | **0.693** | **0.069** |
| P2a deep seed 0 | 6x1 | 5.0B | 14.77 | 0.711 | 0.104 |
| P2b deep seed 0 | 6x1 | 2.5B | 15.27 | 0.700 | 0.092 |
| P2b shallow seed 0 | 3x1 | 2.5B | 15.75 | 0.680 | 0.057 |
| ESM-2 8M (full) | 6x1 | about 1T | 12.86 | 0.742 | 0.204 |

**What more data bought deep.** Perplexity fell 0.60 from P2a's 5.0B to E1's 11.8B, and 1.10 from P2b's 2.5B. Each doubling buys less: 2.5B to 5.0B gave 0.50, and 5.0B to 11.8B, which is more than a doubling, gave 0.60.

**The finding worth keeping: the deep-to-shallow gap grew.** At 2.5B (P2b, both shapes on the same schedule) deep beat shallow by 0.48 perplexity. At 11.8B, with both shapes again on the same schedule, deep beats shallow by 0.92. Depth is worth about twice as much at one full pass as it was at a fifth of one. The structure scores say the same thing more strongly: Q3 0.717 against 0.693, and long contacts 0.130 against 0.069, so deep's contact score is nearly double shallow's.

**Why that matters for the loop question.** PH1 asked whether looping a shallow stack recovers what depth gives. P2b answered "about half of it" at 2.5B. If the quantity being recovered has itself doubled, looped has a harder target than before, and whether it keeps pace is the one number E1 exists to produce. Looped is at 5.8B and due about 09:26.

**Two cautions.** Deep's Q3 has been flat between 0.717 and 0.719 since 7.5B while its perplexity kept falling, so more data has stopped buying secondary structure on this shape. Its long-contact readings bounce between 0.123 and 0.130 over the last four checkpoints, so 0.130 is the top of a noisy band and not a measured improvement over 0.123. The full scoreboard decides both.

**Against ESM-2 8M** the remaining gaps are 1.31 perplexity, 0.025 Q3 and 0.074 long contacts. One full pass over our data closed part of the perplexity gap and left the contact gap as the wide one, which is the same shape of result E1 shallow gave.

**Still to run:** looped seed 0 (5.8B, due about 09:26), then the full scoreboards for all three seed-0 shapes, then the three seed-1 runs, due about 05:15 on 2026-12-11.

## 2026-12-10 09:29 · E1 seed 0 complete: looping recovers half the depth gap in perplexity and almost none of it in contacts {#log-e1-seed0-done}

All three shapes finished one full pass over the UniRef50 families (11.8B letters) with UniRef90 member sampling and FlexAttention, on one identical schedule, seed 0. Full scoreboards for all three ran at 09:28 to 09:29. Total 16 h for seed 0. No crash, no restart, no intervention at any point. Seed 1 started at 09:29:47.

**Full scoreboards, 228 proteins for contacts.** Every row is a full scoreboard, so these are comparable.

| Run | Shape | Letters | Perplexity | Q3 | Long contacts | Medium | Short |
|---|---|---|---|---|---|---|---|
| **E1 deep s0** | 6x1 | 11.8B | **14.340** | **0.7224** | **0.1224** | 0.1047 | 0.1036 |
| **E1 looped s0** | 3x2 | 11.8B | **14.809** | **0.7196** | **0.0847** | 0.0790 | 0.0981 |
| **E1 shallow s0** | 3x1 | 11.8B | **15.233** | **0.6997** | **0.0697** | 0.0530 | 0.0785 |
| P2a deep s0 | 6x1 | 5.0B | 14.947 | 0.7169 | 0.0942 | 0.1050 | 0.1372 |
| P2b deep s0 | 6x1 | 2.5B | 15.389 | 0.7050 | 0.0886 | 0.0829 | 0.1327 |
| P2b looped s0 | 3x2 | 2.5B | 15.602 | 0.7045 | 0.0815 | 0.0819 | 0.1006 |
| P2b shallow s0 | 3x1 | 2.5B | 15.790 | 0.6883 | 0.0562 | 0.0498 | 0.0639 |
| ESM-2 8M | 6x1 | about 1T | 12.863 | 0.7422 | 0.2038 | 0.2105 | 0.2558 |

**The loop-gap share, computed the same way at both budgets.** Share means the fraction of the deep-to-shallow gap that looped recovers.

| Score | E1 at 11.8B | P2b at 2.5B |
|---|---|---|
| Perplexity | 47% of a 0.893 gap | 47% of a 0.401 gap |
| Q3 | 88% of a 0.0227 gap | 97% of a 0.0167 gap |
| Long contacts | **28%** of a 0.0527 gap | **78%** of a 0.0324 gap |

**Reading it.**

1. **The perplexity share is identical at 47% while the gap more than doubled.** Two budgets a factor of 4.7 apart give the same fraction, so looping recovers a constant share of depth rather than a constant amount. In absolute terms looping is worth more with more data: 0.19 perplexity at 2.5B, 0.42 at 11.8B.
2. **Looping still gives almost all of deep's secondary structure.** 88% of a small gap, against 97% before. On Q3 a looped 3x2 is close to a deep 6x1.
3. **Looping lost most of deep's contact advantage.** This is the new result and it reverses the P2b reading. At 2.5B looped recovered 78% of the long-contact gap, which is where the "looped ties deep on structure" line came from. At 11.8B it recovers 28%. Deep's long-contact score grew from 0.0886 to 0.1224 with more data while looped's grew only from 0.0815 to 0.0847. More data buys deep long-range contacts and does not buy them for looped.
4. **Against ESM-2 8M** the gaps for our best model, deep, are 1.48 perplexity, 0.020 Q3 and 0.081 long contacts. One full pass cut the perplexity gap from 2.53 at 2.5B to 1.48 and the long-contact gap from 0.115 to 0.081. Contacts remain the wide one: deep is at 60% of ESM-2's long-contact score.
5. **One oddity to keep an eye on.** E1 deep's short-range contacts, 0.1036, are worse than P2a deep's at 5.0B, 0.1372, and worse than P2b deep's at 2.5B, 0.1327, even though its long-range contacts are much better. Medium is unchanged. Every other number improved with more data. This is one seed and may be noise, and seed 1 will say.

**What one seed settles and what it does not.** The perplexity ordering is safe: the deep-to-looped-to-shallow gaps of 0.47 and 0.42 are far larger than the 0.0084 seed spread measured in the FlexAttention checks, so the ranking and the 47% share will not change. The contact finding is the one that needs seed 1: the long-contact differences of 0.015 to 0.038 are larger than the 0.001 run-to-run noise measured on rescoring but we have no two-seed estimate for contacts at this budget, and P2b's looped seeds differed by 0.02 on this score. Treat the 28% as provisional until seed 1 lands.

**Seed 1, started 09:29:47.** Lane A deep, lane B shallow then looped, same schedule. From measured speeds: shallow about 16:21, deep about 21:51, looped about 01:20 on 2026-12-11, then its full scoreboards. Nothing waits on Walter to keep it running.

## 2026-12-10 16:20 · E1 shallow seed 1 done: a 0.11 perplexity seed spread, and medium contacts differ by half their value {#log-e1-shallow-s1}

Shallow 3x1 seed 1 finished its full pass at 16:20:37, 11.8B letters in 6h51m at 480k letters per second, no crash and no restart. The lane moved straight on to looped seed 1, PID 1076505, at 16:20:37. Deep seed 1 keeps running in the other lane at 6.58B letters.

**Final quick scoreboard, 90 proteins, shallow at 11.8B both seeds.**

| | Perplexity | Q3 | Long | Medium | Short |
|---|---|---|---|---|---|
| shallow seed 1 | 14.980 | 0.7002 | 0.0760 | 0.0741 | 0.0843 |
| shallow seed 0 | 15.091 | 0.6934 | 0.0694 | 0.0505 | 0.0812 |
| two-seed mean | 15.036 | 0.6968 | 0.0727 | 0.0623 | 0.0828 |

**The perplexity seed spread is 0.111 on a full pass.** That is thirteen times the 0.0084 floor measured on the short FlexAttention checks, so the floor does not transfer to a full-length run and should not be quoted for E1. Seed 1 was ahead of seed 0 at eleven of its twelve shared checkpoints and the margin held between 0.09 and 0.13 from 2.5B onward, so this is a steady offset between two runs rather than a late divergence. Q3 differs by 0.0068, which is a third of the whole deep-to-shallow Q3 gap.

**Medium-range contacts differ between the two seeds by 0.0236, or 47 percent of the seed-0 value.** Long differs by 0.0066 and short by 0.0031. One seed's medium-contact number is therefore close to useless on its own at this sample size. The quick scoreboard uses 90 proteins and the full scoreboard uses 228, so the full numbers should be tighter, but a difference this large is a warning about every contact reading in the seed-0 write-up.

**What this does to the loop-gap share.** The share divides by the deep-to-shallow gap, so a 0.111 wobble in the shallow endpoint moves the perplexity share by about 6 points on a 0.89 gap. The honest form is a two-seed mean with that spread attached, not a single percent. On contacts the spread is a larger fraction of the gap than the gap itself in places, which is the subject of the live question below.

**The live question, carried from the check-ins.** The within-seed depth gap on long contacts, deep minus shallow at matched letters, averages +0.0294 across seed 0's first twelve checkpoints and +0.0017 across seed 1's. Seed 0 was positive at eleven of twelve, seed 1 at seven of twelve. So depth bought about 0.03 of long-contact accuracy in seed 0 and nothing measurable in seed 1. Deep seed 1 has 5.2B letters left, so it can still climb, but twelve checkpoints have not shown it starting. If it does not, the seed-0 claim that more data buys deep long-range contacts and buys looped almost none does not reproduce, and the 28 percent long-contact share becomes unreportable rather than imprecise.

**Unaffected.** Perplexity and Q3 still separate the three shapes cleanly in both seeds. Shallow's two seeds span 14.980 to 15.091 while deep sits near 14.34 and looped near 14.81, so the ordering and the rough size of the depth gap survive the spread with room to spare.

## 2026-12-10 22:04 · E1 deep seed 1 done: the two deep seeds agree to 0.009 perplexity and differ by 0.044 on long contacts {#log-e1-deep-s1}

Deep 6x1 seed 1 finished its full pass at 22:04:42, 11.8B letters in 12h35m at 256k letters per second, no crash and no restart. Looped seed 1 now has the GPU alone and has sped up from 274k to 538k letters per second, which confirms the measured solo rate. Looped is at 5.76B letters, so it should finish near 01:15 on 2026-12-11, then the queue runs the three full scoreboards.

**Final quick scoreboard, 90 proteins, deep at 11.8B both seeds.**

| | Perplexity | Q3 | Long | Medium | Short |
|---|---|---|---|---|---|
| deep seed 1 | 14.180 | 0.7165 | 0.0856 | 0.0962 | 0.1126 |
| deep seed 0 | 14.171 | 0.7173 | 0.1300 | 0.1045 | 0.1061 |
| two-seed mean | 14.176 | 0.7169 | 0.1078 | 0.1004 | 0.1094 |

**The headline is a measurement result, not a model result.** The two deep seeds finish 0.009 apart on perplexity and 0.0008 apart on Q3, which is as close as two independent runs can reasonably land. On long-range contacts they finish 0.0444 apart. Two runs that agree to a hundredth on the loss cannot genuinely differ by a third of their value on structure, so the 0.0444 is the probe talking, not the models.

**This is larger than the effect it was meant to measure.** Seed 0's full-scoreboard deep-to-shallow long-contact gap, the gap whose recovery gave the 28 percent loop share, was 0.0527. The spread between deep's own two seeds on the same reading is 0.0444, or 84 percent of it. A single seed's long-contact number therefore cannot support a claim about shape at this budget.

**Deep seed 1 tracked seed 0 closely all the way on perplexity.** Across twenty-four matched checkpoints the gap opened to 0.103 at 1.0B, closed through the middle of the schedule, and sat inside 0.01 for the last six checkpoints. Compare the shallow pair, which held a steady 0.11 offset throughout. So the per-shape seed spread on perplexity is about 0.009 for deep and about 0.111 for shallow, and the shallow figure is the one that limits the loop-share precision.

**The depth effect on contacts, measured within each seed.** Deep minus shallow long contacts at matched letters averages +0.0410 across seed 0's twenty-three shared checkpoints and +0.0046 across seed 1's. Seed 0 was positive at twenty-two of twenty-three, seed 1 at fourteen of twenty-three. Both means are positive, so depth does help long-range contacts in both seeds, but the size differs by a factor of nine and the 90-protein probe cannot resolve which figure is closer to the truth.

**The short-contact oddity from seed 0 repeats.** E1 deep seed 1's short-range contacts read 0.1126 on the quick scoreboard against seed 0's 0.1061, both near 0.11, and both well below P2a deep's 0.1372 and P2b deep's 0.1327 at smaller budgets. Two seeds agreeing makes this more likely to be real than the single-seed reading suggested this morning. The full scoreboards will confirm it.

**What the final write-up can and cannot say.** Perplexity and Q3 will be reported as two-seed means with the per-shape spreads attached, and the ordering and the rough loop share on those two scores are safe. On contacts only the 228-protein full scoreboards should be quoted, both seeds should be given separately, and the resolution limit found here should be stated rather than hidden inside an average. If the full scoreboards show the same seed spread as the quick ones, E1 cannot answer the structural half of PH1 and a larger contact set is the obvious next card.

## 2026-12-11 01:28 · E1 complete, two seeds: looping recovers 48 percent of the depth gap in perplexity, and the long-contact reading cannot be used at all {#log-e1-done}

PD-008 finished at 01:28:34. Looped seed 1 completed its full pass at 01:27:09, then the queue ran the three 228-protein full scoreboards in 85 seconds and printed ALL DONE. Six full passes over 11.8B letters each, three shapes times two seeds, all on one 5090, no crash, no restart and no intervention at any point across 32 hours.

**The full scoreboards, 228 proteins, 11.8B letters, both seeds and their means.**

| Shape | Seed | Perplexity | Q3 | Long | Medium | Short |
|---|---|---|---|---|---|---|
| deep 6x1 | 0 | 14.340 | 0.7224 | 0.1224 | 0.1047 | 0.1036 |
| deep 6x1 | 1 | 14.333 | 0.7197 | 0.0920 | 0.0974 | 0.1128 |
| **deep 6x1** | **mean** | **14.337** | **0.7211** | **0.1072** | **0.1011** | **0.1082** |
| looped 3x2 | 0 | 14.809 | 0.7196 | 0.0847 | 0.0790 | 0.0981 |
| looped 3x2 | 1 | 14.746 | 0.7211 | 0.1143 | 0.0853 | 0.0902 |
| **looped 3x2** | **mean** | **14.777** | **0.7204** | **0.0995** | **0.0821** | **0.0942** |
| shallow 3x1 | 0 | 15.233 | 0.6997 | 0.0697 | 0.0530 | 0.0785 |
| shallow 3x1 | 1 | 15.141 | 0.7050 | 0.0676 | 0.0697 | 0.0869 |
| **shallow 3x1** | **mean** | **15.187** | **0.7023** | **0.0687** | **0.0613** | **0.0827** |
| ESM-2 8M | - | 12.863 | 0.7422 | 0.2038 | 0.2105 | 0.2558 |

**The loop-gap share, per seed and from the means.** Share is the fraction of the deep-to-shallow gap that looped recovers.

| Score | Seed 0 | Seed 1 | From the means | Usable? |
|---|---|---|---|---|
| Perplexity | 47.4% | 48.9% | **48.1%** | yes, the two seeds agree to 1.5 points |
| Medium contacts | 50.2% | 56.3% | **52.4%** | yes, the two seeds agree to 6 points |
| Q3 | 87.7% | 109.4% | 96.2% | directionally, both seeds say looping gives nearly all of deep's Q3 |
| Short contacts | 78.4% | 12.7% | 45.0% | no |
| Long contacts | 28.5% | **191.3%** | 80.1% | no |

**The answer to PH1 on perplexity, and it is a clean one. Looping recovers 48 percent of the depth gap, and the two seeds agree to 1.5 points.** The gap itself is 0.85 perplexity and the per-shape seed spreads on the full scoreboard are 0.006 for deep, 0.063 for looped and 0.092 for shallow, so the measurement is comfortably larger than its own noise. Put beside P2b's 47 percent at 2.5B letters, measured the same way, this says the share is stable across a 4.7-fold change in data budget while the gap it divides grows from 0.40 to 0.85. Looping buys a constant fraction of depth, not a constant amount, and in absolute terms it is worth more with more data: 0.19 perplexity at 2.5B and 0.41 here.

**The long-contact reading is unusable, and that is the second finding of E1.** Seed 0 says looping recovers 28 percent of the depth gap on long-range contacts. Seed 1 says 191 percent, which is to say looped scores above deep. The two seeds do not disagree about size, they disagree about order. Deep's two seeds differ by 0.0304 on this score and looped's by 0.0296, while shallow's differ by only 0.0022, so the instability is in the two deeper shapes rather than across the board. Those swings are 58 and 56 percent of the 0.0527 depth gap that seed 0's 28 percent was computed from. One seed cannot support a claim about shape here, and averaging the two produces 80 percent, a number with no meaning because its two inputs straddle the thing being measured.

**Going to 228 proteins did not rescue it.** The 90-protein quick scoreboard showed the same flip during the run, and the 228-protein full scoreboard reproduces it: deep 0.1224 then 0.0920, looped 0.0847 then 0.1143. Two and a half times the proteins moved deep seed 1's figure from 0.0856 to 0.0920 and left the ordering reversed. So the problem is not sample size in the protein set alone.

**Medium-range contacts, by contrast, do work.** The two seeds give 50.2 and 56.3 percent, a 6-point spread on a share, from a depth gap of 0.0397 and seed spreads of 0.0073 for deep and 0.0063 for looped. That is the one structural score E1 can report: **looping recovers about half of depth's medium-range contact advantage.** It is worth asking why medium behaves and long does not, and the honest answer is that we do not know yet.

**So E1 answers half of PH1.** On how well the model predicts amino acids, looping recovers 48 percent of depth, firmly. On secondary structure, looping recovers nearly all of it. On medium-range contacts, about half. On long-range contacts, which is the part people care about most for structure, E1 cannot say, and a bigger or better-conditioned contact evaluation is the obvious next card rather than more training.

**The short-contact oddity is real.** E1 deep's short-range contacts are 0.1036 and 0.1128 across the two seeds, mean 0.1082, against P2a deep's 0.1372 at 5.0B letters and P2b deep's 0.1327 at 2.5B. Both seeds land below both smaller-budget runs and the seed spread is only 0.0092, so this is not noise: **E1 deep got worse at short-range contacts while getting better at everything else.** Long contacts rose over the same change, 0.0886 at 2.5B to 0.1072 here. A model trading short-range for long-range contact structure as it sees more data is interesting and unexplained.

**Against ESM-2 8M**, our best model by perplexity is deep at a two-seed mean of 14.337, so 1.474 behind ESM-2's 12.863. On Q3 the gap is 0.0211 and on long contacts 0.0966, which puts deep at 53 percent of ESM-2's long-contact score. One full pass cut the perplexity gap from 2.53 at 2.5B to 1.47. Contacts remain the wide gap, and the measurement problem above means we cannot yet tell how much of that gap is the model and how much is the probe.

**What was decided alone overnight.** Nothing about the experiment design, the schedule or the code changed. The only calls made were about what to report: the 0.0084 seed-spread figure from the FlexAttention checks was dropped once a full pass showed per-shape spreads of 0.006 to 0.092 on perplexity, and the decision was made to report contacts per seed rather than as a mean once the ordering flip appeared. Both are written up here rather than applied silently.

**Where everything is.** Runs in `results/protein/runs/e1-u90-{deep,shallow,looped}-s{0,1}/`, full scoreboards in `results/protein/reference/e1-u90-{shape}-s{seed}/full_11800020969.json`, queue log `results/protein/e1-queue.log`, per-run logs `results/protein/e1-logs/`. Card [PD-008](decisions.md#pd-008). Milestones along the way: [shallow s0](#log-e1-shallow-s0), [deep s0](#log-e1-deep-s0), [seed 0 complete](#log-e1-seed0-done), [shallow s1](#log-e1-shallow-s1), [deep s1](#log-e1-deep-s1).

<a id="log-aa-map-e1"></a>
## 2026-12-11 · Amino-acid map rerun with the six E1 models: longer training changes little

**What.** Added the six E1 runs (11.8B letters, both seeds) to `scripts/protein_p0_ours.py`, and their 24-checkpoint series to the trajectory data. Rebuilt `docs/protein/visual/amino-acids-ours.html`. The over-training chart now shows the two deep E1 runs to 11.8B instead of the two P2a runs to 5B. CPU only, a few minutes, nothing on the GPU.

| Model (11.8B) | Nearest in group | r hydropathy | k-means ARI |
|---|---|---|---|
| deep s0 / s1 | 60% / 60% | 0.85 / 0.78 | 0.52 / 0.39 |
| looped s0 / s1 | 65% / 65% | 0.81 / 0.85 | 0.52 / 0.45 |
| shallow s0 / s1 | 65% / 65% | 0.86 / 0.83 | 0.54 / 0.36 |
| ESM-2 8M | 70% | 0.80 | 0.62 |
| 2.5B models (range) | 60–70% | 0.65–0.74 | 0.32–0.52 |

**Result.** The input table is mostly learned by 1B letters. Nearest neighbor is flat from 2.5B (deep, both seeds at 60% at every checkpoint after that). Hydropathy rises until about 5B and then stays flat (deep s0 0.86 at 5B, 0.85 at 11.8B; s1 0.76 and 0.78). The 11.8B models are higher on hydropathy than the 2.5B ones (0.78–0.86 against 0.65–0.74), and 5 of 6 are above ESM-2's 0.80. Clustering against the six chemistry groups does not improve with training and stays below ESM-2. Shape still makes no clear difference, which is expected because all three shapes have the same kind of input table.

**What it means.** The amino-acid table is not where more training goes. This was predicted before the rerun. A second pass (the continued-training option discussed today) is not expected to change this page. Protein-level embeddings, where shape and training length could show, are a separate page that Walter wants as a preset-only picker (no in-browser model), not yet designed.

<a id="log-depth-probe-e1"></a>
## 2026-12-11 · Depth probe rerun on the six E1 models: the second pass does more, the gap is still spread evenly

**What.** The same two eval-only checks as [the 2.5B run](#log-depth-probe), on the final E1 checkpoints (11.8B letters). `scripts/protein_depth_probe.py --set e1`, 176 s of GPU with nothing else running, registered in the lock. The final perplexities match the full scoreboard exactly (deep 14.340 / 14.333, looped 14.809 / 14.746). The page now has a switch between 2.5B and 11.8B and opens on 11.8B.

| Two-seed means | 2.5B (P2b) | 11.8B (E1) |
|---|---|---|
| Looped minus deep, final perplexity | 0.18 | 0.44 |
| Looped second-pass gain / deep last-3-block gain, perplexity | 1.29 / 2.74 (47%) | 2.71 / 3.69 (74%) |
| Same, Q3 | 0.026 / 0.037 (69%) | 0.033 / 0.039 (84%) |
| Same, long contacts | 0.040 / 0.040 (102%) | 0.046 / 0.044 (106%) |
| Share of the shallow-to-deep gap closed, fifths by difficulty | 48–59% | 43–63% |
| Same, fifths by ESM-2 35M gain over 8M | 46–58% | 41–61% |
| Same, fifths by length | 49–56% | 32–57% |
| Correlation of per-protein looped-minus-deep gap with 35M-over-8M gain | -0.02 | 0.07 |
| Shallow-to-deep gap, easiest fifth / hardest fifth | 0.67 / 0.11 | 1.54 / 0.17 |

**Result.** Guess 2 is still wrong at 11.8B. The looped model closes about half the gap in every fifth, and its shortfall does not follow the "needs a bigger model" proxy (r = 0.07). In absolute terms the gap is even more concentrated on easy proteins than at 2.5B (1.54 against 0.17). The second pass now carries more of the gain relative to deep's last three blocks (74% on perplexity, up from 47%), but the looped model's third-block reading is further behind (17.49 against deep's 18.03 and shallow's finished 15.19). Middle readings come from blocks that were never trained to be read, so this split is rough. The long-contact column is the least reliable, given the seed swaps found in E1.

**What it means.** The looped-minus-deep perplexity gap keeps growing with training (0.08, 0.18, 0.44 at 0.75B, 2.5B and 11.8B). That suggests a capacity limit more than slow learning: slow learning should shrink the gap with more letters. It is not a proof, because the schedules differ. Distillation (PD-007 F) is still the direct test.

<a id="log-protein-classes"></a>
## 2026-12-11 · Protein classes map: every model groups proteins by family, mostly from the letter mix

**What.** A new page, `docs/protein/visual/protein-classes.html`, built from `scripts/protein_classes.py` ([design](plans/specs/2026-12-11-protein-classes-page.md), [plan](plans/impl/2026-12-11-protein-classes-page.md)). Built by a Haiku subagent and reviewed here. 440 reviewed UniProt proteins, 40 from each of 11 families, at most 2 per species except antibody V regions (human and mouse only, so no cap). One point per protein is the mean of the final hidden state over its letters. Score: the share of proteins whose nearest neighbor (cosine, full space) is in the same family. Chance is 8.8%. CPU only.

| Model | Same family | Kinase | Capsid | Antimicrobial | C2H2 |
|---|---|---|---|---|---|
| ESM-2 8M | 95.7% | 98% | 98% | 68% | 100% |
| Deep 11.8B s0 / s1 | 97.5% / 95.7% | 100% | 100% | 82% | 100% |
| Looped 11.8B s0 / s1 | 95.7% / 95.9% | 98% | 100% | 80% | 100% |
| Shallow 11.8B s0 / s1 | 95.7% / 96.4% | 98% | 95% | 78% | 98% |
| 2.5B models (range) | 93.6–97.0% | | | | |
| Untrained | 86.8% | 82% | 68% | 52% | 82% |
| Letter counts only | 87.3% | 75% | 70% | 52% | 88% |

(Per-family columns are seed 0.)

**Result.** Letter counts alone place 87% of proteins next to their own family, and an untrained model does the same (averaging a random model over the letters mostly measures the letter mix). Training adds 6 to 10 points, almost all on kinases, viral capsids, antimicrobial peptides and zinc fingers. Globins, collagen, histones, toxins and antibodies are already separated by their letters. Our models beat ESM-2 8M on antimicrobial peptides (78–82% against 68%). The 11.8B models are 1 to 3 points above the 2.5B ones, which is a few proteins.

**What it means.** These 11 families are too easy to rank models: everything trained is at 94–97%. A harder set, for example families inside one superfamily or proteins with the same letter mix but different folds, would be needed for that. Most of these proteins are in training (UniRef covers nearly all of Swiss-Prot), so this shows what was learned, not how well it carries to new proteins.


<a id="log-e2-start"></a>
## 2026-12-11 · E2 started: a second pass for all six E1 runs, continued with a fresh warm-up (PD-010)

**What.** Walter asked to train the E1 models to 2 passes, continuing from where E1 ended, with a short warm-up first ([PD-010](decisions.md#pd-010)). The learning rate is tied to the planned length, so a finished run sits at the floor of 4e-5. A new `--init_from <last.pt>` option in `src/looptf/protein/train.py` starts a new run from a checkpoint. It loads the weights, the optimizer state, the random state and the counters. Then it warms the rate up over 2,000 steps from 4e-5 to the rate a from-scratch 23.6B run would have at this point (about 2.2e-4), and falls back to 4e-5 at 23.6B letters. The old run folders are not touched. From now on, this is the standard way to extend a run. `--resume` is only for crashes. Three new tests cover the schedule shape, the continuation, and a crash-resume of a continued run. All 145 tests pass.

**Smoke test (10 minutes, deep seed 0, then moved to `results/protein/runs/stopped/`).** The rate rose from 4.4e-5 to 1.6e-4 over 1,293 steps, as designed. The training loss moved from 2.42 to about 2.45. Quick-scoreboard perplexity went from 14.171 at the end of E1 to 14.205 at 12.0B and 14.225 at 12.12B. That is the expected small rise while the rate climbs. Speed was 531k letters per second running alone.

**Launched 14:31.** `scripts/protein_e2_queue.sh`, two lanes. Lane A: deep s0, looped s1, shallow s1. Lane B: shallow s0, looped s0, deep s1. About 28 h, so it should finish near 18:30 on 2026-12-12. Seed 0 is complete after about 16 h. The rules were written before the runs, in PD-010.

**Found while building it.** `--hours` counts total time, including the first pass. E1 deep already used 12.6 h, so reusing E1's `--hours 24` would have stopped deep partway through. The E2 queue uses `--hours 60`.

<a id="log-e2-rule1"></a>
## 2026-12-11 15:40 · E2 sanity rule 1 fired on shallow s0. No bug found. The rule was miscalibrated. Run resumed (Claude's call, flagged for Walter)

**What fired.** PD-010 rule 1 says each run's quick perplexity must be back below its E1 end value by 13.0B letters, or stop and look for a bug. Shallow s0 read 15.129 at 13.0B and 15.127 at 13.5B, against its E1 end value of 15.091. The run was paused at 15:39 with SIGSTOP on its exact PID. That kept the process, its GPU memory and the queue intact.

**The bug check (CPU only).**
- Every logged learning rate matches the schedule formula exactly (maximum error 0.0).
- The optimizer state carried over. Adam's step count continues from E1's 47,154.
- The weights are continuous with E1's. The relative change from E1's end to E2's 12.0B checkpoint is 2.6%.
- **At the same learning rate, E2 is better than E1 was.** E1 shallow s0 read 15.305 at 6.5B, where its rate was 2.1e-4. E2 reads 15.127 at a similar rate (2.0e-4), which is 0.18 better. Deep s0 is the same: 14.273 at 12.5B, against E1 deep's 14.586 at the same rate.

**What it means.** No bug. The rise above the E1 end value is the expected cost of raising the rate again. E1's last stretch, at a low and falling rate, bought about 0.16 perplexity for shallow (15.25 at 8.0B to 15.09 at 11.8B). At a rate of 2e-4 the model can't hold that gain until the rate falls again. Rule 1 assumed the bump would be over within about 1B letters. In fact it lasts until the rate comes down, so it was a bad alarm. It would also have fired for deep and the other runs.

**Call made alone, flagged for Walter.** Shallow s0 was resumed at 15:42 with SIGCONT, after about 3 minutes paused. Nothing was lost, and the code, schedule and data are unchanged. Rules 2 to 5, which decide the result, are untouched. From now on, check-ins watch for bugs by comparing each E2 checkpoint with E1 at the same learning rate. If E2 is ever worse than E1 was at the same rate, the run is stopped. That comparison is a monitoring choice. It is not a new pass or fail rule.

<a id="log-e2-shallow-s0"></a>
## 2026-12-11 21:25 · E2 shallow seed 0 finished: 0.31 better on quick perplexity than E1, and nearly flat over its last 2B letters

**What.** The first E2 run to finish ([PD-010](decisions.md#pd-010)). Shallow 3x1, seed 0, continued from E1 at 11.8B letters to 23.6B with a fresh warm-up. It took 6h54m (14:31 to 21:25) at about 478k letters per second, sharing the GPU with deep s0. No bug alarm fired at any checkpoint after the rule-1 pause ([log](#log-e2-rule1)).

| Quick scoreboard (90 proteins) | E1 end, 11.8B | E2 end, 23.6B | Change |
|---|---|---|---|
| Perplexity | 15.091 | 14.779 | -0.312 |
| Q3 | 0.6934 | 0.6988 | +0.0054 |
| Long contacts | 0.0694 | 0.0862 | +0.0168 |

**Convergence (PD-010 rule 5).** Over the last 2B letters, quick perplexity fell from 14.826 at 21.5B to 14.779 at 23.6B, a gain of 0.047. That's about half the shallow seed spread of 0.092. Per rule 5, a third pass is probably not worth it for shallow. The final call waits for seed 1 and the full scoreboards. Most of the second pass's gain came while the rate was falling from 2e-4 to 1e-4 (15.19 at 12.5B to 14.86 at 20.0B).

**Not yet the result.** The quick probe uses 90 proteins. PD-010's gain rule uses the two-seed mean on the 228-protein full scoreboard, and contacts are reported per seed. The single-seed gain of 0.31 is already more than three times the seed spread, so it's likely to hold. The quick long-contact reading has moved between 0.064 and 0.086 during this pass, so its +0.017 is not yet reliable.

**Next.** Looped s0 started at 21:25:14 in lane B. Deep s0 is at 18.5B letters and should finish near 02:30.

## 2026-12-11 22:35, E2 status snapshot {#log-e2-snap-2235}

No new milestone since the shallow s0 entry. Deep s0 is at 19.44B letters, with quick perplexity 13.943 at 19.0B (E1 end 14.171). Looped s0 is at 12.89B letters, in the fall after its warm-up peak, with quick perplexity 14.731 at 12.5B (E1 end 14.629, E1 at the same rate 14.964). Every E2 checkpoint so far is below E1 at the same learning rate. Contacts on the 90-protein quick probe move less than the E1 seed spread of about 0.03 while perplexity keeps falling. The 228-protein full scoreboards after the queue ends are the real read on contacts.

<a id="log-e2-deep-s0"></a>
## 2026-12-12 03:04 · E2 deep seed 0 finished: 0.39 better on quick perplexity than E1, and still improving at the end

**What.** The second E2 run to finish ([PD-010](decisions.md#pd-010)). Deep 6x1, seed 0, continued from E1 at 11.8B letters to 23.6B with a fresh warm-up. It took 12h34m (14:31 to 03:04:43) at about 257k letters per second, sharing the GPU the whole time, first with shallow s0, then with looped s0. Its learning rate never needed the rule-1 pause. No bug alarm fired at any checkpoint: every one was below E1 at the same learning rate.

| Quick scoreboard (90 proteins) | E1 end, 11.8B | E2 end, 23.6B | Change |
|---|---|---|---|
| Perplexity | 14.171 | 13.783 | -0.388 |
| Q3 | 0.7173 | 0.7244 | +0.0071 |
| Short contacts | 0.1061 | 0.1047 | -0.0014 |
| Medium contacts | 0.1045 | 0.1071 | +0.0026 |
| Long contacts | 0.1300 | 0.1360 | +0.0060 |

**Convergence (PD-010 rule 5).** Over the last 2B letters, quick perplexity fell from 13.837 at 21.5B to 13.783 at 23.6B, a gain of 0.054. That's about nine times the deep seed spread of 0.006, so by rule 5 deep is not converged: more data would still help it. This differs from shallow, whose last-2B gain was half its own spread ([log](#log-e2-shallow-s0)). The bigger model keeps using data longer, as expected. The contact changes are all well inside the E1 long-contact seed spread of about 0.03, so the second pass bought perplexity and a little Q3, not measurable contacts. The 228-protein full scoreboards after the queue ends are the real read.

**Next in the queue.** Looped s1 started in lane A at 03:04:43. Looped s0 is at 17.29B letters in lane B.

## 2026-12-12 10:20 EST: classes page gets ESM-2 35M and two clustering views {#log-classes-clusters}

**What.** Walter asked for ESM-2 35M on the protein classes map and for k-means and hierarchical clustering. All of it runs on the CPU from the existing checkpoints, so no GPU time was used. The page's old comparison table was also rewritten in plain words.

**How.** Same 440 proteins and mean-pooled last layer as before. The vectors are scaled to unit length (to match the cosine nearest-neighbor score), then clustered into 11 groups, one per family. K-means uses 20 starts and seed 0. The tree uses Ward linkage. The score is purity: the share of proteins whose group is mostly their own family. Chance comes from 1,000 label shuffles, about 16.5%. Average linkage was tried first. It put 216–255 of the 440 proteins in one group for every model, ESM-2 included, so it measured the method and not the model. Vectors are now cached in `results/protein/classes/emb/`.

| Model | Nearest neighbor | K-means | Tree |
|---|---|---|---|
| ESM-2 35M | 95.0% | 77.5% | 78.4% |
| ESM-2 8M | 95.7% | 79.3% | 79.5% |
| Our 12 models (range) | 93.6–97.5% | 75.0–82.7% | 76.6–86.1% |
| Letter counts | 87.3% | 68.0% | 66.1% |
| Untrained | 86.8% | 58.9% | 65.9% |

**Meaning.** Clustering leaves more room above the baselines than nearest neighbor, which sits near 100% for every model. It also moves more between seeds: up to 7 points on k-means for two seeds of one shape. So no shape wins, and ESM-2 35M is no better than 8M on this test. The families that get split are collagens, C2H2 zinc fingers and antimicrobial peptides. Page: `docs/protein/visual/protein-classes.html`.

<a id="log-e2-looped-s0"></a>
## 2026-12-12 10:05 · E2 looped seed 0 finished: 0.37 better on quick perplexity than E1, and the last 2B letters gained about one seed spread

**What.** The third E2 run to finish ([PD-010](decisions.md#pd-010)). Looped 3x2, seed 0, continued from E1 at 11.8B letters to 23.6B with a fresh warm-up. It took 12h40m (21:25:14 to 10:05:19) at about 259k letters per second, sharing the GPU with deep s0 and then looped s1. No bug alarm fired at any checkpoint: every one was below E1 at the same learning rate.

| Quick scoreboard (90 proteins) | E1 end, 11.8B | E2 end, 23.6B | Change |
|---|---|---|---|
| Perplexity | 14.629 | 14.264 | -0.365 |
| Q3 | 0.7140 | 0.7182 | +0.0042 |
| Short contacts | 0.0934 | 0.1055 | +0.0121 |
| Medium contacts | 0.0773 | 0.0822 | +0.0049 |
| Long contacts | 0.0896 | 0.0972 | +0.0076 |

**Convergence (PD-010 rule 5).** Over the last 2B letters, quick perplexity fell from 14.325 at 21.5B to 14.264 at 23.6B, a gain of 0.061. The looped seed spread is 0.063, so the gain is about one spread: on the edge. Looped sits between shallow (gain about half its spread, near converged) and deep (gain about nine times its spread, not converged). The contact changes are inside the long-contact seed spread of about 0.03, so again the second pass bought perplexity and a little Q3, not measurable contacts.

**Next in the queue.** Deep s1 started in lane B at 10:05:20, from E1 at 11.8B. Looped s1 is at 18.4B letters in lane A.

<a id="log-e2-seed0"></a>
## 2026-12-12 10:05 · E2 seed 0 complete: all three shapes improved by 0.31 to 0.39, and looping still recovers about half of what depth adds

**What.** With looped s0 done, seed 0 has all three shapes at 23.6B letters. Quick scoreboard, 90 proteins.

| Shape | E1 end ppl, 11.8B | E2 end ppl, 23.6B | Change | E1 long contacts | E2 long contacts |
|---|---|---|---|---|---|
| Shallow 3x1 | 15.091 | 14.779 | -0.312 | 0.0694 | 0.0862 |
| Looped 3x2 | 14.629 | 14.264 | -0.365 | 0.0896 | 0.0972 |
| Deep 6x1 | 14.171 | 13.783 | -0.388 | 0.1300 | 0.1360 |

**Loop share, seed 0.** Loop share is (shallow - looped) / (shallow - deep) on quick perplexity. At E1 end, seed 0 alone gives (15.091 - 14.629) / (15.091 - 14.171) = 50.2%. At E2 end it gives (14.779 - 14.264) / (14.779 - 13.783) = 51.7%. E1's two-seed value was 48.1%. So for seed 0, doubling the data moved loop share by +1.5 points, well inside what one seed can swing. The gap from shallow to deep widened from 0.920 to 0.996, and looped kept its place at about the middle of it.

**What it means so far.** Each extra block of compute still buys about the same thing at 2x the data. The bigger the model, the more it gained from the second pass (shallow 0.31, looped 0.37, deep 0.39), which fits deep not being converged. This is one seed. The two-seed result comes when seed 1 finishes, near 23:00 tonight.

<a id="log-fit-gap"></a>
## 2026-12-12 15:45 · Train versus held-out gap: flat or shrinking through both passes, so no sign of memorizing

**What.** `scripts/protein_fit_gap.py` (CPU only) scored seed 0 checkpoints of all three shapes, every 2B letters in E1 and every 3B in E2, on two fixed sets of 2,000 sequences each. The training set is drawn from the training pool (cropped to 1,022 letters). The held-out set is drawn from the 10,326 held-out proteins. Both use the same masked-letter perplexity as the scoreboard. Results are in `results/protein/fit_gap/fit_gap.json`.

| Shape | Gap at 2.5B | Gap at E1 end, 11.8B | Gap at E2 end, 23.6B | Held-out ppl, E1 end to E2 end |
|---|---|---|---|---|
| Shallow 3x1 | 1.029 | 1.020 | 0.962 | 15.241 to 14.936 |
| Looped 3x2 | 1.115 | 1.090 | 1.001 | 14.825 to 14.457 |
| Deep 6x1 | 1.098 | 0.929 | 0.869 | 14.359 to 13.986 |

Gap = held-out perplexity minus training-pool perplexity.

**What it means.** A model that memorizes its data gets better on the training set while the held-out score stalls, so the gap grows. Here the gap never grows. It holds or shrinks in every shape, and it shrinks most in the second pass, when sequences start to repeat. The gap of about 1 is there from the first checkpoint, so it comes from the held-out proteins being a different kind of protein (recent, reviewed, from families removed from training), not from fitting. This matches the training-loss chart, where the gap between batch perplexity and quick perplexity fell from 2.76 to 2.43 (deep) and from 3.02 to 2.75 (shallow) during E2.

**So.** At this model size, more data is not the limit and repeating the data is not yet harmful. The flattening curves are the models' size limit. This agrees with Serrano et al. 2024, where every size plateaus near loss 2.4, and our deep training loss is 2.425.

<a id="log-e2-looped-s1"></a>
## 2026-12-12 15:51 · E2 looped seed 1 finished: 0.35 better on quick perplexity than E1, the same last-2B gain as seed 0

**What.** The fourth E2 run to finish ([PD-010](decisions.md#pd-010)). Looped 3x2, seed 1, continued from E1 at 11.8B letters to 23.6B with a fresh warm-up. It took 12h47m (03:04:43 to 15:51:17) at about 257k letters per second, sharing the GPU with looped s0 and then deep s1. No bug alarm fired at any checkpoint: every one was below E1 at the same learning rate.

| Quick scoreboard (90 proteins) | E1 end, 11.8B | E2 end, 23.6B | Change |
|---|---|---|---|
| Perplexity | 14.562 | 14.211 | -0.351 |
| Q3 | 0.7165 | 0.7181 | +0.0016 |
| Short contacts | 0.0871 | 0.0806 | -0.0065 |
| Medium contacts | 0.0863 | 0.0971 | +0.0108 |
| Long contacts | 0.1178 | 0.1230 | +0.0052 |

**Convergence (PD-010 rule 5).** Over the last 2B letters, quick perplexity fell from 14.272 at 21.5B to 14.211 at 23.6B, a gain of 0.061. That's the same gain as seed 0 and about one looped seed spread (0.063). So looped is on the edge of converged for both seeds.

**Looped, both seeds.** The two-seed mean went from 14.596 at E1 end to 14.238 at E2 end, a gain of 0.358, about six times the looped seed spread. The two E2 seeds sit 0.053 apart, a little closer than in E1 (0.067). Contacts again moved by less than the long-contact seed spread of about 0.03, in both directions.

**Next in the queue.** Shallow s1 started in lane A at 15:51:17 (478k letters per second, due near 22:35). Its first checkpoint at 12.0B reads 15.014 against E1 end 14.980, the usual warm-up bump, and 0.046 below E1 at the same rate. Deep s1 is at 17.3B in lane B, due near 22:40.

**Correction, 2026-12-12 16:20.** The entry above says the gap never grows and is there from the first checkpoint. Both overstate it. The gap rises from about 0.80 at 0.5B letters to 1.03–1.12 at 2.5B, while the models first learn what common proteins look like. From 2.5B on it never grows. The conclusion stands. The training dashboard now has this check as its own section, with both curves and the gap ([page](visual/training.html#fitgap)).

<a id="log-e2-s1-done"></a>
## 2026-12-12 22:44 · E2 shallow seed 1 and deep seed 1 finished, so all six E2 runs are done

**What.** The last two E2 runs ([PD-010](decisions.md#pd-010)) finished, and the queue then ran all 12 full scoreboards and wrote "ALL DONE" at 22:44:01. Shallow 3x1 seed 1 ran 15:51:17 to 22:40:55 (6h50m). Deep 6x1 seed 1 ran 10:05:20 to 22:41:15 (12h36m). No bug alarm fired at any checkpoint of any E2 run.

| Quick scoreboard (90 proteins) | Shallow s1, E1 end | Shallow s1, E2 end | Deep s1, E1 end | Deep s1, E2 end |
|---|---|---|---|---|
| Perplexity | 14.980 | 14.710 | 14.180 | 13.805 |
| Q3 | 0.7002 | 0.7031 | 0.7165 | 0.7159 |
| Short contacts | 0.0843 | 0.0827 | 0.1126 | 0.1230 |
| Medium contacts | 0.0741 | 0.0738 | 0.0962 | 0.0888 |
| Long contacts | 0.0760 | 0.0711 | 0.0856 | 0.0888 |

**Convergence (PD-010 rule 5), last 2B letters of quick perplexity.** Shallow s1 went 14.757 to 14.710, a gain of 0.047 against the shallow seed spread of 0.092, so it is converged. Deep s1 went 13.866 to 13.805, a gain of 0.061 against the deep seed spread of 0.006, so it is still improving.

<a id="log-e2-done"></a>
## 2026-12-12 22:44 · E2 two-seed result: every shape gained 0.31 to 0.38, looped's share of the depth gap rose from 48 to 53 percent, and only deep is still improving

**What.** All six E1 runs continued from 11.8B to 23.6B letters with a fresh warm-up, two seeds per shape. Scores below are the 228-protein full scoreboard, the same one behind E1's 48.1 percent. Files: `results/protein/reference/e2-u90-*/full_*.json`.

| Run | Perplexity, E1 to E2 | Q3 | Short contacts | Medium contacts | Long contacts |
|---|---|---|---|---|---|
| Shallow s0 | 15.233 to 14.902 | .6997 to .7041 | .0785 to .0707 | .0530 to .0571 | .0697 to .0817 |
| Shallow s1 | 15.141 to 14.858 | .7050 to .7082 | .0869 to .0826 | .0697 to .0705 | .0676 to .0715 |
| Looped s0 | 14.809 to 14.428 | .7196 to .7227 | .0981 to .1145 | .0790 to .0843 | .0847 to .0919 |
| Looped s1 | 14.746 to 14.378 | .7211 to .7219 | .0902 to .0864 | .0853 to .0942 | .1143 to .1204 |
| Deep s0 | 14.340 to 13.967 | .7224 to .7282 | .1036 to .1108 | .1047 to .1110 | .1224 to .1259 |
| Deep s1 | 14.333 to 13.978 | .7197 to .7201 | .1128 to .1199 | .0974 to .0937 | .0920 to .0908 |

**Rule 2, gain.** Two-seed mean perplexity, full scoreboard:

| Shape | E1 mean | E2 mean | Gain | Noise floor (E1 seed spread) | Real? |
|---|---|---|---|---|---|
| Shallow 3x1 | 15.187 | 14.880 | 0.306 | 0.092 | yes, 3x the floor |
| Looped 3x2 | 14.777 | 14.403 | 0.375 | 0.063 | yes, 6x |
| Deep 6x1 | 14.337 | 13.973 | 0.364 | 0.006 | yes, 60x |

All three gains are real and sit inside Claude's prior of 0.2 to 0.5. The seeds also moved closer for shallow (0.092 to 0.044) and looped (0.063 to 0.050). Deep's seeds stay very close (0.006 to 0.011).

**Rule 3, loop share.** Loop share = (shallow - looped) / (shallow - deep). On the full scoreboard it went from 48.1 percent (seeds 47.4 and 48.9) to **52.6 percent** (seeds 50.7 and 54.6). The change of +4.5 points is bigger than the 1.5-point spread between E1's seeds, so by the rule written beforehand it is a real change. Two cautions: the two E2 seeds themselves differ by 3.9 points, and the gap from shallow to deep only grew from 0.850 to 0.908. The quick scoreboard agrees: 51.2 to 53.3 percent. So the fair reading is that looped kept at least its half of the depth gap at twice the data, and maybe gained a little. It did not fall behind.

**Rule 4, contacts and Q3.** Q3 rose by 0.000 to 0.006 in every run. Contacts moved by less than the long-contact seed spread of about 0.03 in every run, up in some and down in others. The second pass did not change what these models know about 3D contacts. That matches E1: contact scores this low are mostly noise for models this size.

**Rule 5, convergence.** Gain over the last 2B letters of quick perplexity, against each shape's seed spread:

| Shape | Seed 0 | Seed 1 | Seed spread | Reading |
|---|---|---|---|---|
| Shallow | 0.047 | 0.047 | 0.092 | converged, a third pass is not worth it |
| Looped | 0.061 | 0.061 | 0.063 | on the edge, just under the spread |
| Deep | 0.054 | 0.061 | 0.006 | still improving, a third pass would help |

**What it means.** Doubling the data made every shape better by about the same amount, and the bigger model gained the most where it was still improving. Looping is still worth about half of a real second set of blocks, and that share did not shrink as the models got better. Shallow and looped have about used up what their size allows. Deep has not. If we train further, deep is the only shape where more letters clearly pay. Next up (pre-approved in the check-in plan): the depth probe on the E2 checkpoints, then E2 on the over-training chart and the classes page.

<a id="log-status-2026-12-12-2250"></a>
## 2026-12-12 22:50 · Status: E2 done, GPU free, nothing running

E2 queue finished at 22:44 with all 12 full scoreboards. GPU at 0 percent, `scripts/lock.py show` reports nothing running. Next: the E2 depth probe (GPU, short, registered with lock.py), then E2 models on the over-training chart and the classes page (CPU). Open calls for Walter are listed in the HANDOFF morning report.

<a id="log-e2-probes"></a>
## 2026-12-12 23:20 · E2 on the depth probe, the amino-acid map and the classes map: looped trails deep by the same 0.43, and its second pass now does 91 percent of deep's last three blocks

**What.** The pre-approved follow-ups after E2. The depth probe ran on the GPU in 157 s (registered with `scripts/lock.py`, removed after). The amino-acid map and the classes map ran on the CPU. All three pages now have the six E2 models (23.6B letters). The depth-probe page opens on E2, with a switch to 11.8B and 2.5B.

**Depth probe** (228 proteins, two-seed means, perplexity read after each block):

| Set | Looped behind deep at the end | Looped after block 3 | Deep after block 3 | Looped's second pass, as a share of deep's blocks 4 to 6 |
|---|---|---|---|---|
| 2.5B (P2b) | 0.18 | 16.86 | 18.14 | 47% |
| 11.8B (E1) | 0.44 | 17.49 | 18.03 | 74% |
| 23.6B (E2) | 0.43 | 18.02 | 17.92 | 91% |

The gap from looped to deep did not grow with the second pass. Looped also keeps landing about halfway between shallow and deep in every protein group (easy to hard, short to long), 45 to 60 percent of the gap per group. The new thing: with more training, the looped model's reading after its first pass gets worse (16.86, 17.49, 18.02) while its final reading gets better. It is moving work into the second pass, so the first pass is turning into a setup step for the second rather than a finished answer. Deep's middle reading moves the other way. Why is not known yet. Data: `results/protein/depth_probe/summary.json`.

**Amino-acid map.** E2 models score 60–70% on nearest neighbor in the same group (ESM-2 8M 70%), r 0.79–0.86 with hydropathy (ESM-2 0.80), k-means ARI 0.52–0.62 (ESM-2 0.62, E1 0.36–0.54). Moving one amino acid to another cluster changes ARI by up to about 0.15 (checked on three models), so the ARI rise is one or two letters. The table is set by about 5B letters.

**Classes map.** E2 nearest neighbor 94.8–96.8%, k-means 73.9–81.6%, tree 69.8–82.3%. Deep s0's tree score (69.8%) is the lowest of any trained model. Seeds still differ by more than the passes do, so a second pass did not sharpen family grouping.

**Pages.** `docs/protein/visual/depth-probe.html`, `amino-acids-ours.html`, `protein-classes.html`. All three checked in headless Firefox: every text block fills, no NaN or undefined, no sideways scroll at 390 px, set switch works.

<a id="log-pages-e2"></a>
## 2026-12-13 · Snapshot rewritten for E2, first-results page marked as revised

**What.** Walter asked to bring the pages up to date in plain words. The snapshot page (`docs/protein/visual/snapshot.html`) was from 12-08 and said the loop "fails on perplexity" and that "a longer run would not rescue it". Both are now out of date. It is rewritten around E2: the three shapes at 23.6B letters against ESM-2 8M, the loop's share at each training length (44%, 48%, 53% on perplexity, same UniRef90 data), what longer training changed, the amino-acid and protein-family results, current caveats and the open decisions. The first-results page (`results.html`, 2.5B letters) keeps its content but gets a notice at the top that the contact match did not hold up and the perplexity share held near half. The depth-probe E2 note is reworded in plain terms. Labels at the right edge of the "against ESM-2" rows no longer run off phone screens on either page.
