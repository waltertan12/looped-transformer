# Decisions

One card per decision that changes what an experiment means or what we spend compute on. Newest first. Written with the `decision-brief` skill. Protein cards are numbered PD-001, PD-002… so they never clash with the looped-math D-numbers.

Card format: **Question** · **Options** (with what each outcome would tell us) · **Recommendation** · **Needs Walter?** · **Status**.

---

## PD-004 · After P2b: what to run next (open, 2026-12-08)

**Question.** P2b says loops match deep on structure and long contacts but not on perplexity ([log](research-log.md#log-p2b-done)). What do we spend the next GPU time on? We ask now because every option below costs more than 30 GPU minutes, and they answer different questions.

**What we know.** Per try at 2.5B letters: two deep (or looped 3x2) runs side by side take about 3.6 h, two shallow runs about 1.9 h. Seed noise from P2a: perplexity 0.02, Q3 0.004, long contacts 0.005, but the two looped seeds differ by 0.012 on long contacts, so the contact "match" rests on thin ground.

**Options.**
- **A. Third seed for looped 3x2 and deep 6x1 (about 3.6 h).** Firms up the noise floor and the long-contact match. If looped's spread stays wide, the "match on contacts" claim weakens to "close". Cheapest way to make the P2b result solid before building on it.
- **B. PD-002 option B: the looped-math layout (entry block, one core block run 4 times with input injection, exit block), 2 seeds (about 3.6 h, plus a small code change with tests).** Tests whether more passes close the perplexity gap. If it lands on deep for perplexity, loops can buy capacity after all with enough passes; if it lands where looped 3x2 is, perplexity really needs distinct weights.
- **C. More passes of the same 3 blocks: looped 3x4 (12 layers of compute), 2 seeds (about 7 h).** Same question as B without new code, but at twice deep's compute, so a win is less clean.
- **D. Leave the loop question here and start P3 biology levers** (for example UniRef90 member sampling, crop length for long contacts, Q3 in `hypotheses.md`), with deep 6x1 at 2.5B as the baseline. Each lever is one try of about 3.6 h.
- **E. Strong-lottery-ticket + loops (parked idea, `ideas.md`).** Needs a masked-linear layer and tests first; not ready to run.

**Recommendation.** A, then B. A is short and protects the headline claim; B is the stronger loop test PD-002 already planned and answers the one question P2b left open (perplexity). D after that, whatever B shows.

**Needs Walter?** Yes (GPU time over 30 minutes, and it sets the direction). Also: the GPU is free now, which is the window for the staged multi-person setup (`docs/proposals/2026-12-08-collaboration.md`).
**Status.** Open.

---

## PD-003 · First training runs: the 6-layer ESM-2 8M copy, 2 seeds, overnight (decided: A, 2026-12-07)

**Question.** Before any shallow vs looped comparison, can we train an ESM-2 8M copy from scratch on this machine? And how many letters does each score need before it stops moving? The answer sets the per-try budget for every later run. We ask now because this is the first run of the track and it uses more than 30 GPU minutes.

**Design (Claude's proposal, Walter can change any line).**
- Model: the deep model from PD-002 (exact ESM-2 8M shape, random start).
- Data: UniRef50, current release (9.2 GB compressed), minus the held-out proteins of the scoreboard (`plan.md#scoreboard`). We train on each cluster's representative sequence (one per cluster). ESM-2 reportedly sampled cluster members from UniRef90 instead (not verified, see `prior-art/esm2.md`). That is a biology lever for later, because it changes how much variation within a family the model sees.
- Training recipe: copy ESM-2's recipe (masking, crop length, optimizer, learning rate) once the paper is read. Until then we use these defaults: 15% masking with the standard 80/10/10 split, crops of 1,022 letters, AdamW, learning rate 4e-4 with warmup and decay, and batches of about 250k letters. These are generic choices, not the experiment.
- Budget: 2 seeds side by side (the 2-trainings limit), about 8 hours each, overnight. A 5-minute speed test first turns hours into a number of letters.
- Checkpoints: every 250M letters. At each one, the quick scoreboard runs inside the training process and appends a line to `metrics.jsonl`. The full scoreboard runs on the last checkpoint.

**Options.**
- **A. As above: deep copy, 2 seeds, 8 hours each, overnight.** Gives the learning curves, the seed noise and the per-try budget in one night.
- **B. 1 seed, 8 hours.** Half the GPU time, but no seed-noise estimate yet. Needs a second run later anyway.
- **C. 2 seeds, 2 hours each.** Fast, but if contacts appear late we would not see it, and we would guess the budget.

**Rules, written before the runs.**
1. Sanity: by 1B letters, held-out perplexity must be clearly below the letter-frequency baseline. That baseline is the perplexity of guessing from how common each amino acid is. We compute it from the data, and it is about 17–18 from memory. If perplexity is not clearly below it, stop and look for a bug.
2. Budget: the per-try budget for later runs is the first checkpoint where both seeds have reached 80% of their final gain over the random-weights model. This must hold for the helix/strand/coil probe and for long-range contact precision.
3. If long-range contact precision never beats the random-weights model by at least +0.05, contacts do not appear at this compute. Then we talk before PD-002. The choice is longer runs, or a scoreboard that leans on the other two scores.
4. Seed noise: the end-of-run gap between the 2 seeds, per score, is the noise floor. Later changes smaller than that gap are not signal.
5. Gap to ESM-2 8M: report it per score. There is no pass or fail. ESM-2 trained on far more letters (number not verified), so being behind is expected. The curve shows how fast the gap closes.

**Confounds.** UniRef50 today is larger than ESM-2's 2021 copy. The held-out proteins were made after ESM-2's data, so ESM-2 never saw them but may have seen close relatives. The same is true for our model. The quick scoreboard at checkpoints is smaller than the full one, so checkpoint scores are noisier than the final ones.

**Cost.** About 16 GPU hours, as 2 runs side by side in one night. Data download and conversion use the CPU for about 1–2 hours before the night.

**Recommendation.** A. One night buys the curves, the noise floor and the budget. Every later decision depends on those three.

**Needs Walter?** Yes (more than 30 GPU minutes, and it sets the budget for all later runs).
**Status.** Decided: A, by Walter, 2026-12-07 ("start on P1 and then kick off P2a/P2b after that's done"). It starts when P1 is finished and tested. Rule 3 still holds: if contacts never appear, stop and tell Walter before P2b.

---

## PD-002 · How to build the shallow and looped models from the ESM-2 8M shape (decided: C, starting with A, 2026-12-07)

**Question.** The deep model is an exact copy of ESM-2 8M. It has 6 blocks, width 320, 20 heads, feed-forward width 1280 and about 7.5M weights by our count (to be checked in code). How do we cut it to half the weights for shallow and looped?

**Options.**
- **A. Slice in half.** Shallow is 3 blocks run once (3 layers of compute, about 4M weights). Looped is the same 3 blocks run twice (6 layers of compute, about 4M weights). Embeddings, final norm and letter-guessing head stay the same in all three. This is the simplest reading of "half the weights, same compute as deep".
  Outcome: looped vs shallow tells us if repeating helps. Looped vs deep tells us if repeating replaces the missing weights. It has only 2 passes, so it is a mild loop.
- **B. The looped-math layout.** 1 entry block, 1 core block run 4 times, and 1 exit block. The input is fed back in before each core pass (input injection, as in looped-math). This also has 3 unique blocks and 6 layers of compute, but 4 passes instead of 2.
  Outcome: a stronger loop test, closer to the arithmetic results. It has more moving parts, so a failure is harder to explain.
- **C. Both.** A first, B as a follow-up with the same budget.

**What would change our minds.** If looped in A lands right on shallow, 2 passes may be too few to matter. Then we try B before concluding "loops don't help". If looped in A matches deep, B is less urgent.

**What to expect (Claude's honest prior).** Looped-math found that loops buy steps while distinct weights buy capacity. Guessing masked letters across thousands of protein families probably leans on capacity, so looped may land closer to shallow on perplexity. Contacts are more step-like (linked guesses). If loops help anywhere, it should be there.

**A detail for the contact score.** The contact score reads every attention map. Deep and looped both give 6 × 20 maps (looped gives one set per pass). Shallow gives 3 × 20. So the contact reader for shallow has fewer inputs. That is part of what shallow is, not a bug, but we note it in results.

**Recommendation.** C, starting with A. A is the clean "slice in half" you described. B is the follow-up if A is inconclusive.

**Needs Walter?** Yes. **Status.** Decided: C, starting with A, by Walter, 2026-12-07. P2b runs option A (shallow 3×1 and looped 3×2, 2 seeds each) at the budget P2a sets. Option B waits for that result.

**Note (2026-12-07).** PH1 is Walter's hypothesis: loops match a larger model with fewer weights and more passes. Option A tests it with only 2 passes. If A's looped model lands near shallow, that is weak evidence against PH1, not a verdict, because option B (4 core passes with input injection) is the stronger test.

---

## PD-001 · Direction: build an ESM-2-style model from scratch and score it like ESM (decided, by Walter, 2026-12-07)

**Question.** What is the protein track's target problem, the thing we iterate on?

**What was considered.** Secondary structure as a stand-alone task, contacts, mutation effects, masked-letter training, synthetic toys (coevolution model, HP lattice), signal peptides, genetic-code tasks, and distilling ESM-2 into a small or looped model. The full list, with what each means, is in `ideas.md`. An earlier draft of this card proposed secondary structure first. It was written before Walter chose and is replaced by this one.

**Decision.** Train ESM-2-style protein models from scratch (masked-letter training on raw sequences, no structures, no alignments) on the RTX 5090. Copy ESM-2 8M's shape for the deep model, compare shallow and looped versions (PD-002), and score everything on a fixed scoreboard against ESM-2 8M. This is not distillation: ESM-2 is the yardstick, never the teacher. Loops are one thread, not the whole point. The goal is to learn protein modelling by improving training. We focus on biology levers (sampling across families, context length, masking, when knowledge appears), not generic ML tuning.

**Parts Walter agreed to (2026-12-07):**
- Score checkpoints during training (every 250M letters), not only at the end. Log every checkpoint and show the curves on an HTML page, like the looped-math training-curves page.
- Measure seed noise with 2 seeds of one setup early.
- Use a bigger contact test set than ProteinNet's test set alone.
- Runs of 1–3 hours each and overnight runs are fine. Steering in less-than-a-day steps is the goal.

**Claude's choices inside it (Walter can override, see `plan.md#scoreboard`):** the held-out proteins for perplexity are Swiss-Prot entries created after April 2021 (after ESM-2's data). We remove them from our training data. Mutation effects (ProteinGym) wait for version 2 of the scoreboard.

**Status.** Decided by Walter, 2026-12-07 ("let's do this", "start codifying all of this intent into the harness").
