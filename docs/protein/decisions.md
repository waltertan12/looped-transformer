# Decisions

One card per decision that changes what an experiment means or what we spend compute on. Newest first. Written with the `decision-brief` skill. Protein cards are numbered PD-001, PD-002… so they never clash with the looped-math D-numbers.

Card format: **Question** · **Options** (with what each outcome would tell us) · **Recommendation** · **Needs Walter?** · **Status**.

---

## Open decisions at a glance (2026-12-08, for Walter and fchow)

| Card | Question | Claude's recommendation | GPU cost |
|---|---|---|---|
| [PD-004](#pd-004) | Which experiment next: firm up P2b, push the loop question, or move to better training / biology? | A (third seed) then F (distillation), with E (speed) done first as engineering | 3.6 h per option, more for some |
| [PD-010](#pd-010) | Train all six E1 runs to a second pass (23.6B letters), and make "continue with a fresh warm-up" the standard way to extend a run | Decided (Walter, 2026-12-11): A, continue every run with a fresh warm-up | about 28 h GPU |
| [PD-009](#pd-009) | Does input injection help the looped 3x2 model? | A: a 2.5B-letter pilot (2 seeds), then a full pass only if it passes | about 3 h pilot, about 13 h full |
| [PD-008](#pd-008) | One full pass (11.8B letters) for deep, shallow, looped | Decided (Walter, 2026-12-09): run it, seed 0 then seed 1, then decide | about 32 h GPU |
| [PD-005](#pd-005) | Make training faster before the next run? FlexAttention brief added 2026-12-09 | Done: A chosen, all tests pass, 1.26-1.31x faster, use `--attn flex` | none |
| [PD-007](#pd-007) | Biology levers (D) then distillation (F) | Done: UniRef90 sampling made no clear difference (P2c). Next: F, distillation, needs teacher size and pilot length | F: under 1 h pilot, about 7 h full |
| [PD-006](#pd-006) | Set up the shared machine for two people now? | Yes, while the GPU is idle | none |

Snapshot of all work so far, for this discussion: `visual/snapshot.html` ([GitHub Pages](https://waltertan12.github.io/looped-transformer/protein/visual/snapshot.html), [claude.ai copy](https://claude.ai/artifact/NUfsYbJ1zTRN2Hmc19VM4X), slug adecf2f4-2967-46b3-9264-35641e2bd33c).

---

## PD-010 · A second pass for all six E1 runs, continued with a fresh warm-up (decided, 2026-12-11) {#pd-010}

**Question.** Do the E1 models keep improving with a second pass over the data (11.8B to 23.6B letters)? Does looped's 48 percent share of the depth gap hold as the gap grows? And how do we extend a finished run without starting over? Why now: Walter wants longer-trained models (2026-12-11), and expects to extend runs often.

**The method (strategy A, now the standard way to extend a run).** The learning rate is tied to the run's planned length. It warms up over 2,000 steps to 4e-4, then falls in a straight line to 4e-5 at `letters_total`. A finished run sits at 4e-5. Resuming it with a larger `letters_total` would jump the rate about 5 times in one step, with no warm-up. So instead, `--init_from <last.pt>` starts a **new run** from the checkpoint. It loads the weights, the optimizer's running averages, the random state, the step and the letter count. The rate then warms up again over 2,000 steps (about 0.5B letters), from 4e-5 to a peak, and falls in a straight line back to 4e-5 at the new `letters_total`.
- **The peak** is, by default, the rate that a from-scratch run of the new length would have at this point. For 11.8B to 23.6B that is about 2.2e-4. After the warm-up, the continued run follows the second half of the 23.6B schedule exactly. `--rewarm_peak` overrides it.
- The old run's folder is never written to. The new run's letter count continues from the old one, so curves line up on one x-axis.
- Rule for later: extend a run with `--init_from`, never with `--resume` and a bigger `letters_total`. `--resume` is only for a crashed run.

**Options considered (2026-12-11).** A, continue with a fresh warm-up (about 28 h). B, continue at the floor rate of 4e-5 (same cost, but at that rate the model barely moves). C, train 23.6B from scratch (about 64 h, the cleanest comparison but more than twice the cost). Walter chose A.

**Rules, written before the runs.** The noise floor is E1's end-of-run seed spread for each shape: perplexity 0.006 deep, 0.063 looped, 0.092 shallow.
1. **Sanity:** in the first 0.5B letters (the warm-up), held-out perplexity may rise. If any run's quick-scoreboard perplexity is still above its E1 end value at 13.0B letters (1.2B letters after the start), stop and look for a bug.
2. **Gain:** for each shape, the two-seed mean perplexity gain over E1 is real only if it is bigger than that shape's seed spread. Expected (Claude's prior): 0.2 to 0.5 per shape, because E1's curve was still falling at 11.8B.
3. **Loop share:** report looped's share of the shallow-to-deep perplexity gap, per seed and from the means, against E1's 48.1 percent. A change smaller than the spread between E1's seeds (47.4 and 48.9) is no change.
4. **Contacts and Q3:** reported per seed, no rule. E1 showed that long-range contacts flip between seeds.
5. **"Or convergence."** The schedule is fixed at the start, so a run cannot stop early when it looks converged without leaving the rate high. Convergence is read afterwards from the curve: if the gain over the last 2B letters is below the seed spread, a third pass is not worth it.

**Confounds.** (1) Not the same as training 23.6B from scratch: the first 11.8B used a schedule that ended at the floor, and the warm-up is a bump in between. Compare E2 with E1, not with a from-scratch 23.6B run. (2) The second pass samples new UniRef90 members of the same families, so some proteins repeat. That is intended. (3) The quick scoreboard at checkpoints is noisier than the full one.

**Cost.** About 28 h of GPU, 2 runs at a time, in two lanes of about 28 h each. Lane A: deep s0, looped s1, shallow s1. Lane B: shallow s0, looped s0, deep s1. Seed 0 is complete after about 16 h. Before launch: a 10-minute smoke test from E1 deep s0 to check that the warm-up starts at the floor and the loss stays near E1's end value. Disk: about 1.2 GB of checkpoints per run, about 7 GB in all, with 3.3 TB free.

**Needs Walter?** Yes (more than 30 GPU minutes). **Status.** Decided: A, by Walter, 2026-12-11 ("let's train to 2 epochs (or convergence) continuing from where our E went off. do the small warmup thing before kicking off").

---

## PD-009 · Input injection for the looped 3x2 model: pilot first or full pass? (open, 2026-12-10) {#pd-009}

**Question.** Does feeding the letter embeddings back in at the start of each loop pass shrink the gap between looped 3x2 and deep 6x1? Why now: Walter wants to try it (2026-12-10). The E1 looped model loops all three blocks, [B1,B2,B3]x2, and passes the hidden state straight from pass 1 to pass 2 with no reminder of the input (`src/looptf/protein/model.py`). Looped-math always used injection. The protein looped model never has. Seed 0 of E1: looped closes 47% of the shallow-to-deep perplexity gap, and only 28% of the long-contact gap (provisional).

**The change.** One new option, `inject`, the same options as looped-math (`src/looptf/toy/model.py`):
- `add`: at the start of pass 2, set h = h + e, where e is the embedding output. No new weights, so looped keeps the same weight count as today. **Recommended.**
- `concat`: h = Linear([h, e]), as in looped-math. Adds about 0.2M weights (640x320, about 3% of the model), so the comparison is no longer weight-matched.
- `none`: today's behaviour, the default. A test checks that `none` gives the same outputs as the current code, so old runs stay comparable.

Shallow and deep make one pass, so injection does nothing to them. Their existing runs are the baselines, and no new shallow or deep runs are needed.

**Options.**
- **A. Pilot at 2.5B letters, 2 seeds (about 3 h with both runs side by side), then a full pass only if the pilot passes.** Baseline: P2c looped at 2.5B (same data, schedule and budget): perplexity 15.64 / 15.57. For reference, P2c shallow 15.82 / 15.75, deep 15.36 / 15.40. If it helps, we know cheaply and then spend about 13 h to see whether the gain holds at a full pass. If it doesn't, we have spent 3 h. Risk: an effect that appears only with more data would be missed.
- **B. Full pass (11.8B), 2 seeds, straight away (about 13 h side by side).** Baseline: E1 looped seeds 0 and 1. This compares directly with the E1 headline numbers, but costs four times as much before we know whether the change does anything.
- **C. Not now.** Run distillation (PD-007 F) or the looped-math prefix-attention test (H15) first.

**What would change our minds (written before the runs).** Perplexity is the main score. Contacts are reported but carry no rule, because seed 1 showed the 90-protein contact probe swinging 0.03 to 0.04 between seeds.
- **Pilot passes** if the two-seed mean perplexity is at least 0.07 lower than the P2c looped mean (15.605), and both injection seeds beat both plain-looped seeds. 0.07 is the largest seed gap seen in P2c looped. If it passes, run the full pass (option B) and read the share of the depth gap closed against E1's 47%.
- **Pilot fails** if the mean is within 0.07 of 15.605, or worse. Then injection with `add` doesn't help this model. Record it and move on. Don't try `concat` unless Walter asks.
- **Surprise:** if injection makes looped worse by more than 0.07, check the code (does `none` still match?) before believing it.

**Confounds.** (1) Seed noise: 2 seeds, plus a rule that both must agree. (2) Code drift: the `none` match test, and the pilot uses the same flags as P2c except `--attn flex` (PD-005 measured that flex gives the same results). (3) Weight count: `add` keeps it identical. (4) Training length: the pilot matches P2c's budget and schedule exactly.

**Cost.** A: a code change with CPU tests (can run while seed 1 trains, at 12 threads or fewer with `nice`), then about 3 h of GPU after E1 seed 1 ends (about 01:20 to 01:40 on 2026-12-11). Add about 13 h if it passes. B: about 13 h. C: none now.

**Recommendation.** A with `add`. It is the cheapest way to learn whether injection matters here, keeps the weights matched, and the full pass stays available.

**Needs Walter?** Yes: it changes the model and spends GPU time.
**Status.** Open.

---

## PD-008 · One full pass over UniRef50 families for all three shapes (decided, 2026-12-09) {#pd-008}

**Walter's call (2026-12-09).** Train deep 6x1, shallow 3x1 and looped 3x2 for one full pass over the UniRef50 families with UniRef90 sampling, log them on the training dashboard, see how close we get to ESM-2 8M, then decide what next. This puts F (distillation) after it.

**What "one pass" is.** Measured on our stores: 41.2M families, 11.8B letters after cropping (same for UniRef50-only and UniRef90 sampling, 286 letters per protein on average). Families are drawn with replacement, so after one pass about 37% of draws repeat a family already seen (at 2.5B: about 9%).

**Setup.** `scripts/protein_e1_queue.sh`. Runs `e1-u90-<shape>-s0`: seed 0 only, `--letters_total 11800000000`, own learning-rate schedule (warm-up 2,000 steps, linear decay to a tenth), `--attn flex` (PD-005), `--data data/protein/uniref90/train`, checkpoint and quick scoreboard every 0.5B letters, full scoreboard at the end. Two lanes: deep alone in lane A, shallow then looped in lane B.

**Time estimate.** Deep and looped about 257k letters/s each when paired (measured, PD-005), shallow about 500k paired (estimated from the old 1.95x shallow/deep ratio). Shallow done after about 6.5 h, deep after about 12.8 h, looped after about 16 h (it runs alone at about 535k/s once deep ends). Plus scoreboards: about 16-17 h in total.

**Blunt caveats.** One seed per shape, so only differences well beyond seed noise (perplexity 0.02, Q3 0.004, long contacts 0.005 at 2.5B) count. There is no UniRef50-only run at this length, so this does not test UniRef90 sampling (ESM-2's own ablation found no gain from it, see `prior-art/esm2.md` section 0). ESM-2 8M saw about 1 trillion tokens, 85x more than this.

**What we read off, written before the runs.**
1. Distance to ESM-2 8M (perplexity 12.86, Q3 0.742, long contacts 0.204 on our scoreboard). Rough guess for deep, extending P2a's -0.44 perplexity per doubling (2.5B 15.39, 5B 14.95): perplexity about 14.3-14.6, long contacts about 0.10-0.12.
2. The loop gap: share of the shallow-to-deep perplexity gap that looped closes (44-51% at 2.5B). If it grows, loops catch up with more data. If it stays near half, the gap is about capacity, not training length.
3. Scaling: deep at 2.5B (P2b/P2c), 5B (P2a) and 11.8B (E1), each with its own schedule.

**Status.** Launched 2026-12-09 17:30 EST (see `HANDOFF.md`).

**Added 2026-12-09 17:50 EST (Walter: option B).** Claude had set up seed 0 only, without asking. Walter chose to add seed 1 after seed 0, so the results can be read against seed noise. `scripts/protein_e1_seed1_queue.sh` waits for the seed-0 queue to end with "ALL DONE", then runs the same three shapes with seed 1 (`e1-u90-<shape>-s1`). Seed 1 adds about 16 h: all done about 01:30 EST on 2026-12-11. If seed 0 already answers the question, stop seed 1 before it starts (kill the waiting script by its PID from `scripts/lock.py show`, entry `e1s1-waiting`). Readouts above use the mean of the two seeds, and a difference counts only if both seeds agree on its direction.

---

## PD-007 · Biology levers, then distillation: how to test them (open, 2026-12-08 night) {#pd-007}

**Walter's direction (2026-12-08 night).** Run D (biology levers) then F (distillation). Build UniRef90 sampling regardless, because ESM-2 used it and it sets up longer runs. The UniRef90 download started that night (about 54 GB, see below). What follows is Claude's design for the open parts. Walter can change any line.

**Why ask now.** D is several training runs (over 30 GPU minutes), and the order and pilot length decide what the results can tell us.

**What UniRef90 sampling is and costs.** ESM-2 picks a random UniRef50 cluster, then a random UniRef90 member inside it, so each family shows up as many real variants. We train on one representative per cluster. Build: download `uniref90.fasta.gz` (32.7 GB, 125.7M sequences) and `uniref50.xml.gz` (21.3 GB, the only file that says which UniRef90 members sit in which UniRef50 cluster). About 35-50 min of download at the speed we saw. Then a CPU build of a few hours (stream the XML for the mapping, regroup the sequences by cluster) into a store of roughly 35-40 GB of disk. Disk free: 3.4 TB. RAM: fine if the mapping is sorted on disk, not held in a Python dict. Training change: small (pick cluster, then member). **Blunt caveat:** at 2.5B letters we see each UniRef50 cluster about 0.2 times, so we never repeat a sequence. ESM-2 read roughly 60 passes' worth of UniRef50 (from memory), where UniRef90 sampling mostly prevents repeating the same sequence. At our budget the gain may be small. It should matter more for longer runs (option H).

**Proposed D pilots.** Deep 6x1 (the ESM-2 copy, so results are about protein modeling, not loops), 0.5B letters each with its own learning-rate schedule, 2 seeds each, two at a time (about 45 min per pair, less after PD-005).
1. Baseline: today's data and recipe. Needed because our 2.5B runs are mid-schedule at 0.5B.
2. Masking rate 25% instead of 15%. Scoreboard stays at 15%.
3. UniRef90 sampling (once the store is built).
4. Optional: drop fragments and low-complexity sequences.
Rule written before: a lever counts if both seeds beat baseline by more than the 0.5B seed gap. Winners get confirmed at 2.5B.

**Proposed F pilot (after D).** Teacher ESM-2 35M, loss = half true-letter cross-entropy plus half match-the-teacher (KL at the hidden letters), on deep and looped, 0.5B letters first. If looped closes the perplexity gap to deep under a teacher, the gap was slow learning, not storage ([log](research-log.md#log-depth-probe)).

**Open choices for Walter.** Pilot length (0.5B is cheap but may miss late effects), whether to do PD-005 speedups first (recommended: they make every pilot faster), and teacher size (35M recommended, 150M is stronger and slower).

**Decided 2026-12-08 22:15 (Walter).** Only UniRef90 sampling for now. 25% masking and the quality filter are parked (`ideas.md`), so each change's effect can be told apart. Instead of 0.5B pilots, rerun P2b exactly on the new data: shallow, looped and deep, 2 seeds each, 2.5B letters, same code and schedule (no PD-005 speedups, so the code does not change between P2b and P2c). Order: deep, looped, shallow (deep first because it is the ESM-2 copy). About 9 h of GPU after a build of about 1 h. Runs are named `p2c-u90-<shape>-s<seed>`. Queue: `scripts/protein_p2c_queue.sh`, shepherded overnight by Claude.
**Held-out rule for the new data.** A UniRef90 cluster is left out of training if it contains a held-out protein (by UniProt accession) or equals a held-out sequence. Without this, UniRef90 would put 90%-identical relatives of test proteins into training and perplexity would improve for the wrong reason. P2b only removed exact copies, so P2c is slightly stricter. That makes any P2c gain on perplexity, if anything, an underestimate.
**Rule written before the runs.** UniRef90 sampling helps if, per shape, both P2c seeds beat both P2b seeds on a score by more than the P2a seed noise (perplexity 0.02, Q3 0.004, long contacts 0.005). Expected: small or no gain, because at 2.5B letters we never repeat a cluster.
**Status.** Done 2026-12-09 08:10. Result: no clear change on any score for any shape ([log](research-log.md#log-p2c-done)). UniRef90 sampling does not help at 2.5B letters. Next in Walter's order: F (distillation), open choices above (teacher size, pilot length, PD-005 speed first).

---

## PD-006 · Set up the shared machine for two people (open, 2026-12-08) {#pd-006}

**Question.** fchow is joining. Do we apply the staged multi-person setup now: one checkout per person, shared data, results and checkpoints under `/mnt/data/shared/loop-transformer/`, one shared GPU lock with an owner field, and the "Working together" rules in `CLAUDE.md` and `docs/README.md`?

**Options.**
- **A. Apply now.** The GPU is idle, so moving the 22 GB data folder and the checkpoints is safe. Needs Walter first: `sudo usermod -aG shareddata walter`, and add fchow as a GitHub collaborator.
- **B. Apply after the next experiment.** Keeps things stable for one more run, but every run written before the move has to be moved later.
- **C. Keep one shared checkout.** Simplest, but two Claude sessions editing one working tree will collide, and commits can't be told apart.

**Recommendation.** A. Full plan and drafts in `docs/proposals/2026-12-08-collaboration.md`, onboarding page for fchow at https://claude.ai/artifact/Xvg3GEyQNyx8qpyEpsDFK5. GPU rule already chosen by Walter: no overlapping someone else's running job, but whoever finds the GPU free may use all of it (up to 2 trainings).

**Needs Walter?** Yes (his go, plus the two steps above). **Status.** Open.

---

## PD-005 · Make training faster before the next run (open, 2026-12-08) {#pd-005}

**Question.** Data is our biggest gap to ESM-2 8M (roughly 1 trillion letters for ESM-2, from memory, against our 2.5-5 billion), and P2a showed more letters keep paying (2.5B to 5B gave -0.44 perplexity). Do we spend engineering time to get more letters per GPU hour before the next experiment?

**What is slow now.** About 23% of every batch is padding. Attention passes a bias mask to `scaled_dot_product_attention`, which likely keeps it off the fastest (flash) kernel. No `torch.compile`. Speed today: about 410k letters/s alone, about 195k each with two runs side by side.

**Options.**
- **A. Yes: sequence packing, a mask-free attention path, `torch.compile`.** Expected 1.3-2x. Must pass a same-gradient test against the current code on a fixed batch, and a short run must track the old loss curve. Changes no experiment's meaning.
- **B. Only the cheap part (`torch.compile` and the attention path), no packing.** Less code, maybe 1.2x.
- **C. Not now.** Run the next experiment at today's speed.

**Recommendation.** A. Every later run gets cheaper, and runs at the old and new speed stay comparable because the recipe is unchanged. About 1 h of short GPU tests, not a training run.

**Needs Walter?** Light: it uses short GPU tests and touches the training code. **Status.** Open.

**Update 2026-12-09.** The attention test ([log](research-log.md#log-attn-bench)) found FlashAttention refuses our padding mask, while FlexAttention runs attention 4.5x faster with the same answers. Brief, the 8 tests still needed, and the narrowed options: [plans/specs/2026-12-09-flex-attention.md](plans/specs/2026-12-09-flex-attention.md). Recommendation now: flex with fixed width sizes first (about 1.35-1.4x, recipe unchanged), packing only when we commit to long runs, because packing has to change token dropout and rotary positions to per-protein.

**Decided and done 2026-12-09 (Walter: A).** All 8 tests pass ([log](research-log.md#log-flex-done)). 1.26x alone, 1.31x side by side, loss tracks P2b about 10x closer than seed noise. Built with dynamic shapes, not fixed width sizes. New runs use `--attn flex`. Packing parked. **Status.** Done.

---

## PD-004 · After P2b: what to run next (open, 2026-12-08, options F-H added in the evening) {#pd-004}

**Question.** P2b says loops match deep on structure and long contacts but not on perplexity ([log](research-log.md#log-p2b-done)). What do we spend the next GPU time on? We ask now because every option below costs more than 30 GPU minutes, and they answer different questions.

**What we know.** Per try at 2.5B letters: two deep (or looped 3x2) runs side by side take about 3.6 h, two shallow runs about 1.9 h. Seed noise from P2a: perplexity 0.02, Q3 0.004, long contacts 0.005, but the two looped seeds differ by 0.012 on long contacts, so the contact "match" rests on thin ground.

**Options.**
- **A. Third seed for looped 3x2 and deep 6x1 (about 3.6 h).** Firms up the noise floor and the long-contact match. If looped's spread stays wide, the "match on contacts" claim weakens to "close". Cheapest way to make the P2b result solid before building on it.
- **B. PD-002 option B: the looped-math layout (entry block, one core block run 4 times with input injection, exit block), 2 seeds (about 3.6 h, plus a small code change with tests).** Tests whether more passes close the perplexity gap. If it lands on deep for perplexity, loops can buy capacity after all with enough passes; if it lands where looped 3x2 is, perplexity really needs distinct weights.
- **C. More passes of the same 3 blocks: looped 3x4 (12 layers of compute), 2 seeds (about 7 h).** Same question as B without new code, but at twice deep's compute, so a win is less clean.
- **D. Leave the loop question here and start P3 biology levers** (for example UniRef90 member sampling, crop length for long contacts, Q3 in `hypotheses.md`), with deep 6x1 at 2.5B as the baseline. Each lever is one try of about 3.6 h.
- **E. Strong-lottery-ticket + loops (parked idea, `ideas.md`).** Needs a masked-linear layer and tests first. Not ready to run.
- **F. Distillation from ESM-2 (added 2026-12-08).** Train the small model to copy ESM-2 35M's (or 650M's) letter probabilities at hidden positions, not just the true letter. Likely the biggest gain per GPU hour for a small model. Run it on deep and looped (2 seeds each, 2.5B letters, about 7 h): does a teacher close looped's perplexity gap, i.e. is the missing "memory" something a teacher can hand over? Needs a teacher forward pass per batch (35M is cheap) and a decision on the mix of true-letter and teacher loss.
- **G. Retrieval test, CPU only (added 2026-12-08).** Search the 228 contact-test proteins against our UniRef50 with MMseqs2, compute co-variation contacts from each alignment, and score them on our scoreboard. Measures how much contact signal sits in alignments that our model misses, before building any retrieval model. No GPU.
- **H. Longer runs (added 2026-12-08).** The cleanest measured lever (2.5B to 5B: -0.44 perplexity), but GPU-hungry. Best after PD-005 speeds training up.

**Recommendation (updated 2026-12-08 evening).** PD-005 first (speed, engineering). Then A (third seed, protects the headline claim). Then choose between B (does more looping close the perplexity gap?) and F (does a teacher close it?). F is likely the bigger win in absolute scores, B is the purer loop question. G can run on the CPU at any time, in parallel. D after that.

**Needs Walter?** Yes (GPU time over 30 minutes, and it sets the direction). Also: the GPU is free now, which is the window for the staged multi-person setup (`docs/proposals/2026-12-08-collaboration.md`).
**Status.** Direction chosen 2026-12-08 night: D then F (design in PD-007). Depth checks run first ([log](research-log.md#log-depth-probe)).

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

**Decision.** Train ESM-2-style protein models from scratch (masked-letter training on raw sequences, no structures, no alignments) on the RTX 5090. Copy ESM-2 8M's shape for the deep model, compare shallow and looped versions (PD-002), and score everything on a fixed scoreboard against ESM-2 8M. This is not distillation: ESM-2 is the yardstick, never the teacher. Loops are one thread, not the whole point. The goal is to learn protein modeling by improving training. We focus on biology levers (sampling across families, context length, masking, when knowledge appears), not generic ML tuning.

**Parts Walter agreed to (2026-12-07):**
- Score checkpoints during training (every 250M letters), not only at the end. Log every checkpoint and show the curves on an HTML page, like the looped-math training-curves page.
- Measure seed noise with 2 seeds of one setup early.
- Use a bigger contact test set than ProteinNet's test set alone.
- Runs of 1–3 hours each and overnight runs are fine. Steering in less-than-a-day steps is the goal.

**Claude's choices inside it (Walter can override, see `plan.md#scoreboard`):** the held-out proteins for perplexity are Swiss-Prot entries created after April 2021 (after ESM-2's data). We remove them from our training data. Mutation effects (ProteinGym) wait for version 2 of the scoreboard.

**Status.** Decided by Walter, 2026-12-07 ("let's do this", "start codifying all of this intent into the harness").
