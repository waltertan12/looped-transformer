# Spec: P1, the model, data, scoreboard and dashboard

_Written 2026-12-07. Implements step P1 of `../../plan.md`. Decided by PD-001. Build plan: `../impl/2026-12-07-p1-scoreboard.md`._

## What P1 delivers

At the end of P1 we can train any of the three protein models, watch its scores rise on a web page, and compare it against ESM-2 8M. Nothing trains for longer than a 5-minute speed test. The first real runs wait for PD-003.

1. **A model that is exactly ESM-2's shape.** One class runs deep (6 blocks once), shallow (3 blocks once) and looped (3 blocks twice). The proof that it is exact is a test: loaded with ESM-2 8M's real weights, it gives the same outputs as the HuggingFace ESM-2 8M.
2. **Training data.** UniRef50 (today's release) as a compact file of letters, with the held-out proteins removed.
3. **A training script** that logs loss and runs the quick scoreboard every 250M letters.
4. **The scoreboard** (S1 perplexity, S2 helix / strand / coil probe, S3 contacts from attention). It has a quick version for checkpoints and a full version for finished runs.
5. **Reference scores** for ESM-2 8M, ESM-2 35M and a random-weights model. They are the targets and the floor.
6. **A dashboard page:** every score against letters seen, one line per run, reference lines for ESM-2 8M and random weights.

## Design choices and why

| Choice | Why |
|---|---|
| Write our own model, not HuggingFace's `EsmForMaskedLM` | We need loops, attention maps from every pass, and fast attention when maps are not needed. HuggingFace (HF) stays as the reference for the exactness test |
| Copy every ESM-2 detail, including its odd ones | These are its exact GELU, query scaling before rotary, token dropout (hidden letters are zeroed and the rest scaled up) and the tied letter head. Otherwise "how close to ESM-2" mixes in our own changes |
| Looped = the same 3 blocks run twice, with no input injection | This is option A of PD-002, which is still open. A is the recommendation, and it is what P1 builds so there is something to run. Option B (entry / core / exit with input injection) is a later flag, and no training compares A with B until Walter decides PD-002 |
| Held-out set = Swiss-Prot entries created after 2021-04-30 | ESM-2's data is from April 2021, so ESM-2 never saw them. We remove exact copies from our training data too |
| Store letters as one byte each, read from disk | UniRef50 is about 15–20 GB of letters. Reading from disk keeps RAM free |
| Quick scoreboard inside the training process | The repo rule forbids separate GPU evaluations while trainings run. Inside the run, it is part of the run |
| Contacts read with ESM's own method (symmetrize, APC, logistic regression) | Same method as ESM-2's published contact head, so we can test our code against it |
| Contact test set: ProteinNet validation + test (224 + 40 = 264 proteins, counted 2026-12-07), with 20 validation proteins held back to fit the reader, leaving 244 scored | Bigger than test alone, which has only 40 proteins (Walter asked for a bigger set). A slice of ProteinNet training can be added later if the score is still noisy |

## Scoreboard details

- **S1 perplexity.** We use every held-out protein (up to 1,022 letters) and hide a fixed 15% of its letters. The seed is 0, so the hidden positions are the same for every model. Perplexity = exp(mean cross-entropy over hidden letters). Quick version: the first 2,000 proteins.
- **S2 helix / strand / coil.** We take per-letter vectors from each layer (frozen). A logistic regression (3 classes) is fitted on 200,000 letters sampled from the NetSurfP-2.0 training set, and scored on all of CB513. We report Q3 plus helix, strand and coil recall for each layer, and name the best layer. Quick version: last layer only, 50,000 fitting letters.
- **S3 contacts.** We take attention maps from every layer-step, the same steps as ESM-2's contact head. The steps are: zero attention to and from EOS, drop BOS and EOS, symmetrize, APC, then a logistic regression with an L1 penalty, fitted on 20 proteins. Contacts are pairs closer than 8 Å in ProteinNet's coordinates. We report precision of the top L/5 guesses for long range (24+ apart), medium (12–23) and short (6–11). Quick version: the first 100 of the 244 scored proteins.

## What is not in P1

- Mutation effects (S4): scoreboard version 2.
- PD-002 option B (entry / core / exit with input injection).
- Any training run longer than the 5-minute speed test.

## Open items found while specifying

- **The ProteinNet file's coordinates.** Each protein has `tertiary` coordinates. We have not verified which atom they are (Cα or Cβ). Check the TAPE source before trusting the 8 Å rule, and write the answer in the research log.
- **What `disorder` and `cb513_mask` mean** in the secondary-structure files. Check before scoring S2. Until then, score every letter.
- **ESM-2's training recipe** waits for the paper (bot checks block the download).
