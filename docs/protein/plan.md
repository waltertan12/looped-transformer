# Plan

Next steps for the protein track. We write each step's decision rules **before** it runs. The rules live in its decision card. When a step finishes, revise it and say why.

**Target (PD-001).** Train ESM-2-style models from scratch on raw protein sequences and get as close as we can to ESM-2 8M on a fixed scoreboard. Then compare shallow, looped and deep versions, and iterate on training choices that are about biology.

## Scoreboard {#scoreboard}

The same checks for every model: ESM-2 8M, ESM-2 35M, a random-weights model (the floor) and every checkpoint of ours. We fix it before any training, so "better" cannot drift.

| # | Check | What it asks | Data | Score |
|---|---|---|---|---|
| S1 | Perplexity | How well does it guess hidden letters in proteins it never saw? | Held-out set: Swiss-Prot entries created after 2021-04-30, at most 1,022 letters, removed from our training data. Same fixed masks for every model | Perplexity (20 = random guessing, lower is better) |
| S2 | Helix / strand / coil probe | Do its per-letter vectors hold local structure? | NetSurfP-2.0 training proteins to fit a linear classifier, CB513 to score (already downloaded) | Q3 (share of letters right, where always guessing coil = 0.44), plus helix and strand recall separately. Fit one classifier per layer. Report the best layer's Q3, which layer that was, and the last layer's Q3 |
| S3 | Contacts from attention | Do its attention maps know which residues touch in 3D? | ProteinNet: 20 validation proteins fit the reader (logistic regression, the Rao et al. method), the other 244 score it (224 validation + 40 test, counted 2026-12-07). If that is still too noisy, add a slice of ProteinNet training | Precision of the top L/5 long-range guesses (pairs 24+ apart), plus short and medium range |
| S4 | Mutation effects (version 2, later) | Does its surprise at a mutation match lab results? | ProteinGym | Rank correlation |

Two sizes:
- **Quick scoreboard** at every checkpoint, inside the training process: S1 on 2,000 proteins, S2 last layer only on a fixed subset, S3 on 100 of the 244 scored proteins. A few minutes.
- **Full scoreboard** at the end of a run and on the reference models. About 20–30 minutes.

Method details for S3 come from `prior-art/esm2.md` section 7b (from Rao's dissertation, verified there).

**Fairness notes.** ESM-2 never saw the held-out proteins, because they postdate its data. It may have seen close relatives. The same is true for our model. ProteinNet sequences may be in both models' training data, but structures never are. So S3 is still a fair test of what attention learned.

## Run logging and the dashboard

- Each run writes `results/protein/runs/<run>/metrics.jsonl`. It has one line per log step (loss, learning rate, letters seen) and one per checkpoint (all quick-scoreboard numbers). Each run also writes `config.json` and its checkpoints.
- An export script turns all runs into JSON for one HTML page, `docs/protein/visual/training.html`. We publish it as a private claude.ai artifact, like the looped-math training-curves page. The charts show each score against letters seen, with one line per run. ESM-2 8M and the random-weights model appear as flat reference lines.
- Republish the page at each milestone and when Walter asks. Read `docs/ui-guidelines.md` before building it.

## Steps

| # | Step | Card | Cost | Status |
|---|---|---|---|---|
| P0 | ESM-2's amino-acid table | (before the harness) | CPU seconds | Done 2026-11-24 |
| P1 | Build the model code, data pipeline, scoreboard and dashboard. Score ESM-2 8M, ESM-2 35M and random weights. [Spec](plans/specs/2026-12-07-p1-scoreboard.md), [build plan](plans/impl/2026-12-07-p1-scoreboard.md) | PD-001 (decided) | Code: 1–2 days. GPU: minutes | Done 2026-12-07 |
| P2a | Deep ESM-2 8M copy, 2 seeds, overnight. Sets the per-try budget and the seed noise | PD-003 (decided) | About 16 GPU hours | Running (started 2026-12-07 23:06 EST) |
| P2b | Shallow and looped versions (option A of PD-002) at the budget from P2a, 2 seeds. This tests PH1 | PD-002 (decided) | About 4 runs × budget | After P2a |
| P3 | Iterate on biology levers, one at a time, each with a card | Later | Budget per try | Later |

**P1 checks before any training.** First, our model code must give the same outputs as the HuggingFace ESM-2 8M when loaded with ESM-2 8M's real weights. This is a test, and it proves the copy is exact. Second, the scoreboard must give ESM-2 8M a far better score than random weights on all three checks.

**P3 candidate levers (biology, not generic tuning).**
- Sampling across protein families: one sequence per cluster, or family members from UniRef90.
- Context length: does cropping to 256 letters hurt long-range contacts more than local structure?
- Masking: random letters or spans of letters.
- Data diversity: Swiss-Prot or UniRef50.

We will also watch, without changing anything, when each kind of knowledge appears and which attention heads become contact heads.
