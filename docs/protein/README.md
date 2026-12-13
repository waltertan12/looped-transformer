# Protein: ESM-style protein models from scratch

**Intent.** Learn protein modeling and ML research on a real target. Train ESM-2-style protein models from scratch on one RTX 5090 (masked-letter training on raw sequences), score them against ESM-2 8M on a fixed scoreboard, and compare shallow, looped and deep versions. Then we change training choices that are about biology, one at a time. Loops are one thread, not the whole point.

**Status (2026-12-12).** E1 (one pass, 11.8B letters) and E2 (two passes, 23.6B) are done for all three shapes and both seeds. Next steps are open cards in [decisions.md](decisions.md). Start at `HANDOFF.md`.

## Results

**E2, a second pass (2026-12-12): every shape improved by 0.31 to 0.38 perplexity, and looping still recovers about half of what depth adds.** Full 228-protein scoreboard, two-seed means, E1 to E2: shallow 15.187 to 14.880, looped 14.777 to 14.403, deep 14.337 to 13.973, all far above seed noise. Looped's share of the shallow-to-deep gap went from 48.1 to 52.6 percent (seeds 50.7 and 54.6). Contacts moved by less than seed noise. Over the last 2B letters shallow and looped gained less than a seed spread (converged). Deep still gained ten times its spread. The depth probe at 23.6B: looped still trails deep by 0.43, and its second pass now gives 91 percent of what deep's last three blocks give (74 percent at 11.8B). The amino-acid table and the protein-family clustering did not change in any clear way. [log](research-log.md#log-e2-done), [depth probe](visual/depth-probe.html), card [PD-010](decisions.md#pd-010).

**Protein classes map (2026-12-11, clustering and ESM-2 35M added 2026-12-12): every model groups whole proteins by family, and letter counts alone do most of it.** Update 12-12: k-means (11 groups) puts 75.0–82.7% of proteins in a group led by their own family for our models, against 68.0% for letter counts and 58.9% untrained. A Ward tree gives 76.6–86.1% against 66.1%. ESM-2 35M scores 95.0% / 77.5% / 78.4%, no better than 8M (95.7% / 79.3% / 79.5%). Seeds of one shape differ by up to 7 points on k-means, so no shape wins. Collagens, C2H2 zinc fingers and antimicrobial peptides are the families that get split. 440 reviewed proteins from 11 families, one point per protein (mean of the last layer). Update 12-12 late: the six E2 models (23.6B letters) are added, 18 trained models in all. Their nearest-neighbor scores are 94.8–96.8%, inside the earlier range, k-means 73.9–81.6%, tree 69.8–82.3%, so a second pass did not sharpen family grouping. The nearest protein is in the same family for 93.6–97.5% of proteins with our 12 models and 95.7% with ESM-2 8M. Letter counts alone get 87.3% and an untrained model 86.8%. The trained models add most on kinases (75% with letter counts to 98–100%), viral capsids (70% to 95–100%), antimicrobial peptides (52% to 78–82%, ESM-2 68%) and zinc fingers. The test is near its ceiling, so it cannot rank our models. Page [protein-classes](https://waltertan12.github.io/looped-transformer/protein/visual/protein-classes.html), [log](research-log.md#log-protein-classes).

**Amino-acid map with E1 added (2026-12-11): training to 11.8B letters changes the amino-acid table very little.** The six E1 models score 60–65% on nearest neighbor in the same group (unchanged), hydropathy r 0.78–0.86 (ESM-2 8M 0.80), and k-means ARI 0.36–0.54 (unchanged, ESM-2 0.62). On the two deep E1 runs, nearest neighbor is flat from 2.5B and hydropathy is flat from about 5B. Same script and page as below ([log](research-log.md#log-aa-map-e1)).

**Our amino-acid map (2026-12-08): our models learned the same amino-acid chemistry as ESM-2.** The P0 test rerun on the input embedding tables of our 8 trained models (plus an untrained one and ESM-2 8M). Nearest neighbour in the same side-chain group: 60–70% for ours, 70% for ESM-2 8M, 10% untrained (chance 14%). Main direction vs hydropathy: r 0.65–0.82 (ESM-2 8M 0.80, untrained 0.28). Finding the six groups with no labels (k-means ARI): 0.32–0.52, below ESM-2's 0.62. Shape makes no clear difference (all share the same embedding table). The nearest-neighbour score is mostly there by 0.75B letters; hydropathy keeps sharpening to 5B. Script `scripts/protein_p0_ours.py`, output `results/protein/p0/p0_ours.json`, page [amino-acids-ours](https://waltertan12.github.io/looped-transformer/protein/visual/amino-acids-ours.html) (`visual/amino-acids-ours.html`; claude.ai copy https://claude.ai/artifact/SggR38NmC4mWshn8ArjysY, slug cffec376-dc9c-4364-aa90-3da28bddfcd3).

**P2b (2026-12-08): loops match the deep model on structure, not on perplexity.** Shallow (3 blocks once), looped (the same 3 blocks twice) and deep (6 blocks, the ESM-2 8M shape) were each trained on 2.5 billion letters, 2 seeds each, same schedule. Seed 0 / seed 1:

| Model | unique weights | perplexity | Q3 | long-range contacts |
|---|---|---|---|---|
| Shallow 3x1 | about 4M | 15.79 / 15.74 | 0.688 / 0.693 | 0.056 / 0.062 |
| Looped 3x2 | about 4M | 15.60 / 15.55 | 0.704 / 0.702 | 0.081 / 0.093 |
| Deep 6x1 | 7.5M | 15.39 / 15.40 | 0.705 / 0.707 | 0.089 / 0.090 |
| ESM-2 8M | 7.5M | 12.86 | 0.742 | 0.204 |

Seed noise is about 0.02 perplexity, 0.004 Q3 and 0.005 contacts. Looped beats shallow on every score by well over that. It matches deep within noise on Q3 and long-range contacts, but on perplexity it only gets about halfway from shallow to deep. So PH1 holds for structure and fails for perplexity: guessing letters needs room to remember protein families (distinct weights), while structure needs steps (passes). The two looped seeds differ by 0.012 on contacts, so the contact match is the shakiest part. Details: `research-log.md#log-p2b-done`. Page: [protein results](https://waltertan12.github.io/looped-transformer/protein/visual/results.html) (`visual/results.html`; claude.ai copy https://claude.ai/artifact/BjU5YVVSdJQJPBZkrzpH2k, slug 56e95003-62e4-48af-9d02-3cece28c5aed).

**P2a (2026-12-08): a from-scratch ESM-2 8M copy, one GPU, one night** (5 billion letters, 7 h, 2 seeds): perplexity 14.95 / 14.97, Q3 0.717 / 0.713, long-range contacts 0.094 / 0.099. That's about half of ESM-2 8M's contact score, which saw far more letters.

**P1 (2026-12-07): the scoreboard works, and the reference scores are set.** Perplexity is lower-is-better (20 is random guessing). Q3 is the helix/strand/coil probe, best layer (always guessing coil gives 0.44). Contacts are the precision of the top L/5 long-range guesses, on 228 ProteinNet proteins.

| Model | perplexity | Q3 | long-range contacts |
|---|---|---|---|
| ESM-2 8M | 12.86 | 0.742 | 0.204 |
| ESM-2 35M | 10.23 | 0.785 | 0.333 |
| Random weights | 35 to 37 | 0.511 | 0.017 |

ESM-2 8M beats random weights on all three checks, and 35M beats 8M, so the scoreboard can tell a trained model from an untrained one. Random perplexity is worse than 20 because an untrained model spreads its guesses over all 33 tokens. All three random layouts give the same contact score, so that check cannot tell random models apart. Training speed on the 5090: 410,000 letters per second for one run alone, about 197,000 each with two runs side by side. Details: `research-log.md`.

**P0 (2026-11-24): ESM-2's amino-acid table encodes side-chain chemistry.** In ESM-2 8M, 14 of 20 amino acids (70%) have their nearest neighbour in the same side-chain group. Chance is 14% (label shuffles, 95th percentile 30%). The main direction (PC1) correlates with Kyte–Doolittle hydropathy at r = 0.80. For ESM-2 35M the numbers are 65% and r = 0.74. The nearest-neighbour pairs are K–R, D–E, S–T, F–Y, I–V, N→D and Q→E.

We also clustered the amino acids with no labels. We used 6 clusters and scored them with the adjusted Rand index (ARI) against the 6 side-chain groups. ARI is 0 for random and 1 for an exact match. k-means gives ARI 0.62 for 8M and 0.52 for 35M. Hierarchical clustering gives 0.39 and 0.45. Chance ARI is about 0 (95th percentile 0.12–0.14). The k-means clusters for 8M are A G P C | V L I M | F W Y | S T | N D E | Q K R H. They split our polar group and put each amide (N, Q) with charged neighbours.

Not shown: anything about structure. These are the 20 input embeddings, before any protein is read.

Script `scripts/protein_p0.py`, output `results/protein/p0/p0.json`, page `visual/p0-amino-acids.html`
(artifact https://claude.ai/artifact/9oU5iL23HiH9cMV6efM1ri, public: https://waltertan12.github.io/looped-transformer/protein/visual/p0-amino-acids.html). It ran on CPU only, with 6 threads, in under 10 s and 1 GB RAM. Page template:
`scripts/protein_p0_page.template.html` (data goes in at `__DATA__`).

## Files

| file | holds |
|---|---|
| `HANDOFF.md` | what runs, how to resume, next actions (read first) |
| `plan.md` | scoreboard, run logging and dashboard, steps |
| `plans/specs/`, `plans/impl/` | design of each step, and its step-by-step build plan |
| `hypotheses.md` | PH1… with tests and verdicts |
| `decisions.md` | decision cards PD-001… |
| `ideas.md` | brainstorm backlog (every task considered) and background: protein basics, data sources, ready-made models |
| `history/status-log.md` | status snapshots before 2026-12-07 (newer ones are in `research-log.md`) |
| `research-log.md` | reasoning and results in time order |
| `prior-art/esm2.md` | ESM-2 reference note (partial) |
| `prior-art/pifold-physics-rl.md` | pi-Fold reference note: physics-informed RL with Rosetta and Vina rewards (read, verified) |
| `visual/p0-amino-acids.html` | P0 page: the amino-acid map |
| `visual/training.html`, `visual/dashboard.json` | P1 training dashboard: progress, scores against ESM-2, curves, and the train versus held-out gap (data `results/protein/fit_gap/fit_gap.json`). Refresh with `scripts/protein_dashboard_export.py` (template `scripts/protein_dashboard.template.html`) |
