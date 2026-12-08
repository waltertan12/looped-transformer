# Ideas

Backlog from the 2026-12-07 brainstorm with Walter, and anything that comes up later. These are not decisions. PD-001 picked the direction. Numbers marked "from memory" are unverified.

## Target-task candidates considered (2026-12-07)

| Idea | What it is | Pared down like math? | Data | Verify | Weight if solved | Loop angle |
|---|---|---|---|---|---|---|
| **ESM-style model from scratch (chosen, PD-001)** | Masked-letter training on raw sequences, scored like ESM | No, real data, but a fixed yardstick (ESM-2 8M) | UniRef50, 9.2 GB | Scoreboard in `plan.md` | Learning, plus how cheaply a protein model can be built | Shallow / looped / deep |
| Secondary structure | Label each residue helix / strand / coil | Partly | 10.8k proteins, downloaded | Q3, one number | Low today (a benchmark since AlphaFold 2) | Strands pair far away. Now scoreboard check S2 |
| Contacts | Which residue pairs touch in 3D | Less | ProteinNet | Precision of top guesses | Medium, contacts nearly give the fold | Strong (linked guesses). Now check S3 |
| Mutation effects | Does a mutation break the protein? | No, noisy | ProteinGym, 110 MB | Rank correlation | High (engineering, disease variants) | Weak. Scoreboard version 2 |
| Synthetic coevolution (Potts) | Plant touching pairs in fake families, recover them | Yes, fully | Generated | Exact | Explains how protein models learn contacts | Can be designed in |
| HP lattice folding | Fold H/P bead chains on a 2D grid | Yes, fully | Generated, exact only for short chains | Exact | Classic biophysics toy | Strong (global puzzle) |
| Signal peptides | Find the N-terminal "shipping label" | Fairly | SignalP sets | Yes | Annotation | Weak |
| Genetic-code tasks | Translate DNA, find genes | Yes | Unlimited | Exact | Low, mostly too easy | Weak. Dropped |

## Ways to use ESM-2 that were discussed

- **Distillation:** a small or looped student copies ESM-2's outputs or vectors. Not chosen, because we want to learn from data, with ESM-2 as the yardstick.
- **Layer-by-layer distillation into a loop:** pass k of a shared block copies ESM-2 layer k. A clean test of whether one block can imitate a stack. Possible follow-up.
- **Transplant then loop:** build a looped model from ESM-2's own weights. Risky, because it is close to the stopped Qwen retrofit (`../looped-math/history/`).
- **Self-rewriting weights** (Fan et al. 2026, arXiv 2611.21885): a 27B model edits its own weights. Smaller models broke themselves. Not doable at our scale.

## Non-loop questions

- When does structure knowledge appear during training, and in which heads? (Now question Q2 in `hypotheses.md`.)
- What does pretraining buy when labelled structures are scarce? Compare a model trained only on labels against a pretrained one as labels go from 1% to 100%.
