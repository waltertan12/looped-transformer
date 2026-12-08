# Protein: ESM-style protein models from scratch

**Intent.** Learn protein modelling and ML research on a real target. Train ESM-2-style protein models from scratch on one RTX 5090 (masked-letter training on raw sequences), score them against ESM-2 8M on a fixed scoreboard, compare shallow / looped / deep versions, and iterate on training choices that are about biology. Loops are one thread, not the whole point.

**Status (2026-12-07).** Active. Direction decided (PD-001). Harness written. Next: build P1 (model, data, scoreboard, dashboard). Open for Walter: PD-002 (shallow and looped layout), PD-003 (first overnight runs). Start at `HANDOFF.md`.

## Results

**P0 (2026-11-24): ESM-2's amino-acid table encodes side-chain chemistry.** In ESM-2 8M, 14 of
20 amino acids (70%) have their nearest neighbour in the same side-chain group. Chance is 14%
(label shuffles, 95th percentile 30%). The main direction (PC1) correlates with Kyte–Doolittle
hydropathy at r = 0.80. ESM-2 35M: 65%, r = 0.74. Pairs: K–R, D–E, S–T, F–Y, I–V, N→D, Q→E.
Clustering with no labels (6 clusters, scored by adjusted Rand index against the 6 side-chain
groups; 0 = random, 1 = exact): k-means ARI 0.62 for 8M, 0.52 for 35M; hierarchical 0.39 / 0.45.
Chance ARI is about 0 (95th percentile 0.12–0.14). k-means 8M clusters: A G P C | V L I M | F W Y |
S T | N D E | Q K R H. It splits our polar group and puts each amide (N, Q) with charged neighbours.
Not shown: anything about structure (these are the 20 input embeddings, before any protein is read).
Script `scripts/protein_p0.py`, output `results/protein/p0/p0.json`, page `visual/p0-amino-acids.html`
(artifact https://claude.ai/artifact/9oU5iL23HiH9cMV6efM1ri, public: https://waltertan12.github.io/looped-transformer/protein/visual/p0-amino-acids.html). CPU only, 6 threads, under 10 s, 1 GB RAM. Page template:
`scripts/protein_p0_page.template.html` (data goes in at `__DATA__`).

## Files

| file | holds |
|---|---|
| `HANDOFF.md` | what runs, how to resume, next actions (read first) |
| `plan.md` | scoreboard, run logging and dashboard, steps |
| `plans/specs/`, `plans/impl/` | design of each step, and its step-by-step build plan |
| `hypotheses.md` | PH1… with tests and verdicts |
| `decisions.md` | decision cards PD-001… |
| `ideas.md` | brainstorm backlog: every task considered |
| `research-log.md` | reasoning and results in time order |
| `status.md` | dated snapshots |
| `notes.md` | basics, data sources, ready-made models |
| `prior-art/esm2.md` | ESM-2 reference note (partial) |
| `visual/p0-amino-acids.html` | P0 page: the amino-acid map |
