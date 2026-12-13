# looped-transformer

Research on looped transformers (the same layers run several times in a row). One active
project and two at the idea stage. Code: [GitHub](https://github.com/waltertan12/looped-transformer).
How these docs are organized: [docs README](README.md).

## Looped math (active)

Does looping add reasoning depth? Tiny models trained from scratch on nested arithmetic.
[Project README](looped-math/README.md)

- **[Results page](visual/loop-depth-results.html)**: charts, a primer on every term, what we learned, and the roadmap
- **[Attention viewer](visual/attention.html)**: click any character and see where each model looks, pass by pass
- **[Training curves](visual/training-curves.html)**: loss and accuracy over training for every run
- [Hypotheses](looped-math/hypotheses.md): what's been tested and what's open
- [Plan](looped-math/plan.md): next steps, with decision rules written in advance
- Results: [H13 / H14](looped-math/results/ops.md) (pure addition / subtraction, operator mix) ·
  [H18](looped-math/results/tags.md) (tag fixes for longer numbers) ·
  [H19](looped-math/results/h19.md) (does each loop pass handle one level of brackets?)
- [Related work](looped-math/prior-art/related-work.md): the closest papers, compared with our results
- [Research log](looped-math/research-log.md) · [Decisions](looped-math/decisions.md) · [History](looped-math/history/README.md)

## Protein (active)

Train ESM-2-style protein models from scratch and score them against ESM-2 8M; compare shallow, looped and deep versions. [README](protein/README.md) · [Plan](protein/plan.md) · [Hypotheses](protein/hypotheses.md) · [Decisions](protein/decisions.md) · [Ideas and background](protein/ideas.md)

- **[Training dashboard](protein/visual/training.html)**: progress, scores against ESM-2 8M, training curves for every run, and a train versus held-out check for memorizing (live from P1 task 7 on)
- **[Snapshot](protein/visual/snapshot.html)**: all protein work so far, findings, and the open decisions. Start here. Updated 2026-12-12 with the longest runs: the loop gets about half of what extra layers give on guessing letters, nearly all on local shape
- **[First results](protein/visual/results.html)**: the first shallow vs looped vs deep test at 2.5B letters. Partly revised by the longer runs, see the notice at the top
- **[Why loops lag on perplexity](protein/visual/depth-probe.html)**: the looped model closes about half the perplexity gap on every kind of protein, not just hard ones. Now also at 23.6B letters (E2)
- **[Our amino-acid map](protein/visual/amino-acids-ours.html)**: our own trained models sort amino acids by chemistry about as well as ESM-2 8M, and 23.6B letters changes little
- **[Protein classes map](protein/visual/protein-classes.html)**: 440 proteins from 11 families (globins, kinases, viral capsids, collagen, histones, antibodies and more), placed by each model. Every trained model groups them by family, and letter counts alone do most of it. Now with ESM-2 35M, two clustering views (k-means and a tree) and the E2 models
- **[Amino acid map (P0)](protein/visual/p0-amino-acids.html)**: a protein model that only read letters sorts the amino acids by chemistry

## Virtual cell (idea stage)

Toy gene-network problems shaped like our arithmetic. [README](virtual-cell/README.md) · [Notes](virtual-cell/notes.md)

---

[Glossary](glossary.md)

Every page in one table: [docs README, Pages](README.md#pages-every-html-page-public-on-github-pages).
