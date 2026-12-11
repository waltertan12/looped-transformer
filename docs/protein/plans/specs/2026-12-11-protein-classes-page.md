# Protein classes page: design

Approved by Walter in chat on 2026-12-11. This is a short design for a small change.

## Intent
Walter wants a small, visual way to see what our models learned about whole proteins. The page shows preset protein classes as dots on a PCA map, one map per model, so you can see whether a model puts each class in its own region. It is a companion to the amino-acid map (`visual/amino-acids-ours.html`). That page shows the 20 input letters. This page shows whole proteins after the model has read them.

## Goals
- A model picker covering: ESM-2 8M, deep, looped and shallow at 11.8B (E1) and 2.5B (P2c), an untrained model, and a "letter counts only" baseline.
- Class chips that hide or show each class. A "color by" switch for class or length.
- A hover tooltip on each dot: protein name, organism, length, nearest neighbor.
- A table comparing every model: the percentage of proteins whose nearest neighbor (cosine, full space) is in the same class, plus chance.

## Non-goals
- No sequence input and no model in the browser. Walter dropped both (a 15 MB file is too big).
- No claim about how well the models work on new proteins. These proteins are almost all in training (UniRef covers nearly all of Swiss-Prot), and the page says so.

## Approaches
- **A. Precompute offline, inline the points (picked).** One CPU run embeds about 440 proteins with each model, then writes 2D points and scores into the page. It follows the repo rule that pages carry their data inline. It is cheap.
- B. In-browser model (ONNX). Dropped by Walter: file size.
- C. Local server. Dropped: it would not work on the public page.

## Data
- 11 classes, 40 proteins each, from reviewed UniProt (Swiss-Prot) via the REST API: globins, GPCRs (rhodopsin family), collagen, protein kinases, serine proteases (S1), three-finger toxins, antimicrobial peptides (10-60 letters), C2H2 zinc fingers, histone H2B, antibody heavy-chain V regions (IGHV), viral capsid proteins.
- Spread across organisms: at most 2 per species, with a fixed random seed. If a class has fewer than 40 after that cap, take what there is.
- Sequences longer than 1,022 letters are cut to the first 1,022 (the model limit).
- The fetched set is saved to `results/protein/classes/proteins.json` (accession, name, organism, class, sequence), so the analysis does not depend on UniProt again.

## Method
- Embedding = the mean of the final hidden state (after the final layer norm) over the protein's letters, leaving out the start and end tokens. This is the standard ESM approach.
- "Letter counts only" = the 20 amino-acid frequencies of the sequence.
- PCA is fitted per model on all presets. Hiding a class only hides dots, so the axes do not move. PC1 and PC2, with the variance they keep shown on the page.
- Score = nearest-neighbor class match (cosine) in the full space. Chance comes from shuffling labels 1,000 times.
- CPU only, 12 threads, `nice -n 10`.

## Files
- `scripts/protein_classes.py` (fetch with `--fetch`, embed and score, write JSON and page; `--page-only` rebuilds from JSON).
- `scripts/protein_classes.template.html`.
- `docs/protein/visual/protein-classes.html`, data inlined, follows `docs/ui-guidelines.md`, with a row in the docs README table.
- Output `results/protein/classes/classes.json`.

## Left to the builder
Exact layout and the prose. Color is fixed here: 11 classes is more than a categorical palette can carry, so color shows the five groups from the chat (very different shapes, same job different fold, small and cysteine-rich, DNA-binding, immune and viral) and marker shape (circle, square, triangle) shows the class within its group. A legend names every class.
