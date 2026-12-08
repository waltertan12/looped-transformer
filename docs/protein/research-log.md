# Research log

Reasoning and results in time order. Append only: correct an old entry with a dated note below it. P0 (24 Nov) is written up in `README.md#results`.

---

## 2026-12-07 21:10 EST · Protein track made active; looking at data {#log-setup}

Walter wants the protein track to be a place to learn protein modelling and ML research. He wants to start from something small to iterate on, like nested arithmetic for looped-math.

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
