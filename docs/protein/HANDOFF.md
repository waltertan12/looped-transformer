# Handoff: read this first in a new protein session

_Rewritten 2026-12-07 22:00 EST. Update it whenever the running state changes._

## What this project is
Walter wants to learn protein modelling and ML research. Target (PD-001): train ESM-2-style protein models from scratch on the RTX 5090, score them on a fixed scoreboard against ESM-2 8M, then compare shallow / looped / deep versions and iterate on biology levers. Loops are one thread, not the whole point. Walter decides every open card. In a brainstorm, list options and stop: do not write plans around one option.

## Running now
Nothing.

## Next
1. Build P1. Follow `plans/impl/2026-12-07-p1-scoreboard.md` task by task (design: `plans/specs/2026-12-07-p1-scoreboard.md`). P1 needs no card (PD-001 is decided) and uses only minutes of GPU.
3. Score ESM-2 8M, ESM-2 35M and random weights on the full scoreboard.
4. Then P2a (PD-003, decided): deep copy, 2 seeds, about 8 hours each, side by side. Then P2b (PD-002 option A): shallow and looped, 2 seeds each, at the budget P2a sets. P2b tests PH1.
5. When Walter supplies the ESM-2 paper PDF in `/mnt/data/walter/papers/esm2/` (the curl downloads there on 2026-12-07 are bot-check pages, not PDFs), rerun the prior-art note (`prior-art/esm2.md`), then a language-only pass. Bioinformatics sites block downloads from this machine. Do not bypass the block.

## How to build P1
- Put code in `src/looptf/protein/`. Put scripts in `scripts/protein_*.py`. Put tests in `tests/test_protein_*.py`.
- Write the model to match ESM-2: pre-norm blocks, rotary positions, GELU feed-forward, final LayerNorm, ESM's letter-guessing head, token dropout (`token_dropout: true` in the HF config). Test: load `facebook/esm2_t6_8M_UR50D` weights into it and match HF `EsmForMaskedLM` logits.
- Support `n_blocks` and `n_loops` so deep = 6×1, shallow = 3×1, looped = 3×2.
- Use the ESM-2 tokenizer (33 tokens) for all models.
- Write data as one uint8 token file plus an offsets file under `data/protein/`. Read it memory-mapped.
- Write `metrics.jsonl`, `config.json` and checkpoints to `results/protein/runs/<run>/`.

## How to get the data
- Set `HF_HOME=/mnt/data/walter/huggingface`. ESM-2 8M and 35M are cached there.
- Secondary structure: `hf_hub_download('proteinea/secondary_structure_prediction', '<file>', repo_type='dataset')`. Files: `training_hhblits.csv`, `CB513.csv`, `TS115.csv`, `CASP12.csv`. Columns: `input`, `dssp3`, `dssp8`, `disorder`, `cb513_mask`. Check the meaning of `disorder` and `cb513_mask` before scoring.
- Contacts: `proteinea/contact_prediction` (`train.pickle` 570 MB, `valid.pickle`, `test.pickle`).
- Training sequences: `https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz` (9.2 GB, release of 2026-11-04).
- Held-out set: Swiss-Prot entries created after 2021-04-30, from the UniProt REST API.

## Rules for this project
- Run `scripts/lock.py show` before any GPU work. Register every GPU queue with `scripts/lock.py add`.
- Cap CPU work at 12 threads and run it with `nice -n 10`.
- Write a decision card in `decisions.md` before any run that changes what a result means or uses more than 30 GPU minutes.
- The quick scoreboard runs inside the training process at checkpoints. Do not start separate GPU evaluations while trainings run.
- Number protein hypotheses PH1, PH2… and decisions PD-001, PD-002…. Do not reuse numbers. A hypothesis is a claim that can be wrong. A number we simply measure is a question (Q1, Q2…), not a hypothesis.
- Read `docs/ui-guidelines.md` before any HTML page.

## Where things are

| what | file |
|---|---|
| Intent, status, results, file map | `README.md` |
| Basics, data sources, ready-made models | `notes.md` |
| Brainstorm backlog (all tasks considered) | `ideas.md` |
| Scoreboard, logging, steps | `plan.md` |
| P1 design / step-by-step build plan | `plans/specs/2026-12-07-p1-scoreboard.md`, `plans/impl/2026-12-07-p1-scoreboard.md` |
| The hypothesis (PH1) and the questions we measure | `hypotheses.md` |
| Decision cards PD-001… | `decisions.md` |
| Reasoning and results in time order | `research-log.md` |
| State snapshots | `status.md` |
| ESM-2 reference note (partial: the paper itself was not readable) | `prior-art/esm2.md` |
| P0 script / page | `scripts/protein_p0.py`, `visual/p0-amino-acids.html` |
