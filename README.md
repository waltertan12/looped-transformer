# looped-transformer

A small research monorepo. Each project trains tiny models from scratch on one GPU, asks one question at a time, and writes down every decision and result. The projects share code conventions, a docs harness and the machine.

Public site with every result page: **[waltertan12.github.io/looped-transformer](https://waltertan12.github.io/looped-transformer/)**

## Projects

| project | question | status | start here |
|---|---|---|---|
| Looped math | Does running the same layers several times (a looped transformer) add reasoning depth? Tiny models on nested arithmetic. | results in; wider-block follow-up | [`docs/looped-math/`](docs/looped-math/README.md) |
| Protein models | How close can a small ESM-2-style protein model trained from scratch get to ESM-2 8M, and do loops help it? | shallow / looped / deep comparison done; next step open | [`docs/protein/`](docs/protein/README.md) |
| Virtual cell | Toy gene networks shaped like the arithmetic task | idea | [`docs/virtual-cell/`](docs/virtual-cell/README.md) |

### Looped math

Three models on nested PEMDAS arithmetic, where the number of steps and the number size are separate dials: shallow (2 blocks once, 4.4M weights), looped (the same 2 blocks 8 times, 4.4M), deep (16 blocks, 19M).

- **Loops buy steps.** On many-step problems with small answers, looped beats shallow by +0.11 to +0.25 and matches deep within ±0.03, including past the training depth.
- **Weights buy number size.** On big answers and big inputs, deep beats looped by +0.05 to +0.15.
- **Place-value tags break on longer numbers**, and a model trained at 8 loops works only at 8 loops.

[Results page](https://waltertan12.github.io/looped-transformer/visual/loop-depth-results.html) · [attention viewer](https://waltertan12.github.io/looped-transformer/visual/attention.html) · [hypotheses](docs/looped-math/hypotheses.md) · [how to reproduce](docs/looped-math/README.md#reproduce-moved-here-from-the-root-readme-on-2026-12-08)

Closest prior work: Saunshi et al., *Reasoning with Latent Thoughts* (ICLR 2025) and McLeish et al., *Transformers Can Do Arithmetic with the Right Embeddings* (NeurIPS 2024). See `docs/looped-math/prior-art/related-work.md`.

### Protein models

ESM-2-style models that read only amino-acid sequences and learn by guessing hidden letters, with no 3D structures. They are scored against Meta's ESM-2 8M on perplexity, a helix / strand / coil probe, and contacts read from attention. Same three shapes as looped math: deep (6 blocks), shallow (3 blocks), looped (3 blocks run twice).

- **ESM-2 already sorts amino acids by chemistry** (P0, [page](https://waltertan12.github.io/looped-transformer/protein/visual/p0-amino-acids.html)).
- **A from-scratch copy of ESM-2 8M, one GPU, one night** (5B letters, 7 h): perplexity 14.95 (ESM-2 8M: 12.86), helix / strand / coil Q3 0.717 (0.742), long-range contacts 0.094 (0.204).
- **Loops match the deep model on structure, not on perplexity** (2.5B letters, 2 seeds each). The same 3 blocks run twice (about 4M weights) match the 6-block model (7.5M) on helix / strand / coil (0.703 vs 0.706) and long-range contacts (0.087 vs 0.090), within seed noise, and beat 3 blocks run once. On perplexity they only get halfway: 15.57 vs 15.39 (shallow 15.77). Same pattern as looped math: loops buy steps, weights buy capacity.

[Results page](https://waltertan12.github.io/looped-transformer/protein/visual/results.html) · [Training dashboard](https://waltertan12.github.io/looped-transformer/protein/visual/training.html) · [hypotheses](docs/protein/hypotheses.md)

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -e ".[dev]"
```

Hardware: one RTX 5090 (32 GB). Each project's README says how to rebuild its data and reproduce its runs.

## Layout

- `src/looptf/<project>/`: code per project (`toy/` is looped math, `protein/`)
- `scripts/`: data builds, run queues, scoring, page exports; `scripts/lock.py` coordinates the GPU
- `docs/`: the written memory, one folder per project. Start with `docs/README.md`
- `src/looptf/model.py`, `evaluate.py`, `train.py`, `configs/`: an earlier, stopped approach (Qwen retrofit), see `docs/looped-math/history/`
