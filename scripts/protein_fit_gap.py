#!/usr/bin/env python
"""Fit gap: masked-letter perplexity on training sequences vs held-out sequences, across saved checkpoints.

Question: as training goes on, does the model get better only on what it trains on (memorizing), or on
new proteins too? If the gap (held-out minus training) grows over training, more passes over the same
data are being spent on memorizing, and new data would help more. If the gap stays flat while both fall,
the model learns general rules and its limit is its size, not the data.

Sets (both fixed, seed 0):
  train    N sequences drawn from the UniRef90 training store with the training sampler
           (UniRef50 cluster first, then a member), cropped like training at 1022 letters.
  heldout  N sequences from data/protein/heldout/heldout.fasta: reviewed proteins created after 2021-05.
           Their UniRef50 clusters were removed from training, so nothing within 50% identity was seen.
The two sets differ in kind, so read the change of the gap over training, not its level.

    OMP_NUM_THREADS=12 CUDA_VISIBLE_DEVICES="" nice -n 10 .venv/bin/python scripts/protein_fit_gap.py

CPU only. Writes results/protein/fit_gap/fit_gap.json (appends per checkpoint, skips ones already done).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from looptf.protein.data import MAX_LEN, TokenStore, read_fasta  # noqa: E402

N = 2000
OUT = REPO / "results/protein/fit_gap/fit_gap.json"


def decode(ids: np.ndarray) -> str:
    """Store ids back to letters (inverse of looptf.protein.data.encode on uppercase letters)."""
    from looptf.protein.data import encode
    inv = {int(encode(c)[0]): c for c in "ABCDEFGHIKLMNOPQRSTUVWXYZ.-"}
    return "".join(inv.get(int(i), "X") for i in ids)


def train_sample(store, n: int = N, seed: int = 0) -> list[str]:
    """n training sequences with the training sampler, long ones cropped at a random start like training."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = store.get(store.random_index(rng))
        if len(s) > MAX_LEN:
            start = int(rng.integers(len(s) - MAX_LEN + 1))
            s = s[start:start + MAX_LEN]
        out.append(decode(s))
    return out


def heldout_sample(path: Path, n: int = N, seed: int = 0) -> list[str]:
    seqs = [s for _, s in read_fasta(path)]
    return random.Random(seed).sample(seqs, min(n, len(seqs)))


def pick_ckpts(run_dir: Path, every: float) -> list[Path]:
    """One checkpoint per `every` billion letters (the first at or past each mark), plus the last one."""
    ck = sorted(run_dir.glob("ckpt_*.pt"))
    out, mark = [], 0.0
    for p in ck:
        b = int(p.stem.split("_")[1]) / 1e9
        if b >= mark:
            out.append(p)
            mark = b + every - 0.05
    if ck and ck[-1] not in out:
        out.append(ck[-1])
    return out


def main() -> None:
    from looptf.protein.score import perplexity
    from protein_scoreboard import build

    torch.set_num_threads(12)
    store = TokenStore(REPO / "data/protein/uniref90/train")
    sets = {"train": train_sample(store), "heldout": heldout_sample(REPO / "data/protein/heldout/heldout.fasta")}
    done = json.loads(OUT.read_text()) if OUT.exists() else []
    have = {(r["run"], r["ckpt"]) for r in done}
    runs = [("e1-u90", s) for s in ("shallow", "looped", "deep")] + [("e2-u90", s) for s in ("shallow", "looped", "deep")]
    for prefix, shape in runs:
        run = f"{prefix}-{shape}-s0"
        for p in pick_ckpts(REPO / "results/protein/runs" / run, every=2.0 if prefix == "e1-u90" else 3.0):
            if (run, p.name) in have:
                continue
            m = build("ckpt", str(p)).eval()
            row = {"run": run, "shape": shape, "ckpt": p.name, "letters_b": int(p.stem.split("_")[1]) / 1e9}
            for name, seqs in sets.items():
                row[name] = perplexity(m, seqs, torch.device("cpu"))["ppl"]
            row["gap"] = row["heldout"] - row["train"]
            done.append(row)
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(done, indent=1))
            print(f"{run:22s} {row['letters_b']:5.1f}B  train {row['train']:.3f}  heldout {row['heldout']:.3f}  "
                  f"gap {row['gap']:.3f}", flush=True)


if __name__ == "__main__":
    main()
