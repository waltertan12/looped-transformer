"""Scoreboard S1 (masked-letter perplexity) and S2 (helix / strand / coil probe)."""
from __future__ import annotations

import math
import os

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")

import numpy as np
import torch
import torch.nn.functional as F

from looptf.protein.data import MAX_LEN, encode

BOS, PAD, EOS, MASK = 0, 1, 2, 32
MASK_FRAC = 0.15


def _autocast(device):
    dev = torch.device(device)
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")


def _batches(lengths: list[int], batch_letters: int):
    """Yield lists of protein indices, sorted by length, each batch at most batch_letters padded letters."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    cur: list[int] = []
    for i in order:
        longest = lengths[i] + 2  # sorted ascending, so the new item is the longest
        if cur and longest * (len(cur) + 1) > batch_letters:
            yield cur
            cur = []
        cur.append(i)
    if cur:
        yield cur


def _pad_batch(ids: list[np.ndarray]) -> torch.Tensor:
    T = max(len(x) for x in ids) + 2
    out = torch.full((len(ids), T), PAD, dtype=torch.long)
    for r, x in enumerate(ids):
        out[r, 0] = BOS
        out[r, 1 : 1 + len(x)] = torch.from_numpy(x.astype(np.int64))
        out[r, 1 + len(x)] = EOS
    return out


def perplexity(model, seqs: list[str], device, batch_letters: int = 64_000, seed: int = 0) -> dict:
    """Masked-letter perplexity. 15% of letters of protein i are hidden (positions from seed + i)."""
    ids = [encode(s[:MAX_LEN]) for s in seqs]
    n_cut = sum(len(s) > MAX_LEN for s in seqs)
    masked = []
    for i, x in enumerate(ids):
        L = len(x)
        g = torch.Generator().manual_seed(seed + i)
        k = min(L, max(1, round(MASK_FRAC * L)))
        m = torch.zeros(L, dtype=torch.bool)
        m[torch.randperm(L, generator=g)[:k]] = True
        masked.append(m)
    total, count = 0.0, 0
    with torch.no_grad(), _autocast(device):
        for idx in _batches([len(x) for x in ids], batch_letters):
            tok = _pad_batch([ids[i] for i in idx])
            tgt = tok.clone()
            sel = torch.zeros_like(tok, dtype=torch.bool)
            for r, i in enumerate(idx):
                L = len(ids[i])
                sel[r, 1 : 1 + L] = masked[i]
            tok[sel] = MASK
            logits = model(tok.to(device), need_attn=False).logits.float().cpu()
            ce = F.cross_entropy(logits[sel], tgt[sel], reduction="sum")
            total += float(ce)
            count += int(sel.sum())
    return {"ppl": math.exp(total / max(count, 1)), "n_proteins": len(seqs), "n_cut": n_cut}


def embed_layers(model, seqs: list[str], device, layers: list[int] | None = None,
                 batch_letters: int = 64_000) -> list[np.ndarray]:
    """Per-letter hidden vectors (float16) for each requested hidden index, concatenated over proteins."""
    ids = [encode(s[:MAX_LEN]) for s in seqs]
    per_prot: list[list[np.ndarray] | None] = [None] * len(ids)
    with torch.no_grad(), _autocast(device):
        for idx in _batches([len(x) for x in ids], batch_letters):
            tok = _pad_batch([ids[i] for i in idx])
            hidden = model(tok.to(device), need_attn=False).hidden
            use = list(range(len(hidden))) if layers is None else layers
            sel = [hidden[l].float().cpu() for l in use]
            for r, i in enumerate(idx):
                L = len(ids[i])
                per_prot[i] = [h[r, 1 : 1 + L].numpy().astype(np.float16) for h in sel]
    n_layers = len(per_prot[0]) if per_prot else 0
    return [np.concatenate([p[j] for p in per_prot], axis=0) for j in range(n_layers)]


def ss_probe(train_X, train_y, test_X, test_y, n_fit: int, seed: int = 0) -> dict:
    """Logistic-regression probe for 3-state structure. Labels are ints 0=H, 1=E, 2=C."""
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    train_y, test_y = np.asarray(train_y), np.asarray(test_y)
    rng = np.random.default_rng(seed)
    n = min(n_fit, len(train_X))
    pick = rng.choice(len(train_X), size=n, replace=False)
    Xf = np.asarray(train_X, dtype=np.float32)[pick]
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    with threadpool_limits(12):
        clf = LogisticRegression(max_iter=1000)
        clf.fit((Xf - mu) / sd, train_y[pick])
        pred = clf.predict((np.asarray(test_X, dtype=np.float32) - mu) / sd)
    out = {"q3": float((pred == test_y).mean())}
    for c, name in enumerate("HEC"):
        m = test_y == c
        out[f"recall_{name}"] = float((pred[m] == c).mean()) if m.any() else float("nan")
    return out


SS_FILES = {"train": "training_hhblits.csv", "cb513": "CB513.csv"}
SS_CODE = {"H": 0, "E": 1, "C": 2}


def load_ss(name: str) -> tuple[list[str], list[str]]:
    """Sequences and 3-state labels (letters H/E/C) from proteinea/secondary_structure_prediction."""
    import pandas as pd
    from huggingface_hub import snapshot_download

    root = snapshot_download("proteinea/secondary_structure_prediction", repo_type="dataset")
    df = pd.read_csv(os.path.join(root, SS_FILES[name]))
    seqs = [s[:MAX_LEN] for s in df["input"]]
    labs = [s[:MAX_LEN] for s in df["dssp3"]]
    return seqs, labs
