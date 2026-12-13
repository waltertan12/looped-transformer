#!/usr/bin/env python
"""Protein P0 on our own models: do the amino-acid embeddings we trained sort by chemistry too?

Same analysis as scripts/protein_p0.py (which reads ESM-2), applied to the input embedding table of
our trained checkpoints, an untrained model, and ESM-2 8M for reference. Also follows the scores
through training on the two P2a deep runs, the six E1 runs (11.8B letters) and their E2 continuations (23.6B). CPU only, a few minutes.

    OMP_NUM_THREADS=6 nice -n 10 .venv/bin/python scripts/protein_p0_ours.py   # -> results/protein/p0/p0_ours.json and the page
    .venv/bin/python scripts/protein_p0_ours.py --page-only   # rebuild docs/protein/visual/amino-acids-ours.html from the json

PC signs are arbitrary, so PC1 is flipped to correlate positively with hydropathy.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protein_p0 import AAS, GROUP, KD, NAME, clusters, nn_match  # noqa: E402

from looptf.protein.model import ProteinConfig, ProteinLM, init_weights  # noqa: E402
from transformers import EsmTokenizer  # noqa: E402

torch.set_num_threads(4)
REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "results/protein/runs"
_V = EsmTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D").get_vocab()  # same ids as our data pipeline
IDS = [_V[a] for a in AAS]
LABELS = [GROUP[a] for a in AAS]
KDV = np.array([KD[a] for a in AAS])

# key -> (label, checkpoint or None, shown in the page's picker)
MODELS = {
    "esm2_8m": ("ESM-2 8M (Meta)", "esm", True),
    "e2_deep_s0": ("Deep, 23.6B letters, seed 0", "e2-u90-deep-s0", True),
    "e2_deep_s1": ("Deep, 23.6B letters, seed 1", "e2-u90-deep-s1", False),
    "e2_looped_s0": ("Looped, 23.6B letters, seed 0", "e2-u90-looped-s0", True),
    "e2_looped_s1": ("Looped, 23.6B letters, seed 1", "e2-u90-looped-s1", False),
    "e2_shallow_s0": ("Shallow, 23.6B letters, seed 0", "e2-u90-shallow-s0", True),
    "e2_shallow_s1": ("Shallow, 23.6B letters, seed 1", "e2-u90-shallow-s1", False),
    "e1_deep_s0": ("Deep, 11.8B letters, seed 0", "e1-u90-deep-s0", True),
    "e1_deep_s1": ("Deep, 11.8B letters, seed 1", "e1-u90-deep-s1", False),
    "e1_looped_s0": ("Looped, 11.8B letters, seed 0", "e1-u90-looped-s0", True),
    "e1_looped_s1": ("Looped, 11.8B letters, seed 1", "e1-u90-looped-s1", False),
    "e1_shallow_s0": ("Shallow, 11.8B letters, seed 0", "e1-u90-shallow-s0", True),
    "e1_shallow_s1": ("Shallow, 11.8B letters, seed 1", "e1-u90-shallow-s1", False),
    "deep5b_s0": ("Deep, 5B letters, seed 0", "p2a-deep-s0", True),
    "deep5b_s1": ("Deep, 5B letters, seed 1", "p2a-deep-s1", False),
    "deep_s0": ("Deep, 2.5B, seed 0", "p2b-deep-s0", True),
    "deep_s1": ("Deep, 2.5B, seed 1", "p2b-deep-s1", False),
    "looped_s0": ("Looped, 2.5B, seed 0", "p2b-looped-s0", True),
    "looped_s1": ("Looped, 2.5B, seed 1", "p2b-looped-s1", False),
    "shallow_s0": ("Shallow, 2.5B, seed 0", "p2b-shallow-s0", True),
    "shallow_s1": ("Shallow, 2.5B, seed 1", "p2b-shallow-s1", False),
    "random": ("Untrained (random start)", None, True),
}


def table_from_ckpt(path: Path) -> np.ndarray:
    sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
    return sd["embed.weight"].float().numpy()


def table(src) -> np.ndarray:
    if src == "esm":
        from transformers import AutoModelForMaskedLM
        return AutoModelForMaskedLM.from_pretrained("facebook/esm2_t6_8M_UR50D").get_input_embeddings().weight.detach().numpy()
    if src is None:
        torch.manual_seed(0)
        m = ProteinLM(ProteinConfig())
        init_weights(m)
        return m.embed.weight.detach().numpy()
    return table_from_ckpt(RUNS / src / "last.pt")


def analyse(W: np.ndarray, rng, full: bool = True) -> dict:
    X = W[IDS].astype(np.float64)
    Xc = X - X.mean(0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ Vt[:2].T
    r = [float(np.corrcoef(P[:, k], KDV)[0, 1]) for k in range(2)]
    if r[0] < 0:
        P[:, 0] *= -1
        r[0] = -r[0]
    var = (S**2 / (S**2).sum())[:2]
    match, nn = nn_match(X, LABELS)
    out = {"group_match": match, "r_hydropathy_pc": r, "var_explained": [float(v) for v in var]}
    if not full:
        return out
    chance = [nn_match(X, list(rng.permutation(LABELS)))[0] for _ in range(2000)]
    return out | {
        "dim": int(X.shape[1]), "points": {a: [float(P[i, 0]), float(P[i, 1])] for i, a in enumerate(AAS)},
        "nearest": dict(zip(AAS, nn)), "chance_mean": float(np.mean(chance)),
        "chance_p95": float(np.quantile(chance, 0.95)), "p_value": float(np.mean(np.array(chance) >= match)),
        "clustering": clusters(X, LABELS, rng)}


def write_page(out: dict) -> Path:
    page = (REPO / "scripts/protein_p0_ours.template.html").read_text()
    blob = json.dumps(out, separators=(",", ":")).replace("</", "<\\/")
    dest = REPO / "docs/protein/visual/amino-acids-ours.html"
    dest.write_text(page.replace("__DATA__", blob))
    return dest


def main() -> None:
    if "--page-only" in sys.argv:
        print("->", write_page(json.loads((REPO / "results/protein/p0/p0_ours.json").read_text())))
        return
    rng = np.random.default_rng(0)
    out = {"groups": GROUP, "names": NAME, "hydropathy": KD, "models": {}, "trajectory": {}}
    for key, (label, src, pick) in MODELS.items():
        res = analyse(table(src), rng)
        out["models"][key] = {"label": label, "picker": pick, "source": src or "init_weights, seed 0"} | res
        print(f"{label:30s} match {res['group_match']:.2f} (chance {res['chance_mean']:.2f}, p95 {res['chance_p95']:.2f})"
              f"  r(PC1,KD) {res['r_hydropathy_pc'][0]:.2f}  kmeans ARI {res['clustering']['kmeans']['ari']:.2f}"
              f"  " + " | ".join("".join(m) for m in res["clustering"]["kmeans"]["clusters"]))
    for run in ["p2a-deep-s0", "p2a-deep-s1"] + [f"{e}-u90-{sh}-s{sd}" for e in ("e1", "e2") for sh in ("deep", "looped", "shallow") for sd in (0, 1)]:
        pts = []
        for ck in sorted((RUNS / run).glob("ckpt_*.pt")):
            res = analyse(table_from_ckpt(ck), rng, full=False)
            pts.append([int(ck.stem.split("_")[1]) / 1e9, res["group_match"], res["r_hydropathy_pc"][0]])
        out["trajectory"][run] = pts
        print(run, " ".join(f"{p[0]:.2f}:{p[1]:.2f}/{p[2]:.2f}" for p in pts))
    p = REPO / "results/protein/p0/p0_ours.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print("->", p)
    print("->", write_page(out))


if __name__ == "__main__":
    main()
