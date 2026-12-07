#!/usr/bin/env python
"""H23: does the model "know" it will get a problem wrong, before it writes the answer?

At the '=' token (the state that writes the first answer digit), a linear probe predicts whether the
whole answer will come out exactly right. Read on the state entering the core and after each pass
(looped) or each core layer (shallow, deep). Held-out test problems, depths 1-8, all input sizes.
Split by problem, 80/20. CPU only. Score: AUC (0.5 = no idea, 1.0 = perfect), since right and
wrong are not balanced.

Two baselines, because "it knows the problem is hard" is not the same as "it knows it will fail":
  surface   a probe on what anyone can see in the prompt: depth, operator count, input digits,
            prompt length. (Answer length is left out: the model has not written it yet.)
  conf      the model's own confidence in its first answer digit (top softmax probability).

Reading guide, written before the run (6 Dec):
  knows     last-stage AUC beats both baselines by 0.05 or more.
  hard only last-stage AUC within 0.05 of the surface baseline: the state says "hard problem",
            nothing more.
  Also: does AUC rise over passes (it works this out while looping) or is it there at the start?

    scripts/h23_knows.py      # -> results/toy/probe/h23_knows.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_ckpt import load_checkpoint, train_k  # noqa: E402
from probe_levels import pass_states  # noqa: E402
from looptf.toy.data import decode, encode  # noqa: E402
from looptf.toy.dataset import slice_paths  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
CKPTS = ",".join(f"wide/{t}-w{w}-s0" for w in (256, 512) for t in ("c2k1", "c2k8", "c16k1"))


def load(n_per_depth: int, seed: int = 0):
    root = REPO / "data/nested_bal"
    cols = json.loads((root / "meta.json").read_text())["columns"]
    c = lambda n: cols.index(n)
    rng = np.random.default_rng(seed)
    probs, surf = [], []
    for d in range(1, 9):
        tp, mp = slice_paths(root, "test", d)
        tok, lab = np.load(tp), np.load(mp)
        for i in rng.choice(len(tok), min(n_per_depth, len(tok)), replace=False):
            q = decode(tok[i, :lab[i, c("length")]])
            probs.append(f"{q}{int(lab[i, c('answer')])}#")
            surf.append([d, lab[i, c("n_ops")], lab[i, c("op_digits")], lab[i, c("length")]])
    return probs, np.array(surf, dtype=np.float32)


@torch.no_grad()
def collect(model, k, per_layer, probs, bs=256):
    feats, right, conf = [], [], []
    for s0 in range(0, len(probs), bs):
        chunk = probs[s0:s0 + bs]
        T = max(len(p) for p in chunk)
        x = torch.zeros(len(chunk), T, dtype=torch.long)
        for i, p in enumerate(chunk):
            x[i, :len(p)] = torch.tensor(encode(p))
        logits = model(x, k)
        pred = logits.argmax(-1)
        eq = torch.tensor([p.index("=") for p in chunk])
        b = torch.arange(len(chunk))
        conf.append(logits[b, eq].softmax(-1).max(-1).values.numpy())
        right += [bool((pred[i, eq[i]:len(p) - 1] == x[i, eq[i] + 1:len(p)]).all()) for i, p in enumerate(chunk)]
        st = torch.stack(pass_states(model, x, k, per_layer)[0])
        feats.append(st[:, b, eq].half().numpy())
    return np.concatenate(feats, axis=1), np.array(right), np.concatenate(conf)


def main() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", default=CKPTS)
    ap.add_argument("--n_per_depth", type=int, default=1500)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    threadpool_limits(limits=a.threads)
    torch.set_num_threads(a.threads)
    probs, surf = load(a.n_per_depth)
    idx = np.arange(len(probs))
    test = (idx * 2654435761 % 1000) < 200
    out = REPO / "results/toy/probe/h23_knows.json"
    res = {"n_problems": len(probs), "models": {}}

    def auc(X, y):
        sc = StandardScaler().fit(X[~test])
        clf = LogisticRegression(max_iter=1000, C=0.1).fit(sc.transform(X[~test]), y[~test])
        return float(roc_auc_score(y[test], clf.predict_proba(sc.transform(X[test]))[:, 1]))

    for name in a.ckpts.split(","):
        model, args = load_checkpoint(REPO / f"checkpoints/toy/{name}.pt", "cpu")
        k = train_k(args)
        per_layer = k == 1
        feats, y, conf = collect(model, k, per_layer, probs)
        S = feats.shape[0]
        stages = sorted(set(np.linspace(0, S - 1, min(S, 9)).round().astype(int).tolist()))
        onehot = np.concatenate([surf, np.eye(9)[surf[:, 0].astype(int)], np.eye(4)[surf[:, 2].astype(int)]], 1)
        r = {"exact": float(y.mean()), "stage_unit": "layer" if per_layer else "pass", "stages": stages,
             "auc_state": [auc(feats[s].astype(np.float32), y) for s in stages],
             "auc_surface": auc(onehot, y),
             "auc_conf": float(roc_auc_score(y[test], conf[test])),
             "auc_state_plus_surface": auc(np.concatenate([feats[stages[-1]].astype(np.float32), onehot], 1), y)}
        res["models"][name] = r
        out.write_text(json.dumps(res, indent=1))
        print(f"{name}: exact {r['exact']:.2f}  AUC by stage " + " ".join(f"{v:.2f}" for v in r["auc_state"])
              + f" | surface {r['auc_surface']:.2f}  conf {r['auc_conf']:.2f}  state+surface {r['auc_state_plus_surface']:.2f}",
              flush=True)


if __name__ == "__main__":
    main()
