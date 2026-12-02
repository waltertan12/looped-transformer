#!/usr/bin/env python
"""Place-value probe (idea I-M10 d): does the model's hidden state encode digit places?

The model reads left to right, so a digit's place is only knowable once its number ends. Probes:

  A. number digits: at the token right after a question number ends, read its ones / tens /
     hundreds digit (only numbers that have that place). Chance ~0.10.
  B. number length: at the same token, read how many digits the number has (1-3).
  C. answer place: at each position that predicts an answer digit, read the place of the digit
     about to be written (ones = 0, tens = 1, ...). Answers are written biggest digit first, so
     this needs the answer length in advance. Also split by whether the model got the problem
     right (teacher-forced exact = greedy exact).

Linear probes (logistic regression) on the hidden state entering the core and after each pass
(looped) or each core layer (shallow, deep). Split by problem, 80/20. CPU only.

    scripts/probe_places.py --ckpts wide/c2k8-w512-s0,wide/c16k1-w512-s0 --out results/toy/probe/places.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_ckpt import load_checkpoint, train_k  # noqa: E402
from probe_levels import pass_states  # noqa: E402
from looptf.toy.data import decode, encode  # noqa: E402
from looptf.toy.dataset import slice_paths  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def load_problems(n_per_depth: int, depths=(1, 2, 3), seed: int = 0) -> list[str]:
    """Held-out problems with multi-digit inputs and a non-negative answer, full text 'q=a#'."""
    root = REPO / "data/nested_bal"
    cols = json.loads((root / "meta.json").read_text())["columns"]
    rng = np.random.default_rng(seed)
    out = []
    for d in depths:
        tp, mp = slice_paths(root, "test", d)
        tok, lab = np.load(tp), np.load(mp)
        idx = np.flatnonzero(lab[:, cols.index("op_digits")] >= 2)
        idx = rng.choice(idx, min(n_per_depth, len(idx)), replace=False)
        for i in idx:
            q = decode(tok[i, :lab[i, cols.index("length")]])  # test rows hold the prompt 'q='
            ans = int(lab[i, cols.index("answer")])
            if ans >= 0:
                out.append(f"{q}{ans}#")
    return out


def rows_for(s: str):
    """(kind, position, target) rows for one problem text 'q=a#'."""
    q, a = s.split("=", 1)
    a = a.rstrip("#")
    rows = []
    for m in re.finditer(r"\d+", q):
        num, end = m.group(), m.end()  # end = index of the token right after the number
        rows.append(("len", end, len(num)))
        for p in range(min(3, len(num))):
            rows.append((f"digit{p}", end, int(num[-1 - p])))
    base = len(q) + 1  # index of the first answer character
    for j in range(len(a)):  # state at base+j-1 predicts answer char j
        rows.append(("ans_place", base + j - 1, len(a) - 1 - j))
    return rows


@torch.no_grad()
def collect(model, k, per_layer, probs, bs=256):
    feats, kinds, Y, P, correct = [], [], [], [], []
    for s0 in range(0, len(probs), bs):
        chunk = probs[s0:s0 + bs]
        T = max(len(p) for p in chunk)
        x = torch.zeros(len(chunk), T, dtype=torch.long)
        for i, p in enumerate(chunk):
            x[i, :len(p)] = torch.tensor(encode(p))
        pred = model(x, k).argmax(-1)
        states, _ = pass_states(model, x, k, per_layer)
        st = torch.stack(states)  # [S, B, T, d]
        bi, pi = [], []
        for i, p in enumerate(chunk):
            base = p.index("=") + 1
            ok = bool((pred[i, base - 1:len(p) - 1] == x[i, base:len(p)]).all())
            for kind, pos, y in rows_for(p):
                bi.append(i); pi.append(pos); kinds.append(kind); Y.append(y); P.append(s0 + i); correct.append(ok)
        feats.append(st[:, torch.tensor(bi), torch.tensor(pi)].half().numpy())
    return np.concatenate(feats, axis=1), np.array(kinds), np.array(Y), np.array(P), np.array(correct)


def probe(feats, kinds, Y, P, correct, stages):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    test = (P * 2654435761 % 1000) < 200
    out = {}
    for kind in ("digit0", "digit1", "digit2", "len", "ans_place"):
        m = kinds == kind
        tr, te = m & ~test, m & test
        maj = np.bincount(Y[tr]).argmax()
        res = {"n_test": int(te.sum()), "majority": float((Y[te] == maj).mean()), "acc": [], "stages": list(stages)}
        if kind == "ans_place":
            res["acc_right"], res["acc_wrong"] = [], []
            res["n_right"], res["n_wrong"] = int((te & correct).sum()), int((te & ~correct).sum())
        for si in stages:
            X = feats[si].astype(np.float32)
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=300, C=1.0).fit(sc.transform(X[tr]), Y[tr])
            hit = clf.predict(sc.transform(X)) == Y
            res["acc"].append(float(hit[te].mean()))
            if kind == "ans_place":
                res["acc_right"].append(float(hit[te & correct].mean()))
                res["acc_wrong"].append(float(hit[te & ~correct].mean()))
        out[kind] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", default="wide/c2k1-w512-s0,wide/c2k8-w512-s0,wide/c16k1-w512-s0")
    ap.add_argument("--n_per_depth", type=int, default=3000)
    ap.add_argument("--out", default="results/toy/probe/places.json")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    import warnings
    from threadpoolctl import threadpool_limits
    warnings.filterwarnings("ignore")
    threadpool_limits(limits=a.threads)
    torch.set_num_threads(a.threads)
    probs = load_problems(a.n_per_depth)
    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {"n_problems": len(probs), "models": {}}
    for name in a.ckpts.split(","):
        if name in res["models"]:
            print(f"{name}: done, skipping", flush=True)
            continue
        t0 = time.time()
        model, args = load_checkpoint(REPO / f"checkpoints/toy/{name}.pt", "cpu")
        k = train_k(args)
        per_layer = k == 1
        feats, kinds, Y, P, correct = collect(model, k, per_layer, probs)
        S = feats.shape[0]
        stages = sorted(set(np.linspace(0, S - 1, min(S, 9)).round().astype(int).tolist()))
        r = probe(feats, kinds, Y, P, correct, stages)
        r["exact"] = float(correct[np.unique(P, return_index=True)[1]].mean())
        r["stage_unit"] = "layer" if per_layer else "pass"
        res["models"][name] = r
        out.write_text(json.dumps(res, indent=1))
        print(f"{name}: {time.time() - t0:.0f}s, exact {r['exact']:.2f}", flush=True)
        for kind in ("digit0", "digit1", "digit2", "len", "ans_place"):
            c = r[kind]
            extra = (f"  right {c['acc_right'][-1]:.2f} / wrong {c['acc_wrong'][-1]:.2f}" if kind == "ans_place" else "")
            print(f"  {kind:9s} chance {c['majority']:.2f}  by stage " + " ".join(f"{v:.2f}" for v in c["acc"]) + extra, flush=True)


if __name__ == "__main__":
    main()
