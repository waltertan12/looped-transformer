#!/usr/bin/env python
"""H22: does the looped model's state settle over passes, like a system reaching equilibrium?

Looped 2x8 checkpoints (trained at 8 passes), run out to 16 passes on held-out problems with 1-digit
inputs, depths 1-8 (up to --n_per_depth each). CPU only. Per pass t = 1..16:
  step     relative change of the state, |h_t - h_{t-1}| / |h_{t-1}|, at the positions that write
           answer digits (and '#'), averaged over problems. A settling system goes toward 0.
  to8      relative distance of h_t from the pass-8 state |h_t - h_8| / |h_8|.
  exact    exact accuracy when the model stops after t passes (teacher-forced = greedy here).
Also by depth: the first pass where step < 0.05, and exact at t = 8.

Reading guide, written before the run (6 Dec):
  settles    step falls below 0.05 by pass 8 and stays there to 16, and exact at 9-16 stays within
             0.05 of pass 8. Then the model is near a fixed point and "extra passes" are harmless.
  drifts     step stays above 0.05, or exact after pass 8 drops more than 0.10. Then pass 8 is a
             trained stopping point, not an equilibrium, which fits H5 (fixed-K models fail at other K).
  depth link if settles, does the settle pass rise with depth? (one pass per level would be H19's staircase)

    scripts/h22_settle.py      # -> results/toy/probe/h22_settle.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_ckpt import load_checkpoint  # noqa: E402
from probe_levels import pass_states  # noqa: E402
from looptf.toy.data import decode, encode  # noqa: E402
from looptf.toy.dataset import slice_paths  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
CKPTS = "wide/c2k8-w256-s0,wide/c2k8-w384-s0,wide/c2k8-w512-s0,long/c2k8-s0"
K = 16


def load(n_per_depth: int, seed: int = 0):
    root = REPO / "data/nested_bal"
    cols = json.loads((root / "meta.json").read_text())["columns"]
    rng = np.random.default_rng(seed)
    probs, depth = [], []
    for d in range(1, 9):
        tp, mp = slice_paths(root, "test", d)
        tok, lab = np.load(tp), np.load(mp)
        idx = np.flatnonzero(lab[:, cols.index("op_digits")] == 1)
        for i in rng.choice(idx, min(n_per_depth, len(idx)), replace=False):
            q = decode(tok[i, :lab[i, cols.index("length")]])
            probs.append(f"{q}{int(lab[i, cols.index('answer')])}#")
            depth.append(d)
    return probs, np.array(depth)


@torch.no_grad()
def run(model, probs, bs=128):
    steps, to8, exact = [], [], []
    for s0 in range(0, len(probs), bs):
        chunk = probs[s0:s0 + bs]
        T = max(len(p) for p in chunk)
        x = torch.zeros(len(chunk), T, dtype=torch.long)
        mask = torch.zeros(len(chunk), T, dtype=torch.bool)
        for i, p in enumerate(chunk):
            x[i, :len(p)] = torch.tensor(encode(p))
            base = p.index("=") + 1
            mask[i, base - 1:len(p) - 1] = True
        allst = torch.stack(pass_states(model, x, K, False)[0])  # [K+1, B, T, d]: core input, then passes 1..K
        st, prev = allst[1:], allst[:-1]
        n = mask.sum(1).clamp(min=1)
        rel = (st - prev).norm(dim=-1) / prev.norm(dim=-1).clamp(min=1e-6)        # [K, B, T]
        d8 = (st - st[7]).norm(dim=-1) / st[7].norm(dim=-1).clamp(min=1e-6)
        steps.append(((rel * mask).sum(-1) / n).T.numpy())
        to8.append(((d8 * mask).sum(-1) / n).T.numpy())
        ex = []
        for k in range(1, K + 1):
            pred = model(x, k).argmax(-1)
            ex.append([bool((pred[i, p.index("=") :len(p) - 1] == x[i, p.index("=") + 1:len(p)]).all())
                       for i, p in enumerate(chunk)])
        exact.append(np.array(ex).T)
    return np.concatenate(steps), np.concatenate(to8), np.concatenate(exact)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", default=CKPTS)
    ap.add_argument("--n_per_depth", type=int, default=300)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    probs, depth = load(a.n_per_depth)
    out = REPO / "results/toy/probe/h22_settle.json"
    res = {"n_problems": len(probs), "passes": list(range(1, K + 1)), "models": {}}
    for name in a.ckpts.split(","):
        path = REPO / f"checkpoints/toy/{name}.pt"
        if not path.exists():
            print(f"{name}: no checkpoint, skipped", flush=True)
            continue
        model, _ = load_checkpoint(path, "cpu")
        step, to8, ex = run(model, probs)
        settle = np.where((step < 0.05).any(1), (step < 0.05).argmax(1) + 1, 0)  # 0 = never
        r = {"step": step.mean(0).tolist(), "to8": to8.mean(0).tolist(), "exact": ex.mean(0).tolist(),
             "by_depth": {str(d): {"exact8": float(ex[depth == d, 7].mean()),
                                   "settle_pass_median": float(np.median(settle[(depth == d) & (settle > 0)]))
                                   if ((depth == d) & (settle > 0)).any() else None,
                                   "never_settles": float((settle[depth == d] == 0).mean()),
                                   "step": step[depth == d].mean(0).tolist()} for d in range(1, 9)}}
        res["models"][name] = r
        out.write_text(json.dumps(res, indent=1))
        f = lambda v: " ".join(f"{x:.2f}" for x in v)
        print(f"{name}\n  step  {f(r['step'])}\n  to8   {f(r['to8'])}\n  exact {f(r['exact'])}", flush=True)
        for d in range(1, 9):
            b = r["by_depth"][str(d)]
            print(f"  depth {d}: exact@8 {b['exact8']:.2f}  settle pass {b['settle_pass_median']}  never {b['never_settles']:.2f}", flush=True)


if __name__ == "__main__":
    main()
