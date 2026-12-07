#!/usr/bin/env python
"""H27 / D-017 scoring, CPU only (safe while trainings run).

Held-out nested_bal test problems at depths 2-8 (identical in every carry dataset), split by whether
some `+` or `-` step has 2+ carries or borrows (scripts/build_nested_carry.py's rule):
  nested_carry   exact on every test problem with such a step        (primary)
  nested_plain   exact on a fixed sample of 6,000 without one        (guard)
Also per depth for both. Models run at their training loop count.

    scripts/nested_carry_eval.py carry/c2k8-n50-s0 carry/c2k8-c0-s0 ...   # -> results/toy/carry/nested_scores.json
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_nested_carry import step_carries  # noqa: E402
from eval_ckpt import load_checkpoint, train_k  # noqa: E402
from looptf.toy.data import decode, encode  # noqa: E402
from looptf.toy.dataset import slice_paths  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results/toy/carry/nested_scores.json"


def carries(node) -> tuple[int, int]:
    if isinstance(node, ast.Constant):
        return node.value, 0
    if isinstance(node, ast.UnaryOp):
        v, m = carries(node.operand)
        return -v, m
    a, ma = carries(node.left)
    b, mb = carries(node.right)
    m = max(ma, mb)
    if isinstance(node.op, ast.Mult):
        return a * b, m
    op = "+" if isinstance(node.op, ast.Add) else "-"
    return (a + b if op == "+" else a - b), max(m, step_carries(a, b, op))


def load():
    root = REPO / "data/nested_bal"
    probs, depth, heavy = [], [], []
    for d in range(2, 9):
        tp, _ = slice_paths(root, "test", d)
        for r in np.load(tp):
            s = decode(r).rstrip("_")
            q = s.split("=")[0]
            v, m = carries(ast.parse(q, mode="eval").body)
            assert str(v) == s.split("=")[1].rstrip("#"), s
            probs.append(s)
            depth.append(d)
            heavy.append(m >= 2)
    depth, heavy = np.array(depth), np.array(heavy)
    plain = np.flatnonzero(~heavy)
    keep = heavy.copy()
    keep[np.random.default_rng(0).choice(plain, min(6000, len(plain)), replace=False)] = True
    idx = np.flatnonzero(keep)
    return [probs[i] for i in idx], depth[idx], heavy[idx]


@torch.no_grad()
def exact(model, k, probs, bs=256):
    out = []
    for s0 in range(0, len(probs), bs):
        chunk = probs[s0:s0 + bs]
        T = max(len(p) for p in chunk)
        x = torch.zeros(len(chunk), T, dtype=torch.long)
        for i, p in enumerate(chunk):
            x[i, :len(p)] = torch.tensor(encode(p))
        pred = model(x, k).argmax(-1)
        for i, p in enumerate(chunk):
            b = p.index("=") + 1
            out.append(bool((pred[i, b - 1:len(p) - 1] == x[i, b:len(p)]).all()))
    return np.array(out)


def main() -> None:
    torch.set_num_threads(6)
    probs, depth, heavy = load()
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["_n"] = {"carry": int(heavy.sum()), "plain": int((~heavy).sum())}
    for run in sys.argv[1:]:
        model, args = load_checkpoint(REPO / f"checkpoints/toy/{run}.pt", "cpu")
        ok = exact(model, train_k(args), probs)
        res[run] = {"nested_carry": float(ok[heavy].mean()), "nested_plain": float(ok[~heavy].mean()),
                    "by_depth": {str(d): [float(ok[heavy & (depth == d)].mean()),
                                          float(ok[~heavy & (depth == d)].mean())] for d in range(2, 9)}}
        cur = json.loads(OUT.read_text()) if OUT.exists() else {}   # merge: other scorers may have written
        cur.update({"_n": res["_n"], run: res[run]})
        OUT.write_text(json.dumps(cur, indent=1))
        print(f"{run:26s} nested carry {res[run]['nested_carry']:.3f}  plain {res[run]['nested_plain']:.3f}", flush=True)


if __name__ == "__main__":
    main()
