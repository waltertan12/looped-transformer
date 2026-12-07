#!/usr/bin/env python
"""H26 / D-016 scoring, CPU only (safe while trainings run).

Per run:
  carry_exact   exact accuracy on the 14,105 `a+b` / `a-b` problems of scripts/probe_carries.py
                (held-out test + fresh unseen; none are in any carry dataset). Primary measure.
  slip_share    share of first wrong digits that are carry slips.
  d1_8          held-out exact accuracy, mean over depths 1-8, from the run's final eval (log.jsonl).
  multi / big / d8   the H16 measures from per_example.npz (multi-digit inputs depths 1-3,
                big answers 3-5 digits depths 2-6, depth 8).

    scripts/carry_eval.py carry/c2k1-c25-s0 bal/c2k1-normal-s0 ...   # -> results/toy/carry/scores.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_ckpt import load_checkpoint, train_k  # noqa: E402
from probe_carries import carry_slip, fresh_problems, load_problems  # noqa: E402
from looptf.toy.data import decode, encode  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results/toy/carry/scores.json"


@torch.no_grad()
def carry_scores(model, k, probs, bs=512):
    right, slips = [], []
    for s0 in range(0, len(probs), bs):
        chunk = probs[s0:s0 + bs]
        T = max(len(p) for p in chunk)
        x = torch.zeros(len(chunk), T, dtype=torch.long)
        for i, p in enumerate(chunk):
            x[i, :len(p)] = torch.tensor(encode(p))
        pred = model(x, k).argmax(-1)
        for i, p in enumerate(chunk):
            base = p.index("=") + 1
            ok = bool((pred[i, base - 1:len(p) - 1] == x[i, base:len(p)]).all())
            right.append(ok)
            if not ok:
                s = carry_slip(p, decode(pred[i, base - 1:len(p) - 2].tolist()))
                if s is not None:
                    slips.append(s[0])
    return float(np.mean(right)), (float(np.mean(slips)) if slips else None)


def log_scores(run: str, k: int):
    ev = None
    for line in (REPO / f"results/toy/{run}/log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "eval" in r:
            ev = r
    e = ev["eval"][str(k)]
    d = np.load(REPO / f"results/toy/{run}/per_example.npz")
    sel = d["K"] == k
    c = d["correct"]
    return {"step": ev["step"], "d1_8": float(np.mean([e[str(i)] for i in range(1, 9)])),
            "multi": float(c[sel & (d["op_digits"] >= 2) & (d["depth"] <= 3)].mean()),
            "big": float(c[sel & (d["op_digits"] == 1) & (d["ans_digits"] >= 3) & (d["ans_digits"] <= 5)
                           & (d["depth"] >= 2) & (d["depth"] <= 6)].mean()),
            "d8": float(c[sel & (d["op_digits"] == 1) & (d["depth"] == 8)].mean())}


def main() -> None:
    torch.set_num_threads(6)
    probs = load_problems() + fresh_problems(12000)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for run in sys.argv[1:]:
        model, args = load_checkpoint(REPO / f"checkpoints/toy/{run}.pt", "cpu")
        k = train_k(args)
        ex, sl = carry_scores(model, k, probs)
        res[run] = {"carry_exact": ex, "slip_share": sl, **log_scores(run, k)}
        OUT.parent.mkdir(parents=True, exist_ok=True)
        cur = json.loads(OUT.read_text()) if OUT.exists() else {}   # merge: other scorers may have written
        cur[run] = res[run]
        OUT.write_text(json.dumps(cur, indent=1))
        r = res[run]
        print(f"{run:26s} carry {ex:.3f} slips {sl if sl is None else round(sl, 2)}  d1-8 {r['d1_8']:.3f}  "
              f"multi {r['multi']:.3f} big {r['big']:.3f} d8 {r['d8']:.3f}", flush=True)


if __name__ == "__main__":
    main()
