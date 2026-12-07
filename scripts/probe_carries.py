#!/usr/bin/env python
"""Carry probe: does the model know the carry (or borrow) into each answer digit?

Follows scripts/probe_places.py (log-places-probe), which showed the models know digit places.
Problems: held-out depth-1 test problems `a+b` and `a-b` with multi-digit inputs and an answer >= 10,\nplus fresh problems of the same kind that are not in the training set (--n_fresh).
Answers are written biggest digit first, so the carry into a place must be known before that
digit is written.

  A. Probe: at the position that predicts the answer digit in place p (p >= 1), read the carry into
     place p (addition) or the borrow into place p (subtraction), 0 or 1. Linear probe on the state
     entering the core and after each pass (looped) or each core layer (shallow, deep). Split by
     problem, 80/20. Reported separately for problems the model gets right and wrong, and for
     "chained" carries (the carry passes through a column that sums to 9, or for subtraction a
     column with equal digits, so it depends on more than the next column down).
     Also at the exact digit where a wrong answer first goes wrong: if the probe reads the carry right
     there, the model held the carry and failed to use it; if wrong, it failed to compute it.
  B. Behaviour: on wrong answers with the right length, at the first wrong digit, is the wrong digit
     what the right column would give with the carry flipped (a "carry slip")?

Reading rule, written before the run (2026-12-06):
  carries known  -> last-stage carry probe on wrong problems within 0.05 of right problems, and carry
                    slips are under half of first wrong digits. H26 (carry-heavy data) is dropped.
  carries missed -> wrong-problem probe accuracy 0.10+ below right problems, or carry slips are most
                    first wrong digits. H26 goes ahead.
  in between     -> report as mixed.

    scripts/probe_carries.py                 # 6 checkpoints, CPU, -> results/toy/probe/carries.json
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
CKPTS = ",".join(f"wide/{t}-w{w}-s0" for w in (256, 512) for t in ("c2k1", "c2k8", "c16k1"))


def load_problems() -> list[str]:
    root = REPO / "data/nested_bal"
    cols = json.loads((root / "meta.json").read_text())["columns"]
    tp, mp = slice_paths(root, "test", 1)
    tok, lab = np.load(tp), np.load(mp)
    out = []
    for i in np.flatnonzero(lab[:, cols.index("op_digits")] >= 2):
        q = decode(tok[i, :lab[i, cols.index("length")]])
        m = re.fullmatch(r"(\d+)([+-])(\d+)=", q)
        ans = int(lab[i, cols.index("answer")])
        if m and ans >= 0 and ans >= 10:
            out.append(f"{q}{ans}#")
    return out


def fresh_problems(n: int, seed: int = 1) -> list[str]:
    """New `a+b` / `a-b` problems (1-3 digit inputs, at least one multi-digit, answer >= 10) that are
    not in the depth-1 training set, to give the probe more right and wrong cases."""
    root = REPO / "data/nested_bal"
    vocab = json.loads((root / "meta.json").read_text())["vocab"]
    tp, _ = slice_paths(root, "train", 1)
    tok = np.load(tp)
    lut = np.array([ord(c) for c in vocab], dtype=np.uint8)
    lut[0] = 0
    chars = lut[tok]
    seen = {bytes(r).rstrip(b"\0").split(b"=")[0].decode() for r in chars}
    rng = np.random.default_rng(seed)
    out, have = [], set()
    while len(out) < n:
        da, db = rng.integers(1, 4, 2)
        if max(da, db) < 2:
            continue
        a = int(rng.integers(10 ** (da - 1) if da > 1 else 0, 10 ** da))
        b = int(rng.integers(10 ** (db - 1) if db > 1 else 0, 10 ** db))
        op = "+" if rng.random() < 0.5 else "-"
        if op == "-" and a < b:
            a, b = b, a
        q = f"{a}{op}{b}"
        ans = a + b if op == "+" else a - b
        if ans < 10 or q in seen or q in have:
            continue
        have.add(q)
        out.append(f"{q}={ans}#")
    return out


def columns(a: int, b: int, op: str, n: int):
    """Per place p (0 = ones) up to n places: carry/borrow into p, and whether it is chained."""
    carry, chained, c, run = [0] * n, [False] * n, 0, False
    for p in range(n):
        x, y = a // 10 ** p % 10, b // 10 ** p % 10
        carry[p], chained[p] = c, bool(c and run)
        if op == "+":
            s = x + y + c
            run = c == 1 and x + y == 9  # carry passed through a 9-column
            c = int(s >= 10)
        else:
            s = x - y - c
            run = c == 1 and x == y
            c = int(s < 0)
    return carry, chained


def rows_for(s: str):
    """(position, place, carry, chained, op) for answer digits at places >= 1."""
    m = re.fullmatch(r"(\d+)([+-])(\d+)=(\d+)#", s)
    a, op, b, ans = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4)
    n = len(ans)
    carry, chained = columns(a, b, op, n)
    base = s.index("=") + 1
    return [(base + j - 1, n - 1 - j, carry[n - 1 - j], chained[n - 1 - j], op)
            for j in range(n) if n - 1 - j >= 1]


def carry_slip(s: str, pred_digits: str) -> tuple[bool, bool] | None:
    """For a wrong answer of the right length: (first wrong digit is a carry slip, it is chained)."""
    m = re.fullmatch(r"(\d+)([+-])(\d+)=(\d+)#", s)
    a, op, b, ans = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4)
    if len(pred_digits) != len(ans) or not pred_digits.isdigit() or pred_digits == ans:
        return None
    j = next(i for i in range(len(ans)) if pred_digits[i] != ans[i])
    p = len(ans) - 1 - j
    carry, chained = columns(a, b, op, len(ans))
    x, y = a // 10 ** p % 10, b // 10 ** p % 10
    flip = 1 - carry[p]
    alt = (x + y + flip) % 10 if op == "+" else (x - y - flip) % 10
    return int(pred_digits[j]) == alt, chained[p]


@torch.no_grad()
def collect(model, k, per_layer, probs, bs=256):
    feats, R, P, correct, slips = [], [], [], [], []
    for s0 in range(0, len(probs), bs):
        chunk = probs[s0:s0 + bs]
        T = max(len(p) for p in chunk)
        x = torch.zeros(len(chunk), T, dtype=torch.long)
        for i, p in enumerate(chunk):
            x[i, :len(p)] = torch.tensor(encode(p))
        pred = model(x, k).argmax(-1)
        states, _ = pass_states(model, x, k, per_layer)
        st = torch.stack(states)
        bi, pi = [], []
        for i, p in enumerate(chunk):
            base = p.index("=") + 1
            ok = bool((pred[i, base - 1:len(p) - 1] == x[i, base:len(p)]).all())
            first_pos, slip = -1, None
            if not ok:  # teacher-forced digits up to the first error equal greedy decoding there
                pd = decode(pred[i, base - 1:len(p) - 2].tolist())
                slip = carry_slip(p, pd)
                slips.append(slip)
                miss = (pred[i, base - 1:len(p) - 2] != x[i, base:len(p) - 1]).nonzero()
                first_pos = base - 1 + int(miss[0]) if len(miss) else -1
            for row in rows_for(p):
                fw = 0 if row[0] != first_pos else (2 if slip and slip[0] else 1)  # 2 = slip there, 1 = other error
                bi.append(i); pi.append(row[0]); R.append(row[1:] + (fw,)); P.append(s0 + i); correct.append(ok)
        feats.append(st[:, torch.tensor(bi), torch.tensor(pi)].half().numpy())
    return np.concatenate(feats, axis=1), R, np.array(P), np.array(correct), slips


def probe(feats, R, P, correct, stages):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Y = np.array([r[1] for r in R])
    chained = np.array([r[2] for r in R])
    op = np.array([r[3] for r in R])
    fw = np.array([r[4] for r in R])
    test = (P * 2654435761 % 1000) < 200
    out = {}
    for name, sel in (("add", op == "+"), ("sub", op == "-")):
        tr, te = sel & ~test, sel & test
        maj = np.bincount(Y[tr]).argmax()
        res = {"n_test": int(te.sum()), "n_right": int((te & correct).sum()), "n_wrong": int((te & ~correct).sum()),
               "n_chained": int((te & chained).sum()), "carry_rate": float(Y[te].mean()),
               "majority": float((Y[te] == maj).mean()), "stages": list(stages),
               "acc": [], "acc_right": [], "acc_wrong": [], "acc_chained": [],
               "n_at_slip": int((te & (fw == 2)).sum()), "n_at_other_error": int((te & (fw == 1)).sum()),
               "acc_at_slip": [], "acc_at_other_error": []}
        for si in stages:
            X = feats[si].astype(np.float32)
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=500, C=1.0).fit(sc.transform(X[tr]), Y[tr])
            hit = clf.predict(sc.transform(X)) == Y
            res["acc"].append(float(hit[te].mean()))
            res["acc_right"].append(float(hit[te & correct].mean()) if (te & correct).any() else None)
            res["acc_wrong"].append(float(hit[te & ~correct].mean()) if (te & ~correct).any() else None)
            res["acc_chained"].append(float(hit[te & chained].mean()) if (te & chained).any() else None)
            for key, v in (("acc_at_slip", 2), ("acc_at_other_error", 1)):
                m = te & (fw == v)
                res[key].append(float(hit[m].mean()) if m.any() else None)
        out[name] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", default=CKPTS)
    ap.add_argument("--out", default="results/toy/probe/carries.json")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--n_fresh", type=int, default=12000, help="extra unseen a+b / a-b problems")
    a = ap.parse_args()
    import warnings
    from threadpoolctl import threadpool_limits
    warnings.filterwarnings("ignore")
    threadpool_limits(limits=a.threads)
    torch.set_num_threads(a.threads)
    probs = load_problems() + fresh_problems(a.n_fresh)
    n_add = sum("+" in p for p in probs)
    print(f"{len(probs)} problems ({n_add} add, {len(probs) - n_add} sub)", flush=True)
    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    res = {"n_problems": len(probs), "n_add": n_add, "models": {}}
    for name in a.ckpts.split(","):
        t0 = time.time()
        model, args = load_checkpoint(REPO / f"checkpoints/toy/{name}.pt", "cpu")
        k = train_k(args)
        per_layer = k == 1
        feats, R, P, correct, slips = collect(model, k, per_layer, probs)
        S = feats.shape[0]
        stages = sorted(set(np.linspace(0, S - 1, min(S, 9)).round().astype(int).tolist()))
        r = probe(feats, R, P, correct, stages)
        per_prob = correct[np.unique(P, return_index=True)[1]]
        sl = [s for s in slips if s is not None]
        r["exact"] = float(per_prob.mean())
        r["wrong_same_length"] = len(sl)
        r["wrong_total"] = len(slips)
        r["carry_slip_share"] = float(np.mean([s[0] for s in sl])) if sl else None
        r["carry_slip_share_chained"] = (float(np.mean([s[0] for s in sl if s[1]])) if any(s[1] for s in sl) else None)
        r["n_first_wrong_chained"] = int(sum(s[1] for s in sl))
        r["stage_unit"] = "layer" if per_layer else "pass"
        res["models"][name] = r
        out.write_text(json.dumps(res, indent=1))
        print(f"{name}: {time.time() - t0:.0f}s, exact {r['exact']:.2f}, wrong {len(slips)} "
              f"(same length {len(sl)}), carry slips {r['carry_slip_share']}", flush=True)
        for op in ("add", "sub"):
            c = r[op]
            f = lambda v: "  -  " if v is None else f"{v:.2f}"
            print(f"  {op} carry rate {c['carry_rate']:.2f} chance {c['majority']:.2f} n {c['n_test']} "
                  f"(right {c['n_right']}, wrong {c['n_wrong']}, chained {c['n_chained']})", flush=True)
            print(f"    by stage " + " ".join(f(v) for v in c["acc"])
                  + f" | last: right {f(c['acc_right'][-1])} wrong {f(c['acc_wrong'][-1])} chained {f(c['acc_chained'][-1])}"
                  + f" | at slip {f(c['acc_at_slip'][-1])} (n {c['n_at_slip']}), at other error {f(c['acc_at_other_error'][-1])} (n {c['n_at_other_error']})",
                  flush=True)


if __name__ == "__main__":
    main()
