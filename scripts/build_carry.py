#!/usr/bin/env python
"""H26 / D-016: nested_bal with part of the depth-1 training slice replaced by carry-heavy problems.

A carry-heavy problem is `a+b` or `a-b` with 1-3 digit inputs (at least one has 2+ digits, as in
nested_bal) and at least 2 carries (addition) or borrows (subtraction, counted on |a-b|). Both
answer signs occur, as in nested_bal. Excluded: every depth-1 test prompt, and the 12,000 fresh
problems that scripts/probe_carries.py and scripts/carry_eval.py score on.

Only `train/01.*` changes. Every other file is a symlink to data/nested_bal, so the test sets and the
other depths are identical. Depth sampling is uniform over 1-8, so a share s of depth 1 is s/8 of
all training problems.

    scripts/build_carry.py --share 25       # -> data/nested_carry25
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_carries import fresh_problems, load_problems  # noqa: E402
from looptf.toy.dataset import encode_rows  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "data/nested_bal"


def n_carries(a: int, b: int, op: str) -> int:
    if op == "-" and a < b:
        a, b = b, a
    c, n, p = 0, 0, 0
    while a // 10 ** p or b // 10 ** p:
        x, y = a // 10 ** p % 10, b // 10 ** p % 10
        c = int(x + y + c >= 10) if op == "+" else int(x - y - c < 0)
        n += c
        p += 1
    return n


def leaf(rng, k: int) -> int:
    return int(rng.integers(1, 10)) if k == 1 else int(rng.integers(10 ** (k - 1), 10 ** k))


def carry_rows(n: int, banned: set[str], seed: int):
    rng = np.random.default_rng(seed)
    seqs, labels = [], []
    while len(seqs) < n:
        da, db = (int(v) for v in rng.integers(1, 4, 2))
        if max(da, db) < 2:
            continue
        a, b = leaf(rng, da), leaf(rng, db)
        op = "+" if rng.random() < 0.5 else "-"
        q = f"{a}{op}{b}"
        if q in banned or n_carries(a, b, op) < 2:
            continue
        ans = a + b if op == "+" else a - b
        seq = f"{q}={ans}#"
        seqs.append(seq)
        labels.append((ans, 1, 1, len(q) + 1, len(str(ans)) + 1, max(da, db), len(str(abs(ans)))))
    return seqs, np.array(labels, dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--share", type=int, required=True, help="percent of depth-1 training rows to replace")
    ap.add_argument("--seed", type=int, default=26)
    a = ap.parse_args()
    out = REPO / f"data/nested_carry{a.share}"
    meta = json.loads((SRC / "meta.json").read_text())
    banned = {p.split("=")[0] for p in load_problems() + fresh_problems(12000)}
    for split in ("train", "test"):
        (out / split).mkdir(parents=True, exist_ok=True)
        for f in (SRC / split).iterdir():
            dst = out / split / f.name
            if split == "train" and f.name.startswith("01."):
                continue
            if not dst.exists():
                os.symlink(f.resolve(), dst)
    tok = np.load(SRC / "train/01.tokens.npy")
    lab = np.load(SRC / "train/01.meta.npy")
    rng = np.random.default_rng(a.seed)
    k = round(len(tok) * a.share / 100)
    idx = rng.choice(len(tok), k, replace=False)
    seqs, new_lab = carry_rows(k, banned, a.seed + 1)
    tok = tok.copy(); lab = lab.copy()
    tok[idx] = encode_rows(seqs, tok.shape[1])
    lab[idx] = new_lab
    np.save(out / "train/01.tokens.npy", tok)
    np.save(out / "train/01.meta.npy", lab)
    meta["name"] = f"nested_carry{a.share}"
    meta["carry"] = {"share_of_depth1": a.share / 100, "rows_replaced": int(k), "seed": a.seed,
                     "rule": ">=2 carries or borrows, a+b / a-b, 1-3 digit inputs, max >= 2 digits",
                     "excluded": "depth-1 test prompts and the 12,000 fresh probe problems"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{out}: replaced {k} of {len(tok)} depth-1 rows; e.g. {seqs[:4]}")


if __name__ == "__main__":
    main()
