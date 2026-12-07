#!/usr/bin/env python
"""H27 / D-017: add carry-heavy problems to the nested training slices (depths 2-8).

Start: data/nested_carry50 (depth 1 already 50% carry-heavy, D-016). Depth 1 and every test file are
symlinks to it, so test sets are identical. For each depth d in 2..8 the training slice keeps all its
rows and gets as many new ones as `--share` asks for: share s means new / (old + new) = s, so 50 doubles it.

A new problem comes from the same generator (looptf.toy.data, same n_ops range per depth, same leaf
sizes) and fills the same (op_digits, ans_digits) cell counts as the existing slice, so problem sizes
keep their mix. It is kept only if some `+` or `-` step in its tree has 2+ carries or borrows, counted
on the magnitudes that step really adds or subtracts. Test prompts at that depth are excluded.

    scripts/build_nested_carry.py --share 50       # -> data/nested_ncarry50
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_carry import n_carries  # noqa: E402
from looptf.toy import data as D  # noqa: E402
from looptf.toy.data import answer_tokens, decode, num_digits  # noqa: E402
from looptf.toy.dataset import encode_rows, slice_paths  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "data/nested_carry50"
OP_DIGITS = {2: (1, 2, 3), 3: (1, 2)}      # as build_data.BAL_OP_DIGITS; deeper -> (1,)
CHUNK = 20_000
WIDTH = 80


def step_carries(a: int, b: int, op: str) -> int:
    """Carries/borrows of the magnitude operation a step really does."""
    same = (a >= 0) == (b >= 0)
    x, y = abs(a), abs(b)
    if (op == "+") == same:
        return n_carries(x, y, "+")
    return n_carries(max(x, y), min(x, y), "-")


def max_carries(tree) -> tuple[int, int]:
    """(value, most carries at any + or - step)."""
    if not isinstance(tree, tuple):
        return tree, 0
    op, l, r = tree
    a, ma = max_carries(l)
    b, mb = max_carries(r)
    m = max(ma, mb)
    if op == "*":
        return a * b, m
    return (a + b if op == "+" else a - b), max(m, step_carries(a, b, op))


def work(task):
    depth, op, chunk, seed = task
    h = hashlib.sha256(f"{seed}|ncarry|{depth}|{op}|{chunk}".encode()).digest()
    rng = random.Random(int.from_bytes(h[:8], "little"))
    out = []
    for _ in range(CHUNK):
        n_ops = rng.randint(depth, min(16, 2 ** depth - 1))
        tree = D._freeze(D._build(n_ops, depth, rng), rng, op)
        ans, c = max_carries(tree)
        if c < 2:
            continue
        assert ans == D.tree_value(tree)
        p = D.render(tree) + "="
        nd = num_digits(ans)
        if nd > 12 or len(p) + len(answer_tokens(ans)) > WIDTH:
            continue
        out.append((p, (ans, n_ops, depth, len(p), len(answer_tokens(ans)), op, nd)))
    return out


def build_depth(pool, out: Path, depth: int, share: int, seed: int, threads: int) -> dict:
    tp, mp_ = slice_paths(SRC, "train", depth)
    tok, lab = np.load(tp), np.load(mp_)
    cols = json.loads((SRC / "meta.json").read_text())["columns"]
    oc, ac = cols.index("op_digits"), cols.index("ans_digits")
    n_new = round(len(tok) * share / (100 - share))
    cells = Counter(zip(lab[:, oc].tolist(), lab[:, ac].tolist()))
    quota = {k: round(v * n_new / len(tok)) for k, v in cells.items()}
    tt, _ = slice_paths(SRC, "test", depth)
    banned = {decode(r).split("=")[0] + "=" for r in np.load(tt)}
    rows, labels, short = [], [], {}
    for op in OP_DIGITS.get(depth, (1,)):
        need = {k[1]: q for k, q in quota.items() if k[0] == op and q > 0}
        chunk = 0
        while any(need.values()) and chunk < 4000:
            tasks = [(depth, op, chunk + i, seed) for i in range(threads * 4)]
            chunk += len(tasks)
            for items in pool.map(work, tasks):
                for p, row in items:
                    if need.get(row[6], 0) > 0 and p not in banned:
                        need[row[6]] -= 1
                        rows.append(p + answer_tokens(row[0]))
                        labels.append(row)
        short.update({f"op{op}_ans{k}": v for k, v in need.items() if v})
    new_tok = encode_rows(rows, tok.shape[1])
    new_lab = np.array(labels, dtype=np.int64)
    perm = np.random.default_rng(seed + depth).permutation(len(rows))
    np.save(out / f"train/{depth:02d}.tokens.npy", np.concatenate([tok, new_tok[perm]]))
    np.save(out / f"train/{depth:02d}.meta.npy", np.concatenate([lab, new_lab[perm]]))
    print(f"depth {depth}: {len(tok)} kept + {len(rows)} added (asked {n_new}); unfilled {short or 'none'}; "
          f"e.g. {rows[:2]}", flush=True)
    return {"kept": int(len(tok)), "added": len(rows), "asked": int(n_new), "unfilled": short}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--share", type=int, default=50, help="percent of each depth 2-8 slice that is added")
    ap.add_argument("--seed", type=int, default=27)
    ap.add_argument("--threads", type=int, default=10)
    a = ap.parse_args()
    out = REPO / f"data/nested_ncarry{a.share}"
    meta = json.loads((SRC / "meta.json").read_text())
    for split in ("train", "test"):
        (out / split).mkdir(parents=True, exist_ok=True)
        for f in (SRC / split).iterdir():
            dst = out / split / f.name
            if split == "train" and f.name[:2] in {f"{d:02d}" for d in range(2, 9)}:
                continue
            if not dst.exists() and not dst.is_symlink():
                os.symlink(f.resolve(), dst)
    report = {}
    with mp.Pool(a.threads) as pool:
        for d in range(2, 9):
            report[d] = build_depth(pool, out, d, a.share, a.seed, a.threads)
    meta["name"] = out.name
    meta["nested_carry"] = {"share_added_depth2_8": a.share / 100, "seed": a.seed, "per_depth": report,
                            "rule": "some + or - step has >=2 carries or borrows; same generator and "
                                    "(op_digits, ans_digits) cell counts as the slice; test prompts excluded",
                            "depth1": "from nested_carry50 (D-016)"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
