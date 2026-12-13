"""Build the depth-probe page (docs/protein/visual/depth-probe.html) from the eval output.

Reads results/protein/depth_probe/depth_probe.json (P2b), depth_probe_e1.json (E1) and depth_probe_e2.json (E2), from
protein_depth_probe.py (git-ignored, about 7 MB each),
writes the small summary results/protein/depth_probe/summary.json (committed) and inlines it into
scripts/protein_depth_probe.template.html at __DATA__. CPU only, a few seconds.

    nice -n 10 .venv/bin/python scripts/protein_depth_probe_export.py
"""
import datetime
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRCS = {"p2b": ROOT / "results/protein/depth_probe/depth_probe.json",
        "e1": ROOT / "results/protein/depth_probe/depth_probe_e1.json",
        "e2": ROOT / "results/protein/depth_probe/depth_probe_e2.json"}
LABELS = {"p2b": "2.5B letters (P2b)", "e1": "11.8B letters (E1)", "e2": "23.6B letters (E2)"}
SUMMARY = ROOT / "results/protein/depth_probe/summary.json"
TEMPLATE = ROOT / "scripts/protein_depth_probe.template.html"
OUT = ROOT / "docs/protein/visual/depth-probe.html"
RUN_PREFIX = {"p2b": "p2b", "e1": "e1-u90", "e2": "e2-u90"}


def summarize(set_key: str) -> dict:
    d = json.loads(SRCS[set_key].read_text())
    M = d["models"]
    pre = RUN_PREFIX[set_key]
    SHAPES = {s: [f"{pre}-{s}-s0", f"{pre}-{s}-s1"] for s in ("shallow", "looped", "deep")}
    n = np.array(M["esm2_35m"]["n"])

    def final_ce(name):
        e = M[name]
        return np.array(e["ce"][max(e["ce"], key=int)])

    # Check 1: scores after each block, per run
    by_block = {}
    for shape, runs in SHAPES.items():
        by_block[shape] = [{"seed": int(r[-1]),
                            "ppl": [M[r]["ppl_by_depth"][str(k)] for k in range(1, len(M[r]["ppl_by_depth"]) + 1)],
                            "q3": M[r]["q3_by_depth"][1:],
                            "long": [M[r]["contacts_by_depth"][str(k)]["long"] for k in range(1, len(M[r]["contacts_by_depth"]) + 1)]}
                           for r in runs]

    # Check 2: held-out proteins split into fifths, pooled perplexity per shape (mean of seeds)
    ce35, ce8 = final_ce("esm2_35m") / n, final_ce("esm2_8m") / n
    lengths = np.array(d["lengths"], dtype=float)
    splits = {"difficulty": (np.exp(ce35), "ESM-2 35M perplexity on the protein"),
              "capacity": (ce8 - ce35, "how much ESM-2 35M beats ESM-2 8M on the protein (nats per letter)"),
              "length": (lengths, "protein length (letters)")}
    groups = {}
    for key, (val, label) in splits.items():
        q = np.quantile(val, [0, .2, .4, .6, .8, 1])
        rows = []
        for i in range(5):
            idx = (val >= q[i]) & ((val <= q[i + 1]) if i == 4 else (val < q[i + 1]))
            ppl = {s: float(np.mean([np.exp(final_ce(r)[idx].sum() / n[idx].sum()) for r in runs]))
                   for s, runs in SHAPES.items()}
            rows.append({"lo": float(q[i]), "hi": float(q[i + 1]), "n": int(idx.sum()), **ppl})
        groups[key] = {"label": label, "rows": rows}
    gap = np.mean([final_ce(r) for r in SHAPES["looped"]], 0) / n - np.mean([final_ce(r) for r in SHAPES["deep"]], 0) / n
    return {"label": LABELS[set_key], "n_proteins": d["n_proteins"],
               "by_block": by_block, "groups": groups,
               "corr_gap_capacity": float(np.corrcoef(gap, ce8 - ce35)[0, 1]),
               "corr_gap_difficulty": float(np.corrcoef(gap, ce35)[0, 1]),
               "refs": {"esm2_8m": M["esm2_8m"]["ppl_by_depth"]["6"], "esm2_35m": M["esm2_35m"]["ppl_by_depth"]["12"]}}


def main():
    summary = {"generated": datetime.date.today().isoformat(),
               "sets": {k: summarize(k) for k in SRCS if SRCS[k].exists()}}
    SUMMARY.write_text(json.dumps(summary, indent=1))
    OUT.write_text(TEMPLATE.read_text().replace("__DATA__", json.dumps(summary)))
    print(f"-> {SUMMARY}\n-> {OUT}")


if __name__ == "__main__":
    main()
