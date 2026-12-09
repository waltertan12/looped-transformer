"""PD-005 tests 7-8: does a short FlexAttention run track P2b deep, and how fast is it side by side?

.venv/bin/python -I scripts/protein_flex_compare.py   (CPU only, reads metrics files)
Compares pd005-flex-deep-s{0,1} with p2b-deep-s{0,1} at matched steps (same seed means same data and
masking order). Writes results/protein/flex_compare.json.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/protein/runs"


def train_rows(run):
    rows = [json.loads(line) for line in open(RUNS / run / "metrics.jsonl")]
    return {r["step"]: r for r in rows if r.get("kind") == "train"}


def main():
    out = {}
    for s in (0, 1):
        new, old = train_rows(f"pd005-flex-deep-s{s}"), train_rows(f"p2b-deep-s{s}")
        steps = sorted(set(new) & set(old))
        late = [k for k in steps if k >= 200]
        out[f"s{s}"] = {
            "steps_compared": len(steps), "last_step": steps[-1],
            "loss_new_minus_old": {k: new[k]["loss"] - old[k]["loss"] for k in steps[-5:]},
            "mean_abs_loss_diff_after_200": float(np.mean([abs(new[k]["loss"] - old[k]["loss"]) for k in late])),
            "letters_per_s_new": float(np.median([new[k]["letters_per_s"] for k in late])),
            "letters_per_s_old": float(np.median([old[k]["letters_per_s"] for k in late])),
        }
    a, b = train_rows("p2b-deep-s0"), train_rows("p2b-deep-s1")
    late = [k for k in sorted(set(a) & set(b)) if 200 <= k <= out["s0"]["last_step"]]
    out["seed_gap_p2b_mean_abs_loss_diff"] = float(np.mean([abs(a[k]["loss"] - b[k]["loss"]) for k in late]))
    (ROOT / "results/protein/flex_compare.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
