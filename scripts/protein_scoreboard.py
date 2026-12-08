"""Score one model on the scoreboard and write results/protein/reference/<name>.json."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")
os.environ.setdefault("OMP_NUM_THREADS", "12")

import torch

from looptf.protein.model import ProteinConfig, ProteinLM, init_weights, load_esm2
from looptf.protein.scoreboard import Scoreboard

torch.set_num_threads(12)
ESM = {"esm2_8m": "facebook/esm2_t6_8M_UR50D", "esm2_35m": "facebook/esm2_t12_35M_UR50D"}
RANDOM = {"random_deep": dict(n_blocks=6, n_loops=1), "random_shallow": dict(n_blocks=3, n_loops=1),
          "random_looped": dict(n_blocks=3, n_loops=2)}


def build(name: str, ckpt: str | None):
    if name in ESM:
        return load_esm2(ESM[name])
    if name in RANDOM:
        torch.manual_seed(0)
        m = ProteinLM(ProteinConfig(**RANDOM[name]))
        init_weights(m)
        return m
    sd = torch.load(ckpt, map_location="cpu")
    c = sd["cfg"]
    m = ProteinLM(ProteinConfig(n_blocks=c["n_blocks"], n_loops=c["n_loops"], d_model=c["d_model"],
                                n_heads=c["n_heads"], d_ff=c["d_ff"]))
    m.load_state_dict(sd["model"])
    m.letters = sd["letters"]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=[*ESM, *RANDOM, "ckpt"])
    ap.add_argument("--ckpt")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    model = build(a.model, a.ckpt).to(a.device).eval()
    t0 = time.time()
    res = Scoreboard(quick=a.quick, device=a.device).score(model)
    res["seconds"] = time.time() - t0
    res["quick"] = a.quick
    if a.model == "ckpt":
        run = Path(a.ckpt).parent
        out = Path("results/protein/reference") / run.name / f"full_{model.letters}.json"
    else:
        out = Path("results/protein/reference") / f"{a.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
