"""Train a ProteinLM. Every TrainConfig field is a --flag."""
import argparse
import os
from dataclasses import fields, MISSING

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")
os.environ.setdefault("OMP_NUM_THREADS", "12")

import torch

from looptf.protein.train import TrainConfig, train

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "12")))


def main():
    ap = argparse.ArgumentParser()
    for f in fields(TrainConfig):
        if f.type in ("bool", bool):
            ap.add_argument(f"--{f.name}", action="store_true")
        else:
            t = {"str": str, "int": int, "float": float}[f.type if isinstance(f.type, str) else f.type.__name__]
            ap.add_argument(f"--{f.name}", type=t, required=f.default is MISSING, default=None if f.default is MISSING else f.default)
    cfg = TrainConfig(**vars(ap.parse_args()))
    from looptf.protein.scoreboard import Scoreboard

    sb = Scoreboard(quick=True, device=cfg.device)
    train(cfg, score_fn=sb.score)


if __name__ == "__main__":
    main()
