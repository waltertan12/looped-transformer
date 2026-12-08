import json
import os

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")

import math

import numpy as np
import torch

from looptf.protein.data import build_store
from looptf.protein.model import ProteinConfig, ProteinLM, init_weights
from looptf.protein.train import TrainConfig, accumulate_grads, mask_tokens, train


def test_mask_rates():
    toks = torch.randint(4, 24, (100, 10_000)); toks[:, 0] = 0; toks[:, -1] = 2; toks[:5, -50:] = 1
    inp, tgt = mask_tokens(toks, torch.Generator().manual_seed(0))
    sel = tgt != -100
    assert abs(sel.float().mean().item() - 0.15) < 0.005
    assert not sel[:, 0].any() and not sel[:, -1].any() and not sel[:5, -50:].any()
    frac_mask = (inp[sel] == 32).float().mean().item()
    frac_same = (inp[sel] == toks[sel]).float().mean().item()
    assert abs(frac_mask - 0.80) < 0.01 and abs(frac_same - 0.10) < 0.01  # random can hit the same letter


def _make_store(tmp_path):
    rng = np.random.default_rng(1)
    prots = ["".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 60)) for _ in range(5)]
    fa = tmp_path / "t.fasta"
    fa.write_text("".join(f">p{i}\n{prots[i % 5]}\n" for i in range(200)))
    prefix = tmp_path / "store" / "train"
    build_store(fa, prefix, set())
    return str(prefix)


def _cfg(tmp_path, run, **kw):
    base = dict(run=run, out_root=str(tmp_path / "runs"), data=_make_store(tmp_path) if not (tmp_path / "store").exists() else str(tmp_path / "store" / "train"),
                n_blocks=2, d_model=64, n_heads=4, d_ff=128, letters_per_batch=2000, letters_total=400_000,
                ckpt_every=200_000, device="cpu", warmup_steps=10, lr=1e-3)
    base.update(kw)
    return TrainConfig(**base)


def _lines(tmp_path, run):
    with open(tmp_path / "runs" / run / "metrics.jsonl") as f:
        return [json.loads(x) for x in f]


def test_tiny_run_learns(tmp_path):
    train(_cfg(tmp_path, "a"), score_fn=lambda m: {"stub": 1.0})
    L = _lines(tmp_path, "a")
    tr = [x for x in L if x["kind"] == "train"]
    ck = [x for x in L if x["kind"] == "ckpt"]
    assert tr[-1]["loss"] < 0.7 * tr[0]["loss"]
    assert len(ck) == 2 and all("stub" in c for c in ck)


def test_resume_no_duplicates(tmp_path):
    train(_cfg(tmp_path, "r", letters_total=200_000), score_fn=lambda m: {"stub": 1.0})
    train(_cfg(tmp_path, "r", letters_total=400_000, resume=True), score_fn=lambda m: {"stub": 1.0})
    L = _lines(tmp_path, "r")
    cl = [x["letters"] for x in L if x["kind"] == "ckpt"]
    assert len(cl) == len(set(cl)) and cl == sorted(cl) and len(cl) >= 2
    tl = [x["letters"] for x in L if x["kind"] == "train"]
    assert all(b >= a for a, b in zip(tl, tl[1:]))


def test_init_small_logits():
    torch.manual_seed(0)
    cfg = ProteinConfig()
    m = ProteinLM(cfg)
    init_weights(m)
    assert m.embed.weight[cfg.pad_id].abs().max() == 0
    toks = torch.randint(4, 24, (8, 200))
    with torch.no_grad():
        logits = m(toks).logits
    assert logits.abs().max().item() < 5
    tgt = torch.randint(4, 24, (8, 200))
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, 33), tgt.reshape(-1)).item()
    assert abs(ce - math.log(33)) < 0.5


def test_microbatch_same_gradient():
    torch.manual_seed(0)
    m = ProteinLM(ProteinConfig(n_blocks=2, d_model=32, n_heads=4, d_ff=64))
    init_weights(m)
    lens = [5, 40, 12, 33, 20, 8, 40, 17]
    toks = torch.full((len(lens), 42), 1, dtype=torch.long)
    g = torch.Generator().manual_seed(1)
    for i, n in enumerate(lens):
        toks[i, 0] = 0
        toks[i, 1:1 + n] = torch.randint(4, 24, (n,), generator=g)
        toks[i, 1 + n] = 2
    inp, tgt = mask_tokens(toks, g, rate=0.3)
    dev = torch.device("cpu")
    loss_a, pad_a = accumulate_grads(m, inp, tgt, 10_000, dev)  # one unsplit batch
    ga = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    loss_b, pad_b = accumulate_grads(m, inp, tgt, 120, dev)  # several length-sorted micro-batches
    gb = [p.grad.clone() for p in m.parameters()]
    assert pad_b < pad_a
    assert abs(loss_a - loss_b) < 1e-4
    for x, y in zip(ga, gb):
        assert torch.allclose(x, y, atol=1e-5)
