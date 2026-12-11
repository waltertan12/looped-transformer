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


def test_rewarm_schedule_shape():
    from looptf.protein.train import _lr_at
    cfg = TrainConfig(run="x", lr=4e-4, letters_per_batch=250_000, letters_total=23_600_000_000, warmup_steps=2000)
    start = 47_200  # end of one pass at 11.8B letters
    full = _lr_at(start, cfg)  # from-scratch 23.6B schedule at the halfway point
    assert abs(full - 4e-4 * (1 - 0.9 * (start - 2000) / (94_400 - 2000))) < 1e-12
    assert abs(_lr_at(start, cfg, start) - (4e-5 + (full - 4e-5) / 2000)) < 1e-12  # starts at the floor
    assert abs(_lr_at(start + 1999, cfg, start) - full) < 1e-12  # peak after the warm-up
    assert abs(_lr_at(94_400, cfg, start) - 4e-5) < 1e-12  # floor at the end
    lrs = [_lr_at(s, cfg, start) for s in range(start + 1999, 94_401, 500)]
    assert all(b <= a for a, b in zip(lrs, lrs[1:]))
    cfg.rewarm_peak = 1e-4
    assert abs(_lr_at(start + 1999, cfg, start) - 1e-4) < 1e-12
    assert _lr_at(10, cfg) == _lr_at(10, cfg, 0)  # old runs unchanged


def test_init_from_continues(tmp_path):
    train(_cfg(tmp_path, "p", letters_total=200_000), score_fn=lambda m: {"stub": 1.0})
    parent = tmp_path / "runs" / "p" / "last.pt"
    st = torch.load(parent, weights_only=False)
    cfg = _cfg(tmp_path, "c", letters_total=400_000, init_from=str(parent))
    train(cfg, score_fn=lambda m: {"stub": 1.0})
    L = _lines(tmp_path, "c")
    tr = [x for x in L if x["kind"] == "train"]
    assert tr[0]["letters"] > st["letters"] and tr[0]["step"] == st["step"] + 1
    assert tr[0]["lr"] < 2.5e-4  # one step into a 10-step warm-up from the floor (1e-4), far below the peak
    assert abs(tr[-1]["lr"] - 1e-4) < 2.5e-5  # near the floor (0.1 x lr): batches run over 2000 letters, so the run ends a few steps early
    c = json.loads((tmp_path / "runs" / "c" / "config.json").read_text())
    assert c["sched_start"] == st["step"]
    last = torch.load(tmp_path / "runs" / "c" / "last.pt", weights_only=False)
    assert last["sched_start"] == st["step"] and last["letters"] >= 400_000
    p_lines = _lines(tmp_path, "p")  # the parent run is untouched
    assert max(x["letters"] for x in p_lines) == st["letters"]


def test_init_from_resume_keeps_schedule(tmp_path):
    train(_cfg(tmp_path, "p2", letters_total=200_000), score_fn=lambda m: {"stub": 1.0})
    parent = str(tmp_path / "runs" / "p2" / "last.pt")
    start = torch.load(parent, weights_only=False)["step"]
    train(_cfg(tmp_path, "c2", letters_total=300_000, init_from=parent, ckpt_every=50_000), score_fn=lambda m: {"stub": 1.0})
    train(_cfg(tmp_path, "c2", letters_total=400_000, init_from=parent, resume=True), score_fn=lambda m: {"stub": 1.0})
    last = torch.load(tmp_path / "runs" / "c2" / "last.pt", weights_only=False)
    assert last["sched_start"] == start
    tl = [x["letters"] for x in _lines(tmp_path, "c2") if x["kind"] == "ckpt"]
    assert tl == sorted(tl) and len(tl) == len(set(tl))
