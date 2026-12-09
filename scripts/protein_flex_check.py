"""PD-005 FlexAttention checks (tests 1-5 and 8-alone of docs/protein/plans/specs/2026-12-09-flex-attention.md).

nice -n 10 .venv/bin/python -I scripts/protein_flex_check.py [--steps 300]
Writes results/protein/flex_check.json. GPU only, about 10 minutes.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looptf.protein.data import TokenStore, sample_batch  # noqa: E402
from looptf.protein.model import ProteinConfig, ProteinLM  # noqa: E402
from looptf.protein.train import accumulate_grads, mask_tokens  # noqa: E402

SHAPES = {"deep6x1": (6, 1), "shallow3x1": (3, 1), "looped3x2": (3, 2)}
dev = torch.device("cuda")


def grads_for(model, attn, inp, tgt, amp):
    model.cfg.attn = attn
    model.zero_grad(set_to_none=True)
    loss, _ = accumulate_grads(model, inp, tgt, 65_536, dev, amp)
    return loss, {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}


def rel_err(a, b):
    """Per-parameter relative error |a-b|/|b|, summarized."""
    errs = [((a[n] - b[n]).norm() / b[n].norm().clamp_min(1e-12)).item() for n in b]
    return {"max": max(errs), "median": float(np.median(errs))}


def equivalence(shape, inp, tgt):
    nb, nl = SHAPES[shape]
    torch.manual_seed(0)
    model = ProteinLM(ProteinConfig(n_blocks=nb, n_loops=nl)).to(dev)
    # trained-like weights are not needed: random init exercises every op; use real proteins for lengths
    ref_loss, ref = grads_for(model, "sdpa", inp, tgt, amp=False)  # fp32 reference, explicit mask
    sdpa_loss, sdpa = grads_for(model, "sdpa", inp, tgt, amp=True)
    flex_loss, flex = grads_for(model, "flex", inp, tgt, amp=True)
    bad = any(not torch.isfinite(g).all() for g in flex.values())
    return {"loss_fp32": ref_loss, "loss_sdpa_bf16": sdpa_loss, "loss_flex_bf16": flex_loss,
            "grad_err_sdpa_vs_fp32": rel_err(sdpa, ref), "grad_err_flex_vs_fp32": rel_err(flex, ref),
            "grad_err_flex_vs_sdpa": rel_err(flex, sdpa), "nan_or_inf": bad}


def odd_lengths_batch():
    """Rows of length 2 (just start/end), 50, 127, 128, 129, 300 and 1024 tokens, mixed in one batch."""
    g = torch.Generator().manual_seed(1)
    rows = []
    for L in [2, 50, 127, 128, 129, 300, 1024, 1024]:
        r = torch.full((1024,), 1, dtype=torch.long)
        r[0], r[L - 1] = 0, 2
        if L > 2:
            r[1:L - 1] = torch.randint(4, 24, (L - 2,), generator=g)
        rows.append(r)
    toks = torch.stack(rows)
    inp, tgt = mask_tokens(toks, g)
    tgt[:, 1] = torch.where(toks[:, 1] >= 4, toks[:, 1], tgt[:, 1])  # make sure short rows have a target too
    return inp, tgt


def speed(attn, store, steps):
    torch.manual_seed(0)
    model = ProteinLM(ProteinConfig(attn=attn)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rng, gen = np.random.default_rng(5), torch.Generator().manual_seed(5)
    times, letters = [], []
    for _ in range(steps):
        toks, n = sample_batch(store, rng, 250_000)
        inp, tgt = mask_tokens(toks, gen)
        torch.cuda.synchronize(); t = time.perf_counter()
        accumulate_grads(model, inp, tgt, 65_536, dev, True)
        opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); times.append(time.perf_counter() - t); letters.append(n)
    late = times[20:]
    return {"first_steps_s": [round(x, 2) for x in times[:5]], "median_step_ms": 1000 * float(np.median(late)),
            "max_step_after_20_s": max(late), "slow_steps_after_20": int(sum(x > 3 * np.median(late) for x in late)),
            "letters_per_s": float(sum(letters[20:]) / sum(late)),
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args()
    import torch._dynamo.utils as du
    store = TokenStore(str(ROOT / "data/protein/uniref50/train"))
    toks, _ = sample_batch(store, np.random.default_rng(0), 250_000)
    inp, tgt = mask_tokens(toks, torch.Generator().manual_seed(0))
    out = {"equivalence": {}, "odd_lengths": {}}
    for shape in SHAPES:
        out["equivalence"][shape] = equivalence(shape, inp, tgt)
        print(shape, json.dumps(out["equivalence"][shape]), flush=True)
    oi, ot = odd_lengths_batch()
    out["odd_lengths"] = equivalence("deep6x1", oi, ot)
    print("odd", json.dumps(out["odd_lengths"]), flush=True)
    out["speed"] = {}
    for attn in ["sdpa", "flex"]:
        torch.cuda.reset_peak_memory_stats()
        out["speed"][attn] = speed(attn, store, a.steps)
        print(attn, json.dumps(out["speed"][attn]), flush=True)
    out["dynamo_counters"] = {k: dict(v) for k, v in du.counters.items() if k in ("stats", "recompiles")}
    path = ROOT / "results/protein/flex_check.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
