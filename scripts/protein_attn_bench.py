"""Small GPU test (PD-005): can attention use FlashAttention, and what would it buy?

1. Which SDPA backends accept our current call (float bias mask for padding), on real micro-batches.
2. Attention-only timing: masked (current), unmasked (flash allowed, but attends to padding: timing only),
   and jagged nested tensors (no padding at all, flash-capable), with an output check against masked.
3. Whole training step (forward + backward, deep 6x1, one real 250k-letter batch): current vs attention
   without mask (upper bound of what a faster attention kernel alone can give).
No training, no files written except the printed report. A few minutes of GPU.

  nice -n 10 .venv/bin/python scripts/protein_attn_bench.py
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from looptf.protein import model as M  # noqa: E402
from looptf.protein.data import TokenStore, sample_batch  # noqa: E402
from looptf.protein.train import mask_tokens, split_microbatches  # noqa: E402

dev = "cuda"
torch.manual_seed(0)
store = TokenStore(ROOT / "data/protein/uniref50/train")
toks, _ = sample_batch(store, np.random.default_rng(0), 250_000)
chunks = list(split_microbatches(toks, 65_536))
pad_frac = 1 - (toks != 1).sum().item() / sum(len(i) * w for i, w in chunks)
print(f"batch: {toks.shape[0]} proteins, {len(chunks)} micro-batches, padding {pad_frac:.1%}")
H, D = 20, 16


def bench(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def qkv_for(idx, w):
    rows = toks[idx, :w]
    lengths = (rows != 1).sum(1)
    B = rows.shape[0]
    q, k, v = (torch.randn(B, H, w, D, device=dev, dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
    real = (rows != 1).to(dev)
    bias = torch.zeros(B, 1, 1, w, dtype=torch.bfloat16, device=dev).masked_fill(~real[:, None, None, :], torch.finfo(torch.bfloat16).min)
    return q, k, v, bias, lengths


# 1. backends that accept the current call
print("\n1. Which attention kernels accept our current call (bias mask)?")
idx, w = chunks[len(chunks) // 2]
q, k, v, bias, lengths = qkv_for(idx, w)
for name, be in [("flash", SDPBackend.FLASH_ATTENTION), ("cudnn", SDPBackend.CUDNN_ATTENTION),
                 ("efficient", SDPBackend.EFFICIENT_ATTENTION), ("math", SDPBackend.MATH)]:
    for label, mask in [("with mask", bias), ("no mask", None)]:
        try:
            with sdpa_kernel([be]):
                F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
            ok = "works"
        except RuntimeError as e:
            ok = "refused (" + str(e).split("\n")[0][:70] + ")"
        print(f"   {name:9s} {label:9s}: {ok}")

# 2. attention-only timing over all micro-batches of the batch, forward + backward
print("\n2. Attention only, forward + backward over the whole 250k-letter batch (ms):")
sets = [qkv_for(i, w) for i, w in chunks]


def run_masked():
    for q, k, v, bias, _ in sets:
        F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=1.0).sum().backward()


def run_nomask():
    for q, k, v, _, _ in sets:
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            F.scaled_dot_product_attention(q, k, v, scale=1.0).sum().backward()


jag = []
for q, k, v, _, lengths in sets:
    def nest(x, lengths=lengths):
        return torch.nested.nested_tensor([x[i, :, :L].transpose(0, 1).detach() for i, L in enumerate(lengths.tolist())],
                                          layout=torch.jagged, requires_grad=True).transpose(1, 2)
    jag.append((nest(q), nest(k), nest(v)))


def run_jagged():
    for q, k, v in jag:
        out = F.scaled_dot_product_attention(q, k, v, scale=1.0)
        out.values().sum().backward()


print(f"   current (mask): {bench(run_masked):7.1f}")
print(f"   no mask, flash (timing only, attends to padding): {bench(run_nomask):7.1f}")
try:
    print(f"   jagged nested tensors (no padding): {bench(run_jagged):7.1f}")
    # output check: jagged vs masked on the real positions, one micro-batch
    q, k, v, bias, lengths = sets[len(sets) // 2]
    qj, kj, vj = jag[len(sets) // 2]
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=1.0)
    out = F.scaled_dot_product_attention(qj, kj, vj, scale=1.0).transpose(1, 2)
    err = max((out[i].float() - ref[i, :, :L].transpose(0, 1).float()).abs().max().item() for i, L in enumerate(lengths.tolist()))
    print(f"   jagged vs masked, max abs difference on real letters: {err:.2e} (bf16 rounding is about 1e-2)")
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        F.scaled_dot_product_attention(qj, kj, vj, scale=1.0)
    print("   jagged runs with flash forced: yes")
except Exception as e:  # noqa: BLE001
    print(f"   jagged nested tensors: failed ({str(e).splitlines()[0][:100]})")

# 3. whole step, deep model
print("\n3. Whole training step, deep 6x1, forward + backward, one 250k batch (ms):")
model = M.ProteinLM(M.ProteinConfig()).to(dev)
M.init_weights(model)
gen = torch.Generator().manual_seed(0)
inp, tgt = mask_tokens(toks, gen)


def step():
    for idx, w in chunks:
        x, y = inp[idx, :w].to(dev), tgt[idx, :w].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x).logits
        F.cross_entropy(logits.float().view(-1, logits.shape[-1]), y.view(-1), ignore_index=-100).backward()
    model.zero_grad(set_to_none=True)


t_cur = bench(step, n=5)
orig = F.scaled_dot_product_attention
M.F.scaled_dot_product_attention = lambda q, k, v, attn_mask=None, scale=None: orig(q, k, v, scale=scale)
t_nomask = bench(step, n=5)
M.F.scaled_dot_product_attention = orig
print(f"   current: {t_cur:.0f}   attention without mask: {t_nomask:.0f}   speedup ceiling from the attention kernel alone: {t_cur / t_nomask:.2f}x")
print(f"   letters/s for one run alone: current about {250_000 / t_cur * 1000:,.0f}")
