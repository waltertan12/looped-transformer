"""FlexAttention vs current masked SDPA, attention only (PD-005). nice -n 10 .venv/bin/python -I scripts/protein_attn_flex_bench.py"""
import sys, time, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/mnt/data/walter/loop-transformer/src")
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
from looptf.protein.data import TokenStore, sample_batch
from looptf.protein.train import split_microbatches
dev="cuda"; H, D = 20, 16
store = TokenStore("/mnt/data/walter/loop-transformer/data/protein/uniref50/train")
toks, _ = sample_batch(store, np.random.default_rng(0), 250_000)
chunks = list(split_microbatches(toks, 65_536))
flex = torch.compile(flex_attention, dynamic=False)
def bench(fn, n=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter()-t)/n*1000
sets=[]
for idx, w in chunks:
    rows = toks[idx, :w]; B = rows.shape[0]
    lens = (rows != 1).sum(1).to(dev)
    q,k,v = (torch.randn(B,H,w,D,device=dev,dtype=torch.bfloat16,requires_grad=True) for _ in range(3))
    real = (rows != 1).to(dev)
    bias = torch.zeros(B,1,1,w,dtype=torch.bfloat16,device=dev).masked_fill(~real[:,None,None,:], torch.finfo(torch.bfloat16).min)
    def mask_mod(b, h, qi, ki, lens=lens): return ki < lens[b]
    bm = create_block_mask(mask_mod, B, None, w, w, device=dev)
    sets.append((q,k,v,bias,bm,lens))
def run_sdpa():
    for q,k,v,bias,_,_ in sets: F.scaled_dot_product_attention(q,k,v,attn_mask=bias,scale=1.0).sum().backward()
def run_flex():
    for q,k,v,_,bm,_ in sets: flex(q,k,v,block_mask=bm,scale=1.0).sum().backward()
print(f"current masked SDPA: {bench(run_sdpa):.1f} ms")
print(f"FlexAttention with padding mask (compiled): {bench(run_flex):.1f} ms")
q,k,v,bias,bm,lens = sets[2]
ref = F.scaled_dot_product_attention(q,k,v,attn_mask=bias,scale=1.0)
out = flex(q,k,v,block_mask=bm,scale=1.0)
err = max((out[i,:,:L]-ref[i,:,:L]).abs().max().item() for i,L in enumerate(lens.tolist()))
print(f"max abs difference on real letters: {err:.2e}")
