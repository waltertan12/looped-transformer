"""ESM-2-compatible protein language model with optional loops (weight-shared passes)."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class ProteinConfig:
    n_blocks: int = 6
    n_loops: int = 1
    d_model: int = 320
    n_heads: int = 20
    d_ff: int = 1280
    vocab_size: int = 33
    token_dropout: bool = True
    mask_id: int = 32
    pad_id: int = 1
    eos_id: int = 2
    ln_eps: float = 1e-5
    attn: str = "sdpa"  # "sdpa" (masked scaled_dot_product_attention) or "flex" (FlexAttention, PD-005)


@dataclass
class ProteinOut:
    logits: Tensor
    hidden: list
    attn: list | None


def esm_gelu(x: Tensor) -> Tensor:
    # ESM's own GELU, not F.gelu (the HF source says F.gelu is subtly wrong for ESM)
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


_flex_fn = None


def flex_attn(q: Tensor, k: Tensor, v: Tensor, block_mask) -> Tensor:
    """Compiled FlexAttention. dynamic=True so changing micro-batch rows and widths do not recompile
    every step (static shapes hit the recompile limit and fall back to the slow unfused path)."""
    global _flex_fn
    if _flex_fn is None:
        from torch.nn.attention.flex_attention import flex_attention
        _flex_fn = torch.compile(flex_attention, dynamic=True)
    return _flex_fn(q, k, v, block_mask=block_mask, scale=1.0)


def padding_block_mask(real: Tensor):
    """BlockMask for right-padded rows: a query may attend to key j of row b only if j < length of row b."""
    from torch.nn.attention.flex_attention import create_block_mask
    lens = real.sum(1)
    B, T = real.shape

    def mask_mod(b, h, q_idx, kv_idx):
        return kv_idx < lens[b]

    return create_block_mask(mask_mod, B, None, T, T, device=real.device)


def rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Block(nn.Module):
    def __init__(self, cfg: ProteinConfig):
        super().__init__()
        d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = d // cfg.n_heads
        self.ln1 = nn.LayerNorm(d, eps=cfg.ln_eps)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d, eps=cfg.ln_eps)
        self.w1 = nn.Linear(d, cfg.d_ff)
        self.w2 = nn.Linear(cfg.d_ff, d)

    def forward(self, h, cos, sin, bias, need_attn):
        B, T, _ = h.shape
        x = self.ln1(h)
        shape = (B, T, self.n_heads, self.head_dim)
        q = self.q(x).view(shape).transpose(1, 2)
        k = self.k(x).view(shape).transpose(1, 2)
        v = self.v(x).view(shape).transpose(1, 2)
        q = q * self.head_dim**-0.5  # scale BEFORE rotary, as ESM does
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        if need_attn:
            p = torch.softmax(q @ k.transpose(-1, -2) + bias, dim=-1)
            ctx = p @ v
        elif not torch.is_tensor(bias):  # a FlexAttention BlockMask
            p = None
            ctx = flex_attn(q, k, v, bias)
        else:
            p = None
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=1.0)
        h = h + self.o(ctx.transpose(1, 2).reshape(B, T, -1))
        h = h + self.w2(esm_gelu(self.w1(self.ln2(h))))
        return h, p


class ProteinLM(nn.Module):
    def __init__(self, cfg: ProteinConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.embed = nn.Embedding(cfg.vocab_size, d, padding_idx=cfg.pad_id)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_blocks)])
        self.ln_after = nn.LayerNorm(d, eps=cfg.ln_eps)
        self.head_dense = nn.Linear(d, d)
        self.head_ln = nn.LayerNorm(d, eps=cfg.ln_eps)
        self.decoder = nn.Linear(d, cfg.vocab_size, bias=False)
        self.decoder.weight = self.embed.weight  # tied
        self.head_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        hd = d // cfg.n_heads
        inv_freq = 1.0 / (10000 ** (torch.arange(0, hd, 2, dtype=torch.float) / hd))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def num_params(self) -> int:
        seen, n = set(), 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                n += p.numel()
        return n

    def forward(self, tokens: Tensor, need_attn: bool = False) -> ProteinOut:
        cfg = self.cfg
        B, T = tokens.shape
        real = tokens != cfg.pad_id
        h = self.embed(tokens)
        if cfg.token_dropout:
            is_mask = tokens == cfg.mask_id
            h = h.masked_fill(is_mask.unsqueeze(-1), 0.0)
            ratio_obs = is_mask.sum(-1).float() / real.sum(-1).float()
            h = h * (1 - 0.15 * 0.8) / (1 - ratio_obs)[:, None, None]
        h = h * real.unsqueeze(-1)
        pos = torch.arange(T, device=tokens.device).float()
        freqs = pos[:, None] * self.inv_freq.to(tokens.device)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(h.dtype)[None, None]
        sin = emb.sin().to(h.dtype)[None, None]
        if cfg.attn == "flex" and not need_attn and h.is_cuda:
            bias = padding_block_mask(real)
        else:  # the explicit-table path is kept for eval readers that need attention maps
            bias = torch.zeros(B, 1, 1, T, dtype=h.dtype, device=tokens.device)
            bias = bias.masked_fill(~real[:, None, None, :], torch.finfo(h.dtype).min)
        hidden = [h]
        attn = [] if need_attn else None
        for _ in range(cfg.n_loops):
            for blk in self.blocks:
                h, p = blk(h, cos, sin, bias, need_attn)
                if need_attn:
                    attn.append(p)
                # hidden entries are raw block outputs, except the last which gets the final LN
                hidden.append(h)
        h = self.ln_after(h)
        hidden[-1] = h
        x = esm_gelu(self.head_dense(h))
        logits = self.decoder(self.head_ln(x)) + self.head_bias
        return ProteinOut(logits=logits, hidden=hidden, attn=attn)


def load_esm2(name: str) -> ProteinLM:
    os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")
    from transformers import EsmForMaskedLM

    hf = EsmForMaskedLM.from_pretrained(name, dtype=torch.float32)
    c = hf.config
    cfg = ProteinConfig(
        n_blocks=c.num_hidden_layers, n_loops=1, d_model=c.hidden_size, n_heads=c.num_attention_heads,
        d_ff=c.intermediate_size, vocab_size=c.vocab_size, token_dropout=c.token_dropout,
        mask_id=c.mask_token_id, pad_id=c.pad_token_id, ln_eps=c.layer_norm_eps,
    )
    m = ProteinLM(cfg)
    sd = hf.state_dict()
    new = {"embed.weight": sd["esm.embeddings.word_embeddings.weight"],
           "ln_after.weight": sd["esm.encoder.emb_layer_norm_after.weight"],
           "ln_after.bias": sd["esm.encoder.emb_layer_norm_after.bias"],
           "head_dense.weight": sd["lm_head.dense.weight"], "head_dense.bias": sd["lm_head.dense.bias"],
           "head_ln.weight": sd["lm_head.layer_norm.weight"], "head_ln.bias": sd["lm_head.layer_norm.bias"],
           "head_bias": sd["lm_head.bias"]}
    pairs = {"q": "attention.self.query", "k": "attention.self.key", "v": "attention.self.value",
             "o": "attention.output.dense", "ln1": "attention.LayerNorm", "w1": "intermediate.dense",
             "w2": "output.dense", "ln2": "LayerNorm"}
    for i in range(cfg.n_blocks):
        for ours, theirs in pairs.items():
            for s in ("weight", "bias"):
                new[f"blocks.{i}.{ours}.{s}"] = sd[f"esm.encoder.layer.{i}.{theirs}.{s}"]
    # decoder.weight is tied to embed.weight and appears in our state_dict too
    new["decoder.weight"] = sd["esm.embeddings.word_embeddings.weight"]
    m.load_state_dict(new, strict=True)
    # The ESM-2 checkpoint stores rotary inv_freq in low precision (e.g. 0.31616 instead of 0.31623).
    # HF uses the stored values, so we copy them too. Computing them fresh gives errors near 4e-3 in cos/sin.
    m.inv_freq.copy_(hf.esm.rotary_embeddings.inv_freq.to(m.inv_freq.dtype))
    return m


def init_weights(model: ProteinLM) -> None:
    """Small-init for a fresh run: weights N(0, 0.02), biases 0, LayerNorm 1/0, pad row 0."""
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        model.head_bias.zero_()
        model.embed.weight[model.cfg.pad_id].zero_()
