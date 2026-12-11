"""Training loop for ProteinLM: masked-letter loss, checkpoints, metrics.jsonl, resume."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")

import numpy as np
import torch
import torch.nn.functional as F

from looptf.protein.data import TokenStore, sample_batch
from looptf.protein.model import ProteinConfig, ProteinLM, init_weights

MASK_ID = 32


@dataclass
class TrainConfig:
    run: str
    out_root: str = "results/protein/runs"
    data: str = "data/protein/uniref50/train"
    n_blocks: int = 6
    n_loops: int = 1
    d_model: int = 320
    n_heads: int = 20
    d_ff: int = 1280
    letters_total: int = 10_000_000_000
    hours: float = 8.0
    letters_per_batch: int = 250_000
    lr: float = 4e-4
    warmup_steps: int = 2000
    weight_decay: float = 0.01
    ckpt_every: int = 250_000_000
    seed: int = 0
    resume: bool = False
    device: str = "cuda"
    micro_tokens: int = 65_536  # padded tokens per forward pass (rows x width); length-sorted chunks
    attn: str = "sdpa"  # "flex" = FlexAttention (PD-005, faster, same math); eval always uses sdpa
    # Continued training with a fresh warm-up (strategy A, PD-010). Start a NEW run from this checkpoint:
    # weights, optimizer moments, random state, step and letters are loaded. The rate then warms up over
    # warmup_steps from the floor (0.1 x lr) to rewarm_peak, and falls linearly to the floor at letters_total.
    init_from: str = ""
    rewarm_peak: float = 0.0  # 0 = the rate a from-scratch schedule of letters_total has at the start point


def mask_tokens(tokens: torch.Tensor, gen: torch.Generator, rate: float = 0.15):
    """BERT-style masking on letter positions (ids 4-31). Returns (inputs, targets), targets -100 where unselected."""
    letter = (tokens >= 4) & (tokens <= 31)
    sel = (torch.rand(tokens.shape, generator=gen) < rate) & letter
    r = torch.rand(tokens.shape, generator=gen)
    rand_letters = torch.randint(4, 24, tokens.shape, generator=gen)
    inputs = tokens.clone()
    inputs[sel & (r < 0.8)] = MASK_ID
    swap = sel & (r >= 0.8) & (r < 0.9)
    inputs[swap] = rand_letters[swap]
    targets = torch.where(sel, tokens, torch.full_like(tokens, -100))
    return inputs, targets


def split_microbatches(tokens: torch.Tensor, micro_tokens: int, pad_id: int = 1):
    """Sort rows by length (longest first). Yield (row_index, width) chunks with rows * width <= micro_tokens
    (a single row wider than micro_tokens gets its own chunk). Each chunk is padded only to its own longest row."""
    lengths = (tokens != pad_id).sum(1)
    order = torch.argsort(lengths, descending=True, stable=True)
    i, n = 0, tokens.shape[0]
    while i < n:
        width = int(lengths[order[i]])
        rows = max(1, micro_tokens // width)
        yield order[i:i + rows], width
        i += rows


def accumulate_grads(model, inp, tgt, micro_tokens: int, dev, amp: bool = False, pad_id: int = 1):
    """Backward over length-sorted micro-batches. Loss is divided by the masked letters of the whole batch,
    so the summed gradient equals the gradient of one pass over the full batch. Returns (loss, padded_tokens)."""
    n_sel = (tgt != -100).sum().item()
    loss_sum, padded = 0.0, 0
    for idx, w in split_microbatches(inp, micro_tokens, pad_id):
        x, y = inp[idx, :w].to(dev), tgt[idx, :w].to(dev)
        padded += x.numel()
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x).logits
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1),
                             ignore_index=-100, reduction="sum") / max(1, n_sel)
        ce.backward()
        loss_sum += ce.item()
    return loss_sum, padded


def _lr_at(step: int, cfg: TrainConfig, start: int = 0) -> float:
    """start = 0: warm up from zero, then fall linearly to 0.1 x lr at letters_total.
    start > 0 (continued run): warm up from 0.1 x lr to the peak over warmup_steps after start, then fall
    linearly to 0.1 x lr at letters_total."""
    total = max(1, cfg.letters_total // cfg.letters_per_batch)
    if start > 0:
        floor = 0.1 * cfg.lr
        peak = cfg.rewarm_peak or _lr_at(start, cfg)
        k = step - start
        if k < cfg.warmup_steps:
            return floor + (peak - floor) * (k + 1) / cfg.warmup_steps
        frac = min(1.0, (k - cfg.warmup_steps) / max(1, total - start - cfg.warmup_steps))
        return peak + (floor - peak) * frac
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    frac = min(1.0, (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps))
    return cfg.lr * (1.0 - 0.9 * frac)


def _make_optimizer(model: ProteinLM, cfg: TrainConfig):
    decay, no_decay = [], []
    for n, p in model.named_parameters():  # tied weight appears once
        (no_decay if p.ndim < 2 or n == "embed.weight" else decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=(0.9, 0.98), eps=1e-8)


def _trim_metrics(path: Path, letters: int) -> None:
    """Drop lines written after the checkpoint we resume from (a crash may leave them)."""
    if not path.exists():
        return
    keep = []
    for line in path.read_text().splitlines():
        if line.strip() and json.loads(line)["letters"] <= letters:
            keep.append(line)
    path.write_text("".join(k + "\n" for k in keep))


def train(cfg: TrainConfig, score_fn: Callable[[ProteinLM], dict] | None) -> None:
    run_dir = Path(cfg.out_root) / cfg.run
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(cfg.device)
    store = TokenStore(cfg.data)
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    mcfg = ProteinConfig(n_blocks=cfg.n_blocks, n_loops=cfg.n_loops, d_model=cfg.d_model,
                         n_heads=cfg.n_heads, d_ff=cfg.d_ff, attn=cfg.attn)
    model = ProteinLM(mcfg)
    opt = _make_optimizer(model, cfg)
    step, letters, elapsed_prev, start = 0, 0, 0.0, 0
    metrics_path = run_dir / "metrics.jsonl"
    resuming = cfg.resume and (run_dir / "last.pt").exists()
    if resuming or cfg.init_from:
        st = torch.load(run_dir / "last.pt" if resuming else cfg.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        step, letters, elapsed_prev = st["step"], st["letters"], st.get("elapsed", 0.0)
        rng.bit_generator.state = st["np_rng"]
        gen.set_state(st["torch_rng"])
        start = st.get("sched_start", 0) if resuming else step
        if cfg.init_from and start == 0:
            raise ValueError("init_from needs a checkpoint with step > 0")
    if resuming:
        _trim_metrics(metrics_path, letters)
    elif cfg.init_from:
        (run_dir / "config.json").write_text(json.dumps({**asdict(cfg), "sched_start": start}, indent=1))
        metrics_path.write_text("")
    else:
        init_weights(model)
        (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
        metrics_path.write_text("")
    model.to(dev)
    for s in opt.state.values():
        for k, v in s.items():
            if torch.is_tensor(v):
                s[k] = v.to(dev)
    model.train()

    ckpt_letters = letters if step > 0 else -1  # letters at the last checkpoint line
    next_ckpt = (letters // cfg.ckpt_every + 1) * cfg.ckpt_every
    t0 = time.time()
    t_log, letters_log = t0, letters
    amp = dev.type == "cuda"
    mf = open(metrics_path, "a")

    def elapsed() -> float:
        return elapsed_prev + time.time() - t0

    def write(obj):
        mf.write(json.dumps(obj) + "\n")
        mf.flush()

    def checkpoint():
        nonlocal ckpt_letters
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step, "letters": letters,
                 "elapsed": elapsed(), "np_rng": rng.bit_generator.state, "torch_rng": gen.get_state(),
                 "cfg": asdict(cfg), "sched_start": start}
        torch.save(state, run_dir / f"ckpt_{letters:012d}.pt")
        torch.save(state, run_dir / "last.pt")
        extra = {}
        if score_fn is not None:
            model.eval()
            with torch.no_grad():
                extra = score_fn(model)
            model.train()
        write({"kind": "ckpt", "step": step, "letters": letters, "time": elapsed(), **extra})
        ckpt_letters = letters

    while letters < cfg.letters_total and elapsed() < cfg.hours * 3600:
        toks, n = sample_batch(store, rng, cfg.letters_per_batch)
        inp, tgt = mask_tokens(toks, gen)
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, cfg, start)
        loss_sum, padded = accumulate_grads(model, inp, tgt, cfg.micro_tokens, dev, amp)
        pad_frac = 1.0 - (toks != 1).sum().item() / padded
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        letters += n
        done = letters >= cfg.letters_total or elapsed() >= cfg.hours * 3600
        if step % 100 == 0 or step == 1 or done:  # also first and last step, so short runs have a curve
            now = time.time()
            write({"kind": "train", "step": step, "letters": letters, "loss": loss_sum, "lr": _lr_at(step, cfg, start),
                   "letters_per_s": (letters - letters_log) / max(1e-9, now - t_log), "time": elapsed(), "pad_frac": pad_frac})
            t_log, letters_log = now, letters
        if letters >= next_ckpt:
            checkpoint()
            next_ckpt += cfg.ckpt_every
    if ckpt_letters != letters:
        checkpoint()
    mf.close()
