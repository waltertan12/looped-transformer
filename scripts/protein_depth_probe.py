"""Two eval-only checks on the P2b checkpoints (no training).

Check 1, score after each block: perplexity and contact precision read after every block (pass 1 and
pass 2 for the looped model). Q3 per block already sits in the full scoreboards (ss_q3_by_layer).
Check 2, where the perplexity gap lives: per-protein perplexity for every model plus ESM-2 35M, so the
held-out proteins can be split by how hard ESM-2 35M finds them.

  nice -n 10 .venv/bin/python scripts/protein_depth_probe.py              # P2b, 2.5B letters
  nice -n 10 .venv/bin/python scripts/protein_depth_probe.py --set e1     # E1, 11.8B letters
Writes results/protein/depth_probe/depth_probe.json (P2b) or depth_probe_e1.json (E1).
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")
os.environ.setdefault("OMP_NUM_THREADS", "12")

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from looptf.protein.contacts import attention_features, contact_precision, fit_contact_reader  # noqa: E402
from looptf.protein.model import esm_gelu, load_esm2  # noqa: E402
from looptf.protein.score import MASK, MASK_FRAC, _autocast, _batches, _pad_batch  # noqa: E402
from looptf.protein.data import MAX_LEN, encode  # noqa: E402
from looptf.protein.scoreboard import Scoreboard  # noqa: E402
from protein_scoreboard import build  # noqa: E402

torch.set_num_threads(12)
DEV = "cuda"
# Three sets: "p2b" (2.5B letters, the original page), "e1" (11.8B letters, one full pass) and "e2" (23.6B, two passes). Pick with --set.
SETS = {
    "p2b": (["p2b-shallow-s0", "p2b-shallow-s1", "p2b-looped-s0", "p2b-looped-s1", "p2b-deep-s0", "p2b-deep-s1"],
            "ckpt_0025*.pt", "depth_probe.json"),
    "e1": (["e1-u90-shallow-s0", "e1-u90-shallow-s1", "e1-u90-looped-s0", "e1-u90-looped-s1", "e1-u90-deep-s0", "e1-u90-deep-s1"],
           "ckpt_0118*.pt", "depth_probe_e1.json"),
    "e2": (["e2-u90-shallow-s0", "e2-u90-shallow-s1", "e2-u90-looped-s0", "e2-u90-looped-s1", "e2-u90-deep-s0", "e2-u90-deep-s1"],
           "ckpt_0236*.pt", "depth_probe_e2.json"),
}
SET = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "p2b"
RUNS, CKPT_GLOB, _out = SETS[SET]
OUT = ROOT / "results/protein/depth_probe" / _out


def head(model, h):
    x = esm_gelu(model.head_dense(h))
    return model.decoder(model.head_ln(x)) + model.head_bias


def per_protein_ce(model, seqs, all_depths: bool, seed: int = 0, batch_letters: int = 64_000):
    """Returns ce[depth][protein] (summed nats) and n[protein]. Same masks as score.perplexity."""
    ids = [encode(s[:MAX_LEN]) for s in seqs]
    masked = []
    for i, x in enumerate(ids):
        L = len(x)
        g = torch.Generator().manual_seed(seed + i)
        k = min(L, max(1, round(MASK_FRAC * L)))
        m = torch.zeros(L, dtype=torch.bool)
        m[torch.randperm(L, generator=g)[:k]] = True
        masked.append(m)
    n_depth = len(model.blocks) * model.cfg.n_loops
    depths = list(range(1, n_depth + 1)) if all_depths else [n_depth]
    ce = {d: np.zeros(len(ids)) for d in depths}
    cnt = np.zeros(len(ids))
    with torch.no_grad(), _autocast(DEV):
        for idx in _batches([len(x) for x in ids], batch_letters):
            tok = _pad_batch([ids[i] for i in idx])
            tgt = tok.clone()
            sel = torch.zeros_like(tok, dtype=torch.bool)
            for r, i in enumerate(idx):
                sel[r, 1 : 1 + len(ids[i])] = masked[i]
            tok[sel] = MASK
            out = model(tok.to(DEV), need_attn=False)
            for d in depths:
                h = out.hidden[d]
                if d < n_depth:  # intermediate entries are raw block outputs: apply the final LayerNorm
                    h = model.ln_after(h)
                logits = head(model, h).float().cpu()
                lp = -F.cross_entropy(logits.transpose(1, 2), tgt, reduction="none")
                lp = (lp * sel).sum(1)
                for r, i in enumerate(idx):
                    ce[d][i] = -float(lp[r])
            for r, i in enumerate(idx):
                cnt[i] = int(sel[r].sum())
    return ce, cnt


def contacts_by_depth(model, sb: Scoreboard):
    """Contact precision with the reader given only the attention maps of the first k blocks."""
    n_depth = len(model.blocks) * model.cfg.n_loops
    H = model.cfg.n_heads

    def feats(p):
        ids = torch.from_numpy(np.concatenate([[0], encode(p["seq"]), [2]]).astype(np.int64))[None].to(DEV)
        with torch.no_grad():
            attn = model(ids, need_attn=True).attn
            return attention_features(ids, attn).float().cpu()

    fit_f = [feats(p) for p in sb.fit_prots]
    readers = {}
    for k in range(1, n_depth + 1):
        readers[k] = fit_contact_reader([f[..., : k * H] for f in fit_f], [p["contacts"] for p in sb.fit_prots],
                                        [p["valid"] for p in sb.fit_prots])
    acc = {k: {"short": [], "medium": [], "long": []} for k in readers}
    for p in sb.scored_prots:
        L = len(p["seq"])
        if L < 5 or L > MAX_LEN:
            continue
        f = feats(p)
        for k, rd in readers.items():
            r = contact_precision(rd, [f[..., : k * H]], [p["contacts"]], [p["valid"]])
            for rng in acc[k]:
                v = r[f"p_l5_{rng}"]
                if not np.isnan(v):
                    acc[k][rng].append(v)
    return {k: {rng: float(np.mean(a)) for rng, a in d.items()} for k, d in acc.items()}


def main():
    t0 = time.time()
    sb = Scoreboard(quick=False, device=DEV, root=str(ROOT))
    seqs = sb.heldout
    res = {"n_proteins": len(seqs), "lengths": [min(len(s), MAX_LEN) for s in seqs], "models": {}}
    for name in RUNS + ["esm2_35m", "esm2_8m"]:
        if name.startswith("esm2"):
            model = load_esm2({"esm2_35m": "facebook/esm2_t12_35M_UR50D", "esm2_8m": "facebook/esm2_t6_8M_UR50D"}[name])
        else:
            ck = sorted(glob.glob(str(ROOT / f"results/protein/runs/{name}/{CKPT_GLOB}")))[-1]
            model = build("ckpt", ck)
        model = model.to(DEV).eval()
        is_ours = not name.startswith("esm2")
        ce, cnt = per_protein_ce(model, seqs, all_depths=is_ours)
        entry = {"ce": {str(d): v.tolist() for d, v in ce.items()}, "n": cnt.tolist(),
                 "ppl_by_depth": {str(d): float(np.exp(v.sum() / cnt.sum())) for d, v in ce.items()}}
        if is_ours:
            entry["contacts_by_depth"] = {str(k): v for k, v in contacts_by_depth(model, sb).items()}
            fs = sorted(glob.glob(str(ROOT / f"results/protein/reference/{name}/full_*.json")))[-1]
            entry["q3_by_depth"] = json.load(open(fs))["ss_q3_by_layer"]
        res["models"][name] = entry
        print(name, {d: round(p, 3) for d, p in entry["ppl_by_depth"].items()},
              entry.get("contacts_by_depth", {}), f"{time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res))
    print(f"-> {OUT} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
