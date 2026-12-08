"""Scoreboard runner: S1 perplexity, S2 helix/strand/coil probe, S3 contact precision."""
from __future__ import annotations

import os

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")

import numpy as np
import torch

from looptf.protein.contacts import (attention_features, contact_precision, fit_contact_reader,
                                     load_proteinnet)
from looptf.protein.data import MAX_LEN, encode, read_fasta
from looptf.protein.score import SS_CODE, embed_layers, load_ss, perplexity, ss_probe

HELDOUT = "data/protein/heldout/heldout.fasta"
N_FIT_PROTEINS = 20


class Scoreboard:
    def __init__(self, quick: bool, device: str, root: str = "."):
        self.quick, self.device = quick, device
        seqs = [s for _, s in read_fasta(os.path.join(root, HELDOUT))]
        self.heldout = seqs[:2000] if quick else seqs
        self.n_fit = 50_000 if quick else 200_000
        # S2 data. Embed only as many training proteins as the probe can use (1.2 x n_fit letters).
        tr_seqs, tr_labs = load_ss("train")
        order = np.random.default_rng(0).permutation(len(tr_seqs))
        if True:  # embed only the proteins the probe can use (all-train would need ~50 GB of RAM for 35M)
            keep, tot = [], 0
            for i in order:
                keep.append(int(i))
                tot += len(tr_seqs[i])
                if tot >= int(1.2 * self.n_fit):
                    break
            order = keep
        self.ss_train_seqs = [tr_seqs[i] for i in order]
        self.ss_train_y = self._codes([tr_labs[i] for i in order])
        te_seqs, te_labs = load_ss("cb513")
        self.ss_test_seqs, self.ss_test_y = te_seqs, self._codes(te_labs)
        # S3 data. Fit proteins come from valid (fixed, seed 0); the rest of valid plus test are scored.
        valid, test = load_proteinnet("valid"), load_proteinnet("test")
        ok = [i for i, p in enumerate(valid) if 5 <= len(p["seq"]) <= MAX_LEN]
        fit_idx = set(np.random.default_rng(0).choice(ok, size=min(N_FIT_PROTEINS, len(ok)), replace=False).tolist())
        self.fit_prots = [valid[i] for i in sorted(fit_idx)]
        scored = [p for i, p in enumerate(valid) if i not in fit_idx] + test
        self.scored_prots = scored[:100] if quick else scored

    @staticmethod
    def _codes(labs: list[str]) -> np.ndarray:
        return np.concatenate([np.array([SS_CODE[c] for c in s], dtype=np.int64) for s in labs])

    def _features(self, model, prot):
        ids = torch.from_numpy(np.concatenate([[0], encode(prot["seq"]), [2]]).astype(np.int64))[None].to(self.device)
        with torch.no_grad():
            attn = model(ids, need_attn=True).attn
            f = attention_features(ids, attn)
        return f.float().cpu()

    def score(self, model) -> dict:
        was_training = model.training
        model.to(self.device)
        model.eval()
        out: dict = {}
        out["ppl"] = perplexity(model, self.heldout, self.device)["ppl"]
        # S2
        n_hidden = len(model.blocks) * model.cfg.n_loops + 1
        use = [n_hidden - 1] if self.quick else list(range(n_hidden))
        trX = embed_layers(model, self.ss_train_seqs, self.device, layers=use)
        teX = embed_layers(model, self.ss_test_seqs, self.device, layers=use)
        res = [ss_probe(a, self.ss_train_y, b, self.ss_test_y, n_fit=self.n_fit) for a, b in zip(trX, teX)]
        best = int(np.argmax([r["q3"] for r in res]))
        out["ss_q3"] = res[best]["q3"]
        for c in "HEC":
            out[f"ss_recall_{c}"] = res[best][f"recall_{c}"]
        out["ss_layer"] = use[best]
        if not self.quick:
            out["ss_q3_by_layer"] = [r["q3"] for r in res]
            out["ss_best_layer"] = use[best]
        del trX, teX
        # S3
        reader = fit_contact_reader([self._features(model, p) for p in self.fit_prots],
                                    [p["contacts"] for p in self.fit_prots], [p["valid"] for p in self.fit_prots])
        acc = {"short": [], "medium": [], "long": []}
        n, skipped = 0, 0
        for p in self.scored_prots:
            L = len(p["seq"])
            if L < 5 or L > MAX_LEN:
                skipped += 1
                continue
            r = contact_precision(reader, [self._features(model, p)], [p["contacts"]], [p["valid"]])
            skipped += r["n_skipped"]
            n += r["n_proteins"] - r["n_skipped"]
            for k in acc:
                v = r[f"p_l5_{k}"]
                if not np.isnan(v):
                    acc[k].append(v)
        for k, a in acc.items():
            out[f"contact_l5_{k}"] = float(np.mean(a)) if a else float("nan")
        out["contact_n"] = n
        out["contact_n_skipped"] = skipped
        model.train(was_training)
        return out
