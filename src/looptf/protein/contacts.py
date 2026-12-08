"""Scoreboard S3: contact precision from attention maps (ProteinNet, ESM-style reader)."""
from __future__ import annotations

import io
import os
import pickle

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")

import numpy as np
import torch
from torch import Tensor

REPO = "proteinea/contact_prediction"
_ALLOWED = {
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
}
_printed_shape = False


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")
        return super().find_class(module, name)


def safe_load_pickle(path):
    with open(path, "rb") as f:
        return _SafeUnpickler(io.BytesIO(f.read())).load()


def load_proteinnet(split: str) -> list[dict]:
    """Return [{"id", "seq", "contacts": bool[L,L], "valid": bool[L]}] (contact = distance < 8.0)."""
    global _printed_shape
    assert split in ("train", "valid", "test"), split
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, f"{split}.pickle", repo_type="dataset")
    data = safe_load_pickle(path)
    if isinstance(data, dict):  # tolerate a dict of columns
        keys = list(data.keys())
        data = [{k: data[k][i] for k in keys} for i in range(len(data[keys[0]]))]
    out = []
    for i, item in enumerate(data):
        seq = str(item["primary"])
        xyz = np.asarray(item["tertiary"], dtype=np.float64)
        if not _printed_shape:
            print(f"[proteinnet] first protein tertiary shape {xyz.shape}, L={len(seq)}")
            _printed_shape = True
        if xyz.shape != (len(seq), 3):
            raise ValueError(f"tertiary shape {xyz.shape} is not (L, 3) for L={len(seq)}")
        d = np.sqrt(((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1))
        valid = np.asarray(item["valid_mask"]).astype(bool)
        out.append({"id": str(item.get("id", i)), "seq": seq, "contacts": d < 8.0, "valid": valid})
    return out


def symmetrize(x: Tensor) -> Tensor:
    return x + x.transpose(-1, -2)


def apc(x: Tensor) -> Tensor:
    a1 = x.sum(-1, keepdim=True)
    a2 = x.sum(-2, keepdim=True)
    a12 = x.sum((-1, -2), keepdim=True)
    return x - (a1 * a2) / a12


def attention_features(tokens: Tensor, attn: list, eos_id: int = 2) -> Tensor:
    """tokens [1,T]; attn list of [1,H,T,T]. Returns [L, L, n_maps], same as HF EsmContactPredictionHead."""
    a = torch.stack([m[0] for m in attn], 0)  # [S,H,T,T]
    a = a.reshape(-1, *a.shape[-2:])  # [S*H,T,T]
    eos = (tokens[0] != eos_id).to(a.dtype)
    mask = eos[:, None] * eos[None, :]
    a = a * mask
    a = a[:, 1:-1, 1:-1]
    a = apc(symmetrize(a))
    return a.permute(1, 2, 0).contiguous()


def _pair_sets(valid, L, min_sep):
    v = np.asarray(valid, bool)
    i, j = np.triu_indices(L, k=min_sep)
    keep = v[i] & v[j]
    return i[keep], j[keep]


def fit_contact_reader(feats, labels, valids, min_sep: int = 6):
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    X, y = [], []
    for f, lab, v in zip(feats, labels, valids):
        L = f.shape[0]
        i, j = _pair_sets(v, L, min_sep)
        X.append(f[i, j].float().numpy())
        y.append(np.asarray(lab)[i, j].astype(int))
    X, y = np.concatenate(X), np.concatenate(y)
    clf = LogisticRegression(penalty="l1", C=0.15, solver="liblinear")
    with threadpool_limits(12):
        clf.fit(X, y)
    return clf


def contact_precision(reader, feats, labels, valids) -> dict:
    ranges = {"short": (6, 12), "medium": (12, 24), "long": (24, 10**9)}
    acc = {k: [] for k in ranges}
    skipped = set()
    n_proteins = 0
    for idx, (f, lab, v) in enumerate(zip(feats, labels, valids)):
        L = f.shape[0]
        if L < 5 or L > 1022:
            skipped.add(idx)
            continue
        n_proteins += 1
        lab = np.asarray(lab)
        v = np.asarray(v, bool)
        scores = None
        for name, (lo, hi) in ranges.items():
            ii, jj = np.triu_indices(L, k=lo)
            sep = jj - ii
            keep = (sep < hi) & v[ii] & v[jj]
            ii, jj = ii[keep], jj[keep]
            if len(ii) == 0 or L // 5 < 1:
                skipped.add(idx)
                continue
            if scores is None:
                scores = reader.decision_function(f.reshape(L * L, -1).float().numpy()).reshape(L, L)
            s = scores[ii, jj]
            k = min(L // 5, len(s))
            top = np.argsort(-s, kind="stable")[:k]
            acc[name].append(float(lab[ii[top], jj[top]].mean()))
    out = {f"p_l5_{k}": (float(np.mean(a)) if a else float("nan")) for k, a in acc.items()}
    out["n_proteins"] = n_proteins
    out["n_skipped"] = len(skipped)
    return out
