import os

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")

import pickle

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, EsmForMaskedLM

from looptf.protein.contacts import (
    attention_features,
    contact_precision,
    load_proteinnet,
    safe_load_pickle,
)
from looptf.protein.model import load_esm2

NAME = "facebook/esm2_t6_8M_UR50D"
LETTERS = "LAGVSERTIDPKQNFYMHWC"


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo hi",))


def test_safe_pickle_rejects_code(tmp_path):
    p = tmp_path / "evil.pickle"
    p.write_bytes(pickle.dumps(_Evil()))
    with pytest.raises(pickle.UnpicklingError):
        safe_load_pickle(p)
    ok = tmp_path / "ok.pickle"
    ok.write_bytes(pickle.dumps(np.arange(6, dtype=np.float32).reshape(2, 3)))
    assert safe_load_pickle(ok).shape == (2, 3)


def test_features_match_hf_contact_head():
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(NAME)
    hf = EsmForMaskedLM.from_pretrained(NAME, dtype=torch.float32, attn_implementation="eager").eval()
    ours = load_esm2(NAME).eval()
    g = torch.Generator().manual_seed(1)
    seq = "".join(LETTERS[i] for i in torch.randint(0, len(LETTERS), (80,), generator=g))
    enc = tok([seq], return_tensors="pt")
    ids, am = enc["input_ids"], enc["attention_mask"]
    with torch.no_grad():
        f = attention_features(ids, ours(ids, need_attn=True).attn)
        head = hf.esm.contact_head.regression
        pred = torch.sigmoid(f @ head.weight.T + head.bias).squeeze(-1)
        ref = hf.predict_contacts(ids, am)[0]
    assert f.shape == (80, 80, 6 * 20)
    assert torch.allclose(pred, ref, atol=1e-4)


class _Reader:
    """Stub reader: its score is the first feature channel."""

    def decision_function(self, X):
        return X[:, 0]


def _feats_from_map(c):
    L = c.shape[0]
    return torch.from_numpy(c.astype(np.float32)).reshape(L, L, 1)


def test_contacts_short_proteins():
    rng = np.random.default_rng(0)
    feats, labels, valids = [], [], []
    for L in (3, 20):
        c = rng.random((L, L)) < 0.3
        feats.append(_feats_from_map(c))
        labels.append(c)
        valids.append(np.ones(L, bool))
    out = contact_precision(_Reader(), feats, labels, valids)
    assert out["n_skipped"] == 2
    assert out["n_proteins"] <= 1
    assert not np.isnan(out["n_proteins"]) and not np.isnan(out["n_skipped"])


def test_precision_perfect_reader():
    L = 100
    rng = np.random.default_rng(0)
    c = rng.random((L, L)) < 0.4
    c = np.triu(c, 1)
    c = c | c.T
    out = contact_precision(_Reader(), [_feats_from_map(c)], [c], [np.ones(L, bool)])
    assert out["p_l5_long"] == 1.0
    assert out["p_l5_medium"] == 1.0
    assert out["p_l5_short"] == 1.0
    assert out["n_proteins"] == 1 and out["n_skipped"] == 0


def test_long_protein_rules():
    # Proteins longer than 1,022 letters are skipped and counted.
    L = 1030
    c = np.zeros((L, L), bool)
    out = contact_precision(_Reader(), [torch.zeros(L, L, 1)], [c], [np.ones(L, bool)])
    assert out["n_skipped"] == 1 and out["n_proteins"] == 0


def test_load_proteinnet_valid():
    data = load_proteinnet("valid")
    assert len(data) > 0
    x = data[0]
    L = len(x["seq"])
    assert x["contacts"].shape == (L, L) and x["contacts"].dtype == bool
    assert x["valid"].shape == (L,)
    assert bool((x["contacts"] == x["contacts"].T).all())
