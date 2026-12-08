import os

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")

import numpy as np
import pytest
import torch

from looptf.protein.model import ProteinConfig, ProteinLM, ProteinOut, init_weights, load_esm2
from looptf.protein.score import embed_layers, load_ss, perplexity, ss_probe

torch.set_num_threads(4)
LETTERS = "LAGVSERTIDPKQNFYMHWC"


class UniformStub:
    def __call__(self, tokens, need_attn=False):
        logits = torch.full((*tokens.shape, 33), -1e9)
        logits[..., 4:24] = 0.0
        return ProteinOut(logits=logits, hidden=[torch.zeros(*tokens.shape, 4)], attn=None)


def _rand_seqs(n, lo, hi, seed=0):
    g = np.random.default_rng(seed)
    return ["".join(g.choice(list(LETTERS), size=g.integers(lo, hi))) for _ in range(n)]


def test_perplexity_uniform_model():
    out = perplexity(UniformStub(), _rand_seqs(8, 20, 80), "cpu")
    assert abs(out["ppl"] - 20.0) < 1e-3


def _tiny():
    torch.manual_seed(0)
    m = ProteinLM(ProteinConfig(n_blocks=2, d_model=32, n_heads=2, d_ff=64))
    init_weights(m)
    return m.eval()


def test_perplexity_fixed_masks():
    seqs = _rand_seqs(6, 20, 80)
    m = _tiny()
    a = perplexity(m, seqs, "cpu")
    b = perplexity(m, seqs, "cpu")
    assert a["ppl"] == b["ppl"]
    # batching must not change the masks or the result
    c = perplexity(m, seqs, "cpu", batch_letters=100)
    assert abs(a["ppl"] - c["ppl"]) < 1e-3 * a["ppl"]


def test_long_protein_rules():
    out = perplexity(_tiny(), ["A" * 1500, "MKV" * 10], "cpu")
    assert out["n_cut"] == 1 and out["n_proteins"] == 2


def test_embed_layers_shapes():
    seqs = ["A" * 1500, "MKV" * 10]
    m = _tiny()
    embs = embed_layers(m, seqs, "cpu", layers=[0, 2])
    assert len(embs) == 2 and embs[0].shape == (1022 + 30, 32) and embs[0].dtype == np.float16
    assert len(embed_layers(m, seqs, "cpu", None)) == 3


def test_ss_probe_learns_signal():
    g = np.random.default_rng(0)
    y = g.integers(0, 3, 3000)
    X = np.eye(3)[y] @ g.normal(size=(3, 8)) * 3 + g.normal(size=(3000, 8))
    tr, te = slice(0, 2000), slice(2000, 3000)
    out = ss_probe(X[tr], y[tr], X[te], y[te], n_fit=2000)
    assert out["q3"] > 0.9


@pytest.mark.slow
def test_esm2_8m_ss_sanity():
    m = load_esm2("facebook/esm2_t6_8M_UR50D").eval()
    code = {"H": 0, "E": 1, "C": 2}
    trs, trl = load_ss("train")
    tes, tel = load_ss("cb513")
    n, tot = 0, 0
    while tot < 20000:
        tot += len(trs[n]); n += 1
    Xtr = embed_layers(m, trs[:n], "cpu", [-1])[0]
    ytr = np.array([code[c] for s in trl[:n] for c in s])
    Xte = embed_layers(m, tes[:50], "cpu", [-1])[0]
    yte = np.array([code[c] for s in tel[:50] for c in s])
    assert len(Xtr) == len(ytr) and len(Xte) == len(yte)
    out = ss_probe(Xtr, ytr, Xte, yte, n_fit=20000)
    print("ESM-2 8M probe:", out)
    assert out["q3"] > 0.60
