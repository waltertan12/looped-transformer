import os

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")

import numpy as np
import pytest
from transformers import EsmTokenizer

from looptf.protein.data import TokenStore, build_store, encode, read_fasta, sample_batch

SEQS = [
    "MKTAYIAKQRQISFVKSHFSRQ",
    "MKXUBZOACDEFG",
    "ACDEFGHIKLMNPQRSTVWY" * 75,  # 1500 letters
    "acdefghik",
    "GGGGSSSSTTTT",
]


def _write_fasta(path):
    with open(path, "w") as f:
        for i, s in enumerate(SEQS):
            f.write(f">seq{i} test\n")
            for j in range(0, len(s), 60):
                f.write(s[j : j + 60] + "\n")
    return path


def test_nonstandard_letters():
    tok = EsmTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
    for s in ["MKXU", "BZOAC", "acdef"]:
        assert encode(s).tolist() == tok(s.upper(), add_special_tokens=False)["input_ids"]


def test_roundtrip(tmp_path):
    fasta = _write_fasta(tmp_path / "t.fasta")
    assert [s for _, s in read_fasta(fasta)] == SEQS
    stats = build_store(fasta, tmp_path / "train", exclude=set())
    assert stats["n_seqs"] == 5
    store = TokenStore(tmp_path / "train")
    assert len(store) == 5
    for i, s in enumerate(SEQS):
        assert store.get(i).tolist() == encode(s).tolist()


def test_heldout_excluded(tmp_path):
    fasta = _write_fasta(tmp_path / "t.fasta")
    stats = build_store(fasta, tmp_path / "train", exclude={SEQS[2]})
    assert stats["n_excluded"] == 1 and stats["n_seqs"] == 4
    store = TokenStore(tmp_path / "train")
    bad = encode(SEQS[2]).tolist()
    assert all(store.get(i).tolist() != bad for i in range(len(store)))


def test_batch_crop(tmp_path):
    fasta = _write_fasta(tmp_path / "t.fasta")
    build_store(fasta, tmp_path / "train", exclude=set())
    store = TokenStore(tmp_path / "train")
    toks, n = sample_batch(store, np.random.default_rng(0), letters_per_batch=3000)
    assert toks.shape[1] <= 1024
    assert n == int(((toks >= 4) & (toks <= 31)).sum())
    assert (toks[:, 0] == 0).all()


def test_random_index_without_clusters_matches_old_sampler(tmp_path):
    fasta = _write_fasta(tmp_path / "t.fasta")
    build_store(fasta, tmp_path / "train", exclude=set())
    store = TokenStore(tmp_path / "train")
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    assert [store.random_index(a) for _ in range(50)] == [int(b.integers(len(store))) for _ in range(50)]


def test_random_index_with_clusters(tmp_path):
    fasta = _write_fasta(tmp_path / "t.fasta")
    build_store(fasta, tmp_path / "train", exclude=set())
    # clusters: {0, 3}, {4}; records 1 and 2 are excluded from every cluster
    np.array([0, 2, 3], dtype=np.int64).tofile(tmp_path / "train.cptr.i64")
    np.array([0, 3, 4], dtype=np.int64).tofile(tmp_path / "train.members.i64")
    store = TokenStore(tmp_path / "train")
    rng = np.random.default_rng(0)
    picks = [store.random_index(rng) for _ in range(4000)]
    counts = {k: picks.count(k) for k in set(picks)}
    assert set(counts) == {0, 3, 4}
    assert abs(counts[4] / 4000 - 0.5) < 0.04  # each cluster drawn half the time
    assert abs(counts[0] / 4000 - 0.25) < 0.04
