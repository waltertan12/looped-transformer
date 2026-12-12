import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location("protein_classes", ROOT / "scripts" / "protein_classes.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)

sample_class, dedupe, composition = mod.sample_class, mod.dedupe, mod.composition
mean_pool, nn_class_match, pca2 = mod.mean_pool, mod.nn_class_match, mod.pca2
AAS = mod.AAS


def test_sample_class_caps_species_and_count():
    e = [{"acc": f"A{i}", "organism": f"sp{i % 3}", "seq": "M" * 50} for i in range(30)]
    out = sample_class(e, n=40, per_species=2, seed=0)
    assert len(out) == 6
    assert max(Counter(x["organism"] for x in out).values()) == 2
    assert sample_class(e, seed=0) == sample_class(e, seed=0)


def test_dedupe_keeps_first_class():
    a = {"acc": "P1", "seq": "ACD"}
    out = dedupe({"amp": [a], "three_finger": [dict(a)]})
    assert [x["acc"] for x in out["amp"]] == ["P1"] and out["three_finger"] == []


def test_composition_ignores_nonstandard_and_empty():
    c = composition("AAXB")
    assert c[AAS.index("A")] == 1.0 and abs(c.sum() - 1) < 1e-9
    assert composition("XXX").sum() == 0


def test_mean_pool_skips_special_tokens():
    tok = torch.tensor([[0, 5, 6, 2, 1]])
    h = torch.zeros(1, 5, 2)
    h[0, 1] = 1.0
    h[0, 2] = 3.0
    h[0, 0] = h[0, 3] = h[0, 4] = 100.0
    assert torch.allclose(mean_pool(h, tok), torch.tensor([[2.0, 2.0]]))


def test_nn_class_match_and_pca():
    X = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], float)
    rate, nn = nn_class_match(X, ["a", "a", "b", "b"])
    assert rate == 1.0 and nn == [1, 0, 3, 2]
    P, var = pca2(X)
    assert P.shape == (4, 2) and abs(sum(var) - 1) < 1e-9


def test_purity_counts_majority_family_per_cluster():
    assert mod.purity([0, 0, 1, 1], ["a", "a", "b", "b"]) == 1.0
    assert mod.purity([0, 0, 0, 0], ["a", "a", "a", "b"]) == 0.75


def test_cluster_scores_separate_clean_groups():
    rng = np.random.default_rng(0)
    centers = np.eye(3) * 10
    X = np.concatenate([c + rng.normal(0, 0.1, (8, 3)) for c in centers])
    labels = ["a"] * 8 + ["b"] * 8 + ["c"] * 8
    out = mod.cluster_scores(X, labels, k=3, n_chance=20)
    for m in ("kmeans", "tree"):
        assert out[m]["purity"] == 1.0
        assert len(out[m]["assign"]) == 24 and len(set(out[m]["assign"])) == 3
        assert out[m]["chance_mean"] < 0.6
    assert sorted(out["tree"]["order"]) == list(range(24))
    assert len(out["tree"]["linkage"]) == 23 and len(out["tree"]["linkage"][0]) == 3
