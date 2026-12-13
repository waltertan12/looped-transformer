#!/usr/bin/env python
"""Protein classes: do our models put whole proteins from known families in their own regions?

Preset classes of reviewed UniProt (Swiss-Prot) proteins are embedded by each model (mean of the final
hidden state over the protein's letters), projected to 2D with PCA, and scored by nearest-neighbor class
match in the full space. Chance comes from shuffling the class labels.

    OMP_NUM_THREADS=12 nice -n 10 .venv/bin/python scripts/protein_classes.py --fetch   # UniProt -> proteins.json
    OMP_NUM_THREADS=12 nice -n 10 .venv/bin/python scripts/protein_classes.py           # embed, score -> classes.json and the page
    .venv/bin/python scripts/protein_classes.py --page-only                             # rebuild the page from classes.json

CPU only. Writes results/protein/classes/ and docs/protein/visual/protein-classes.html.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protein_p0 import AAS  # noqa: E402

from looptf.protein.score import BOS, EOS, PAD  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

CLASSES = {
    "globin": {"label": "Globins", "group": "Very different shapes",
               "query": 'reviewed:true AND family:"globin family"'},
    "gpcr": {"label": "GPCRs (rhodopsin family)", "group": "Very different shapes",
             "query": 'reviewed:true AND family:"G-protein coupled receptor 1 family"'},
    "collagen": {"label": "Collagens", "group": "Very different shapes",
                 "query": "reviewed:true AND keyword:KW-0176"},
    "kinase": {"label": "Protein kinases", "group": "Same job, different fold",
               "query": 'reviewed:true AND family:"protein kinase superfamily" AND length:[200 TO 1000]'},
    "s1_protease": {"label": "Serine proteases (S1)", "group": "Same job, different fold",
                    "query": 'reviewed:true AND family:"peptidase S1 family" AND length:[200 TO 800]'},
    "three_finger": {"label": "Three-finger toxins", "group": "Small and cysteine-rich",
                     "query": 'reviewed:true AND family:"three-finger toxin family"'},
    "amp": {"label": "Antimicrobial peptides", "group": "Small and cysteine-rich",
            "query": "reviewed:true AND keyword:KW-0929 AND length:[10 TO 60]"},
    "c2h2": {"label": "C2H2 zinc fingers", "group": "DNA-binding",
             "query": 'reviewed:true AND family:"krueppel C2H2-type zinc-finger protein family"'},
    "h2b": {"label": "Histone H2B", "group": "DNA-binding",
            "query": 'reviewed:true AND family:"histone H2B family"'},
    "ighv": {"label": "Antibody heavy-chain V regions", "group": "Immune and viral",
             "query": "reviewed:true AND gene:IGHV*"},
    "capsid": {"label": "Viral capsid proteins", "group": "Immune and viral",
               "query": "reviewed:true AND keyword:KW-0167"},
}
GROUPS = ["Very different shapes", "Same job, different fold", "Small and cysteine-rich",
          "DNA-binding", "Immune and viral"]
MAX_LEN = 1022  # looptf.protein.data.MAX_LEN, the model's limit
SPECIAL = (BOS, EOS, PAD)


def sample_class(entries: list[dict], n: int = 40, per_species: int = 2, seed: int = 0) -> list[dict]:
    """Up to per_species entries per organism, then up to n in total. Deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    by_org: dict[str, list[dict]] = {}
    for e in entries:
        by_org.setdefault(e["organism"], []).append(e)
    picked = []
    for org in sorted(by_org):
        group = by_org[org]
        for i in rng.permutation(len(group))[:per_species]:
            picked.append(group[i])
    order = rng.permutation(len(picked))
    return [picked[i] for i in order][:n]


def dedupe(by_class: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Drop a protein (by accession or sequence) when an earlier class already has it."""
    seen_acc: set[str] = set()
    seen_seq: set[str] = set()
    out: dict[str, list[dict]] = {}
    for key, entries in by_class.items():
        kept = []
        for e in entries:
            if e["acc"] in seen_acc or e["seq"] in seen_seq:
                continue
            seen_acc.add(e["acc"])
            seen_seq.add(e["seq"])
            kept.append(e)
        out[key] = kept
    return out


def composition(seq: str) -> np.ndarray:
    """Frequencies of the 20 standard amino acids in AAS order. Other letters are ignored. All zeros if none."""
    counts = np.array([seq.count(a) for a in AAS], dtype=float)
    total = counts.sum()
    return counts / total if total > 0 else counts


def mean_pool(hidden: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """(B, T, d) -> (B, d): mean over positions whose token is a letter (not BOS, EOS or PAD)."""
    keep = ~torch.isin(tokens, torch.tensor(SPECIAL, device=tokens.device))
    w = keep.unsqueeze(-1).to(hidden.dtype)
    return (hidden * w).sum(1) / w.sum(1).clamp(min=1)


def nn_class_match(X: np.ndarray, labels: list[str]) -> tuple[float, list[int]]:
    """Share of points whose nearest neighbor (cosine, self excluded) has the same label, and each neighbor index."""
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    nn = S.argmax(1)
    match = float(np.mean([labels[i] == labels[j] for i, j in enumerate(nn)]))
    return match, [int(j) for j in nn]


def pca2(X: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """First two principal components: (N, 2) points, and the share of variance kept by PC1 and PC2."""
    Xc = X - X.mean(0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ Vt[:2].T
    var = (S**2 / (S**2).sum())[:2]
    return P, [float(v) for v in var]


def purity(assign: list[int], labels: list[str]) -> float:
    """Share of proteins whose cluster's most common family is their own family."""
    from collections import Counter

    by: dict[int, list[str]] = {}
    for a, lab in zip(assign, labels):
        by.setdefault(a, []).append(lab)
    return sum(Counter(v).most_common(1)[0][1] for v in by.values()) / len(labels)


def cluster_scores(X: np.ndarray, labels: list[str], k: int = 11, n_chance: int = 1000) -> dict:
    """Cluster the proteins without their labels, two ways, on unit-length vectors (cosine, like the neighbor score).

    kmeans: k-means with k clusters, 20 starts, seed 0.
    tree: Ward tree (each join adds the least spread) on the unit vectors, cut into k clusters. Average
    linkage was tried first: it put about half the proteins in one group for every model, ESM-2 included. Also returns the leaf order and the
    merges ([child a, child b, height], scipy numbering) so the page can draw the tree.
    Chance: purity of the same clusters after shuffling the family labels.
    """
    from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    with threadpool_limits(12):
        km = KMeans(n_clusters=k, n_init=20, random_state=0).fit(Xn).labels_
    Z = linkage(Xn, method="ward")
    tree = fcluster(Z, k, criterion="maxclust") - 1
    rng = np.random.default_rng(0)
    out = {}
    for name, assign in (("kmeans", km), ("tree", tree)):
        assign = [int(a) for a in assign]
        chance = [purity(assign, list(rng.permutation(labels))) for _ in range(n_chance)]
        out[name] = {"assign": assign, "purity": purity(assign, labels),
                     "chance_mean": float(np.mean(chance)), "chance_p95": float(np.quantile(chance, 0.95))}
    out["tree"]["order"] = [int(i) for i in leaves_list(Z)]
    out["tree"]["linkage"] = [[int(a), int(b), round(float(h), 5)] for a, b, h, _ in Z]
    return out


# ---------------------------------------------------------------- fetch (UniProt REST, run once)

UNIPROT = "https://rest.uniprot.org/uniprotkb/search"
UA = "protein-classes-script/1.0"
RAW_CAP = 2000  # stop paging a class after this many hits; the sample comes from these
PER_CLASS = 40
DATA = REPO / "results/protein/classes"
PROTEINS = DATA / "proteins.json"


def _get(url: str) -> tuple[dict, str, int]:
    """One REST request with 3 attempts. Returns the JSON, the Link header and the X-Total-Results count."""
    import json
    import time
    import urllib.request

    last: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = json.loads(r.read().decode("utf-8"))
                return body, r.headers.get("Link", ""), int(r.headers.get("X-Total-Results", "-1"))
        except Exception as e:  # network error, HTTP error or bad JSON: retry, then fail loudly
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"UniProt request failed 3 times: {url[:160]}") from last


def _search_all(query: str) -> list[dict]:
    """Every hit for a query, up to RAW_CAP. Raises if a page is missing rather than returning a partial list."""
    import re
    import urllib.parse

    params = urllib.parse.urlencode({"query": query, "format": "json", "size": 500,
                                     "fields": "accession,protein_name,organism_name,sequence"})
    url, out, total = f"{UNIPROT}?{params}", [], None
    while url and len(out) < RAW_CAP:
        body, link, n_total = _get(url)
        total = n_total if total is None else total
        for r in body.get("results", []):
            d = r.get("proteinDescription", {})
            rec = d.get("recommendedName") or (d.get("submissionNames") or [{}])[0]
            seq = r["sequence"]
            out.append({"acc": r["primaryAccession"], "name": rec.get("fullName", {}).get("value", "unknown"),
                        "organism": r["organism"]["scientificName"], "length": int(seq["length"]),
                        "seq": seq["value"][:MAX_LEN]})
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    want = min(total, RAW_CAP) if total is not None else None
    if want is not None and len(out) < want:
        raise RuntimeError(f"partial UniProt result for {query!r}: got {len(out)} of {want}")
    return out


def fetch() -> None:
    """Fetch, cut, dedupe across classes, sample per class, and write proteins.json atomically."""
    import json

    raw = {}
    for key, c in CLASSES.items():
        raw[key] = _search_all(c["query"])
        print(f"{key:14s} {len(raw[key]):5d} hits in UniProt (capped at {RAW_CAP})", flush=True)
    unique = dedupe(raw)
    rows = []
    for key in CLASSES:
        # IGHV entries come from two species only (59 human, 7 mouse), so the species cap would leave 4.
        # They are different human genes, so for this class we drop the cap and keep up to PER_CLASS.
        cap = PER_CLASS if key == "ighv" else 2
        picked = sample_class(unique[key], n=PER_CLASS, per_species=cap, seed=0)
        print(f"{key:14s} {len(picked):3d} proteins after the species cap", flush=True)
        for e in picked:
            rows.append({"acc": e["acc"], "name": e["name"], "organism": e["organism"], "class": key,
                         "length": e["length"], "seq": e["seq"]})
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = PROTEINS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rows, indent=1))
    tmp.replace(PROTEINS)
    print("->", PROTEINS, len(rows), "proteins", flush=True)


# ---------------------------------------------------------------- embed and score

# key -> (label, source, shown in the page's model picker)
#   source: ("esm", hf name), ("ckpt", run name), None (untrained), or "composition"
MODELS = {
    "esm2_35m": ("ESM-2 35M (Meta)", ("esm", "esm2_35m"), True),
    "esm2_8m": ("ESM-2 8M (Meta)", ("esm", "esm2_8m"), True),
    "e2_deep_s0": ("Deep, 23.6B letters, seed 0", ("ckpt", "e2-u90-deep-s0"), True),
    "e2_deep_s1": ("Deep, 23.6B letters, seed 1", ("ckpt", "e2-u90-deep-s1"), False),
    "e2_looped_s0": ("Looped, 23.6B letters, seed 0", ("ckpt", "e2-u90-looped-s0"), True),
    "e2_looped_s1": ("Looped, 23.6B letters, seed 1", ("ckpt", "e2-u90-looped-s1"), False),
    "e2_shallow_s0": ("Shallow, 23.6B letters, seed 0", ("ckpt", "e2-u90-shallow-s0"), True),
    "e2_shallow_s1": ("Shallow, 23.6B letters, seed 1", ("ckpt", "e2-u90-shallow-s1"), False),
    "e1_deep_s0": ("Deep, 11.8B letters, seed 0", ("ckpt", "e1-u90-deep-s0"), True),
    "e1_deep_s1": ("Deep, 11.8B letters, seed 1", ("ckpt", "e1-u90-deep-s1"), False),
    "e1_looped_s0": ("Looped, 11.8B letters, seed 0", ("ckpt", "e1-u90-looped-s0"), True),
    "e1_looped_s1": ("Looped, 11.8B letters, seed 1", ("ckpt", "e1-u90-looped-s1"), False),
    "e1_shallow_s0": ("Shallow, 11.8B letters, seed 0", ("ckpt", "e1-u90-shallow-s0"), True),
    "e1_shallow_s1": ("Shallow, 11.8B letters, seed 1", ("ckpt", "e1-u90-shallow-s1"), False),
    "p2c_deep_s0": ("Deep, 2.5B letters, seed 0", ("ckpt", "p2c-u90-deep-s0"), True),
    "p2c_deep_s1": ("Deep, 2.5B letters, seed 1", ("ckpt", "p2c-u90-deep-s1"), False),
    "p2c_looped_s0": ("Looped, 2.5B letters, seed 0", ("ckpt", "p2c-u90-looped-s0"), True),
    "p2c_looped_s1": ("Looped, 2.5B letters, seed 1", ("ckpt", "p2c-u90-looped-s1"), False),
    "p2c_shallow_s0": ("Shallow, 2.5B letters, seed 0", ("ckpt", "p2c-u90-shallow-s0"), True),
    "p2c_shallow_s1": ("Shallow, 2.5B letters, seed 1", ("ckpt", "p2c-u90-shallow-s1"), False),
    "random": ("Untrained (random start)", None, True),
    "composition": ("Letter counts only", "composition", True),
}
N_PER_BATCH = 32
N_CHANCE = 1000
N_CLUSTERS = 11  # one per family
EMB = DATA / "emb"  # cached per-model vectors, so a rerun only embeds new models
HF = {"esm2_8m": "facebook/esm2_t6_8M_UR50D", "esm2_35m": "facebook/esm2_t12_35M_UR50D"}


def _load(src):
    """A ProteinLM on the CPU, in eval mode. Uses the same loaders as scripts/protein_scoreboard.py."""
    from protein_scoreboard import build
    from looptf.protein.model import ProteinConfig, ProteinLM, init_weights

    kind, name = src if src else (None, None)
    if kind == "esm":
        m = build(name, None)
    elif kind == "ckpt":
        m = build("ckpt", str(REPO / "results/protein/runs" / name / "last.pt"))
    else:
        torch.manual_seed(0)
        m = ProteinLM(ProteinConfig())
        init_weights(m)
    return m.to("cpu").eval()


def embed(src, seqs: list[str]) -> np.ndarray:
    """(N, d) per-protein vectors: mean of the final hidden state over letters, or the 20 letter frequencies."""
    from looptf.protein.data import encode
    from looptf.protein.score import _pad_batch

    if src == "composition":
        return np.stack([composition(s) for s in seqs])
    model = _load(src)
    ids = [encode(s) for s in seqs]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = None
    with torch.no_grad():
        for b in range(0, len(order), N_PER_BATCH):
            idx = order[b:b + N_PER_BATCH]
            tok = _pad_batch([ids[i] for i in idx])
            pooled = mean_pool(model(tok).hidden[-1].float(), tok).numpy()
            if out is None:
                out = np.zeros((len(ids), pooled.shape[1]))
            out[idx] = pooled
    return out


def score(X: np.ndarray, labels: list[str]) -> dict:
    """PCA points (PC1 signed so the first protein is at positive x), nearest-neighbor match, chance, per class."""
    P, var = pca2(X)
    if P[0, 0] < 0:
        P[:, 0] *= -1
    match, nn = nn_class_match(X, labels)
    clusters = cluster_scores(X, labels, k=N_CLUSTERS, n_chance=N_CHANCE)
    rng = np.random.default_rng(0)
    chance = [nn_class_match(X, list(rng.permutation(labels)))[0] for _ in range(N_CHANCE)]
    per_class = {}
    for key in CLASSES:
        idx = [i for i, lab in enumerate(labels) if lab == key]
        per_class[key] = float(np.mean([labels[i] == labels[nn[i]] for i in idx])) if idx else float("nan")
    return {"dim": int(X.shape[1]), "points": [[round(float(x), 5), round(float(y), 5)] for x, y in P],
            "var": var, "nn": nn, "match": match, "chance_mean": float(np.mean(chance)),
            "chance_p95": float(np.quantile(chance, 0.95)), "per_class": per_class, **clusters}


def run() -> None:
    import json

    if not PROTEINS.exists():
        raise SystemExit(f"{PROTEINS} is missing: run with --fetch first")
    rows = json.loads(PROTEINS.read_text())
    seqs = [r["seq"] for r in rows]
    labels = [r["class"] for r in rows]
    models = {}
    for key, (label, src, picker) in MODELS.items():
        cache = EMB / f"{key}.npy"
        if cache.exists() and np.load(cache).shape[0] == len(seqs):
            X = np.load(cache)
        else:
            X = embed(src, seqs)
            EMB.mkdir(parents=True, exist_ok=True)
            np.save(cache, X)
        res = score(X, labels)
        models[key] = {"label": label, "picker": picker,
                       "source": "letter frequencies" if src == "composition" else (
                           "init_weights, seed 0" if src is None else (src[1] if src[0] == "ckpt" else HF[src[1]])),
                       **res}
        print(f"{label:32s} match {res['match']:.3f}  chance {res['chance_mean']:.3f}  "
              f"kmeans {res['kmeans']['purity']:.3f}  tree {res['tree']['purity']:.3f}  "
              f"(chance {res['kmeans']['chance_mean']:.3f})", flush=True)
    out = {
        "classes": {k: {"label": v["label"], "group": v["group"], "n": labels.count(k)} for k, v in CLASSES.items()},
        "groups": GROUPS,
        "proteins": [{"acc": r["acc"], "name": r["name"], "organism": r["organism"], "class": r["class"],
                      "length": r["length"]} for r in rows],
        "models": models,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "classes.json").write_text(json.dumps(out, indent=1))
    print("->", DATA / "classes.json", flush=True)


def write_page(out: dict) -> Path:
    """Inline classes.json into the template's __DATA__ slot and write the page."""
    import json

    page = (REPO / "scripts/protein_classes.template.html").read_text()
    blob = json.dumps(out, separators=(",", ":")).replace("</", "<\\/")
    dest = REPO / "docs/protein/visual/protein-classes.html"
    dest.write_text(page.replace("__DATA__", blob))
    return dest


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="fetch the presets from UniProt into proteins.json")
    ap.add_argument("--page-only", action="store_true", help="rebuild the page from classes.json")
    a = ap.parse_args()
    if a.fetch:
        fetch()
        return
    if a.page_only:
        import json
        write_page(json.loads((DATA / "classes.json").read_text()))
        return
    run()
    import json
    print("->", write_page(json.loads((DATA / "classes.json").read_text())))


if __name__ == "__main__":
    main()
