# Protein Classes Page Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A static page that shows preset protein classes as dots on a per-model PCA map, with data computed offline and inlined.

**Architecture:** One script, `scripts/protein_classes.py`, has three stages: fetch the presets from UniProt once, embed and score them on the CPU, and write the JSON and the page. The pure functions (sampling, pooling, composition, scoring, PCA) are unit-tested. The page is a template with `__DATA__`, the same pattern as `scripts/protein_p0_ours.py`.

**Tech Stack:** Python, numpy, torch on CPU, `urllib` for the UniProt REST API, and plain HTML, SVG and JS.

**Spec:** `docs/protein/plans/specs/2026-12-11-protein-classes-page.md`

## Global Constraints
- CPU only: `torch.set_num_threads(12)`, and the script runs under `nice -n 10`. No GPU.
- 11 classes, at most 40 proteins each, at most 2 per species, fixed seed 0. Sequences are cut to 1,022 letters (`looptf.protein.data.MAX_LEN`).
- Embedding: the mean of `ProteinOut.hidden[-1]` over letter positions only (not BOS, EOS or PAD).
- Models: `esm2_8m`, E1 `e1-u90-{deep,looped,shallow}-s0` and `-s1`, P2c `p2c-u90-{deep,looped,shallow}-s0` and `-s1`, an untrained model (`init_weights`, seed 0), and `composition` (20 letter frequencies).
- The page follows `docs/ui-guidelines.md`, uses plain US English with no semicolons in prose, inlines its data, and gets a row in the `docs/README.md` table.
- Color encodes the five groups, and marker shape (circle, square, triangle) encodes the class within its group.

## Review Focus
1. Sequences containing B, Z, X, U or O. `encode` maps them, and composition must ignore non-standard letters without dividing by zero.
2. A class with fewer than 40 entries after the species cap (IGHV has 66 entries, mostly human). Keep what there is, and the page shows the per-class count.
3. A UniProt fetch that fails or returns a partial page. Retry, and fail loudly. Never write a half-filled `proteins.json`.
4. Very long proteins (collagen) must be cut before embedding, not just in the composition count. Both use the cut sequence.
5. Duplicate sequences across classes, for example a toxin that is also an antimicrobial peptide. Keep the first class, and drop the duplicate accession or sequence.

---

### Task 1: Pure helpers with tests

**Files:**
- Create: `scripts/protein_classes.py` (the helpers section only)
- Test: `tests/test_protein_classes.py`

**Interfaces:**
- Produces:
  - `CLASSES: dict[str, dict]` maps a class key to `{"label", "group", "query"}`. It covers the 11 keys `globin, gpcr, collagen, kinase, s1_protease, three_finger, amp, c2h2, h2b, ighv, capsid`, with the query strings from the chat.
  - `GROUPS: list[str]` lists the 5 groups in order.
  - `sample_class(entries: list[dict], n: int = 40, per_species: int = 2, seed: int = 0) -> list[dict]`
  - `dedupe(by_class: dict[str, list[dict]]) -> dict[str, list[dict]]`
  - `composition(seq: str) -> np.ndarray` returns 20 frequencies in `AAS` order that sum to 1, or all zeros.
  - `mean_pool(hidden: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor` takes `(B,T,d)` and returns `(B,d)`, averaging over ids that are not in {BOS, EOS, PAD}.
  - `nn_class_match(X: np.ndarray, labels: list[str]) -> tuple[float, list[int]]` uses cosine similarity, excludes self, and returns the match rate and each point's neighbor index.
  - `pca2(X: np.ndarray) -> tuple[np.ndarray, list[float]]` returns `(N,2)` points and the variance kept by PC1 and PC2.

- [ ] **Step 1: Write the failing tests**

```python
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
    h = torch.zeros(1, 5, 2); h[0, 1] = 1.0; h[0, 2] = 3.0; h[0, 0] = h[0, 3] = h[0, 4] = 100.0
    assert torch.allclose(mean_pool(h, tok), torch.tensor([[2.0, 2.0]]))

def test_nn_class_match_and_pca():
    X = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], float)
    rate, nn = nn_class_match(X, ["a", "a", "b", "b"])
    assert rate == 1.0 and nn == [1, 0, 3, 2]
    P, var = pca2(X)
    assert P.shape == (4, 2) and abs(sum(var) - 1) < 1e-9
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `.venv/bin/python -m pytest tests/test_protein_classes.py -q`
Expected: FAIL with an ImportError.

- [ ] **Step 3: Implement the helpers in `scripts/protein_classes.py`**

Reuse `AAS` from `scripts/protein_p0.py`, and BOS, EOS and PAD from `looptf.protein.score`. Sampling groups entries by organism, shuffles with `np.random.default_rng(seed)`, takes up to `per_species` from each organism in shuffled order, then truncates to `n`.

- [ ] **Step 4: Run the tests and see them pass**

Run: `.venv/bin/python -m pytest tests/test_protein_classes.py -q`
Expected: 5 passed.

- [ ] **Step 5: Commit** `scripts/protein_classes.py` and `tests/test_protein_classes.py`.

### Task 2: Fetch, embed, score, write the JSON

**Files:**
- Modify: `scripts/protein_classes.py` (add `fetch`, `embed_all` and `main`)

**Interfaces:**
- Consumes: Task 1 helpers, `scripts/protein_scoreboard.build(name, ckpt)` to load models (`"esm2_8m"` or `"ckpt"`), `looptf.protein.score._pad_batch`, and `looptf.protein.data.encode`.
- Produces:
  - `results/protein/classes/proteins.json` is a list of `{acc, name, organism, class, seq}`. `seq` is already cut to 1,022 letters.
  - `results/protein/classes/classes.json` has the form `{classes: {key: {label, group, n}}, groups: [...], proteins: [{acc, name, organism, class, length}], models: {key: {label, points: [[x,y],...], var: [v1,v2], nn: [int,...], match: float, chance_mean: float, chance_p95: float, per_class: {key: float}}}}`.

- [ ] **Step 1: `fetch() -> None`**

Query `https://rest.uniprot.org/uniprotkb/search?format=json&fields=accession,protein_name,organism_name,sequence&size=500&query=<CLASSES[k].query>`. Follow the `Link: rel="next"` header until done. Retry each request 3 times. Sample, dedupe, cut sequences, and write the file atomically (temp file, then rename). Run with `--fetch`. Expected: 11 classes, each with between 20 and 40 proteins, printed per class.

- [ ] **Step 2: `embed_all(proteins) -> dict[str, np.ndarray]`**

For each model, batch about 32 sequences sorted by length, call `model(tokens).hidden[-1]` in fp32 under `torch.no_grad()`, then `mean_pool`. `composition` gives the baseline. The untrained model is `ProteinLM(ProteinConfig())` with `init_weights` under `torch.manual_seed(0)`.

- [ ] **Step 3: Score and write `classes.json`**

For each model, run `pca2` and `nn_class_match`. Chance is the mean and 95th percentile of the match rate over 1,000 label shuffles (`default_rng(0)`). `per_class` is the match rate within each class. Flip the PC1 sign so the same protein (the first one) has a positive x, so the maps don't flip at random between models.

- [ ] **Step 4: Run it**

Run: `OMP_NUM_THREADS=12 nice -n 10 .venv/bin/python scripts/protein_classes.py`
Expected: a printed table of the match rate per model, with ESM-2 8M and the trained models well above chance and above or near `composition`, and the untrained model lower. The results file is written. Also run the Task 1 tests again.

- [ ] **Step 5: Commit** the script. `results/` is git-ignored.

### Task 3: The page

**Files:**
- Create: `scripts/protein_classes.template.html` and `docs/protein/visual/protein-classes.html`
- Modify: `scripts/protein_classes.py` (`write_page`, `--page-only`), `docs/README.md` (a table row), `docs/protein/README.md` (a result line), `docs/protein/research-log.md` (an entry `#log-protein-classes`), and `docs/protein/HANDOFF.md`

**Interfaces:**
- Consumes: `classes.json` from Task 2.

- [ ] **Step 1: Template**

Copy the head, CSS tokens, `tipAt` and the `scatter` pattern from `scripts/protein_p0_ours.template.html`. The sections, in order:
1. H1 plus a lede computed from the data.
2. Tiles: the best trained match, ESM-2 8M, composition, untrained.
3. The map: a model `<select>`, class chips (toggle buttons with `aria-pressed`) and a color-by switch (class or length, length on a sequential single-hue ramp). Group colors come from the validated palette, and the 3 marker shapes go within each group. Hover and focus tooltips show name, organism, length, class and nearest neighbor.
4. "Every model, side by side": a table of match, chance and the per-class rates.
5. "What this shows, and what it doesn't", including that these proteins are training proteins.

Run `node`-free palette validation by reusing the p0 page's colors.

- [ ] **Step 2: Build and check**

Run: `.venv/bin/python scripts/protein_classes.py --page-only`. Then take Firefox headless screenshots at 1280 and 390 wide (profile and output under `~/snap/firefox/common/`). Check that there's no overflow and no label collisions, and that switching models redraws the map.

- [ ] **Step 3: Docs and commit**

Add the README row, the research-log entry with the per-model table, and a HANDOFF line. Commit by explicit paths, with the trailer, and push.
