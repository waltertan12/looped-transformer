# Protein P1 build plan: model, data, scoreboard, dashboard

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an ESM-2-compatible model (deep / shallow / looped), the UniRef50 data store, a training script with checkpoint logging, the three-check scoreboard, reference scores and a dashboard.

**Architecture:** `ProteinLM` copies ESM-2's block and adds `n_loops`. Scoreboard functions take any model that returns logits, per-step hidden states and attention maps. Training writes `metrics.jsonl`. An export script feeds an HTML page.

**Tech Stack:** Python 3.12, PyTorch 2.11 (CUDA, bf16), transformers 5.24 (reference only), numpy, pandas, scikit-learn, threadpoolctl, huggingface_hub, pytest.

**Spec:** `docs/protein/plans/specs/2026-12-07-p1-scoreboard.md`. Read it first.

## Global Constraints

- Work in `/mnt/data/walter/loop-transformer`. Run Python as `.venv/bin/python`. Run tests as `.venv/bin/python -m pytest`.
- Put code in `src/looptf/protein/`. Put scripts in `scripts/protein_*.py`. Put tests in `tests/test_protein_*.py`.
- In every script and test file, set `os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")` before importing transformers or huggingface_hub.
- Use the tokenizer of `facebook/esm2_t6_8M_UR50D` for every model. Ids: `<cls>`=0 (BOS), `<pad>`=1, `<eos>`=2, `<unk>`=3, letters 4–30, `<mask>`=32. Vocabulary size 33.
- Maximum protein length: 1,022 letters. With BOS and EOS: 1,024 tokens.
- CPU-heavy work: call `torch.set_num_threads(12)` and wrap sklearn in `threadpoolctl.threadpool_limits(12)`. Run scripts with `nice -n 10`.
- GPU work: run `.venv/bin/python scripts/lock.py show` first. If any training runs, do not use the GPU. Do not train longer than the 5-minute speed test in Task 3.
- Write outputs to `data/protein/` and `results/protein/`. Both are gitignored.
- Never call `pickle.load` on a downloaded file. Use `safe_load_pickle` from Task 5.
- Do not use `pkill -f`. Do not use `rm -rf` on globbed paths.
- Commit after each task. End every commit message with the line `Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>` (or the attribution line your session gives). Push after each commit with `git push`.
- If a step's expected output does not match, stop and report. Do not change a test to make it pass.

## Review Focus

1. Proteins longer than 1,022 letters in an evaluation set. Expected: S1 and S2 use the first 1,022 letters, S3 skips the protein, and the output reports how many proteins were cut or skipped. Test: Task 5, `test_long_protein_rules`.
2. Non-standard letters (X, U, B, Z, O). Expected: the same ids as the ESM tokenizer, and no protein dropped because of them. Test: Task 2, `test_nonstandard_letters`.
3. Held-out leakage. Expected: a held-out sequence that is also in UniRef50 is absent from the training store. Test: Task 2, `test_heldout_excluded`.
4. Short proteins in S3 (fewer than 5 letters, or no pair 24+ apart). Expected: skipped and counted, never NaN in the mean. Test: Task 5, `test_contacts_short_proteins`.
5. Resume after a crash. Expected: no duplicate checkpoint lines in `metrics.jsonl`, and letters seen keeps rising. Test: Task 3, `test_resume_no_duplicates`.

---

### Task 1: ESM-2-compatible model with loops

**Files:**
- Create: `src/looptf/protein/__init__.py` (empty), `src/looptf/protein/model.py`
- Test: `tests/test_protein_model.py`

**Interfaces:**
- Produces, in `looptf.protein.model`:
  - `@dataclass ProteinConfig`: `n_blocks: int = 6`, `n_loops: int = 1`, `d_model: int = 320`, `n_heads: int = 20`, `d_ff: int = 1280`, `vocab_size: int = 33`, `token_dropout: bool = True`, `mask_id: int = 32`, `pad_id: int = 1`, `eos_id: int = 2`, `ln_eps: float = 1e-5`.
  - `@dataclass ProteinOut`: `logits: Tensor[B,T,33]`, `hidden: list[Tensor[B,T,d]]`, `attn: list[Tensor[B,H,T,T]] | None`.
  - `class ProteinLM(nn.Module)`: `__init__(cfg: ProteinConfig)`, `forward(tokens: LongTensor[B,T], need_attn: bool = False) -> ProteinOut`, `num_params() -> int`.
  - `load_esm2(name: str) -> ProteinLM`: build from the HF config and copy the HF weights.
- `hidden` has `1 + n_blocks * n_loops` entries: index 0 is the embedding output, then one per layer-step. The last entry is after the final LayerNorm. `attn` has one entry per layer-step.

- [ ] **Step 1: Write the failing tests.**

```python
def test_matches_hf_esm2_8m():
    # EsmForMaskedLM.from_pretrained("facebook/esm2_t6_8M_UR50D").eval(), fp32, CPU
    # ours = load_esm2("facebook/esm2_t6_8M_UR50D").eval()
    # batch: 3 random protein strings of lengths 10, 57, 300 (letters from "LAGVSERTIDPKQNFYMHWC"),
    #   tokenized with padding=True; one sequence also has 2 positions set to <mask>.
    # hf_out = hf(input_ids, attention_mask, output_hidden_states=True, output_attentions=True)
    # out = ours(input_ids, need_attn=True)
    # on non-pad positions:
    assert torch.allclose(out.logits, hf_out.logits, atol=1e-4)
    assert torch.allclose(out.hidden[-1], hf_out.hidden_states[-1], atol=1e-4)
    for a, b in zip(out.attn, hf_out.attentions):
        assert torch.allclose(a, b, atol=1e-5)   # compare rows/cols of non-pad positions only

def test_param_counts_and_shapes():
    deep = ProteinLM(ProteinConfig(n_blocks=6, n_loops=1))
    shallow = ProteinLM(ProteinConfig(n_blocks=3, n_loops=1))
    looped = ProteinLM(ProteinConfig(n_blocks=3, n_loops=2))
    assert deep.num_params() == 7_512_474 - 120 - 1   # HF count minus the contact head (120 + 1)
    assert shallow.num_params() == looped.num_params()
    x = torch.randint(4, 24, (2, 20))
    assert len(deep(x, need_attn=True).attn) == 6
    assert len(shallow(x, need_attn=True).attn) == 3
    out = looped(x, need_attn=True)
    assert len(out.attn) == 6 and len(out.hidden) == 7

def test_padding_does_not_change_outputs():
    # one sequence alone vs the same sequence padded in a batch with a longer one:
    # logits on its real positions are allclose(atol=1e-5)
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_protein_model.py -q`. Expected: FAIL with `ModuleNotFoundError: looptf.protein`.
- [ ] **Step 3: Implement `ProteinLM` in `src/looptf/protein/model.py`.** Read `transformers/models/esm/modeling_esm.py` (find it with `.venv/bin/python -c "import transformers.models.esm.modeling_esm as m; print(m.__file__)"`). Copy these details exactly:
  - Embedding: `nn.Embedding(33, d, padding_idx=1)`. No position embedding. No LayerNorm before the blocks.
  - Token dropout, when `cfg.token_dropout`: zero the embeddings at `<mask>` positions, then multiply each sequence's embeddings by `(1 - 0.15*0.8) / (1 - n_mask/n_real)`, where `n_real` counts non-pad tokens. Apply it in training and evaluation, as HF does.
  - Pad positions: zero the embedding at pad positions after token dropout (HF does this through the attention mask path; check that the padding test passes).
  - Block (pre-norm): `h = h + Wo(attn(LN1(h)))`, then `h = h + W2(gelu(W1(LN2(h))))`. All linear layers have bias. Use ESM's exact GELU: `x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))`.
  - Attention: q, k, v from separate linear layers. Scale q by `head_dim ** -0.5` **before** rotary. Rotary on q and k, base 10000, rotate-half layout as in HF `rotate_half`. Key padding mask on pad tokens.
  - When `need_attn=False`, use `F.scaled_dot_product_attention` with `scale=1.0` (q is already scaled). When `need_attn=True`, compute `softmax(q @ k.T + mask)` explicitly and keep the maps.
  - After the last layer-step: `emb_layer_norm_after` (LayerNorm).
  - Letter head: `dense(d→d)` → ESM GELU → `LayerNorm` → `decoder(d→33, no bias)` with weight tied to the embedding, plus a separate `bias(33)`.
  - Loops: `for _ in range(n_loops): for blk in blocks: h = blk(h)`. No input injection.
  - `load_esm2`: map HF names to ours. HF names for block i: `esm.encoder.layer.{i}.attention.self.{query,key,value}`, `.attention.output.dense`, `.attention.LayerNorm` (= LN1), `.intermediate.dense` (= W1), `.output.dense` (= W2), `.LayerNorm` (= LN2). Also `esm.embeddings.word_embeddings`, `esm.encoder.emb_layer_norm_after`, `lm_head.{dense,layer_norm,bias}`. Skip `esm.contact_head.*` and `esm.rotary_embeddings.inv_freq`. Use `strict=True` on our side after the mapping.
  - `num_params()`: count unique parameters (tied and shared weights once).
- [ ] **Step 4: Run** the tests. Expected: 3 passed. If `test_matches_hf_esm2_8m` fails, compare `hidden[1]` (after block 0) first, then the embeddings, to find the first mismatch.
- [ ] **Step 5: Commit** `feat(protein): ESM-2-compatible model with loops (P1 task 1)`.

### Task 2: Data store and held-out set

**Files:**
- Create: `src/looptf/protein/data.py`, `scripts/protein_build_data.py`
- Test: `tests/test_protein_data.py`

**Interfaces:**
- Produces, in `looptf.protein.data`:
  - `encode(seq: str) -> np.ndarray[uint8]`: letter ids only, no BOS/EOS. Matches `EsmTokenizer` ids. Lowercase is uppercased first.
  - `read_fasta(path) -> Iterator[tuple[str, str]]` (header, sequence). Handles `.gz`.
  - `build_store(fasta_path, out_prefix, exclude: set[str]) -> dict` writes `{out_prefix}.u8` and `{out_prefix}.offsets.i64` (length n+1), returns `{"n_seqs", "n_letters", "n_excluded"}`.
  - `class TokenStore(prefix)`: `__len__()`, `get(i) -> np.ndarray[uint8]`. Opens both files with `np.memmap`.
  - `sample_batch(store, rng: np.random.Generator, letters_per_batch: int, max_len: int = 1022) -> tuple[LongTensor[B,T], int]`: draw random sequence indices, crop each sequence longer than `max_len` at a random start, add BOS (0) and EOS (2), pad with 1 to the longest row. Stop adding rows when the letter count reaches `letters_per_batch`. Return the tensor and the number of letters.
- Files after the build: `data/protein/heldout/heldout.fasta`, `data/protein/uniref50/train.u8`, `data/protein/uniref50/train.offsets.i64`, `data/protein/uniref50/build.json`.

- [ ] **Step 1: Write the failing tests** (use `tmp_path` and a 5-sequence FASTA you write in the test: one with `X` and `U`, one of 1,500 letters, one lowercase):

```python
def test_nonstandard_letters():
    tok = EsmTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
    for s in ["MKXU", "BZOAC", "acdef"]:
        assert encode(s).tolist() == tok(s.upper(), add_special_tokens=False)["input_ids"]

def test_roundtrip(tmp_path):   # build_store then TokenStore.get(i) equals encode(seq_i) for all i

def test_heldout_excluded(tmp_path):
    stats = build_store(fasta, tmp_path / "train", exclude={seq_2})
    assert stats["n_excluded"] == 1 and stats["n_seqs"] == 4
    # no stored sequence equals encode(seq_2)

def test_batch_crop(tmp_path):
    toks, n = sample_batch(store, np.random.default_rng(0), letters_per_batch=3000)
    assert toks.shape[1] <= 1024
    assert n == int(((toks >= 4) & (toks <= 31)).sum())
    assert (toks[:, 0] == 0).all()
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_protein_data.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement `data.py`.** Build the letter table from the tokenizer vocabulary once at import (letters `A`–`Z` plus `.` and `-`). Map unknown characters to `<unk>` (3) and count them in `build_store`'s stats as `n_unknown`. Write the store in one streaming pass with buffered writes (do not keep all sequences in RAM).
- [ ] **Step 4: Run** the tests. Expected: 4 passed.
- [ ] **Step 5: Implement `scripts/protein_build_data.py`** with two subcommands:
  - `heldout`: download `https://rest.uniprot.org/uniprotkb/stream?query=reviewed:true+AND+date_created:[2021-05-01+TO+*]+AND+length:[30+TO+1022]&format=fasta` with `urllib.request` to `data/protein/heldout/heldout_raw.fasta`. Deduplicate exact sequences. Write `heldout.fasta`. Print the count.
  - `uniref50`: if `data/protein/raw/uniref50.fasta.gz` is missing, download `https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz` (9.2 GB) with `curl -L -C - -o` (resumable). Read the held-out sequences into a set. Call `build_store(..., exclude=heldout_set)`. Write the returned stats plus the download date and the UniRef50 release header to `build.json`. Print the stats.
- [ ] **Step 6: Run** `nice -n 10 .venv/bin/python scripts/protein_build_data.py heldout`. Expected: a count of a few thousand to a few tens of thousands of proteins. Then run `nice -n 10 .venv/bin/python scripts/protein_build_data.py uniref50` in the background (`nohup ... > results/protein/build_uniref50.log 2>&1 &`). It takes 1–2 hours. Go on to Task 3 while it runs. When it finishes, expected: `n_seqs` in the tens of millions, `n_letters` in the billions, `n_excluded` small.
- [ ] **Step 7: Commit** `feat(protein): UniRef50 store and held-out set (P1 task 2)`. Add one line to `docs/protein/research-log.md` with the held-out count. Add the UniRef50 stats when the build finishes.

### Task 3: Training script with checkpoint logging

**Files:**
- Create: `src/looptf/protein/train.py`, `scripts/protein_train.py`
- Test: `tests/test_protein_train.py`

**Interfaces:**
- Consumes: `ProteinLM`, `ProteinConfig` (Task 1); `TokenStore`, `sample_batch` (Task 2). The checkpoint scorer is passed in as a function, so this task tests with a stub. Task 6 supplies the real one.
- Produces, in `looptf.protein.train`:
  - `mask_tokens(tokens: LongTensor, gen: torch.Generator, rate: float = 0.15) -> tuple[LongTensor, LongTensor]`: returns `(inputs, targets)`. Select `rate` of the letter positions (ids 4–31). Of those: 80% become `<mask>` (32), 10% become a random letter id in 4–23, 10% stay. `targets` holds the original id at selected positions and `-100` elsewhere.
  - `train(cfg: TrainConfig, score_fn: Callable[[ProteinLM], dict] | None) -> None`.
  - `@dataclass TrainConfig`: `run: str`, `out_root: str = "results/protein/runs"`, `data: str = "data/protein/uniref50/train"`, `n_blocks: int = 6`, `n_loops: int = 1`, `d_model: int = 320`, `n_heads: int = 20`, `d_ff: int = 1280`, `letters_total: int = 10_000_000_000`, `hours: float = 8.0`, `letters_per_batch: int = 250_000`, `lr: float = 4e-4`, `warmup_steps: int = 2000`, `weight_decay: float = 0.01`, `ckpt_every: int = 250_000_000`, `seed: int = 0`, `resume: bool = False`, `device: str = "cuda"`.
- Files per run in `{out_root}/{run}/`: `config.json`, `metrics.jsonl`, `ckpt_{letters:012d}.pt`, `last.pt` (model, optimizer, step, letters, numpy and torch RNG states).
- `metrics.jsonl` lines, one JSON object each:
  - every 100 steps: `{"kind": "train", "step": int, "letters": int, "loss": float, "lr": float, "letters_per_s": float, "time": float}`
  - at each checkpoint: `{"kind": "ckpt", "step": int, "letters": int, "time": float, **score_fn(model)}`
- CLI: `scripts/protein_train.py` takes every `TrainConfig` field as a `--flag` and calls `train(cfg, score_fn=quick_scoreboard_fn)`, where `quick_scoreboard_fn` comes from Task 6. Until Task 6 exists, pass `score_fn=None` (skip scoring, still write the checkpoint line).

- [ ] **Step 1: Write the failing tests.**

```python
def test_mask_rates():
    toks = torch.randint(4, 24, (100, 10_000)); toks[:, 0] = 0; toks[:, -1] = 2; toks[:5, -50:] = 1
    inp, tgt = mask_tokens(toks, torch.Generator().manual_seed(0))
    sel = tgt != -100
    assert abs(sel.float().mean().item() - 0.15) < 0.005
    assert not sel[:, 0].any() and not sel[:, -1].any() and not sel[:5, -50:].any()
    frac_mask = (inp[sel] == 32).float().mean().item()
    frac_same = (inp[sel] == toks[sel]).float().mean().item()
    assert abs(frac_mask - 0.80) < 0.01 and abs(frac_same - 0.10) < 0.01   # random can hit the same letter: allow 0.10–0.105

def test_tiny_run_learns(tmp_path):
    # store of 200 copies of 5 fixed 60-letter proteins; TrainConfig(n_blocks=2, d_model=64, n_heads=4, d_ff=128,
    #   letters_per_batch=2000, letters_total=400_000, ckpt_every=200_000, device="cpu", warmup_steps=10, lr=1e-3)
    # train(cfg, score_fn=lambda m: {"stub": 1.0})
    # read metrics.jsonl: last train loss < 0.7 * first train loss; exactly 2 "ckpt" lines, each with "stub"

def test_resume_no_duplicates(tmp_path):
    # run with letters_total=200_000 (1 checkpoint), then rerun with letters_total=400_000 and resume=True
    # ckpt letters values are unique and increasing; train "letters" values never decrease
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_protein_train.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement `train.py`.**
  - Seed numpy (`np.random.default_rng(seed)`) for batches and a `torch.Generator` for masks.
  - Optimizer: `torch.optim.AdamW(lr=cfg.lr, betas=(0.9, 0.98), eps=1e-8, weight_decay=cfg.weight_decay)`. No weight decay on biases, LayerNorm weights and the embedding.
  - Schedule: linear warmup over `warmup_steps`, then linear decay to `0.1 * lr` at `letters_total / letters_per_batch` steps.
  - Loss: cross-entropy on `targets` (ignore -100), mean over selected positions.
  - bf16 autocast on CUDA, fp32 on CPU. Gradient clipping at 1.0.
  - Stop when letters seen ≥ `letters_total` or elapsed time ≥ `hours`. Write a final checkpoint line at the stop.
  - On `resume`: load `last.pt`, restore everything, and open `metrics.jsonl` in append mode. Before appending, drop any lines with `letters` greater than the restored letters (a crash may have left them).
  - Call `model.eval()` and `torch.no_grad()` around `score_fn`, then `model.train()`.
- [ ] **Step 4: Run** the tests. Expected: 3 passed.
- [ ] **Step 5: Speed test (GPU, 5 minutes).** Wait until Task 2's UniRef50 build has finished. Run `.venv/bin/python scripts/lock.py show` (expect "Nothing running"). Run `.venv/bin/python scripts/protein_train.py --run speedtest-deep --hours 0.08`, then `--run speedtest-looped --n_blocks 3 --n_loops 2 --hours 0.08`. Read `letters_per_s` from the last train line of each. Expected: roughly 0.3–1.5 million letters per second. Record both numbers and the letters per 8 hours in `docs/protein/research-log.md`. Move the two run folders to `results/protein/runs/stopped/`.
- [ ] **Step 6: Commit** `feat(protein): training script with checkpoint logging (P1 task 3)`.

### Task 4: Scoreboard S1 (perplexity) and S2 (helix / strand / coil probe)

**Files:**
- Create: `src/looptf/protein/score.py`
- Test: `tests/test_protein_score.py`

**Interfaces:**
- Consumes: any `model` callable as `model(tokens, need_attn=bool) -> ProteinOut` (Task 1). HF ESM models are wrapped into the same shape in Task 6.
- Produces, in `looptf.protein.score`:
  - `perplexity(model, seqs: list[str], device, batch_letters: int = 64_000, seed: int = 0) -> dict`: returns `{"ppl": float, "n_proteins": int, "n_cut": int}`. Cut each protein to 1,022 letters (count in `n_cut`). Hide 15% of letters with `torch.Generator().manual_seed(seed + i)` for protein i (the same positions for every model; all hidden positions become `<mask>`, no 80/10/10). `ppl = exp(total cross-entropy / total hidden letters)`.
  - `embed_layers(model, seqs, device, layers: list[int] | None) -> list[np.ndarray[float16]]`: for each requested `hidden` index, the per-letter vectors concatenated over proteins (BOS, EOS and pad removed). `None` = all layers.
  - `ss_probe(train_X, train_y, test_X, test_y, n_fit: int, seed: int = 0) -> dict`: sample `n_fit` training letters, standardize, fit `LogisticRegression(max_iter=1000)` (3 classes, lbfgs). Returns `{"q3": float, "recall_H": float, "recall_E": float, "recall_C": float}`.
  - `load_ss(name: str) -> tuple[list[str], list[str]]`: sequences and 3-state labels from `proteinea/secondary_structure_prediction` (`"train"` = `training_hhblits.csv`, `"cb513"` = `CB513.csv`), columns `input` and `dssp3`. Cut both to 1,022.

- [ ] **Step 1: Write the failing tests.**

```python
def test_perplexity_uniform_model():
    # a stub model whose logits are 0 for letter ids 4..23 and -1e9 elsewhere -> ppl == 20 within 1e-3

def test_perplexity_fixed_masks():
    # two calls with the same seqs and seed give identical ppl for the same model

def test_long_protein_rules():
    # perplexity on ["A"*1500, "MKV"*10] with any model: n_cut == 1, n_proteins == 2

def test_ss_probe_learns_signal():
    # X = one-hot of label + noise (N=3000, 8 dims); ss_probe(..., n_fit=2000) -> q3 > 0.9

def test_esm2_8m_ss_sanity():   # mark slow: @pytest.mark.slow
    # ESM-2 8M via load_esm2, last hidden, fit on 20k letters of "train", score on the first 50 CB513 proteins
    # q3 > 0.60 (always-coil is 0.44)
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_protein_score.py -q -m "not slow"`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the four functions in `score.py`. Batch proteins by sorted length until `batch_letters` is reached. Use `torch.no_grad()` and bf16 autocast on CUDA.
- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/test_protein_score.py -q`. Expected: 5 passed (the slow test runs on CPU in a few minutes).
- [ ] **Step 5: Commit** `feat(protein): scoreboard S1 perplexity and S2 probe (P1 task 4)`.

### Task 5: Scoreboard S3 (contacts from attention)

**Files:**
- Create: `src/looptf/protein/contacts.py`
- Test: `tests/test_protein_contacts.py`

**Interfaces:**
- Consumes: `ProteinOut.attn` (Task 1).
- Produces, in `looptf.protein.contacts`:
  - `safe_load_pickle(path) -> object`: a `pickle.Unpickler` subclass whose `find_class` allows only `("numpy.core.numeric", "_frombuffer")`, `("numpy._core.numeric", "_frombuffer")`, `("numpy", "dtype")`, `("numpy.core.multiarray", "_reconstruct")`, `("numpy._core.multiarray", "_reconstruct")`, `("numpy", "ndarray")` and raises `pickle.UnpicklingError` for anything else.
  - `load_proteinnet(split: str) -> list[dict]`: `split` in `"train" | "valid" | "test"`. File `{split}.pickle` from `proteinea/contact_prediction`. Each item has `primary` (str), `tertiary` (coordinates) and `valid_mask` (bool per letter). Returns `[{"id", "seq", "contacts": bool[L,L], "valid": bool[L]}]`, with `contacts = pairwise distance < 8.0` on `tertiary`. Print `tertiary`'s shape for the first protein once, and stop with a clear error if it is not `(L, 3)`.
  - `attention_features(tokens: LongTensor[1,T], attn: list[Tensor[1,H,T,T]], eos_id: int = 2) -> Tensor[L, L, n_maps]`: stack the maps (`n_maps = layer-steps × heads`), zero rows and columns of EOS, drop BOS and EOS, `symmetrize` (`x + x.T`), then `apc` (`x - a1*a2/a12`, sums over rows, columns, all). This must match HF `EsmContactPredictionHead.forward` up to the final linear layer.
  - `fit_contact_reader(feats: list[Tensor], labels: list[bool[L,L]], valids, min_sep: int = 6) -> LogisticRegression`: use pairs with `|i-j| >= min_sep` and both letters valid. `LogisticRegression(penalty="l1", C=0.15, solver="liblinear")`.
  - `contact_precision(reader, feats, labels, valids) -> dict`: for each protein and range (short 6–11, medium 12–23, long ≥24), take the top `L // 5` scored pairs (`i < j`, both valid) and the share that are real contacts. Average over proteins. Returns `{"p_l5_long", "p_l5_medium", "p_l5_short", "n_proteins", "n_skipped"}`. Skip proteins with `L < 5`, `L > 1022`, or no valid pair in a range (count them in `n_skipped`).

- [ ] **Step 1: Write the failing tests.**

```python
def test_safe_pickle_rejects_code(tmp_path):
    # pickle an object whose __reduce__ returns (os.system, ("echo hi",)); safe_load_pickle raises UnpicklingError

def test_features_match_hf_contact_head():
    # ESM-2 8M: hf = EsmForMaskedLM (fp32); ours = load_esm2(...)
    # one 80-letter protein; f = attention_features(tok, ours(tok, need_attn=True).attn)
    # pred = sigmoid(f @ hf.esm.contact_head.regression.weight.T + bias).squeeze(-1)
    # assert torch.allclose(pred, hf.predict_contacts(tok, attention_mask)[0], atol=1e-4)

def test_contacts_short_proteins():
    # proteins of length 3 and 20 (no pair 24+ apart) -> both counted in n_skipped for long range, no NaN

def test_precision_perfect_reader():
    # a reader stub whose scores equal the true contact map -> p_l5_long == 1.0 on a protein with >= L/5 long contacts
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_protein_contacts.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `contacts.py`. Write `symmetrize` and `apc` as small functions.
- [ ] **Step 4: Run** the tests. Expected: 4 passed.
- [ ] **Step 5: Check the coordinates.** Read the TAPE source for its ProteinNet dataset (GitHub `songlab-cal/tape`, file `tape/datasets.py`, class `ProteinnetDataset`). Write in `docs/protein/research-log.md` which atom `tertiary` holds and which distance rule TAPE uses. If TAPE uses a different rule from "< 8.0 on these coordinates", stop and report.
- [ ] **Step 6: Commit** `feat(protein): scoreboard S3 contacts from attention (P1 task 5)`.

### Task 6: Scoreboard runner and reference scores

**Files:**
- Create: `src/looptf/protein/scoreboard.py`, `scripts/protein_scoreboard.py`
- Modify: `scripts/protein_train.py` (pass the real quick scoreboard)
- Test: `tests/test_protein_scoreboard.py`

**Interfaces:**
- Consumes: `perplexity`, `embed_layers`, `ss_probe`, `load_ss` (Task 4); `load_proteinnet`, `attention_features`, `fit_contact_reader`, `contact_precision` (Task 5); `load_esm2`, `ProteinLM` (Task 1).
- Produces, in `looptf.protein.scoreboard`:
  - `class Scoreboard(quick: bool, device: str)`: loads all evaluation data once in `__init__` (held-out proteins from `data/protein/heldout/heldout.fasta`; SS train and CB513; ProteinNet `valid` + `test`). Fixed selections, seed 0: the 20 proteins that fit the contact reader come from `valid`, the rest of `valid` plus all of `test` are scored.
  - `Scoreboard.score(model) -> dict` with flat keys: `ppl`, `ss_q3`, `ss_recall_H`, `ss_recall_E`, `ss_recall_C`, `ss_layer` (the hidden index used), `contact_l5_long`, `contact_l5_medium`, `contact_l5_short`, `contact_n`. In full mode also `ss_q3_by_layer` (a list, one per hidden index) and `ss_best_layer`; `ss_q3` is then the best layer's score.
  - Sizes. Quick: S1 on the first 2,000 held-out proteins, S2 last hidden only with `n_fit=50_000`, S3 on the first 100 scored proteins. Full: S1 on all held-out proteins, S2 every hidden index with `n_fit=200_000`, S3 on all scored proteins.
- `scripts/protein_scoreboard.py --model {esm2_8m,esm2_35m,random_deep,random_shallow,random_looped,ckpt} [--ckpt PATH] [--quick]`: scores one model and writes `results/protein/reference/{name}.json` (or `{run}/full_{letters}.json` for a checkpoint). `random_*` = `ProteinLM` with seed 0 and no training, in the PD-002 option A shapes.

- [ ] **Step 1: Write the failing test** (mark `@pytest.mark.slow`):

```python
def test_quick_scoreboard_orders_models():
    sb = Scoreboard(quick=True, device="cuda" if torch.cuda.is_available() else "cpu")
    esm = sb.score(load_esm2("facebook/esm2_t6_8M_UR50D"))
    rnd = sb.score(ProteinLM(ProteinConfig()))
    assert esm["ppl"] < rnd["ppl"] - 3
    assert esm["ss_q3"] > rnd["ss_q3"] + 0.05
    assert esm["contact_l5_long"] > rnd["contact_l5_long"]
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_protein_scoreboard.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `scoreboard.py` and the script. In `scripts/protein_train.py`, build one `Scoreboard(quick=True)` before training and pass `score_fn=sb.score`.
- [ ] **Step 4: Run** the test. Expected: PASS. Note how long `Scoreboard.score` takes in quick mode on the GPU. Expected: under 5 minutes. If longer, report it before going on: it runs at every checkpoint.
- [ ] **Step 5: Reference scores.** Run `.venv/bin/python scripts/lock.py show` (expect nothing running). Then run, one at a time: `nice -n 10 .venv/bin/python scripts/protein_scoreboard.py --model esm2_8m`, then `esm2_35m`, `random_deep`, `random_shallow`, `random_looped`. Expected: five JSON files in `results/protein/reference/`. ESM-2 8M must beat every random model on all three checks. ESM-2 35M should beat ESM-2 8M on all three. If either does not hold, stop and report.
- [ ] **Step 6: Record** the reference scores as a table in `docs/protein/research-log.md` (new dated entry: ppl, Q3 and best layer, long / medium / short contact precision, contact protein count, for all five models).
- [ ] **Step 7: Commit** `feat(protein): scoreboard runner and reference scores (P1 task 6)`.

### Task 7: Dashboard (export script and HTML page)

**Files:**
- Create: `scripts/protein_dashboard_export.py`, `docs/protein/visual/training.html`
- Test: `tests/test_protein_dashboard.py`

**Interfaces:**
- Consumes: `results/protein/runs/*/metrics.jsonl` and `config.json` (Task 3); `results/protein/reference/*.json` (Task 6).
- Produces: `export(runs_root: Path, ref_root: Path) -> dict` in the script, and the file `docs/protein/visual/dashboard.json`: `{"generated": iso_time, "runs": [{"run", "model" ("deep"|"shallow"|"looped" from n_blocks/n_loops), "seed", "status" ("running" if last.pt is younger than 15 minutes else "stopped"), "train": [[letters, loss]...] thinned to at most 500 points, "ckpt": [{"letters", ...scores}]}], "reference": {"esm2_8m": {...}, "esm2_35m": {...}, "random_deep": {...}, ...}}`.

- [ ] **Step 1: Write the failing test:** build two fake runs in `tmp_path` (one deep, one looped; 1,200 train lines and 3 ckpt lines each) plus two fake reference files. Assert: 2 runs, model names `deep` and `looped`, `len(train) <= 500`, the 3 ckpt entries in letters order, both references present.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_protein_dashboard.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the export. Skip `results/protein/runs/stopped/`. Write the JSON with `indent=None` to keep it small.
- [ ] **Step 4: Run** the test. Expected: PASS.
- [ ] **Step 5: Build the page.** Read `docs/ui-guidelines.md` first and follow it. Use `docs/visual/training-curves.html` as the pattern for loading the data and drawing the charts. The page embeds the data at a `__DATA__` placeholder, as `scripts/protein_p0_page.template.html` does: the export script writes the final page with the JSON inlined, so the page works as a standalone file. Charts, each with the score on the y axis and letters seen (in billions) on the x axis, one line per run, colour by model (deep / shallow / looped), dashed line per seed 1, flat reference lines for ESM-2 8M and random weights:
  1. Training loss
  2. Held-out perplexity (lower is better)
  3. Helix / strand / coil Q3
  4. Strand recall
  5. Long-range contact precision (top L/5)
  Above the charts, in this order:
  - A **progress table**, one row per run: model, seed, status (running / stopped), letters seen, letter budget (`letters_total` from `config.json`), percent done, hours elapsed (`time` of the last line), hour budget (`hours`), and an estimated finish time (from the recent `letters_per_s`, capped by the hour budget). Show the page's own "data as of" time next to the table.
  - One short paragraph saying what each chart means in plain language.
  - A **scores table**: each run's latest checkpoint next to ESM-2 8M, ESM-2 35M and random weights (perplexity, Q3, strand recall, long-range contact precision).
  The export adds to each run in `dashboard.json`: `"letters_total"`, `"hours"`, `"elapsed_h"`, `"letters_per_s"` (mean of the last 10 train lines) and `"eta"` (ISO time, or null when stopped). Extend the Step 1 test: a run with `letters_total` 1e9, last line `letters` 2.5e8 at `time` 3600 s gives percent 25 and a non-null `eta` while running.
- [ ] **Step 6: Run** the export with the reference files and no runs. Expected: the page shows the reference lines and the table with references only. Open nothing in a browser (headless browsers hang on this machine).
- [ ] **Step 7: Make the page work on GitHub Pages.** The committed `docs/protein/visual/training.html` is the shareable copy (public URL `https://waltertan12.github.io/looped-transformer/protein/visual/training.html`). It must be a complete standalone document: start with `<!DOCTYPE html>`, include `<meta charset="utf-8">` and a viewport tag, inline the data (no fetch of other files), and load nothing from paths that are gitignored. `docs/housekeeping.md` explains why older pages break on GitHub Pages.
- [ ] **Step 8: Commit** `docs/protein/visual/training.html`, `docs/protein/visual/dashboard.json`, the export script and the test, with message `feat(protein): training dashboard (P1 task 7)`, and push. Every later refresh also commits and pushes the regenerated page. The main session also publishes the page as a claude.ai artifact: report the page path when done.

### Task 8: Docs

**Files:**
- Modify: `docs/protein/HANDOFF.md`, `docs/protein/plan.md`, `docs/protein/README.md`

- [ ] **Step 1:** In `plan.md`, mark P1 done in the steps table with the date.
- [ ] **Step 2:** In `HANDOFF.md`, rewrite "Running now" and "Next", add the commands to start a run (`scripts/protein_train.py ...`), to score a checkpoint (`scripts/protein_scoreboard.py --model ckpt --ckpt ...`) and to refresh the dashboard (`scripts/protein_dashboard_export.py`).
- [ ] **Step 3:** In `research-log.md`, append a `## <date> · Status snapshot` entry: what P1 built, the reference scores in one line each, the speed test result, next decision PD-003.
- [ ] **Step 4:** In `README.md`, add the reference scores under "Results" and the dashboard to the file map.
- [ ] **Step 5: Commit** `docs(protein): P1 done, reference scores, handoff (P1 task 8)` and push.
