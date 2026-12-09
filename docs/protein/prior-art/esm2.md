# ESM-2 reference note

**Update 2026-12-09: the paper has now been read.** Walter uploaded the bioRxiv preprint v1 (posted 2022-07-21, CC-BY-NC-ND 4.0). It is saved at `papers/lin2022-esm2-biorxiv-v1.pdf`. Section 0 below lists what the paper says, with page numbers, and how our setup compares. Where section 0 disagrees with sections 1-11, section 0 wins. The older sections are kept as written.

Status before 2026-12-09: partial. The ESM-2 paper and its supplement could not be read (HTTP 403 on every bioRxiv, Science and Europe PMC route tried). Most ESM-2 training and evaluation numbers below are therefore **not verified**. What is verified is the architecture of the 8M model (from its HuggingFace config), the contact-prediction method (from Rao et al., read in the author's dissertation), the ESM-1b probe list (from the PNAS paper's PMC page), and the Frey et al. abstract.

How the facts were obtained: the fetch tool used for most pages is a summarizer. It returns text produced by a small model, not the page itself. Numbers taken from it are marked "summarizer fetch" and should be checked against the original before being cited.

Terms used below:
- **Masked language model (MLM)**: a model that hides some tokens in an input and is trained to predict them from the rest.
- **Perplexity**: how surprised a language model is by held-out data. Lower is better.
- **Contact**: two residues (amino acids) in a protein that sit close together in the folded 3D structure.
- **Attention map**: a square matrix per attention head in a transformer, giving how strongly each position attends to every other position.
- **Precision at L**: of the top L predicted contacts (L = protein length), the fraction that are real.

---

## 0. Verified from the paper (read 2026-12-09)

Source: Lin et al., "Language models of protein sequences at the scale of evolution enable accurate structure prediction", bioRxiv 10.1101/2022.07.20.500902 v1, file `papers/lin2022-esm2-biorxiv-v1.pdf`. Page numbers are the printed ones.

**Data (supplement 1.1.1, p. 27).**
- UniRef50, release 2021_04.
- Validation: 0.5% of UniRef50 (about 250,000 sequences) picked at random. Every training sequence that matches a validation sequence at 50% identity or more (MMseqs search) is removed from training.
- Removed: sequences labeled "artificial sequence" (1,027) and everything jackhmmer finds around 81 designed proteins (58,462).
- Sampling, quoted: "we sampled a minibatch of UniRef50 sequences for each training update. We then replaced each sequence with a sequence sampled uniformly from the corresponding UniRef90 cluster. This allowed ESM-2 models to train on over 60M protein sequences."

**Objective (main text p. 3, supplement p. 25).** Mask 15% of amino acids. Of those, 80% become the mask token, 10% a random token, 10% stay unchanged.

**Training (supplement 1.2.4, p. 28, and Table S1, p. 21).**
- No dropout anywhere (removed after ESM-1b, no loss seen).
- Adam, betas 0.9 and 0.98, eps 1e-8, weight decay 0.01 (0.1 for 15B).
- Learning rate warms up over 2,000 steps to 4e-4, then decays linearly to one tenth "over the 90% of training duration".
- 500,000 updates of 2 million tokens each, so about 1 trillion tokens (15B model: 270,000 updates of 3.2M tokens).
- Gradient clipping: none for 8M to 650M (clip norm 0), 1.0 for 3B and 15B.
- Long proteins are cropped to a random 1,024-token window. BOS and EOS mark the real start and end.
- RoPE position encoding. It helped small models, and the gain faded with size and training length.
- 8M model: 6 layers, width 320, 20 heads (Table S1).

**Ablation of UniRef90 sampling (supplement 1.2.5, p. 29, Table S2, p. 22).** A 150M model trained for 100,000 steps:

| Setting | long-range P@L | long-range P@L/5 | validation perplexity |
|---|---|---|---|
| Baseline (with UniRef90 sampling) | 0.381 | 0.626 | 8.42 |
| No UniRef90 sampling | 0.387 | 0.631 | 8.40 |
| No RoPE | 0.365 | 0.599 | 8.62 |
| Older UniRef data | 0.368 | 0.599 | 7.98 |

The authors write: "We do observe a slight regression when sampling from UniRef90 clusters, however we believe this difference is small and the UniRef90 cluster sampling is likely to help for the larger models." So **ESM-2's own test found no gain from UniRef90 sampling**, at about 200 billion tokens. They kept it on the belief that it helps bigger models. Our P2c result (no clear change at 2.5B letters) agrees with their test.

**Reported scores.** The 8M model reaches perplexity 10.45 on their validation set after 270,000 updates (main text p. 4). This is not comparable with our 12.86 for ESM-2 8M, which is measured on our own held-out set.

### Our setup compared with the paper

| | ESM-2 8M (paper) | Ours (P2b / P2c) | Matters? |
|---|---|---|---|
| Architecture | 6 layers, 320 wide, 20 heads, RoPE, no dropout | same (deep 6x1) | no |
| Masking | 15%, 80/10/10 | same | no |
| Crop | random 1,024 tokens, BOS/EOS | random 1,022 letters plus BOS/EOS (1,024 tokens) | no |
| Optimizer | Adam 0.9/0.98, eps 1e-8, wd 0.01 | AdamW, same numbers | no |
| LR schedule | warm-up 2,000 steps to 4e-4, linear to 1/10 | same shape, decayed over all steps after warm-up | small |
| Gradient clipping | none | clip norm 1.0 | small, probably |
| Batch | 2M tokens | 250k letters (8x smaller) | yes: more, noisier steps per letter |
| Letters seen | about 1 trillion | 2.5-5 billion (200-400x fewer) | yes: the main gap |
| Data | UniRef50 2021_04 | UniRef50 downloaded 2026-12-07 (bigger) | small |
| UniRef90 sampling | pick UniRef50 cluster, then a random UniRef90 member | same in P2c, off in P2b | P2c says no difference at 2.5B |
| Held-out rule | drop training sequences 50%+ identical to validation | P2b: exact copies. P2c: whole UniRef90 clusters holding a held-out protein (90%+ relatives) | yes: ours is looser, so our perplexity can be a little optimistic |
| Designed-protein filter | yes | no | small |
| Token dropout | in the released code (not described in the paper text) | yes | no |

---

## 1. Citation and links

| Source | Status | Link |
|---|---|---|
| Lin et al., "Evolutionary-scale prediction of atomic-level protein structure with a language model," *Science* 379(6637):1123–1130, 2023 (published 17 March 2023 per a search snippet). DOI 10.1126/science.ade2574 (DOI from the task brief). | **Not read** (403). Metadata from a search snippet. | https://www.science.org/doi/10.1126/science.ade2574 (403); https://pubmed.ncbi.nlm.nih.gov/36927031/ (cookie wall, no content) |
| Same paper, bioRxiv preprint, DOI 10.1101/2022.07.20.500902 (v2 and v3 tried). | **Not read** (403). | https://www.biorxiv.org/content/10.1101/2022.07.20.500902v3.full |
| Rao et al., "Transformer protein language models are unsupervised structure learners," ICLR 2021. | **Read**, as chapter 3 of Roshan Rao's 2021 UC Berkeley dissertation ("Training, Evaluating, and Understanding Evolutionary Models for Protein Sequences"). The ICLR paper itself was not read. | Dissertation: https://escholarship.org/uc/item/56r3b8dn (PDF fetched). ICLR poster page: https://iclr.cc/virtual/2021/poster/3016. bioRxiv DOI 10.1101/2020.12.15.422761 (403, not read). |
| Rives et al., "Biological structure and function emerge from scaling unsupervised learning to 250 million protein sequences," *PNAS* 118(15):e2016239118, 2021. PMID 33876751. | **Read** via summarizer fetch of the PMC page. | https://pmc.ncbi.nlm.nih.gov/articles/PMC8053943/ . bioRxiv DOI 10.1101/622803 (403, not read). |
| Frey et al., "Cramming Protein Language Model Training in 24 GPU Hours." | **Abstract read** (ICML 2024 workshop page, summarizer fetch). Full text not read (bioRxiv 403). | bioRxiv DOI 10.1101/2024.05.14.594108; https://icml.cc/virtual/2024/35925; OpenReview forum linked from that page: https://openreview.net/forum?id=2024---11-4acaad51 (not opened). |
| HuggingFace model `facebook/esm2_t6_8M_UR50D`, config.json. | **Read** directly (downloaded with `hf_hub_download`). | https://huggingface.co/facebook/esm2_t6_8M_UR50D |
| Facebook Research ESM repository, pre-trained model table. | **Read** via summarizer fetch. | https://github.com/facebookresearch/esm |

Unrelated document found along the way: Geiping and Goldstein, "Cramming: Training a Language Model on a Single GPU in One Day," ICML 2023. Only its header was read. It is about natural language, not proteins.

---

## 2. One-paragraph summary

ESM-2 is a transformer language model trained on protein amino-acid sequences only. It is trained with a masked language model objective: random residues are hidden and the model must predict them from the surrounding sequence. The paper's main claim, as described in a search snippet (not verified in the paper), is that as the model is scaled from 8M to 15B parameters, its perplexity on held-out sequences drops and its internal representations increasingly encode 3D structure. The same paper pairs ESM-2 with a structure predictor called ESMFold that takes a single sequence as input (from memory, not verified). The paper's headline is that structure prediction works without a multiple sequence alignment (MSA) (from memory, not verified).

---

## 3. Inputs and outputs

**Inputs (verified for the 8M model via HF config):**
- A single protein sequence, one token per residue. No MSA is needed for inference in the setup described in the search snippet (not verified in the paper).
- The HF config for the 8M model gives `vocab_size: 33`, `mask_token_id: 32`, `pad_token_id: 1`, `token_dropout: true`, `position_embedding_type: rotary`, `max_position_embeddings: 1026`. The rotary value means positions are encoded by rotating the query and key vectors, not by learned position embeddings.
- The exact token list (which of the 33 IDs are amino acids and which are special tokens) is **not verified**. From memory (not verified): 20 standard amino acids plus special tokens for padding, end-of-sequence, unknown, mask, and rare residues.

**Outputs:**
- Per-residue vectors: one hidden vector per token, of width `hidden_size` (320 for the 8M model). Verified from HF config.
- Per-residue letter probabilities: the masked-LM head gives a probability over the 33-token vocabulary at each position (architecture implied by `architectures: EsmForMaskedLM`, verified in HF config).
- Attention maps: one L×L map per head per layer, which the contact method in section 7 reads.

**Not used in training:** Not verified. The claim that ESM-2 trains on sequences alone, with no structures or MSAs, is from memory and needs checking against the paper's methods section.

---

## 4. Training data

Not verified from the paper. What the sources say:

- The NVIDIA BioNeMo docs (search snippet, not opened) say the original HF ESM-2 checkpoints used the **UniProt 2021_04** database and that the original authors did not publish their train/test splits.
- The ESM GitHub model table (summarizer fetch) gives the dataset as **"UR50/D 2021_04"** and the training sampling as **"UR50 (sample UR90)"**. This indicates UniRef50 with a UniRef90 sampling step. Exact meaning of the sampling is not verified.
- Validation set construction: not verified.
- Filtering against test sets: not verified.
- Release date: the GitHub table says "Released with Lin et al. 2022 (Aug 2022 update)" (summarizer fetch). Not verified against the paper.

### ESM-2's data compared with ours (added 2026-12-08)

All of it is real protein sequence. Neither ESM-2 nor we train on generated sequences, 3D structures (the PDB) or alignments. Some UniProt entries are proteins predicted from genome sequence rather than seen in a lab, but they are still copied from real genomes.

| | ESM-2 (from memory where marked) | Ours (verified from `data/protein/uniref50/build.json` and `scripts/protein_build_data.py`) |
|---|---|---|
| Source | UniRef50 release 2021_04 (GitHub table) | UniRef50 downloaded 2026-12-07 |
| What one training example is | For each UniRef50 cluster, a random member from its UniRef90 sub-clusters (GitHub table says "UR50 (sample UR90)", exact rule from memory) | The UniRef50 representative sequence only, one per cluster |
| Size | About 60M clusters, about 140M UniRef90 members (from memory) | 41.2M sequences, 12.7B letters |
| Length | Cropped to 1,024 positions (from memory) | Long proteins cropped to 1,022 letters at a random start, each time they are drawn |
| Held out | A share of UniRef50 clusters, with similar training sequences removed (from memory) | Swiss-Prot (reviewed) proteins created after May 2021: 10,326 after removing exact repeats. Only exact copies are removed from training |
| How much was read | About 1 trillion letters (500k steps × 2M tokens, from memory) | 2.5B letters per run (5B in P2a), about a fifth of one pass over the data |

What the differences mean for us:

- **UniRef90 sampling** is the main data lever we have not copied. Each cluster then shows up as many slightly different real variants instead of one fixed sequence, which is a direct lesson in which letters can swap. See PD-004 option D.
- **Our held-out set is easier for our models than for ESM-2.** We remove only exact copies, and our 2026 UniRef50 contains close relatives of proteins described after 2021. ESM-2's 2021 data mostly does not. Comparisons between our own models stay fair (all see the same data). The size of the gap to ESM-2's perplexity is probably understated somewhat.
- **We read far less.** At 2.5B letters we used about 0.25% of ESM-2's reading, so "train longer" is still a large unexplored lever.

---

## 5. Training recipe

**Not verified.** The paper's training details (masking rate, crop length, batch size, step count, total tokens, optimizer, learning rate and schedule, precision, hardware) are in the main text and supplement, and neither could be read.

From memory (not verified, do not cite): masking about 15% of tokens, crops of up to 1024 residues, AdamW, mixed precision, training on many GPUs for weeks.

The search snippet for the batch size and learning rate found nothing (see the search log in section 11).

What is verified about the 8M architecture (HF config): GELU activation, hidden size 320, intermediate (feed-forward) size 1280, 20 attention heads, 6 layers, LayerNorm epsilon 1e-5, all dropout probabilities 0.0 (`hidden_dropout_prob`, `attention_probs_dropout_prob`), `token_dropout: true`.

---

## 6. Model sizes

| Name (HF / repo) | Layers | Parameters | Embedding dim | Attention heads | Source |
|---|---|---|---|---|---|
| esm2_t6_8M_UR50D | 6 | 8M | 320 | **20** | Layers, width and heads: HF config, verified. Params: GitHub table, summarizer fetch. |
| esm2_t12_35M_UR50D | 12 | 35M | 480 | not verified | Layers, params, width: GitHub table, summarizer fetch. |
| esm2_t30_150M_UR50D | 30 | 150M | 640 | not verified | GitHub table, summarizer fetch. |
| esm2_t33_650M_UR50D | 33 | 650M | 1280 | not verified (NVIDIA doc snippet says 20; unverified) | GitHub table, summarizer fetch. |
| esm2_t36_3B_UR50D | 36 | 3B | 2560 | not verified (NVIDIA doc snippet says 40; unverified) | GitHub table, summarizer fetch. |
| esm2_t48_15B_UR50D | 48 | 15B | 5120 | not verified | GitHub table, summarizer fetch. |

The 8M row was checked against the HF config: 6 layers, hidden size 320, 20 heads, vocabulary 33. The "t6" in the name matches the 6 layers. The "8M" parameter count is not verified by the config alone (the config does not state a parameter count). Only the GitHub table gives it.

---

## 7. How they evaluate

### 7a. Perplexity

Not verified. The paper reports validation perplexity per model size (per the search snippet, the perplexity is correlated with structure accuracy). The 8M and 35M perplexity values are **not verified**.

### 7b. Unsupervised contact prediction (method from Rao et al., verified)

Method, read from Roshan Rao's dissertation, chapter 3 (the ICLR paper's content), sections 3.2 and 3.4 and appendices B.2 and B.7:

1. Run the protein sequence through the model once and collect every attention map (one per head per layer).
2. Symmetrize each map (average it with its transpose) and apply **APC** (average product correction, which removes background entropy and phylogeny effects). APC is defined as F_ij − (F_i F_j)/F, where F_i and F_j are row and column sums and F is the total sum (appendix B.2, equation B.1).
3. Feed the corrected maps into an **L1-regularized logistic regression**. Each residue pair (i, j) gets a probability of contact, using one weight per head per layer plus an intercept (appendix B.7, equations B.4–B.6). The regularization pushes most weights to zero.
4. Only the logistic regression is trained. Gradients do not flow back through the transformer. The prediction runs in one forward pass with no database search.
5. Rao's training set for the regression: the thesis says the weights were learned "on 20 structures" (Table 3.1 caption and appendix C.1). The number of training proteins in the ESM-2 paper's own evaluation is **not verified**.

Metric and ranges (thesis section 3.2 "Metrics"):
- Precision of the top L, L/2 and L/5 predicted contacts, where L is the protein length.
- **Short range**: |i − j| in [6, 12). **Medium range**: [12, 24). **Long range**: |i − j| ≥ 24.
- Local contacts [3, 6) are used only for secondary structure (thesis appendix B.9).
- The thesis states that the medium and long-range metric is "a standard metric reported in CASP" and is computed on the ProteinNet CASP12 test set (thesis chapter 2 text). The ESM-2 paper's own test set is **not verified**.

Numbers for ESM-2 8M and 35M contact precision: **not verified**. One third-party search snippet (a mirror of the fair-esm table, not opened) lists a 35M row of 28.8 and 16.4 for unsupervised contact prediction, with ambiguous column headers. Do not cite it without checking the original table.

Reference numbers from Rao's thesis, Table 3.1 (for ESM-1b, not ESM-2; 14,842 test structures; logistic regression trained on 20 structures). Percentages are precision values:

| Model | Sep 6–11 L | Sep 6–11 L/5 | Sep 12–23 L | Sep 12–23 L/5 | Sep ≥24 L | Sep ≥24 L/5 |
|---|---|---|---|---|---|---|
| ESM-1b | 21.6 | 52.7 | 26.2 | 56.4 | 41.1 | 66.1 |
| ESM-1 (34 layer) | 20.3 | 46.0 | 23.8 | 49.2 | 34.7 | 56.0 |

Columns are L and L/5 only. L/2 values are in the same table but omitted here.

### 7c. Structure prediction (ESMFold)

From memory (not verified): ESMFold predicts a 3D structure from one sequence with the ESM-2 embeddings feeding a folding head. The paper's structure accuracy numbers (TM-score, lDDT, comparison with AlphaFold2) are **not verified**.

### 7d. Other probes

Not verified for ESM-2.

---

## 8. ESM-1b evaluation methods (from Rives et al., PNAS 2021, summarizer fetch of the PMC page)

Each probe below is from the PNAS paper's section headings. Numbers are from a summarizer fetch of the PMC page and need checking against the original tables.

1. **Remote homology (section "Learning Encodes Remote Homology")**. Unsupervised nearest-neighbour search on embeddings over SCOPe domains. Rossmann-like folds and four- to eight-bladed β-propellers are excluded. Metrics: AUC and Hit-10, at fold and superfamily level. Summarizer numbers for the 34-layer UR50/S model: fold Hit-10 0.639, AUC 0.931; superfamily Hit-10 0.825, AUC 0.933.
2. **Secondary structure, linear (section "Linear Projections")**. Logistic regression on frozen representations, 8-class labels, fivefold cross-validation on 15,297 SCOPe structures. ESM-1b fold-level accuracy 70.6 ± 0.9 (vs HMM profile 48.0).
3. **Secondary structure, deep head (section "Deep Neural Network")**. NetSurf architecture on top of the embeddings, tested on CB513 and CASP13. ESM-1b 71.6 ± 0.1 on CB513 (HMM profile 71.2); 72.5 on CASP13 (HMM profile 72.3).
4. **Contact prediction, linear (section "Linear Projections")**. Two linear projections whose dot product predicts contacts. Metric top-L long-range precision. ESM-1b 49.2 (family), 43.5 (superfamily), 42.8 (fold). CCMpred about 32.6 at fold level.
5. **Contact prediction, deep head (section "Deep Neural Network")**. Dilated residual convolution on embeddings, RaptorX train set and CASP tests. ESM-1b 56.9 (Test), 47.4 (CASP11), 42.7 (CASP12), 35.9 (CASP13). The text and tables disagree on which model is the comparison, so do not cite the RaptorX comparison without rereading.
6. **Feature combination (sections "Secondary Structure" and "Residue–Residue Contacts")**. Transformer features added to NetSurf or RaptorX inputs. Reported: NetSurf + avg 73.7 (CB513), 75.1 (CASP13); RaptorX + cov 63.3 (Test) vs RaptorX 59.4.
7. **Mutation effect (section "Prediction of Mutational Effects")**. Supervised fine-tuning of the 34-layer model on Envision and DeepSequence deep mutational scans. Per protein 80/20 train/test, fivefold cross-validation, plus leave-one-out for new proteins. Metric not stated in the extracted text.
8. **Unsupervised analyses (sections "Learning Encodes Biochemical Properties," "Biological Variations Are Encoded in Representation Space," "Learning Encodes Alignment within a Protein Family")**. t-SNE, PCA and cosine similarity on embeddings. No trained head.

---

## 9. Cramming paper (Frey et al., 2024)

Abstract only (ICML 2024 workshop page, summarizer fetch). Full text not read.

- **Task**: train a performant protein language model within 24 hours on a single GPU. Fine-tuning per downstream task is capped at 10% of the budget (2.4 hours).
- **Model**: 67 million parameters. Layers, width and objective details: **not verified**.
- **Hardware**: a single GPU. The GPU model: **not verified**.
- **Comparison**: the abstract compares against ESM-3B, which the authors say used more than 15,000× the GPU hours. The abstract's comparison is "comparable performance" on downstream fitness tasks. It does not benchmark against ESM-2 as a measured comparison (ESM-2 is mentioned as motivation only). Exact metrics and numbers: **not verified**.
- Code: released as the LBSTER library (abstract, summarizer fetch).

---

## 10. What this means for replicating ESM-2 8M on one RTX 5090

Only facts from sources that bear on this:

- The 8M architecture is 6 layers, width 320, 20 heads, vocabulary 33, rotary positions (verified, HF config).
- The 8M parameter count (8M) is from the GitHub table (summarizer fetch).
- The original training token count, step count, and GPU-hours for ESM-2 8M are **not verified**. So the compute budget that the original used cannot be compared with one RTX 5090.
- The only single-GPU budget figure in the sources is Frey et al.'s 24 hours for a 67M-parameter model (abstract, summarizer fetch). Their 8M-scale result is not given in the abstract.
- The training data size (UniRef50 2021_04, per the GitHub table) is not verified in count of sequences or residues.

One-line estimate (not from any source): a 1-GPU, 24-hour budget is the most relevant published reference point, and it would need a token count from the Frey full text, which was not read.

---

## 11. Open questions and not verified

Could not read (blocked):
- The ESM-2 paper's main text, methods, supplement, and tables (Science and bioRxiv both returned 403; Europe PMC returned 403 or timed out; PubMed showed a cookie wall).
- The Rao ICLR paper itself (bioRxiv 403). The thesis chapter was used instead. Its content matches the ICLR paper's method by the thesis's own statement that the chapter is the ICLR paper, but the ICLR paper's wording was not read.
- The Frey et al. full text (bioRxiv 403).
- The Rives et al. PNAS full text (only a summarizer fetch of the PMC page).

Not verified for ESM-2:
- Training data sampling and validation construction, filtering against test sets, release date.
- All training hyperparameters: masking rate, crop length, batch size, steps, total tokens, optimizer, learning rate and schedule, precision, hardware, GPU-hours.
- Model sizes beyond the 8M row (heads for 35M and larger; parameter counts from the GitHub table only).
- Perplexity for 8M and 35M.
- Contact precision for 8M and 35M (only a third-party snippet, flagged as ambiguous).
- Structure prediction numbers (ESMFold).
- Whether ESM-2 trains on sequences alone with no MSA or structure input.

Other limits:
- The summarizer fetch returns model-generated text. Every number taken from it (Rives probes, GitHub table, Frey abstract) needs checking against the original.
- The NVIDIA BioNeMo snippet (dataset name, heads for 650M and 3B) came from a search result, not an opened page. Do not cite it.
