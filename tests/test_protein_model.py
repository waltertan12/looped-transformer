import os

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")

import torch
from transformers import AutoTokenizer, EsmForMaskedLM

from looptf.protein.model import ProteinConfig, ProteinLM, load_esm2

NAME = "facebook/esm2_t6_8M_UR50D"
LETTERS = "LAGVSERTIDPKQNFYMHWC"


def _random_seqs(lengths, seed=0):
    g = torch.Generator().manual_seed(seed)
    return ["".join(LETTERS[i] for i in torch.randint(0, len(LETTERS), (n,), generator=g)) for n in lengths]


def test_matches_hf_esm2_8m():
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(NAME)
    hf = EsmForMaskedLM.from_pretrained(NAME, dtype=torch.float32, attn_implementation="eager").eval()
    ours = load_esm2(NAME).eval()
    seqs = _random_seqs([10, 57, 300])
    enc = tok(seqs, return_tensors="pt", padding=True)
    ids, am = enc["input_ids"], enc["attention_mask"]
    ids[1, 5] = tok.mask_token_id
    ids[1, 20] = tok.mask_token_id
    assert tok.mask_token_id == 32 and tok.pad_token_id == 1
    with torch.no_grad():
        hf_out = hf(input_ids=ids, attention_mask=am, output_hidden_states=True, output_attentions=True)
        out = ours(ids, need_attn=True)
    real = am.bool()
    assert len(out.hidden) == len(hf_out.hidden_states) == 7
    assert torch.allclose(out.logits[real], hf_out.logits[real], atol=1e-4)
    assert torch.allclose(out.hidden[-1][real], hf_out.hidden_states[-1][real], atol=1e-4)
    assert len(out.attn) == len(hf_out.attentions) == 6
    for a, b in zip(out.attn, hf_out.attentions):
        for i in range(ids.shape[0]):
            n = int(am[i].sum())
            assert torch.allclose(a[i, :, :n, :n], b[i, :, :n, :n], atol=1e-5)


def test_param_counts_and_shapes():
    deep = ProteinLM(ProteinConfig(n_blocks=6, n_loops=1))
    shallow = ProteinLM(ProteinConfig(n_blocks=3, n_loops=1))
    looped = ProteinLM(ProteinConfig(n_blocks=3, n_loops=2))
    assert deep.num_params() == 7_512_474 - 120 - 1  # HF count minus the contact head (120 + 1)
    assert shallow.num_params() == looped.num_params()
    x = torch.randint(4, 24, (2, 20))
    assert len(deep(x, need_attn=True).attn) == 6
    assert len(shallow(x, need_attn=True).attn) == 3
    out = looped(x, need_attn=True)
    assert len(out.attn) == 6 and len(out.hidden) == 7


def test_padding_does_not_change_outputs():
    torch.manual_seed(0)
    m = ProteinLM(ProteinConfig(n_blocks=3, n_loops=2)).eval()
    a = torch.randint(4, 24, (1, 12))
    b = torch.randint(4, 24, (1, 30))
    a[0, 3] = 32  # a mask token too, so token dropout sees real length
    batch = torch.full((2, 30), 1, dtype=torch.long)
    batch[0, :12] = a[0]
    batch[1] = b[0]
    with torch.no_grad():
        alone = m(a).logits
        padded = m(batch).logits
    # Tolerance: logits are ~40, and batching changes matmul shapes, so fp32 rounding alone gives
    # differences up to ~1e-4 (relative ~1e-6). A real padding bug (pad tokens leaking into attention
    # or token dropout) gives differences of order 0.1-1, far above this. The plan's first draft used
    # atol=1e-5, which is tighter than fp32 rounding; corrected 2026-12-07.
    assert torch.allclose(alone[0], padded[0, :12], atol=1e-4, rtol=1e-5)
    # Guard that the test can fail: corrupting one pad token into a real letter must change the output.
    leaky = batch.clone()
    leaky[0, 12] = 5
    with torch.no_grad():
        changed = m(leaky).logits
    assert (changed[0, :12] - alone[0]).abs().max() > 1e-2
