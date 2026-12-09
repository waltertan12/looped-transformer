"""UniRef50 token store: one byte per letter, read from disk with np.memmap."""
import gzip
import os
from array import array
from pathlib import Path

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")

import numpy as np
import torch
from transformers import EsmTokenizer

BOS, PAD, EOS, UNK = 0, 1, 2, 3
MAX_LEN = 1022

# Byte -> id table from the ESM-2 tokenizer vocabulary. Unknown characters map to <unk>.
_vocab = EsmTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D").get_vocab()
_LUT = np.full(256, UNK, dtype=np.uint8)
for _c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ.-":
    if _c not in _vocab:  # J is not in the ESM vocabulary: it becomes <unk>
        continue
    _LUT[ord(_c)] = _vocab[_c]
    _LUT[ord(_c.lower())] = _vocab[_c]  # lowercase is uppercased first
del _vocab


def _encode_bytes(b: bytes) -> np.ndarray:
    return _LUT[np.frombuffer(b, dtype=np.uint8)]


def encode(seq: str) -> np.ndarray:
    """Letter ids only (no BOS/EOS), uint8. Matches EsmTokenizer ids."""
    return _encode_bytes(seq.encode("ascii", "replace"))


def read_fasta(path):
    """Yield (header, sequence). Handles .gz."""
    path = str(path)
    opener = gzip.open if path.endswith(".gz") else open
    header, parts = None, []
    with opener(path, "rt", encoding="ascii", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(parts)
                header, parts = line[1:], []
            elif line:
                parts.append(line.strip())
        if header is not None:
            yield header, "".join(parts)


def build_store(fasta_path, out_prefix, exclude: set, flush_bytes: int = 1 << 26) -> dict:
    """Stream a FASTA into {prefix}.u8 and {prefix}.offsets.i64 (n+1 offsets)."""
    out_prefix = str(out_prefix)
    Path(out_prefix).parent.mkdir(parents=True, exist_ok=True)
    offsets = array("q", [0])
    n_letters = n_excluded = n_unknown = 0
    buf, buf_n = [], 0
    with open(out_prefix + ".u8", "wb") as out:
        for _, seq in read_fasta(fasta_path):
            seq = seq.upper()
            if seq in exclude:
                n_excluded += 1
                continue
            ids = encode(seq)
            n_unknown += int((ids == UNK).sum())
            buf.append(ids.tobytes())
            buf_n += len(ids)
            n_letters += len(ids)
            offsets.append(n_letters)
            if buf_n >= flush_bytes:
                out.write(b"".join(buf))
                buf, buf_n = [], 0
        out.write(b"".join(buf))
    np.frombuffer(offsets, dtype=np.int64).tofile(out_prefix + ".offsets.i64")
    return {
        "n_seqs": len(offsets) - 1,
        "n_letters": n_letters,
        "n_excluded": n_excluded,
        "n_unknown": n_unknown,
    }


class TokenStore:
    def __init__(self, prefix):
        prefix = str(prefix)
        self.offsets = np.memmap(prefix + ".offsets.i64", dtype=np.int64, mode="r")
        self.letters = np.memmap(prefix + ".u8", dtype=np.uint8, mode="r")

        # Optional cluster files (UniRef90 store): pick a UniRef50 cluster uniformly, then a member in it.
        self.cptr = self.members = None
        if os.path.exists(prefix + ".cptr.i64"):
            self.cptr = np.memmap(prefix + ".cptr.i64", dtype=np.int64, mode="r")
            self.members = np.memmap(prefix + ".members.i64", dtype=np.int64, mode="r")

    def __len__(self):
        return len(self.offsets) - 1

    def get(self, i) -> np.ndarray:
        return np.asarray(self.letters[self.offsets[i] : self.offsets[i + 1]])

    def random_index(self, rng: np.random.Generator) -> int:
        """A uniform sequence, or with cluster files a uniform cluster then a uniform member of it."""
        if self.cptr is None:
            return int(rng.integers(len(self)))
        c = int(rng.integers(len(self.cptr) - 1))
        lo, hi = int(self.cptr[c]), int(self.cptr[c + 1])
        return int(self.members[lo + int(rng.integers(hi - lo))])


def sample_batch(store, rng: np.random.Generator, letters_per_batch: int, max_len: int = MAX_LEN):
    """Random sequences, long ones cropped at a random start, with BOS/EOS, padded with 1."""
    rows, total = [], 0
    while total < letters_per_batch:
        s = store.get(store.random_index(rng))
        if len(s) > max_len:
            start = int(rng.integers(len(s) - max_len + 1))
            s = s[start : start + max_len]
        rows.append(s)
        total += len(s)
    width = max(len(r) for r in rows) + 2
    toks = np.full((len(rows), width), PAD, dtype=np.int64)
    for k, r in enumerate(rows):
        toks[k, 0] = BOS
        toks[k, 1 : 1 + len(r)] = r
        toks[k, 1 + len(r)] = EOS
    return torch.from_numpy(toks), total
