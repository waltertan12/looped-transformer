"""Build the UniRef90 store: every UniRef90 sequence, grouped by its UniRef50 cluster (PD-007).

Training then picks a UniRef50 cluster uniformly and a UniRef90 member inside it, which is how ESM-2
sampled (from memory, see prior-art/esm2.md). Inputs in data/protein/raw/:
  uniref50.xml.gz    which UniRef90 clusters sit in which UniRef50 cluster, and their UniProt accessions
  uniref90.fasta.gz  the UniRef90 representative sequences
Held-out rule: a UniRef90 cluster is left out if any member is a held-out protein (by accession) or its
sequence equals a held-out sequence. This removes held-out proteins' close (90%+) relatives too.

  nice -n 10 .venv/bin/python scripts/protein_build_uniref90.py            # map, then store
  nice -n 10 .venv/bin/python scripts/protein_build_uniref90.py --stage map
Outputs data/protein/uniref90/: map.npz, train.u8, train.offsets.i64, train.cptr.i64, train.members.i64,
build.json. CPU only, uses about 3 cores (pigz, grep, python).
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from array import array
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from looptf.protein.data import _LUT, read_fasta  # noqa: E402

RAW = ROOT / "data/protein/raw"
OUT = ROOT / "data/protein/uniref90"
HELDOUT = ROOT / "data/protein/heldout/heldout.fasta"


def h64(b: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little")


def stream(cmd: str):
    p = subprocess.Popen(["bash", "-c", "set -o pipefail; " + cmd], stdout=subprocess.PIPE, bufsize=1 << 24)
    yield from p.stdout
    if p.wait() != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}")


def heldout():
    acc, seqs = set(), set()
    for header, seq in read_fasta(HELDOUT):
        acc.add(header.split("|")[1].encode())
        seqs.add(seq.upper().encode())
    return acc, seqs


def stage_map(xml: Path):
    """UniRef90 id hash -> UniRef50 cluster index, plus the hashes of UniRef90 clusters holding a held-out protein."""
    acc_ho, _ = heldout()
    h90, c50 = array("Q"), array("i")
    bad, ci, last_acc, n_lines = set(), -1, None, 0
    seen: set = set()
    pat = r'^(<entry id=|<property type="UniProtKB accession"|<property type="UniRef90 ID")'
    t0 = time.time()
    for line in stream(f"pigz -dc {xml} | LC_ALL=C grep -E '{pat}'"):
        n_lines += 1
        if line.startswith(b"<entry"):
            ci += 1
            seen = set()
            last_acc = None
            if ci % 2_000_000 == 0:
                print(f"[map] {ci:,} clusters, {len(h90):,} pairs, {time.time() - t0:.0f}s", flush=True)
        elif b"accession" in line:
            last_acc = line.split(b'value="')[1].split(b'"')[0]
        else:
            u = line.split(b'value="')[1].split(b'"')[0]
            if u not in seen:
                seen.add(u)
                hv = h64(u)
                h90.append(hv)
                c50.append(ci)
                if last_acc is not None and last_acc in acc_ho:
                    bad.add(hv)
            last_acc = None  # an accession belongs to the dbReference whose UniRef90 line follows it
    h = np.frombuffer(h90, dtype=np.uint64)
    c = np.frombuffer(c50, dtype=np.int32)
    h, first = np.unique(h, return_index=True)  # a UniRef90 cluster sits in one UniRef50 cluster
    c = c[first]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "map.npz", h90=h, c50=c, bad=np.array(sorted(bad), dtype=np.uint64), n50=np.int64(ci + 1))
    stats = {"n_uniref50": ci + 1, "n_uniref90_mapped": int(len(h)), "n_pairs_raw": len(h90),
             "n_uniref90_with_heldout": len(bad), "map_seconds": round(time.time() - t0)}
    print(json.dumps(stats), flush=True)
    return stats


def stage_store(fasta: Path, flush: int = 1 << 27):
    """Letters of every UniRef90 sequence in file order, then the cluster index files."""
    _, seq_ho = heldout()
    len_ho = {len(s) for s in seq_ho}
    offsets, hashes, excl = array("q", [0]), array("Q"), array("q")
    buf = bytearray()
    n_letters, rec_start = 0, 0
    t0 = time.time()
    out = open(OUT / "train.u8", "wb")

    def end_record():
        nonlocal n_letters
        L = len(buf) - rec_start
        if L in len_ho and bytes(buf[rec_start:]).upper() in seq_ho:
            excl.append(len(offsets) - 1)
        n_letters += L
        offsets.append(n_letters)

    started = False
    for line in stream(f"pigz -dc {fasta}"):
        if line[:1] == b">":
            if started:
                end_record()
                if len(buf) >= flush:
                    out.write(_LUT[np.frombuffer(bytes(buf), dtype=np.uint8)].tobytes())
                    buf.clear()
            started = True
            rec_start = len(buf)
            sp = line.find(b" ")
            hashes.append(h64(line[1:sp if sp > 0 else len(line)].rstrip()))
            if len(hashes) % 10_000_000 == 0:
                print(f"[store] {len(hashes):,} sequences, {n_letters / 1e9:.1f}B letters, {time.time() - t0:.0f}s", flush=True)
        else:
            buf += line.rstrip(b"\r\n")
    if started:
        end_record()
    out.write(_LUT[np.frombuffer(bytes(buf), dtype=np.uint8)].tobytes())
    out.close()
    np.frombuffer(offsets, dtype=np.int64).tofile(OUT / "train.offsets.i64")

    m = np.load(OUT / "map.npz")
    h90, c50, bad, n50 = m["h90"], m["c50"], m["bad"], int(m["n50"])
    rh = np.frombuffer(hashes, dtype=np.uint64)
    pos = np.searchsorted(h90, rh).clip(0, len(h90) - 1)
    found = h90[pos] == rh
    cl = np.where(found, c50[pos], -1).astype(np.int64)
    drop_heldout = np.isin(rh, bad)
    drop_exact = np.zeros(len(rh), bool)
    drop_exact[np.frombuffer(excl, dtype=np.int64)] = True
    keep = found & ~drop_heldout & ~drop_exact
    idx = np.nonzero(keep)[0]
    order = idx[np.argsort(cl[idx], kind="stable")]
    counts = np.bincount(cl[order], minlength=n50)
    nonempty = counts > 0
    cptr = np.concatenate([[0], np.cumsum(counts[nonempty])]).astype(np.int64)
    order.astype(np.int64).tofile(OUT / "train.members.i64")
    cptr.tofile(OUT / "train.cptr.i64")
    stats = {"n_seqs": len(rh), "n_letters": n_letters, "n_unmapped": int((~found).sum()),
             "n_dropped_heldout_cluster": int((found & drop_heldout).sum()), "n_dropped_exact": int(drop_exact.sum()),
             "n_members": int(len(order)), "n_clusters": int(nonempty.sum()), "n_uniref50": n50,
             "mean_members_per_cluster": round(len(order) / max(1, nonempty.sum()), 3),
             "store_seconds": round(time.time() - t0)}
    print(json.dumps(stats), flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["map", "store", "all"], default="all")
    ap.add_argument("--xml", default=str(RAW / "uniref50.xml.gz"))
    ap.add_argument("--fasta", default=str(RAW / "uniref90.fasta.gz"))
    ap.add_argument("--out", default=None, help="output folder (tests)")
    ap.add_argument("--heldout", default=None, help="held-out FASTA (tests)")
    a = ap.parse_args()
    global OUT, HELDOUT
    if a.out:
        OUT = Path(a.out)
    if a.heldout:
        HELDOUT = Path(a.heldout)
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {}
    if a.stage in ("map", "all"):
        stats |= stage_map(Path(a.xml))
    if a.stage in ("store", "all"):
        stats |= stage_store(Path(a.fasta))
    bj = OUT / "build.json"
    old = json.loads(bj.read_text()) if bj.exists() else {}
    bj.write_text(json.dumps(old | stats, indent=1))


if __name__ == "__main__":
    main()
