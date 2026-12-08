"""Build the held-out set and the UniRef50 token store.

  nice -n 10 .venv/bin/python scripts/protein_build_data.py heldout
  nice -n 10 .venv/bin/python scripts/protein_build_data.py uniref50
"""
import argparse
import datetime
import gzip
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from looptf.protein.data import build_store, read_fasta  # noqa: E402

DATA = ROOT / "data" / "protein"
HELDOUT_URL = (
    "https://rest.uniprot.org/uniprotkb/stream?query=reviewed:true+AND+"
    "date_created:%5B2021-05-01+TO+*%5D+AND+length:%5B30+TO+1022%5D&format=fasta"
)
UNIREF_URL = "https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz"


def heldout():
    d = DATA / "heldout"
    d.mkdir(parents=True, exist_ok=True)
    raw = d / "heldout_raw.fasta"
    urllib.request.urlretrieve(HELDOUT_URL, raw)
    seen, n = set(), 0
    with open(d / "heldout.fasta", "w") as out:
        for header, seq in read_fasta(raw):
            seq = seq.upper()
            if seq in seen:
                continue
            seen.add(seq)
            out.write(f">{header}\n{seq}\n")
            n += 1
    print(f"heldout proteins: {n}")


def uniref50():
    raw = DATA / "raw" / "uniref50.fasta.gz"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        subprocess.run(["curl", "-L", "-C", "-", "-o", str(raw), UNIREF_URL], check=True)
    exclude = {seq for _, seq in read_fasta(DATA / "heldout" / "heldout.fasta")}
    print(f"held-out sequences to exclude: {len(exclude)}", flush=True)
    with gzip.open(raw, "rt") as f:
        release = f.readline().strip()
    out = DATA / "uniref50"
    out.mkdir(parents=True, exist_ok=True)
    stats = build_store(raw, out / "train", exclude)
    stats["download_date"] = datetime.date.fromtimestamp(raw.stat().st_mtime).isoformat()
    stats["first_header"] = release
    (out / "build.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["heldout", "uniref50"])
    args = ap.parse_args()
    {"heldout": heldout, "uniref50": uniref50}[args.cmd]()
