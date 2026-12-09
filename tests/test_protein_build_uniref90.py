import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from looptf.protein.data import TokenStore, encode  # noqa: E402

XML = """<?xml version="1.0" encoding="ISO-8859-1" ?>
<UniRef50 xmlns="http://uniprot.org/uniref">
<entry id="UniRef50_A" updated="2026-11-04">
<representativeMember>
<dbReference type="UniProtKB ID" id="P1_X">
<property type="UniProtKB accession" value="P1"/>
<property type="UniRef90 ID" value="UniRef90_X"/>
</dbReference>
<sequence length="5" checksum="0">MKTAY</sequence>
</representativeMember>
<member>
<dbReference type="UniProtKB ID" id="P2_X">
<property type="UniProtKB accession" value="P2"/>
<property type="UniRef90 ID" value="UniRef90_X"/>
</dbReference>
</member>
<member>
<dbReference type="UniProtKB ID" id="HO1_Y">
<property type="UniProtKB accession" value="HO1"/>
<property type="UniRef90 ID" value="UniRef90_Y"/>
</dbReference>
</member>
</entry>
<entry id="UniRef50_B" updated="2026-11-04">
<representativeMember>
<dbReference type="UniParc ID" id="UPI1">
<property type="UniRef90 ID" value="UniRef90_Z"/>
</dbReference>
</representativeMember>
</entry>
<entry id="UniRef50_C" updated="2026-11-04">
<representativeMember>
<dbReference type="UniParc ID" id="UPI2">
<property type="UniRef90 ID" value="UniRef90_V"/>
</dbReference>
</representativeMember>
<member>
<dbReference type="UniParc ID" id="UPI3">
<property type="UniRef90 ID" value="UniRef90_U"/>
</dbReference>
</member>
</entry>
</UniRef50>
"""
FASTA = {"UniRef90_X": "MKTAYIAKQR", "UniRef90_Y": "GGGGSSSS", "UniRef90_Z": "ACDEFGHIK",
         "UniRef90_W": "LLLLLLLL", "UniRef90_V": "WWWWYYYY" * 20, "UniRef90_U": "PPPPQQ"}
HELDOUT = ">sp|HO1|NAME something\nGGGGSSSSA\n>sp|HO2|OTHER\nacdefghik\n"


def test_build(tmp_path):
    with gzip.open(tmp_path / "u50.xml.gz", "wt") as f:
        f.write(XML)
    with gzip.open(tmp_path / "u90.fasta.gz", "wt") as f:
        for k, s in FASTA.items():
            f.write(f">{k} Some name n=1 Tax=x RepID=y\n")
            for j in range(0, len(s), 60):
                f.write(s[j:j + 60] + "\n")
    (tmp_path / "ho.fasta").write_text(HELDOUT)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/protein_build_uniref90.py"), "--xml", str(tmp_path / "u50.xml.gz"),
                        "--fasta", str(tmp_path / "u90.fasta.gz"), "--out", str(out), "--heldout", str(tmp_path / "ho.fasta")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    st = json.loads((out / "build.json").read_text())
    assert st["n_uniref50"] == 3 and st["n_uniref90_mapped"] == 5 and st["n_uniref90_with_heldout"] == 1
    assert st["n_seqs"] == 6 and st["n_unmapped"] == 1  # W is in no cluster
    assert st["n_dropped_heldout_cluster"] == 1  # Y holds held-out accession HO1
    assert st["n_dropped_exact"] == 1  # Z equals held-out HO2's sequence (case ignored)
    assert st["n_members"] == 3 and st["n_clusters"] == 2  # A: {X}, C: {V, U}; B is empty
    store = TokenStore(out / "train")
    names = list(FASTA)
    for i, k in enumerate(names):
        assert store.get(i).tolist() == encode(FASTA[k]).tolist()
    clusters = [sorted(names[m] for m in store.members[store.cptr[c]:store.cptr[c + 1]]) for c in range(len(store.cptr) - 1)]
    assert clusters == [["UniRef90_X"], ["UniRef90_U", "UniRef90_V"]]
