import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location("fit_gap", ROOT / "scripts" / "protein_fit_gap.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_decode_inverts_encode():
    from looptf.protein.data import encode
    s = "MKTAYIAKQRQISFVKSHFSRQ"
    assert mod.decode(encode(s)) == s


def test_pick_ckpts_spacing(tmp_path):
    for b in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5):
        (tmp_path / f"ckpt_{int(b * 1e9):012d}.pt").touch()
    names = [p.stem for p in mod.pick_ckpts(tmp_path, every=2.0)]
    assert names == ["ckpt_000500000000", "ckpt_002500000000", "ckpt_004500000000"]
