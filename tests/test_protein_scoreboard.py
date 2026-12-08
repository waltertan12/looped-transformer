import os

os.environ.setdefault("HF_HOME", "/mnt/data/walter/huggingface")

import pytest
import torch

from looptf.protein.model import ProteinConfig, ProteinLM, load_esm2
from looptf.protein.scoreboard import Scoreboard


@pytest.mark.slow
def test_quick_scoreboard_orders_models():
    sb = Scoreboard(quick=True, device="cuda" if torch.cuda.is_available() else "cpu")
    esm = sb.score(load_esm2("facebook/esm2_t6_8M_UR50D"))
    rnd = sb.score(ProteinLM(ProteinConfig()))
    assert esm["ppl"] < rnd["ppl"] - 3
    assert esm["ss_q3"] > rnd["ss_q3"] + 0.05
    assert esm["contact_l5_long"] > rnd["contact_l5_long"]
