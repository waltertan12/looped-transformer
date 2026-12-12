import importlib.util
import json
import os
import time
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "protein_dashboard_export", Path(__file__).resolve().parent.parent / "scripts" / "protein_dashboard_export.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def make_run(root, name, n_blocks, n_loops, seed=0, last_letters=2.5e8, age_s=0, ckpts=3):
    d = root / name
    d.mkdir(parents=True)
    cfg = {"run": name, "n_blocks": n_blocks, "n_loops": n_loops, "seed": seed, "letters_total": 1e9, "hours": 8.0}
    (d / "config.json").write_text(json.dumps(cfg))
    lines = []
    for i in range(1200):
        lines.append({"kind": "train", "step": i, "letters": last_letters * (i + 1) / 1200, "loss": 3.0 - i / 1000,
                      "letters_per_s": 70000.0, "time": 3600.0 * (i + 1) / 1200})
    for j in range(ckpts):  # written in reverse to test the sort
        k = ckpts - j
        lines.append({"kind": "ckpt", "step": k, "letters": 5e7 * k, "time": 10.0 * k, "ppl": 20.0 - k, "ss_q3": 0.5 + 0.01 * k})
    (d / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    last = d / "last.pt"
    last.write_bytes(b"x")
    t = time.time() - age_s
    os.utime(last, (t, t))
    os.utime(d / "metrics.jsonl", (t, t))
    return d


def test_export(tmp_path):
    runs, ref = tmp_path / "runs", tmp_path / "ref"
    ref.mkdir()
    make_run(runs, "deep0", 6, 1)
    make_run(runs, "looped1", 3, 2, seed=1, age_s=3600)
    (runs / "stopped").mkdir()
    make_run(runs / "stopped", "old", 6, 1)
    (ref / "esm2_8m.json").write_text(json.dumps({"ppl": 12.8, "ss_q3": 0.74}))
    (ref / "random_deep.json").write_text(json.dumps({"ppl": 36.0, "ss_q3": 0.51}))
    out = mod.export(runs, ref)
    assert len(out["runs"]) == 2
    by = {r["run"]: r for r in out["runs"]}
    assert by["deep0"]["model"] == "deep" and by["looped1"]["model"] == "looped"
    assert all(len(r["train"]) <= 500 for r in out["runs"])
    assert [c["letters"] for c in by["deep0"]["ckpt"]] == [5e7, 1e8, 1.5e8]
    assert set(out["reference"]) == {"esm2_8m", "random_deep"}
    # progress fields
    d = by["deep0"]
    assert d["status"] == "running" and by["looped1"]["status"] == "stopped"
    assert d["letters_total"] == 1e9 and d["hours"] == 8.0
    assert abs(d["letters"] / d["letters_total"] * 100 - 25) < 1e-6
    assert abs(d["elapsed_h"] - 1.0) < 1e-6
    assert d["eta"] is not None and by["looped1"]["eta"] is None
    json.dumps(out)


def test_tolerates_incomplete_run(tmp_path):
    runs, ref = tmp_path / "runs", tmp_path / "ref"
    ref.mkdir()
    d = runs / "fresh"
    d.mkdir(parents=True)
    (d / "metrics.jsonl").write_text("")
    d2 = runs / "nocfg"
    d2.mkdir()
    (d2 / "config.json").write_text(json.dumps({"n_blocks": 6, "n_loops": 1}))
    (d2 / "metrics.jsonl").write_text(json.dumps({"kind": "train", "step": 1, "letters": 1e5, "loss": 3.3, "time": 2.0}) + "\n")
    out = mod.export(runs, ref)
    assert len(out["runs"]) == 2
    assert all(r["eta"] is None or isinstance(r["eta"], str) for r in out["runs"])


def test_fit_gap_loads_and_tolerates_missing(tmp_path):
    import importlib.util, json
    spec = importlib.util.spec_from_file_location("dash", "scripts/protein_dashboard_export.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    assert m._fit_gap(tmp_path / "nope.json") == []
    p = tmp_path / "fg.json"
    p.write_text(json.dumps([{"run": "e1-x", "shape": "deep", "ckpt": "c.pt", "letters_b": 0.5, "train": 15.0, "heldout": 16.0, "gap": 1.0},
                             {"run": "bad"}]))
    assert m._fit_gap(p) == [{"run": "e1-x", "shape": "deep", "letters_b": 0.5, "train": 15.0, "heldout": 16.0, "gap": 1.0}]
