"""Build the protein results page (docs/protein/visual/results.html).

Reads checkpoint curves from results/protein/runs/*/metrics.jsonl and the full
scoreboards from results/protein/reference/, and inlines them into
scripts/protein_results.template.html at __DATA__. CPU only, a few seconds.

    nice -n 10 .venv/bin/python scripts/protein_results_export.py
"""
import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results/protein/runs"
REF = ROOT / "results/protein/reference"
TEMPLATE = ROOT / "scripts/protein_results.template.html"
OUT = ROOT / "docs/protein/visual/results.html"

# Unique weights per shape, counted from ProteinLM (see research-log, P2b).
PARAMS = {"shallow": 3813473, "looped": 3813473, "deep": 7512353}
SCORE_KEYS = ["ppl", "ss_q3", "contact_l5_long", "contact_l5_medium", "contact_l5_short"]


def shape(cfg):
    if cfg["n_loops"] > 1:
        return "looped"
    return "deep" if cfg["n_blocks"] >= 6 else "shallow"


def full_scores(run):
    files = sorted((REF / run).glob("full_*.json"))
    if not files:
        return None
    d = json.loads(files[-1].read_text())
    return {k: round(d[k], 4) for k in SCORE_KEYS} | {"ss_best_layer": d.get("ss_best_layer")}


def main():
    runs = []
    for name in ["p2b-shallow-s0", "p2b-shallow-s1", "p2b-looped-s0", "p2b-looped-s1",
                 "p2b-deep-s0", "p2b-deep-s1", "p2a-deep-s0", "p2a-deep-s1"]:
        cfg = json.loads((RUNS / name / "config.json").read_text())
        curve = []
        for line in (RUNS / name / "metrics.jsonl").read_text().splitlines():
            d = json.loads(line)
            if d.get("kind") == "ckpt":
                curve.append([round(d["letters"] / 1e9, 3), round(d["ppl"], 3), round(d["ss_q3"], 4),
                              round(d["contact_l5_long"], 4)])
        runs.append({"name": name, "phase": name[:3].upper(), "shape": shape(cfg), "seed": cfg["seed"],
                     "blocks": cfg["n_blocks"], "loops": cfg["n_loops"],
                     "letters": cfg["letters_total"] / 1e9, "curve": curve, "full": full_scores(name)})
    refs = {}
    for key in ["esm2_8m", "esm2_35m", "random_deep"]:
        d = json.loads((REF / f"{key}.json").read_text())
        refs[key] = {k: round(d[k], 4) for k in SCORE_KEYS}
    p2a = [r["full"] for r in runs if r["phase"] == "P2A"]
    noise = {k: round(abs(p2a[0][k] - p2a[1][k]), 4) for k in ["ppl", "ss_q3", "contact_l5_long"]}
    blob = json.dumps({"runs": runs, "refs": refs, "params": PARAMS, "noise": noise,
                       "generated": datetime.date.today().isoformat()}, separators=(",", ":"))
    page = TEMPLATE.read_text().replace("__DATA__", blob.replace("</", "<\\/"))
    OUT.write_text(page)
    print(f"{len(runs)} runs -> {OUT}")


if __name__ == "__main__":
    main()
