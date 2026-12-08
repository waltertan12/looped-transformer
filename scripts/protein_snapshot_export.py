"""Build the protein snapshot page (docs/protein/visual/snapshot.html).

A one-page brief of all protein-track work, for choosing a direction. Reads the full
scoreboards in results/protein/reference/ and results/protein/p0/p0_ours.json, and inlines
them into scripts/protein_snapshot.template.html at __DATA__. The prose in the template is
written by hand: update it when the findings or open decisions change.

    .venv/bin/python scripts/protein_snapshot_export.py
"""
import datetime
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "results/protein/reference"


def full(run):
    d = json.loads(Path(sorted(glob.glob(str(REF / run / "full_*.json")))[-1]).read_text())
    return [round(d["ppl"], 3), round(d["ss_q3"], 4), round(d["contact_l5_long"], 4)]


def ref(name):
    d = json.loads((REF / f"{name}.json").read_text())
    return [round(d["ppl"], 3), round(d["ss_q3"], 4), round(d["contact_l5_long"], 4)]


def main():
    data = {s: [full(f"p2b-{s}-s0"), full(f"p2b-{s}-s1")] for s in ["shallow", "looped", "deep"]}
    data["deep5"] = [full("p2a-deep-s0"), full("p2a-deep-s1")]
    data |= {"esm8": ref("esm2_8m"), "esm35": ref("esm2_35m"), "random": ref("random_deep")}
    p0 = json.loads((ROOT / "results/protein/p0/p0_ours.json").read_text())["models"]
    data["aa"] = {k: [v["label"], round(v["group_match"], 2), round(v["r_hydropathy_pc"][0], 3),
                      round(v["clustering"]["kmeans"]["ari"], 3)] for k, v in p0.items()}
    data["generated"] = datetime.date.today().isoformat()
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out = ROOT / "docs/protein/visual/snapshot.html"
    out.write_text((ROOT / "scripts/protein_snapshot.template.html").read_text().replace("__DATA__", blob))
    print("->", out)


if __name__ == "__main__":
    main()
