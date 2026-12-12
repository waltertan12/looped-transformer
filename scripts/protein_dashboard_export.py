#!/usr/bin/env python
"""Protein training dashboard: read runs and reference scores, write dashboard.json and the page.

    nice -n 10 .venv/bin/python scripts/protein_dashboard_export.py
    # -> docs/protein/visual/dashboard.json and docs/protein/visual/training.html (data inlined)

Skips results/protein/runs/stopped/. A run with no ckpt lines, no config or missing fields still
shows up. After a refresh, commit both files and push.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TEMPLATE = REPO / "scripts" / "protein_dashboard.template.html"
OUT_DIR = REPO / "docs" / "protein" / "visual"
MAX_TRAIN = 500
RUNNING_S = 15 * 60
DROP_REF = {"ss_q3_by_layer"}
FIT_GAP = REPO / "results" / "protein" / "fit_gap" / "fit_gap.json"  # from scripts/protein_fit_gap.py


def _thin(pts: list, n: int = MAX_TRAIN) -> list:
    if len(pts) <= n:
        return pts
    idx = sorted({round(i * (len(pts) - 1) / (n - 1)) for i in range(n)})
    return [pts[i] for i in idx]


def _model_kind(cfg: dict) -> str:
    if cfg.get("n_loops", 1) > 1:
        return "looped"
    return "deep" if cfg.get("n_blocks", 6) >= 6 else "shallow"


def _clean(x):
    """NaN and inf are not valid JSON: turn them into null."""
    if isinstance(x, float) and (x != x or x in (float("inf"), float("-inf"))):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def _read_lines(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a half-written last line
    return out


def _run(d: Path, now: float) -> dict:
    cfg = {}
    if (d / "config.json").exists():
        try:
            cfg = json.loads((d / "config.json").read_text())
        except json.JSONDecodeError:
            pass
    lines = _read_lines(d / "metrics.jsonl")
    train = [x for x in lines if x.get("kind") == "train" and "letters" in x and "loss" in x]
    ckpt = sorted((x for x in lines if x.get("kind") == "ckpt" and "letters" in x), key=lambda x: x["letters"])
    # Liveness: the newer of last.pt and metrics.jsonl. last.pt alone goes stale between checkpoints (about 1 h apart).
    mtimes = [p.stat().st_mtime for p in (d / "last.pt", d / "metrics.jsonl") if p.exists()]
    age = now - max(mtimes) if mtimes else float("inf")
    total = cfg.get("letters_total")
    hours = cfg.get("hours")
    last = train[-1] if train else {}
    letters = last.get("letters", 0)
    elapsed_s = last.get("time", 0.0)
    status = "running" if age < RUNNING_S else "stopped"
    if total and letters >= total:
        status = "stopped"
    recent = [x["letters_per_s"] for x in train[-10:] if x.get("letters_per_s")]
    lps = sum(recent) / len(recent) if recent else None
    eta = None
    if status == "running" and lps and total:
        rem = (total - letters) / lps
        if hours:
            rem = min(rem, max(0.0, hours * 3600 - elapsed_s))
        eta = datetime.fromtimestamp(now + rem, timezone.utc).isoformat(timespec="seconds")
    return {
        "run": d.name, "model": _model_kind(cfg), "seed": cfg.get("seed", 0), "status": status,
        "letters": letters, "letters_total": total, "hours": hours,
        "elapsed_h": elapsed_s / 3600.0, "letters_per_s": lps, "eta": eta,
        "train": _thin([[x["letters"], x["loss"]] for x in train]),
        "ckpt": [{k: v for k, v in x.items() if k not in ("kind", "ss_q3_by_layer")} for x in ckpt],
    }


def _fit_gap(path: Path) -> list:
    """Train-pool vs held-out perplexity per checkpoint. Empty list when the file is missing or bad."""
    try:
        rows = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    keep = ("run", "shape", "letters_b", "train", "heldout", "gap")
    return [{k: r[k] for k in keep} for r in rows if all(k in r for k in keep)]


def export(runs_root: Path, ref_root: Path, fit_gap: Path = FIT_GAP) -> dict:
    now = time.time()
    runs = []
    if runs_root.exists():
        for d in sorted(runs_root.iterdir()):
            if d.is_dir() and d.name != "stopped":
                runs.append(_run(d, now))
    ref = {}
    if ref_root.exists():
        for p in sorted(ref_root.glob("*.json")):
            ref[p.stem] = {k: v for k, v in json.loads(p.read_text()).items() if k not in DROP_REF}
    return _clean({"generated": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds"), "runs": runs, "reference": ref,
                   "fit_gap": _fit_gap(fit_gap)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(REPO / "results/protein/runs"))
    ap.add_argument("--ref", default=str(REPO / "results/protein/reference"))
    ap.add_argument("--out", default=str(OUT_DIR))
    a = ap.parse_args()
    data = export(Path(a.runs), Path(a.ref))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(data, indent=None, separators=(",", ":"), allow_nan=False)
    (out / "dashboard.json").write_text(blob)
    page = TEMPLATE.read_text().replace("__DATA__", blob.replace("</", "<\\/"))
    (out / "training.html").write_text(page)
    print(f"{len(data['runs'])} runs, {len(data['reference'])} references -> {out}")


if __name__ == "__main__":
    main()
