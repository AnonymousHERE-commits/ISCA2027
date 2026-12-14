#!/usr/bin/env python3
"""One picture of recorded episodes: the detector overlay at evenly spaced moments, one row per run.

    python3 scripts/contact_sheet.py runs/showcase/<stamp>              # every run below the folder
    python3 scripts/contact_sheet.py <run> <run> --cols 6 --out sheet.jpg

The frames are the overlay snapshots the recorder kept (launch argument
``snapshot_topics:=/splicev/overlay``).  The window opens 1 s before the first hazard pedestrian
starts walking and lasts ``--span`` seconds (10 by default).  Each row is labelled with the run's outcome
and recall from the repository's evaluator; the evaluations are written next to the sheet
(``<out>.md``).  Only images the recorder kept are shown; nothing is redrawn.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "splicev_hil"))

TOPIC = "/splicev/overlay"


def without_foreign_venvs() -> None:
    """Under the system Python, leave out the packages of a virtual environment that PYTHONPATH
    brings in (exported for a detector that runs on this computer, e.g. PyTorch in
    ~/venvs/splicev): that venv's numpy is not the one the system matplotlib and OpenCV are
    built against.  Run from inside a venv, its packages are the right ones and stay."""
    if sys.prefix != sys.base_prefix:
        return

    def in_venv(p: str) -> bool:
        q = Path(p or ".").resolve()
        return any((a / "pyvenv.cfg").is_file() for a in (q, *q.parents))
    sys.path[:] = [p for p in sys.path if not in_venv(p)]


def find_runs(paths: List[str]) -> List[Path]:
    runs: List[Path] = []
    for p in map(Path, paths):
        if (p / "snapshots.jsonl").exists():
            runs.append(p)
        elif p.is_dir():
            runs += sorted(d for d in p.iterdir() if (d / "snapshots.jsonl").exists())
    return runs


def snapshots(run: Path, topic: str = TOPIC) -> List[Tuple[int, Path]]:
    rows = [json.loads(line) for line in (run / "snapshots.jsonl").read_text().splitlines() if line.strip()]
    return sorted((int(r["stamp_sim_ns"]), run / r["file"]) for r in rows if r["topic"] == topic)


def evaluate(run: Path) -> Tuple[Optional[Dict[str, Any]], Optional[int], Optional[int]]:
    """The evaluator's metrics, the episode's first stamp and the first hazard's start (ns)."""
    try:
        from splicev_hil.evaluation.report import evaluate_run
        from splicev_hil.evaluation.trace import load
    except ImportError:
        return None, None, None
    try:
        tr = load(str(run))
        m = evaluate_run(str(run), write=False)
    except Exception as exc:   # an unfinished run still gets its pictures
        print(f"{run.name}: not evaluated ({exc})", file=sys.stderr)
        return None, None, None
    t0 = int(tr.ego[0, 0]) if tr.ego.size else None
    hazards = [p["name"] for p in (tr.scenario or {}).get("pedestrians", []) if p.get("role") == "hazard"]
    starts = [ev.get("trigger_s") for n, ev in (m.get("events", {}).get("pedestrians") or {}).items() if n in hazards]
    starts = [s for s in starts if s is not None]
    t_start = int(t0 + min(starts) * 1e9) if starts and t0 is not None else None
    return m, t0, t_start


def label(run: Path, m: Optional[Dict[str, Any]]) -> str:
    if m is None:
        return run.name
    ev = m.get("events", {})
    allh = ev.get("all_hazards") or ev.get("primary") or {}
    contact = allh.get("collision")
    sep = allh.get("min_separation_m")
    rec = ((m.get("detection") or {}).get("completed") or {}).get("recall") or {}

    def r(key: str) -> str:
        v = (rec.get(key) or {}).get("recall")
        return "–" if v is None else f"{v:.2f}"

    out = [run.name, str(m.get("comparator", ""))]
    out.append(f"contact {'yes' if contact else 'no'}" + ("" if sep is None else f", min sep {sep:.1f} m"))
    out.append(f"recall: reachable {r('reachable')}")
    out.append(f"heavy {r('vis:heavy')}, crowd {r('crowd:yes')}")
    return "\n".join(out)


def sheet(runs: List[Path], out: Path, cols: int = 6, span_s: float = 10.0,
          crop: Tuple[float, float] = (0.30, 0.66)) -> Path:   # rows of the frame kept: above the ego's hood
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    rows = []
    md = []
    for run in runs:
        snaps = snapshots(run)
        if not snaps:
            print(f"{run.name}: no {TOPIC} snapshots (launch with snapshot_topics:={TOPIC})", file=sys.stderr)
            continue
        m, t0, t_start = evaluate(run)
        lo = (t_start - 1_000_000_000) if t_start is not None else snaps[0][0]
        hi = lo + int(span_s * 1e9)
        window = [s for s in snaps if lo <= s[0] <= hi] or snaps
        k = min(cols, len(window))
        pick = [window[round(i * (len(window) - 1) / max(1, k - 1))] for i in range(k)]
        rows.append((run, m, t0, pick))
        if m is not None:
            from splicev_hil.evaluation.report import run_markdown
            md.append(run_markdown(m))
    if not rows:
        raise SystemExit("no run with overlay snapshots")
    fig, axes = plt.subplots(len(rows), cols, figsize=(2.9 * cols, 1.75 * len(rows) + 0.45), squeeze=False)
    for i, (run, m, t0, pick) in enumerate(rows):
        for j in range(cols):
            ax = axes[i][j]
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j >= len(pick):
                continue
            stamp, path = pick[j]
            im = Image.open(path).convert("RGB")
            im = im.crop((0, int(crop[0] * im.height), im.width, int(crop[1] * im.height)))
            ax.imshow(im)
            t = (stamp - t0) * 1e-9 if t0 is not None else stamp * 1e-9
            ax.set_title(f"t = {t:.1f} s", fontsize=8.5, color="#52514e", pad=2)
        axes[i][0].set_ylabel(label(run, m), fontsize=7.5, color="#0b0b0b", rotation=0, ha="right", va="center",
                              labelpad=8)
    fig.suptitle("Detector overlays of the recorded episodes (one row per run)", fontsize=10, color="#0b0b0b",
                 x=0.01, ha="left")
    fig.tight_layout()
    png = out.with_suffix(".png")
    fig.savefig(png, dpi=120, facecolor="#fcfcfb")
    plt.close(fig)
    Image.open(png).convert("RGB").save(out, quality=88, optimize=True)
    if png != out:
        png.unlink()
    if md:
        out.with_suffix(".md").write_text("\n\n".join(md) + "\n")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", help="run folders, or folders that contain runs")
    ap.add_argument("--out", help="output JPEG (default: <first path>/contact_sheet.jpg)")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--span", type=float, default=10.0, help="seconds shown from 1 s before the first crossing")
    a = ap.parse_args(argv)
    without_foreign_venvs()
    runs = find_runs(a.paths)
    if not runs:
        print("no run with snapshots.jsonl under " + ", ".join(a.paths), file=sys.stderr)
        return 1
    out = Path(a.out) if a.out else Path(a.paths[0]) / "contact_sheet.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(sheet(runs, out, a.cols, a.span))
    return 0


if __name__ == "__main__":
    sys.exit(main())
