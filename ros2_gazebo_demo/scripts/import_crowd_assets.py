#!/usr/bin/env python3
"""Turn the demo workflow's renders of a crowd world into the documentation's figures.

    gh workflow run demo.yml -f world=crowd_intertwined -f yolo=true -f gui=true
    git fetch origin ci-demo-assets-crowd_intertwined && mkdir /tmp/ci && git archive FETCH_HEAD | tar -x -C /tmp/ci
    python3 scripts/import_crowd_assets.py /tmp/ci --world crowd_intertwined --run-id <workflow run> --commit <sha>

Writes, under ``docs/figures/gazebo/crowd/``:

* ``<world>_hero.jpg``      chase camera with the YOLO26-S overlay inset, at the most crowded moment
* ``<world>_overlays.jpg``  the detector overlays of the oracle and of YOLO26-S at the same moments
* ``<world>_gui.jpg``       a Gazebo GUI screenshot (the world in Ogre2 with the detector panels)
* ``<world>.md``            provenance and the evaluator's report of each episode

Only images and streams the workflow recorded are used; nothing is redrawn.  Each run is one
episode: the images illustrate the loop, the numbers are that episode's.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "splicev_hil"))
sys.path.insert(0, str(ROOT / "scripts"))

import import_demo_assets as demo  # noqa: E402  (shared caption and font helpers)

FIG = ROOT / "docs" / "figures" / "gazebo" / "crowd"
RUNS = {"oracle": "oracle (ground truth)", "dpub": "YOLO26-S, published weights, CPU"}


def overlay_stamps(run: Path) -> List[int]:
    rows = [json.loads(line) for line in (run / "snapshots.jsonl").read_text().splitlines() if line.strip()]
    return sorted(int(r["stamp_sim_ns"]) for r in rows if r["topic"] == "/splicev/overlay")


def persons_in_view(run: Path) -> Dict[int, int]:
    """Truth persons per front-camera stamp (visible box at least 10 px high)."""
    from splicev_hil.evaluation.trace import load
    tr = load(str(run))
    return {s: sum(1 for b in boxes if b.class_id == 0 and b.visible_height >= 10.0)
            for (c, s), boxes in tr.truth.items() if c == 0}


def pick_times(run: Path, n: int, span_s: float = 6.0) -> Tuple[List[int], int]:
    """``n`` overlay stamps over ``span_s`` around the most crowded frame, and that frame."""
    stamps = overlay_stamps(run)
    crowd = persons_in_view(run)
    best = max(stamps, key=lambda s: (crowd.get(s, 0), -s))
    lo = best - int(span_s * 0.4e9)
    window = [s for s in stamps if lo <= s <= lo + int(span_s * 1e9)] or stamps
    k = min(n, len(window))
    return [window[round(i * (len(window) - 1) / max(1, k - 1))] for i in range(k)], best


def overlays(runs: List[Path], stamps: List[int], t0: int, out: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    fig, axes = plt.subplots(len(runs), len(stamps), figsize=(2.9 * len(stamps), 1.75 * len(runs) + 0.5),
                             squeeze=False)
    for i, run in enumerate(runs):
        for j, s in enumerate(stamps):
            ax = axes[i][j]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            p = run / "snapshots" / "splicev_overlay" / f"{s:015d}.jpg"
            if not p.exists():
                continue
            im = Image.open(p).convert("RGB")
            im = im.crop((0, int(0.30 * im.height), im.width, int(0.66 * im.height)))   # above the ego's hood
            ax.imshow(im)
            if i == 0:
                ax.set_title(f"t = {(s - t0) * 1e-9:.1f} s", fontsize=9, color="#52514e")
            if j == 0:
                ax.set_ylabel(RUNS.get(run.name, run.name).replace(", ", "\n", 1), fontsize=8.5, color="#0b0b0b")
    fig.suptitle(title, fontsize=10, color="#0b0b0b", x=0.01, ha="left")
    fig.tight_layout()
    png = out.with_suffix(".png")
    fig.savefig(png, dpi=130, facecolor="#fcfcfb")
    plt.close(fig)
    Image.open(png).convert("RGB").save(out, quality=88, optimize=True)
    png.unlink()


def hero(run: Path, stamp: int, t0: int, world: str, out: Path) -> bool:
    from PIL import Image
    chase = run / "snapshots" / "ego_chase_image" / f"{stamp:015d}.jpg"
    ov = run / "snapshots" / "splicev_overlay" / f"{stamp:015d}.jpg"
    if not (chase.exists() and ov.exists()):
        return False
    c = Image.open(chase).convert("RGB")
    o = Image.open(ov).convert("RGB")
    o = o.crop((0, 0, o.width, int(o.height * 0.66))).resize((380, int(380 * 0.66 * o.height / o.width)))
    frame = Image.new("RGB", (o.width + 4, o.height + 4), (252, 252, 251))
    frame.paste(o, (2, 2))
    c.paste(frame, (c.width - frame.width - 12, 12))
    demo._caption(c, f"Gazebo Harmonic (Ogre2)  ·  {world}  ·  {RUNS.get(run.name, run.name)} in the loop  ·  "
                     f"t = {(stamp - t0) * 1e-9:.1f} s")
    c.save(out, quality=86, optimize=True)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("assets", help="extracted ci-demo-assets-<world> tree")
    ap.add_argument("--world", required=True)
    ap.add_argument("--run-id", required=True, help="the demo workflow run")
    ap.add_argument("--commit", required=True, help="the commit it rendered")
    ap.add_argument("--cols", type=int, default=6)
    a = ap.parse_args(argv)
    src = Path(a.assets)
    runs = [src / "runs" / r for r in RUNS if (src / "runs" / r / "snapshots.jsonl").exists()]
    if not runs:
        print(f"no recorded runs with snapshots under {src / 'runs'}", file=sys.stderr)
        return 1
    FIG.mkdir(parents=True, exist_ok=True)
    from splicev_hil.evaluation.report import evaluate_run, run_markdown
    from splicev_hil.evaluation.trace import load
    t0 = int(load(str(runs[0])).ego[0, 0])
    stamps, best = pick_times(runs[0], a.cols)
    overlays(runs, stamps, t0, FIG / f"{a.world}_overlays.jpg",
             f"{a.world}: detector overlays at the same moments of the episodes")
    hero_run = next((r for r in runs if r.name == "dpub"), runs[0])
    made_hero = hero(hero_run, best, t0, a.world, FIG / f"{a.world}_hero.jpg")
    shots = sorted((src / "shots").glob("*.jpg"))
    if shots:
        from PIL import Image
        Image.open(shots[-1]).convert("RGB").save(
            FIG / f"{a.world}_gui.jpg", quality=86, optimize=True)
    lines = [f"# `{a.world}` rendered in Gazebo", "",
             f"Rendered and recorded by the `demo` workflow (run {a.run_id}, commit `{a.commit[:7]}`) on a GitHub-hosted "
             "runner: ROS 2 Jazzy, Gazebo Harmonic 8 with the Ogre2 engine, software rendering (Mesa llvmpipe), "
             "lockstep episodes. Each run is one episode; the numbers below are that episode's.", ""]
    for r in runs:
        m = evaluate_run(str(r), write=False)
        body = "\n".join("##" + line if line.startswith("#") else line for line in run_markdown(m).splitlines())
        lines += [f"## {RUNS.get(r.name, r.name)}", "", body, ""]
    (FIG / f"{a.world}.md").write_text("\n".join(lines))
    print("wrote", ", ".join(p.name for p in sorted(FIG.glob(f"{a.world}*"))), "" if made_hero else "(no hero frame)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
