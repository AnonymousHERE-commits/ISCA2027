#!/usr/bin/env python3
"""Turn the demo workflow's outputs into the repository's figures and example data.

    git fetch origin ci-demo-assets-crossing_demo && mkdir /tmp/assets && git archive FETCH_HEAD | tar -x -C /tmp/assets
    python3 scripts/import_demo_assets.py /tmp/assets --run-id <workflow run> --commit <sha>

Writes

* ``examples/data/gazebo_demo/<run>/``   the recorded streams (gzip), manifest and scenario
* ``docs/figures/gazebo/hero.jpg``       chase camera with the detector overlay inset
* ``docs/figures/gazebo/overlays.jpg``   the same rendered frames: oracle vs YOLO26-S
* ``docs/figures/gazebo/drive.gif``      the episode, chase camera and overlay side by side
* ``docs/figures/gazebo/gui.jpg``        the Gazebo GUI with the detector panels
* ``docs/figures/gazebo/SOURCE.md``      provenance

Only images and streams the workflow recorded are used; nothing is redrawn.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures" / "gazebo"
DATA = ROOT / "examples" / "data" / "gazebo_demo"
STREAMS = ("control", "ego", "pedestrians", "events", "frames", "truth")
LABEL = {"oracle": "oracle (ground truth, perfect)", "dpub": "YOLO26-S, published weights, CPU"}
SHORT = {"oracle": "oracle", "dpub": "YOLO26-S"}


def _font(size: int):
    from PIL import ImageFont
    import matplotlib.font_manager as fm
    return ImageFont.truetype(fm.findfont("DejaVu Sans"), size)


def _snap(run: Path, topic_dir: str, t: float) -> Optional[Path]:
    p = run / "snapshots" / topic_dir / f"{int(round(t * 1e9)):015d}.jpg"
    return p if p.exists() else None


def _caption(im, text: str, size: int = 15):
    from PIL import ImageDraw
    d = ImageDraw.Draw(im)
    f = _font(size)
    w = d.textlength(text, font=f)
    pad = 6
    d.rectangle([0, im.height - size - 2 * pad, w + 2 * pad, im.height], fill=(11, 11, 11))
    d.text((pad, im.height - size - pad - 1), text, fill=(240, 239, 236), font=f)
    return im


def hero(run: Path, t: float, out: Path) -> None:
    from PIL import Image
    chase = Image.open(_snap(run, "ego_chase_image", t)).convert("RGB")
    ov = Image.open(_snap(run, "splicev_overlay", t)).convert("RGB")
    ov = ov.crop((0, 0, ov.width, int(ov.height * 0.62))).resize((360, int(360 * 0.62 * ov.height / ov.width)))
    frame = Image.new("RGB", (ov.width + 4, ov.height + 4), (252, 252, 251))
    frame.paste(ov, (2, 2))
    chase.paste(frame, (chase.width - frame.width - 12, 12))
    _caption(chase, f"Gazebo Harmonic (Ogre2)  ·  {LABEL[run.name]} in the loop  ·  t = {t:.1f} s")
    chase.save(out, quality=86, optimize=True)


def overlays(runs: List[Path], times: List[float], visible: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    fig, axes = plt.subplots(len(runs), len(times), figsize=(2.7 * len(times), 2.0 * len(runs) + 0.4))
    for i, run in enumerate(runs):
        for j, t in enumerate(times):
            ax = axes[i][j]
            im = Image.open(_snap(run, "splicev_overlay", t)).convert("RGB")
            im = im.crop((int(0.45 * im.width), int(0.27 * im.height), int(0.95 * im.width), int(0.60 * im.height)))
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(f"t = {t:.1f} s", fontsize=9, color="#52514e")
            if j == 0:
                ax.set_ylabel(f"{SHORT[run.name]}\nvisible {visible[run.name]:.2f} s", fontsize=8.5, color="#0b0b0b")
    fig.suptitle("Detector overlays at the same moments of the two episodes (crop around the van)", fontsize=10,
                 color="#0b0b0b", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=130, facecolor="#fcfcfb")
    plt.close(fig)
    Image.open(out.with_suffix(".png")).convert("RGB").save(out, quality=88, optimize=True)
    out.with_suffix(".png").unlink()


def drive_gif(run: Path, t_from: float, t_to: float, step: float, out: Path) -> None:
    from PIL import Image
    frames = []
    t = t_from
    while t <= t_to + 1e-9:
        a, b = _snap(run, "ego_chase_image", t), _snap(run, "splicev_overlay", t)
        if a and b:
            chase = Image.open(a).convert("RGB").resize((480, 270))
            ov = Image.open(b).convert("RGB")
            ov = ov.crop((0, int(0.04 * ov.height), ov.width, int(0.64 * ov.height))).resize((450, 270))
            im = Image.new("RGB", (chase.width + ov.width + 6, 270), (252, 252, 251))
            im.paste(chase, (0, 0))
            im.paste(ov, (chase.width + 6, 0))
            _caption(im, f"t = {t:5.1f} s   {LABEL[run.name]}", size=13)
            frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=96))
        t += step
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(step * 1000), loop=0, optimize=True)


def first_visible(run: Path) -> Optional[float]:
    m = run / "metrics.json"
    if m.exists():
        ev = json.loads(m.read_text()).get("events", {})
        return ev.get("first_visible_s")
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("assets", help="extracted ci-demo-assets-<world> tree")
    ap.add_argument("--run-id", default="", help="workflow run id (provenance)")
    ap.add_argument("--commit", default="", help="commit the workflow ran (provenance)")
    ap.add_argument("--hero-run", default="dpub")
    ap.add_argument("--hero-t", type=float, default=12.2)
    a = ap.parse_args(argv)
    src = Path(a.assets)
    runs = [src / "runs" / r for r in ("oracle", "dpub") if (src / "runs" / r / "frames.jsonl").exists()]
    FIG.mkdir(parents=True, exist_ok=True)
    for run in runs:
        dst = DATA / run.name
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        for s in STREAMS:
            p = run / f"{s}.jsonl"
            if p.exists():
                with p.open("rb") as fi, gzip.open(dst / f"{s}.jsonl.gz", "wb", compresslevel=9) as fo:
                    shutil.copyfileobj(fi, fo)
        for f in ("run_manifest.json", "scenario.json"):
            shutil.copy2(run / f, dst / f)
    # first visibility from the evaluator, to align the overlay comparison
    import sys
    sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "splicev_hil"))
    from splicev_hil.evaluation.report import evaluate_run
    visible = {run.name: evaluate_run(str(run), write=False)["events"]["pedestrians"]["ped_1"]["first_visible_s"]
               for run in runs}
    hero(src / "runs" / a.hero_run, a.hero_t, FIG / "hero.jpg")
    if len(runs) == 2:
        t0 = min(visible.values())
        times = [round(t0 + d, 1) for d in (0.0, 0.1, 0.2, 0.4)]
        overlays(runs, times, visible, FIG / "overlays.jpg")
    drive_gif(src / "runs" / a.hero_run, 10.6, 15.4, 0.2, FIG / "drive.gif")
    shots = sorted((src / "shots").glob("gui_*.jpg"))
    if shots:
        from PIL import Image
        im = Image.open(shots[-3]).convert("RGB")
        im.resize((1400, int(1400 * im.height / im.width))).save(FIG / "gui.jpg", quality=82, optimize=True)
    manifest = json.loads((src / "assets_manifest.json").read_text()) if (src / "assets_manifest.json").exists() else {}
    (FIG / "SOURCE.md").write_text(
        "# Provenance of the Gazebo figures\n\n"
        f"Rendered and recorded by the `demo` workflow (run {a.run_id or manifest.get('workflow_run', '?')}, "
        f"commit `{a.commit or '?'}`, {manifest.get('created_utc', '?')}) on a GitHub-hosted runner: "
        "ROS 2 Jazzy, Gazebo Harmonic 8 with the Ogre2 engine, software rendering (Mesa llvmpipe), "
        "lockstep episodes of the `crossing_demo` world (40 km/h, TTC 1.6 s, two overlapping "
        "pedestrians behind a van, noon).\n\n"
        "| run | detector | latency mode |\n|---|---|---|\n"
        "| `oracle` | ground truth through the oracle backend (`oracle_perfect.yaml`) | deployment (declared service) |\n"
        "| `dpub` | YOLO26-S, published weights `yolo26s.pt`, ultralytics on the CPU | declared 2.515 ms |\n\n"
        "Each run is **one episode**: the images illustrate the loop, and the numbers in the visual tour are "
        "that episode's, not estimates of a detector's behaviour.  The streams are in "
        "`examples/data/gazebo_demo/`; `examples/09_gazebo_tour.py` re-evaluates them with the repository's "
        "evaluator.\n")
    print(f"imported {len(runs)} runs -> {DATA.relative_to(ROOT)}, figures -> {FIG.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
