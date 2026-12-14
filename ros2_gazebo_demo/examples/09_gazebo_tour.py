"""09 - A recorded Gazebo episode, re-evaluated: oracle vs the published YOLO26-S.

``examples/data/gazebo_demo/`` holds two lockstep episodes of the ``crossing_demo`` world
(40 km/h, TTC 1.6 s, two overlapping pedestrians behind a van) recorded by the ``demo``
workflow with Gazebo Harmonic and Ogre2 (``docs/figures/gazebo/SOURCE.md``): one with the
oracle (ground truth) and one with YOLO26-S (published weights, ultralytics on the CPU, declared
latency 2.515 ms).  The example runs the repository's evaluator on the recorded streams and
plots what the vehicle did.

One episode per detector: the numbers describe these two episodes, not the detectors.
"""
from __future__ import annotations

import gzip
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np

import _common
from splicev_hil import plotting as P
from splicev_hil.evaluation.report import evaluate_run, run_markdown

RUNS = {"oracle": ("oracle", P.ROLE["perfect"]), "dpub": ("YOLO26-S (published, CPU)", P.ROLE["reference"])}
SRC = _common.DATA / "gazebo_demo"


def available() -> bool:
    return all((SRC / r / "frames.jsonl.gz").exists() for r in RUNS)


def unpack(run: str, dst: Path) -> Path:
    d = dst / run
    d.mkdir(parents=True)
    for f in (SRC / run).iterdir():
        if f.suffix == ".gz":
            with gzip.open(f, "rb") as fi, (d / f.stem).open("wb") as fo:
                shutil.copyfileobj(fi, fo)
        else:
            shutil.copy2(f, d / f.name)
    return d


def main(out: Path, quick: bool = False) -> Dict[str, Any]:
    if not available():
        raise SystemExit(f"recorded runs not found under {SRC}")
    metrics, series = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for run in RUNS:
            d = unpack(run, Path(tmp))
            m = evaluate_run(str(d), write=False)
            metrics[run] = m
            (out / f"09_gazebo_tour_{run}.md").write_text(run_markdown(m))
            ego = [json.loads(l) for l in (d / "ego.jsonl").read_text().splitlines()]
            ctrl = [json.loads(l) for l in (d / "control.jsonl").read_text().splitlines()]
            series[run] = (np.array([e["t_ns"] * 1e-9 for e in ego]), np.array([e["v"] for e in ego]),
                           np.array([c["t_ns"] * 1e-9 for c in ctrl]), np.array([c["a_cmd"] for c in ctrl]))
    ev = {r: metrics[r]["events"]["pedestrians"]["ped_1"] for r in RUNS}

    plt = P.use()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.4, 4.0), gridspec_kw={"width_ratios": [1.25, 1.0]})
    t_lo = min(e["trigger_s"] for e in ev.values()) - 0.5
    for r, (name, c) in RUNS.items():
        t, v, _, _ = series[r]
        keep = (t > t_lo) & (t < t_lo + 5.0)
        a1.plot(t[keep], v[keep] * 3.6, color=c, label=name)
        tb = ev[r]["brake_onset_s"]
        a1.plot(tb, np.interp(tb, t, v) * 3.6, "o", color=c, ms=6, zorder=4)
        P.label_end(a1, tb, np.interp(tb, t, v) * 3.6, f"brake {tb:.2f} s", dx=8 if r == "dpub" else -8,
                    dy=6 if r == "dpub" else -10, ha="left" if r == "dpub" else "right", fontsize=8)
    tv = ev["oracle"]["first_visible_s"]
    a1.axvline(tv, color=P.INK2, lw=0.8, ls=(0, (2, 2)))
    P.label_end(a1, tv, 8, "pedestrian visible", dx=-4, ha="right", fontsize=8)
    a1.set_xlabel("simulation time (s)")
    a1.set_ylabel("ego speed (km/h)")
    a1.set_ylim(0, 45)
    a1.set_title("(a) Same street, same controller: speed of the two episodes")
    a1.legend(loc="lower left")
    # (b) the event ladder, relative to first visibility of each run
    steps = [("first_detected_s", "first detection"), ("first_reliable_s", "2-of-3 confirmed"),
             ("brake_onset_s", "brake onset")]
    for i, (r, (name, c)) in enumerate(RUNS.items()):
        base = ev[r]["first_visible_s"]
        xs = [1000 * (ev[r][k] - base) for k, _ in steps]
        ys = np.arange(len(steps))[::-1] + (0.14 if i == 0 else -0.14)
        a2.plot(xs, ys, "o", color=c, ms=7, label=f"{name}: closest {ev[r]['min_separation_m']:.2f} m", zorder=3)
        for x, y in zip(xs, ys):
            P.label_end(a2, x, y, f"{x:.0f} ms", dx=7, fontsize=7.5)
    a2.set_yticks(np.arange(len(steps))[::-1])
    a2.set_yticklabels([s for _, s in steps])
    a2.set_xlim(-15, 470)
    a2.set_ylim(-0.6, len(steps) - 0.4)
    a2.set_xlabel("time after the pedestrian becomes visible (ms)")
    a2.set_title("(b) The event ladder of each episode")
    a2.grid(axis="y", visible=False)
    a2.legend(loc="upper right", fontsize=8)
    rows = [[r] + [ev[r][k] for k, _ in steps] + [ev[r]["min_separation_m"], ev[r]["collision"]] for r in RUNS]
    P.save(fig, out / "09_gazebo_tour.png",
           (["run"] + [k for k, _ in steps] + ["min_separation_m", "collision"], rows))
    return {"oracle_detection_delay_s": ev["oracle"]["detection_delay_s"],
            "yolo_detection_delay_s": ev["dpub"]["detection_delay_s"],
            "brake_onset_s": ev["dpub"]["brake_onset_s"],
            "brake_onset_difference_s": ev["dpub"]["brake_onset_s"] - ev["oracle"]["brake_onset_s"],
            "oracle_min_separation_m": ev["oracle"]["min_separation_m"],
            "yolo_min_separation_m": ev["dpub"]["min_separation_m"],
            "yolo_recall_on_rendered_frames": metrics["dpub"]["detection"]["completed"]["recall"]["all"]["recall"]}


if __name__ == "__main__":
    _common.run(main, __doc__)
