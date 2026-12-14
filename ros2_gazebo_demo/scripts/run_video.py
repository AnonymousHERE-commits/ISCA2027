#!/usr/bin/env python3
"""A recorded episode as a video at the speed of simulated time: the detector overlay, smooth.

    python3 scripts/run_video.py runs/showcase/<stamp>              # every run below the folder
    python3 scripts/run_video.py <run> [--fps 30] [--out video.mp4]

A lockstep run with a slow detector pauses the world whenever the detector works, so the live
Gazebo window moves in bursts. The recorder keeps the overlay frames with their simulation
time stamps (launch argument ``snapshot_topics:=/splicev/overlay``; ``scripts/showcase.sh
--video`` keeps every one of them), and this script lays them out on the simulation clock: each
frame is shown until the next one's time, so the video plays the episode at its real speed,
with the boxes exactly when the detector delivered them. Nothing is redrawn or interpolated.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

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


def frames(run: Path, topic: str = TOPIC) -> List[Tuple[int, Path]]:
    rows = [json.loads(line) for line in (run / "snapshots.jsonl").read_text().splitlines() if line.strip()]
    return sorted((int(r["stamp_sim_ns"]), run / r["file"]) for r in rows if r.get("topic") == topic)


def write_video(run: Path, out: Path, fps: float, topic: str = TOPIC) -> Tuple[int, float]:
    """(video frames written, seconds of simulated time covered)."""
    import cv2  # type: ignore
    shots = frames(run, topic)
    if not shots:
        raise SystemExit(f"{run}: no {topic} frames recorded (run with snapshot_topics:={topic})")
    first = cv2.imread(str(shots[0][1]))
    if first is None:
        raise SystemExit(f"cannot read {shots[0][1]}")
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise SystemExit(f"OpenCV cannot write {out}")
    t0, t_end = shots[0][0], shots[-1][0]
    step = 1e9 / fps
    i, img, n = 0, first, 0
    t = float(t0)
    while t <= t_end + 1:
        while i + 1 < len(shots) and shots[i + 1][0] <= t:
            i += 1
            nxt = cv2.imread(str(shots[i][1]))
            if nxt is not None:
                img = nxt if nxt.shape[:2] == (h, w) else cv2.resize(nxt, (w, h))
        writer.write(img)
        n += 1
        t += step
    writer.release()
    return n, (t_end - t0) / 1e9


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="run folders, or a folder of runs (runs/showcase/<stamp>)")
    ap.add_argument("--fps", type=float, default=30.0, help="video frame rate (default 30, the camera's)")
    ap.add_argument("--out", help="output file (one run only; default <run>/overlay.mp4)")
    ap.add_argument("--topic", default=TOPIC)
    a = ap.parse_args(argv)
    without_foreign_venvs()
    runs = find_runs(a.paths)
    if not runs:
        print("no recorded runs (folders with snapshots.jsonl) in " + ", ".join(a.paths), file=sys.stderr)
        return 1
    if a.out and len(runs) > 1:
        print("--out needs exactly one run", file=sys.stderr)
        return 2
    for run in runs:
        out = Path(a.out) if a.out else run / "overlay.mp4"
        n, span = write_video(run, out, a.fps, a.topic)
        print(f"video: {out} ({len(frames(run, a.topic))} overlay frames over {span:.1f} s of simulated time, "
              f"{n} video frames at {a.fps:g} fps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
