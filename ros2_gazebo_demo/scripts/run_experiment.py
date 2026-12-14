#!/usr/bin/env python3
"""Run an experiment campaign: every comparator x timing mode x scenario of an experiment file,
one ``ros2 launch splicev_bringup experiment.launch.py`` episode each, then evaluate and compare.

    python3 scripts/run_experiment.py configs/experiments/phase5_occlusion.yaml \\
        --worlds generated_worlds/phase5 --runs runs/phase5 [--only splicev-e-ve2302] \\
        [--timing lockstep-deployment] [--max 10] [--dry-run] [--gui]

Run ids are deterministic (``<comparator>__<timing>__<scenario_id>``); an existing run
directory with a manifest is skipped unless ``--redo``, so an interrupted campaign resumes.
Episodes run one at a time (they share the board).  Each episode runs in its own Gazebo
transport partition (``GZ_PARTITION`` in the environment of its ``ros2 launch`` and
``gz_partition:=``), and whatever of it outlives the launch (Gazebo slow to stop, or the nodes of
a timed-out launch) is stopped before the next episode starts, so it can neither answer the next
episode's bridge nor take its CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "splicev_hil"))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "splicev_bringup"))

from splicev_bringup.launch_util import run_processes, stop_processes  # noqa: E402

TIMING = {
    "realtime": ("realtime", "none"),
    "lockstep-deployment": ("lockstep", "deployment"),
    "lockstep-measured": ("lockstep", "measured"),
}


@dataclass(frozen=True)
class Episode:
    comparator: str
    backend: str
    timing: str
    scenario_dir: str
    scenario_id: str
    run_root: str

    @property
    def run_id(self) -> str:
        return f"{self.comparator}__{self.timing}__{self.scenario_id}"

    @property
    def run_dir(self) -> Path:
        return Path(self.run_root) / self.run_id


def load_yaml(path: str) -> Dict:
    import yaml
    with open(path) as fh:
        return yaml.safe_load(fh)


def ensure_worlds(cfg_path: str, worlds: str) -> List[Path]:
    """Scenario bundles of the experiment (generated when the directory has no index)."""
    out = Path(worlds)
    if not (out / "index.json").exists():
        subprocess.run([sys.executable, "-m", "splicev_hil", "scenarios", cfg_path, "--out", str(out)], check=True,
                       env=dict(os.environ, PYTHONPATH=str(ROOT / "ros2_ws" / "src" / "splicev_hil")))
    index = json.loads((out / "index.json").read_text())
    return [out / row["scenario_id"] for row in index]


def plan(cfg: Dict, scenario_dirs: Sequence[Path], run_root: str, only: Sequence[str] = (),
         timings: Sequence[str] = (), limit: int = 0) -> List[Episode]:
    comps = [c for c in cfg["comparators"] if not only or c["name"] in only]
    modes = list(timings) or list(cfg.get("timing_modes", ["realtime"]))
    for m in modes:
        if m not in TIMING:
            raise ValueError(f"unknown timing mode {m!r}; use one of {sorted(TIMING)}")
    eps: List[Episode] = []
    for m in modes:
        for d in scenario_dirs:
            sid = d.name
            for c in comps:
                eps.append(Episode(c["name"], c["backend"], m, str(d), sid, run_root))
    return eps[:limit] if limit else eps


def command(ep: Episode, gui: bool = False, enable_motion: bool = True, extra: Sequence[str] = (),
            partition: str = "") -> List[str]:
    mode, latency = TIMING[ep.timing]
    args = {
        "scenario_dir": os.path.abspath(ep.scenario_dir),
        "backend_config": ep.backend,
        "comparator": ep.comparator,
        "mode": mode,
        "latency_mode": latency,
        "enable_motion": str(enable_motion).lower(),
        "record": "true",
        "run_root": os.path.abspath(ep.run_root),
        "run_id": ep.run_id,
        "gui": str(gui).lower(),
        "headless_rendering": str(not gui).lower(),
        "follow_ego": str(gui).lower(),
    }
    if partition:
        args["gz_partition"] = partition
    return ["ros2", "launch", "splicev_bringup", "experiment.launch.py"] + [f"{k}:={v}" for k, v in args.items()] + list(extra)


def done(ep: Episode) -> bool:
    m = ep.run_dir / "run_manifest.json"
    if not m.exists():
        return False
    try:
        return "counts" in json.loads(m.read_text())
    except json.JSONDecodeError:
        return False


def reap_run(partition: str, world_sdf: str, grace_s: float = 5.0) -> int:
    """Stop what is left of an episode (its partition, or ``gz sim`` on its world); returns how
    many processes could not be stopped."""
    return stop_processes(lambda: run_processes(partition, world_sdf=world_sdf), grace_s=grace_s)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("experiment")
    ap.add_argument("--worlds", help="scenario bundle directory (default generated_worlds/<name>)")
    ap.add_argument("--runs", help="run root (default runs/<name>)")
    ap.add_argument("--only", nargs="*", default=[], help="comparator names")
    ap.add_argument("--timing", nargs="*", default=[], choices=sorted(TIMING))
    ap.add_argument("--max", type=int, default=0, help="at most this many episodes")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--no-motion", action="store_true", help="controller commands zero speed")
    ap.add_argument("--timeout-s", type=float, default=0.0, help="wall-clock limit per episode (0: 60 s + 40x duration)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args(argv)

    cfg = load_yaml(a.experiment)
    name = cfg.get("name", Path(a.experiment).stem)
    worlds = a.worlds or str(ROOT / "generated_worlds" / name)
    runs = a.runs or str(ROOT / "runs" / name)
    dirs = ensure_worlds(a.experiment, worlds)
    eps = plan(cfg, dirs, runs, a.only, a.timing, a.max)
    print(f"{len(eps)} episodes ({name})", file=sys.stderr)
    failures = 0
    for i, ep in enumerate(eps, 1):
        partition = f"splicev_{os.getpid()}_{i}"
        cmd = command(ep, a.gui, not a.no_motion, partition=partition)
        if a.dry_run:
            print(shlex.join(cmd))
            continue
        if done(ep) and not a.redo:
            print(f"[{i}/{len(eps)}] {ep.run_id}: done, skipped", file=sys.stderr)
            continue
        spec = json.loads((Path(ep.scenario_dir) / "scenario.json").read_text())
        timeout = a.timeout_s or 60.0 + 40.0 * float(spec.get("duration_s", 14.0))
        t0 = time.monotonic()
        print(f"[{i}/{len(eps)}] {ep.run_id}", file=sys.stderr)
        try:
            r = subprocess.run(cmd, cwd=str(ROOT), timeout=timeout, env=dict(os.environ, GZ_PARTITION=partition))
            ok = r.returncode == 0 and done(ep)
        except subprocess.TimeoutExpired:
            ok = False
        if reap_run(partition, str(Path(ep.scenario_dir).resolve() / "world.sdf")):
            print(f"    processes of partition {partition} did not exit", file=sys.stderr)
        if not ok:
            failures += 1
            print(f"    FAILED after {time.monotonic() - t0:.0f} s", file=sys.stderr)
    if a.dry_run or a.no_eval:
        return 0
    env = dict(os.environ, PYTHONPATH=str(ROOT / "ros2_ws" / "src" / "splicev_hil"))
    done_dirs = [str(ep.run_dir) for ep in eps if done(ep)]
    if done_dirs:
        subprocess.run([sys.executable, "-m", "splicev_hil", "evaluate", *done_dirs], env=env, check=False)
        base = cfg.get("baseline")
        ran = {ep.comparator for ep in eps if done(ep)}
        if base and base not in ran:
            print(f"paired comparison skipped: the baseline {base} has no finished runs here", file=sys.stderr)
        elif base:
            for timing in sorted({ep.timing for ep in eps}):
                sel = [str(ep.run_dir) for ep in eps if ep.timing == timing and done(ep)]
                out = Path(runs) / f"comparison_{timing}.md"
                subprocess.run([sys.executable, "-m", "splicev_hil", "compare", *sel, "--baseline", base,
                                "--out", str(out)], env=env, check=False)
        # every finished run of the campaign so far, link by link, beside the theory
        all_done = [str(d) for d in sorted(Path(runs).iterdir()) if (d / "run_manifest.json").exists()] \
            if Path(runs).is_dir() else done_dirs
        subprocess.run([sys.executable, "-m", "splicev_hil", "campaign", *all_done, "--config", a.experiment,
                        "--out", runs], env=env, check=False)
        print(f"campaign report: {Path(runs) / 'campaign.md'}", file=sys.stderr)
    print(f"{len(eps) - failures} of {len(eps)} episodes completed", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
