#!/usr/bin/env python3
"""Stop what is left of one Gazebo run after its launch has ended.

    python3 scripts/gz_reap.py <partition> [--world <world.sdf>] [--grace-s 3] [--list]

A run is its Gazebo transport partition: ``scripts/run_sim.sh`` and ``scripts/run_experiment.py``
start ``ros2 launch`` with ``GZ_PARTITION=<partition>`` (and ``gz_partition:=<partition>``), so
every process of the run carries it in its initial environment -- also the server and GUI that
``gz sim`` forks and renames, whose command lines no longer name the world.  Leftovers get
SIGINT, then SIGTERM, then SIGKILL, ``--grace-s`` apart.  Only the current user's processes can
be read, and the partition is unique to the run, so nothing else on the machine is touched.
``--world`` also matches ``gz sim`` processes by the world file on their command line.
Exit status 0 when nothing of the run is left.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws" / "src" / "splicev_bringup"))

from splicev_bringup.launch_util import run_processes, stop_processes  # noqa: E402


def describe(pid: int) -> str:
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        cmd = "?"
    return f"  {pid}  {cmd[:110]}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("partition")
    ap.add_argument("--world", help="also match `gz sim` processes running this world file")
    ap.add_argument("--grace-s", type=float, default=3.0, help="wait between SIGINT, SIGTERM and SIGKILL")
    ap.add_argument("--list", action="store_true", help="only list the processes of the run")
    a = ap.parse_args(argv)

    def find():
        return run_processes(a.partition, world_sdf=a.world)

    left = find()
    if not left:
        return 0
    print(f"processes of Gazebo run {a.partition} still running after the launch:", file=sys.stderr)
    print("\n".join(describe(p) for p in left), file=sys.stderr)
    if a.list:
        return 1
    try:
        n = stop_processes(find, grace_s=a.grace_s)
    except KeyboardInterrupt:
        return 130
    print(f"  {'stopped' if n == 0 else f'{n} could not be stopped'}", file=sys.stderr)
    return 0 if n == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
