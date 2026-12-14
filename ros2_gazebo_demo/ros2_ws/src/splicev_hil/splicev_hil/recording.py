"""Run directories: one schema for Gazebo runs and kinematic runs.

::

    runs/<run_id>/
      run_manifest.json   who/what/where: scenario, comparator identity, controller and
                          hazard configuration, camera model, timing mode, software versions
      scenario.json       the frozen scenario (when the run has one)
      frames.jsonl        one line per *resolved* frame (every offered frame resolves once)
      truth.jsonl         ground-truth boxes per captured frame (evaluator only)
      ego.jsonl           ego state samples (ground truth)
      pedestrians.jsonl   pedestrian positions (ground truth)
      control.jsonl       controller outputs with mode, reason, hazard gap, observation age
      events.jsonl        discrete events (pedestrian triggers, MRM entries, watchdog states)

Truth streams are written by the recorder and read by the evaluator; the controller never
reads them (the observation path and the evaluation path stay separate).
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import IO, Any, Dict, Iterator, Optional

import numpy as np

from . import __version__

STREAMS = ("frames", "truth", "ego", "pedestrians", "control", "events", "snapshots")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if hasattr(o, "to_dict"):
        return o.to_dict()
    if hasattr(o, "value") and hasattr(o, "name"):
        return o.name
    return str(o)


def dumps(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), default=_default, sort_keys=False)


def repo_commit(path: Optional[str] = None) -> Optional[str]:
    try:
        here = path or str(Path(__file__).resolve().parent)
        return subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                              check=True).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def new_run_id(prefix: str = "run") -> str:
    return f"{prefix}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:6]}"


class RunRecorder:
    """Append-only JSONL streams; safe to call from several threads."""

    def __init__(self, run_dir: str, flush_every: int = 50):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._fh: Dict[str, IO[str]] = {}
        self._locks: Dict[str, threading.Lock] = {s: threading.Lock() for s in STREAMS}
        self._count: Dict[str, int] = {s: 0 for s in STREAMS}
        self.flush_every = int(flush_every)
        self.closed = False

    def write(self, stream: str, obj: Dict[str, Any]) -> None:
        if stream not in self._locks:
            raise ValueError(f"unknown stream {stream!r}")
        line = dumps(obj) + "\n"
        with self._locks[stream]:
            fh = self._fh.get(stream)
            if fh is None:
                fh = open(self.dir / f"{stream}.jsonl", "a", buffering=1 << 16)
                self._fh[stream] = fh
            fh.write(line)
            self._count[stream] += 1
            if self._count[stream] % self.flush_every == 0:
                fh.flush()

    def write_json(self, name: str, obj: Dict[str, Any]) -> Path:
        p = self.dir / name
        p.write_text(json.dumps(obj, indent=2, default=_default, sort_keys=True) + "\n")
        return p

    def manifest(self, **fields: Any) -> Path:
        doc = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "splicev_hil": __version__,
               "repo_commit": repo_commit(), "host": platform.node(), "python": platform.python_version(),
               "numpy": np.__version__, "pid": os.getpid()}
        doc.update(fields)
        return self.write_json("run_manifest.json", doc)

    def counts(self) -> Dict[str, int]:
        return dict(self._count)

    def close(self) -> None:
        for s, fh in self._fh.items():
            with self._locks[s]:
                fh.close()
        self._fh.clear()
        self.closed = True

    def __enter__(self) -> "RunRecorder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    if not Path(path).exists():
        return iter(())
    def gen():
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)
    return gen()


def load_run(run_dir: str) -> Dict[str, Any]:
    """All streams of a run directory as lists (small runs; the evaluator streams large ones)."""
    d = Path(run_dir)
    out: Dict[str, Any] = {s: list(read_jsonl(d / f"{s}.jsonl")) for s in STREAMS}
    out["manifest"] = json.loads((d / "run_manifest.json").read_text()) if (d / "run_manifest.json").exists() else {}
    out["scenario"] = json.loads((d / "scenario.json").read_text()) if (d / "scenario.json").exists() else None
    out["dir"] = str(d)
    return out
