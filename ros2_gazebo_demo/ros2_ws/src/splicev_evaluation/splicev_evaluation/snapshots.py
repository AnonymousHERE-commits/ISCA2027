"""Image snapshots of a run (ROS-free helpers, unit-tested).

The recorder can keep JPEG snapshots of image topics -- the detector overlay, the raw camera,
the presentation (chase) camera -- at a fixed simulation-time spacing inside a window.  They
are for figures, animations and visual inspection; no metric is computed from them.

Layout::

    <run>/snapshots/<topic_slug>/<stamp_ns>.jpg     one file per kept frame
    <run>/snapshots.jsonl                           {"topic", "stamp_sim_ns", "file"} per file
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def parse_topics(spec: str) -> List[str]:
    """``"/a, /b"`` -> ``["/a", "/b"]`` (empty entries dropped)."""
    return [t.strip() for t in str(spec).split(",") if t.strip()]


def topic_slug(topic: str) -> str:
    """``/ego/chase/image`` -> ``ego_chase_image``."""
    return re.sub(r"[^A-Za-z0-9]+", "_", topic).strip("_") or "topic"


class SnapshotPolicy:
    """Keep a frame of a topic when it is at least ``every_s`` of simulation time after the last
    kept frame of that topic and inside ``[from_s, to_s]``; at most ``max_per_topic`` (0: no cap)."""

    def __init__(self, every_s: float = 0.1, from_s: float = 0.0, to_s: float = math.inf, max_per_topic: int = 0):
        if every_s < 0:
            raise ValueError("every_s must be >= 0")
        self.every_ns = int(round(every_s * 1e9))
        self.from_ns = int(round(from_s * 1e9))
        self.to_ns = math.inf if math.isinf(to_s) else int(round(to_s * 1e9))
        self.max_per_topic = int(max_per_topic)
        self._last: Dict[str, int] = {}
        self._count: Dict[str, int] = {}

    def due(self, topic: str, stamp_ns: int) -> bool:
        if stamp_ns < self.from_ns or stamp_ns > self.to_ns:
            return False
        if self.max_per_topic and self._count.get(topic, 0) >= self.max_per_topic:
            return False
        last = self._last.get(topic)
        if last is not None and stamp_ns - last < self.every_ns:
            return False
        self._last[topic] = int(stamp_ns)
        self._count[topic] = self._count.get(topic, 0) + 1
        return True

    def counts(self) -> Dict[str, int]:
        return dict(self._count)


def write_jpeg(path: Path, rgb: np.ndarray, quality: int = 90) -> Path:
    """Write an RGB uint8 image as JPEG (OpenCV if present, else Pillow)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    try:
        import cv2  # type: ignore
        if not cv2.imwrite(str(path), rgb[..., ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]):
            raise OSError(f"cv2 could not write {path}")
    except ImportError:
        from PIL import Image  # type: ignore
        Image.fromarray(rgb).save(path, quality=int(quality))
    return path


def snapshot_path(run_dir: Path, topic: str, stamp_ns: int) -> Path:
    return Path(run_dir) / "snapshots" / topic_slug(topic) / f"{int(stamp_ns):015d}.jpg"


def index_entry(run_dir: Path, topic: str, stamp_ns: int, path: Path) -> Dict[str, object]:
    return {"topic": topic, "stamp_sim_ns": int(stamp_ns), "file": str(Path(path).relative_to(run_dir))}


def load_index(run_dir: Path, topic: Optional[str] = None) -> List[Dict[str, object]]:
    import json
    p = Path(run_dir) / "snapshots.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return [r for r in rows if topic is None or r["topic"] == topic]
