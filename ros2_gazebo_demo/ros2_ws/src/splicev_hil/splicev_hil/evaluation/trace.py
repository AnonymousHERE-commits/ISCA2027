"""Reading a run directory into evaluation-ready structures."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..groundtruth import TruthBox
from ..recording import read_jsonl
from ..results import FrameResult, Status, detections_to_array
from .detection_metrics import EvalFrame


@dataclass
class Run:
    dir: Path
    manifest: Dict[str, Any]
    scenario: Optional[Dict[str, Any]]
    frames: List[Dict[str, Any]]                  # frames.jsonl records (with parsed "result")
    truth: Dict[Tuple[int, int], List[TruthBox]]  # (camera, stamp) -> truth boxes
    ego: np.ndarray                               # (N, 5) t_ns, x, y, yaw, v
    peds: Dict[str, np.ndarray]                   # name -> (N, 3) t_ns, x, y
    control: List[Dict[str, Any]]
    events: List[Dict[str, Any]]
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return self.manifest.get("run_id", self.dir.name)

    @property
    def scenario_id(self) -> Optional[str]:
        return self.manifest.get("scenario_id") or (self.scenario or {}).get("scenario_id")

    @property
    def comparator(self) -> str:
        c = self.manifest.get("comparator", {})
        return c.get("name") if isinstance(c, dict) else str(c)

    @property
    def clock(self) -> str:
        return self.manifest.get("clock", "host")

    def results(self) -> List[FrameResult]:
        return [r["_result"] for r in self.frames]

    def eval_frames(self, camera_id: int = 0) -> List[EvalFrame]:
        """Every captured frame of a camera paired with its resolved result (if any)."""
        by_stamp = {}
        for rec in self.frames:
            res: FrameResult = rec["_result"]
            if res.camera_id == camera_id:
                by_stamp[res.stamp_sim_ns] = res
        out = []
        for (cam, stamp), truth in sorted(self.truth.items()):
            if cam != camera_id:
                continue
            res = by_stamp.get(stamp)
            if res is not None and res.status is Status.OK:
                out.append(EvalFrame(detections_to_array(res.detections), truth, True))
            else:
                out.append(EvalFrame(np.zeros((0, 6)), truth, False))
        return out

    def ego_at(self, t_ns: float) -> np.ndarray:
        """Interpolated [x, y, yaw, v] at time t."""
        if self.ego.size == 0:
            raise ValueError("run has no ego stream")
        t = self.ego[:, 0]
        return np.array([np.interp(t_ns, t, self.ego[:, k]) for k in range(1, 5)])

    def ped_at(self, name: str, t_ns: float) -> np.ndarray:
        a = self.peds[name]
        return np.array([np.interp(t_ns, a[:, 0], a[:, 1]), np.interp(t_ns, a[:, 0], a[:, 2])])


def load(run_dir: str) -> Run:
    d = Path(run_dir)
    manifest = json.loads((d / "run_manifest.json").read_text()) if (d / "run_manifest.json").exists() else {}
    scenario = json.loads((d / "scenario.json").read_text()) if (d / "scenario.json").exists() else None
    frames = []
    for rec in read_jsonl(d / "frames.jsonl"):
        rec["_result"] = FrameResult.from_dict(rec["result"])
        frames.append(rec)
    truth: Dict[Tuple[int, int], List[TruthBox]] = {}
    for rec in read_jsonl(d / "truth.jsonl"):
        truth[(int(rec["camera_id"]), int(rec["stamp_sim_ns"]))] = [TruthBox.from_dict(b) for b in rec["boxes"]]
    ego = np.array([[r["t_ns"], r["x"], r["y"], r["yaw"], r["v"]] for r in read_jsonl(d / "ego.jsonl")],
                   dtype=np.float64).reshape(-1, 5)
    ped_rows: Dict[str, list] = defaultdict(list)
    for r in read_jsonl(d / "pedestrians.jsonl"):
        ped_rows[r["name"]].append((r["t_ns"], r["x"], r["y"]))
    peds = {k: np.asarray(v, dtype=np.float64) for k, v in ped_rows.items()}
    control = list(read_jsonl(d / "control.jsonl"))
    events = list(read_jsonl(d / "events.jsonl"))
    return Run(d, manifest, scenario, frames, truth, ego, peds, control, events)
