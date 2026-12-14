"""Replay recorded perception results (identical perception, different controller).

A recorded ``frames.jsonl`` stream (``recording.RunRecorder``) is indexed by
(camera, capture stamp).  In lockstep simulation the capture stamps repeat exactly, so a
controller variant can be evaluated against the *same* detections, delays included, that a
detector produced in an earlier run.  The replayed result keeps the original timing fields
and producer identity under ``counters['replayed_from']``; its own kind is REPLAY.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ..results import BackendKind, FrameRequest, FrameResult, Status
from .base import Backend


class ReplayBackend(Backend):
    kind = BackendKind.REPLAY
    model_version = "replay"
    name = "replay"

    def __init__(self, frames_jsonl: str, tolerance_ns: int = 0):
        self.path = Path(frames_jsonl)
        self.tolerance_ns = int(tolerance_ns)
        self.index: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.source_identity: Dict[str, Any] = {}
        with open(self.path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                res = rec.get("result", rec)
                self.index[(int(res["camera_id"]), int(res["stamp_sim_ns"]))] = res
                if not self.source_identity and "backend" in rec:
                    self.source_identity = rec["backend"]
        self._stamps: Dict[int, list] = {}
        for cam, stamp in self.index:
            self._stamps.setdefault(cam, []).append(stamp)
        for v in self._stamps.values():
            v.sort()

    def identity(self) -> Dict[str, Any]:
        return {"backend": self.name, "kind": self.kind.name, "model_version": self.model_version,
                "source": str(self.path), "records": len(self.index), "tolerance_ns": self.tolerance_ns}

    def _lookup(self, cam: int, stamp: int) -> Optional[Dict[str, Any]]:
        rec = self.index.get((cam, stamp))
        if rec is not None or self.tolerance_ns <= 0:
            return rec
        import bisect
        stamps = self._stamps.get(cam, [])
        i = bisect.bisect_left(stamps, stamp)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(stamps) and abs(stamps[j] - stamp) <= self.tolerance_ns:
                if best is None or abs(stamps[j] - stamp) < abs(best - stamp):
                    best = stamps[j]
        return None if best is None else self.index[(cam, best)]

    def infer(self, req: FrameRequest, timeout_s: Optional[float] = None) -> FrameResult:
        rec = self._lookup(req.camera_id, req.stamp_sim_ns)
        if rec is None:
            return self._fail(req, Status.NOT_READY, "no recorded result for this capture stamp")
        orig = FrameResult.from_dict(rec)
        counters = dict(orig.counters)
        counters["replayed_from"] = {"status": orig.status.name, "kind": orig.backend_kind.name,
                                     "model_version": orig.model_version, "times": orig.times}
        status = orig.status if orig.status is not Status.TIMEOUT else Status.TIMEOUT
        return FrameResult(req.frame_id, req.camera_id, status, self.kind, self.model_version, req.stamp_sim_ns,
                           orig.detections if status is Status.OK else [], {"t_callback_ns": req.t_callback_ns},
                           orig.device_cycles, counters, orig.error)
