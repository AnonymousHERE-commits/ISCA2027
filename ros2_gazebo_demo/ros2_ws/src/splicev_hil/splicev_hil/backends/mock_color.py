"""Mock detector on the workstation: saturated red blobs -> boxes (plumbing only)."""
from __future__ import annotations

from typing import Any, Dict, Optional

from ..results import BackendKind, Detection, FrameRequest, FrameResult, Status
from ..vision import color_blobs
from .base import Backend


class MockColorBackend(Backend):
    """Finds red objects of the smoke world.  It exercises frame identity, channel order,
    overlay alignment and controller routing; it carries no detection-quality meaning."""

    kind = BackendKind.MOCK
    model_version = "mock"
    name = "mock"

    def __init__(self, class_id: int = 0, stride: int = 4):
        self.class_id = int(class_id)
        self.stride = int(stride)

    def identity(self) -> Dict[str, Any]:
        return {"backend": self.name, "kind": self.kind.name, "model_version": self.model_version,
                "rule": "RGB in [150..255, 0..90, 0..90]", "stride": self.stride, "class_id": self.class_id}

    def infer(self, req: FrameRequest, timeout_s: Optional[float] = None) -> FrameResult:
        t0 = self.now()
        blobs = color_blobs(req.rgb(), stride=self.stride)
        dets = [Detection(x0, y0, x1, y1, min(0.99, 0.5 + 0.5 * f), self.class_id) for x0, y0, x1, y1, f in blobs]
        t1 = self.now()
        return FrameResult(req.frame_id, req.camera_id, Status.OK, self.kind, self.model_version, req.stamp_sim_ns,
                           dets, {"t_callback_ns": req.t_callback_ns, "t_infer_start_ns": t0, "t_infer_done_ns": t1},
                           0, {"blobs": len(dets)}, "")
