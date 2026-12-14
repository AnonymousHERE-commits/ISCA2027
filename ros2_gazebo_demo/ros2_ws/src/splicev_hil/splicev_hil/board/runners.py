"""Runners that need no accelerator: the mock used for plumbing and transport studies."""
from __future__ import annotations

import platform
import time
from typing import Any, Dict, Optional

import numpy as np

from ..results import BackendKind, Detection
from ..vision import color_blobs
from .frame_api import FrameRunner, RunnerOutput
from .preprocess import InputSpec


class MockRunner(FrameRunner):
    """Colour-blob 'detector' with an optional emulated device interval.

    It answers *is the image path correct?* (frame identity, channel order, geometry, overlay
    alignment, transport, queueing) and nothing about detection quality.  Saturated red
    objects in the smoke world are reported as class ``class_id`` (default 0 = person).

    ``service_ms`` emulates a device interval by sleeping, so transport and admission
    behaviour can be studied at the manuscript's operating point (A = 2.499 ms) before the
    real runtime exists.  The emulation is labelled in the identity and the counters.
    """

    kind = BackendKind.MOCK
    model_version = "mock"

    def __init__(self, input_spec: Optional[InputSpec] = None, class_id: int = 0, service_ms: float = 0.0,
                 jitter_ms: float = 0.0, seed: int = 0):
        self.input_spec = input_spec or InputSpec()
        if not self.input_spec.passthrough:
            raise ValueError("MockRunner expects the uint8 HWC pass-through input")
        self.class_id = int(class_id)
        self.service_ms = float(service_ms)
        self.jitter_ms = float(jitter_ms)
        self._rng = np.random.default_rng(seed)

    def identity(self) -> Dict[str, Any]:
        return {"runner": "mock", "kind": self.kind.name, "model_version": self.model_version,
                "emulated_service_ms": self.service_ms, "emulated_jitter_ms": self.jitter_ms,
                "input_spec": self.input_spec.to_dict(), "machine": platform.machine(),
                "note": "plumbing detector: colour blobs, no detection-quality meaning"}

    def run(self, model_input: np.ndarray, frame_id: int) -> RunnerOutput:
        t0 = time.monotonic_ns()
        rgb = model_input if self.input_spec.channel_order == "RGB" else model_input[..., ::-1]
        blobs = color_blobs(rgb)
        dets = [Detection(x0, y0, x1, y1, min(0.99, 0.5 + 0.5 * fill), self.class_id) for x0, y0, x1, y1, fill in blobs]
        if self.service_ms > 0:
            target = self.service_ms + (self._rng.normal(0.0, self.jitter_ms) if self.jitter_ms > 0 else 0.0)
            remaining = t0 + int(max(0.0, target) * 1e6) - time.monotonic_ns()
            if remaining > 0:
                time.sleep(remaining * 1e-9)
        t1 = time.monotonic_ns()
        return RunnerOutput(dets, 0, {"blobs": len(dets), "emulated": self.service_ms > 0}, t0, t1)
