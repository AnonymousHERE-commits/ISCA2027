"""The runner interface of the board service and the full-frame contract SPLICE-V must meet.

A *runner* owns the device.  The server calls ``run`` from exactly one worker thread, so a
runner never needs internal locking for device access.

What the HIL needs from the SPLICE-V implementation (gate G10 of its roadmap)
-----------------------------------------------------------------------------
The implementation repository (the manuscript's artifact; PS side in
``ps/splicev_ps``) currently provides host-orchestrated unit, engine and toy-slice paths
(gates G05-G07) but no full-frame submission.  The HIL attaches to the full detector through
the module below, which G10 is expected to add to ``splicev_ps``.  The contract is
deliberately small, and it keeps every per-fragment decision on the device (manuscript
Fig. 3(b): Python is outside the deterministic frame path)::

    # splicev_ps/frame.py
    class FrameSession:
        def __init__(self, release_json: str, graph_mode: str = "auto", timeout_ms: int = 1000): ...
        identity: dict        # release identity: manifest_sha256, xclbin_sha256, model/checkpoint hash,
                              # platform/board, tool versions, deployable flag
        input_spec: dict      # InputSpec fields: width, height, channel_order, layout, dtype,
                              # scale, zero_point (from the export manifest)
        class_names: list     # index -> name, the detector's class order
        def submit(self, frame, frame_id: int) -> FrameOutput: ...
        def close(self) -> None: ...

    class FrameOutput:
        candidates: np.ndarray   # (N, 6) float [x0, y0, x1, y1, score, class] in input pixels
        score_q15: np.ndarray    # (N,) int, the Q0.15 class-score codes p = floor(sigma(l) gamma)
        counters: dict           # counted branches of the frame: F, budget exits, F/N caps,
                                 # QP caps, clamps, saturations, abstentions, skipped blocks
        device_cycles: int       # PL cycle counter for the frame, 0 if unavailable
        t_issue_ns: int          # PS monotonic time of the first issue (paper's execution start)
        t_done_ns: int           # PS monotonic time when decoded candidates are in DDR

``SpliceVFrameRunner`` in ``splicev_adapter`` wraps exactly this.  Until it exists the runner
refuses to start (``NotReadyError``); no other runner may label its output ``HARDWARE``.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from ..results import BackendKind, Detection
from .preprocess import InputSpec


class NotReadyError(RuntimeError):
    """The runner's runtime, release or artifacts are missing; the service must not start."""


@dataclass
class RunnerOutput:
    detections: List[Detection]
    device_cycles: int = 0
    counters: Dict[str, Any] = field(default_factory=dict)
    t_dev_start_ns: int = 0     # board monotonic: first issue to the device
    t_dev_done_ns: int = 0      # board monotonic: decoded candidates available


class FrameRunner(abc.ABC):
    """One device (or one emulated device) behind the board service."""

    kind: BackendKind = BackendKind.MOCK
    model_version: str = "mock"
    input_spec: InputSpec = InputSpec()

    @abc.abstractmethod
    def identity(self) -> Dict[str, Any]:
        """Release/runtime identity recorded in every run manifest."""

    def warmup(self, iterations: int = 3) -> None:
        """Bring caches, clocks and the graph to steady state (default: run blank frames)."""
        blank = np.zeros((self.input_spec.height, self.input_spec.width, 3), dtype=np.uint8)
        for i in range(iterations):
            self.run(blank, -(i + 1))

    @abc.abstractmethod
    def run(self, model_input: np.ndarray, frame_id: int) -> RunnerOutput:
        """Execute one frame already converted by ``preprocess.prepare`` to ``input_spec``.

        Boxes are returned in model-input pixels; the server maps them back to the camera."""

    def probe(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Optional device-side diagnostics (e.g. a conformance slice); runs between frames."""
        return {"ok": False, "error": f"{type(self).__name__} has no probe {request.get('kind')!r}"}

    def close(self) -> None:
        pass
