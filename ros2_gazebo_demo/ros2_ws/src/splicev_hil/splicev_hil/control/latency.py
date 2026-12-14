"""Simulation-time latency injection for lockstep experiments.

In lockstep mode the world is paused while the detector works, so wall-clock latency does
not advance the simulation.  The perception delay of each frame is then applied explicitly
on the simulation clock: the command computed from frame k is released at

    t_release = t_capture(k) + L(k)

where L(k) is either the *measured* end-to-end latency of that frame (HIL as built,
including the workstation-to-board Ethernet hop) or a declared *deployment-equivalent*
latency (camera readout + preprocessing + device response; no HIL transport).  Reporting
both separates the vehicle outcome of the detector from artefacts of the test bench.
"""
from __future__ import annotations


import heapq
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

from ..results import BackendKind, FrameResult


@dataclass(order=True)
class _Item:
    t_release_ns: int
    seq: int
    payload: Any = field(compare=False)


class LatencyInjector:
    """Holds payloads until their release time; the newest due payload wins."""

    def __init__(self):
        self._heap: List[_Item] = []
        self._seq = 0
        self.released = 0
        self.superseded = 0

    def push(self, payload: Any, t_release_ns: int) -> None:
        self._seq += 1
        heapq.heappush(self._heap, _Item(int(t_release_ns), self._seq, payload))

    def next_release_ns(self) -> Optional[int]:
        return self._heap[0].t_release_ns if self._heap else None

    def pop_due(self, t_now_ns: int) -> Optional[Tuple[int, Any]]:
        """Release everything due by ``t_now_ns``; returns (release time, payload) of the most
        recently *pushed* due item (a later computation supersedes an earlier one)."""
        due: List[_Item] = []
        while self._heap and self._heap[0].t_release_ns <= t_now_ns:
            due.append(heapq.heappop(self._heap))
        if not due:
            return None
        newest = max(due, key=lambda it: it.seq)
        self.released += 1
        self.superseded += len(due) - 1
        return newest.t_release_ns, newest.payload

    def __len__(self) -> int:
        return len(self._heap)


@dataclass
class DeploymentLatency:
    """Declared deployment-equivalent latency (ms) for lockstep runs.

    Defaults: half a frame of rolling-shutter readout is *not* included (Gazebo renders a
    global shutter); preprocessing 0 for the native-size pass-through input; device response
    = measured board response (queue + device) of the same frame."""

    camera_readout_ms: float = 0.0
    preprocess_ms: float = 0.0
    fixed_ms: float = 0.0

    def latency_ms(self, board_response_ms: float) -> float:
        return self.camera_readout_ms + self.preprocess_ms + self.fixed_ms + board_response_ms


LATENCY_MODES = ("none", "measured", "deployment", "declared")


def release_ns(res: FrameResult, mode: str, deploy: Optional[DeploymentLatency] = None,
               declared_ms: float = 0.0) -> int:
    """Simulation time at which a result is handed to the controller.

    ``measured``    capture + host callback-to-result latency of this frame (what the bench
                    measured, Ethernet hop included for board results)
    ``deployment``  capture + declared terms + board response of this frame (queue, pre-
                    processing, device, postprocessing on the board; no Ethernet), falling back
                    to the local inference interval for workstation detectors; the oracle
                    contributes its *declared* service interval (``service_ms_model``), so its
                    injected latency never depends on how fast the bench renders truth
    ``declared``    capture + ``declared_ms`` for every frame: a latency-swapped control that
                    gives every comparator the same latency, so that differences in outcome
                    come from detection alone (Phase 5, H2)
    """
    if mode not in LATENCY_MODES:
        raise ValueError(f"latency mode must be one of {LATENCY_MODES}")
    if mode == "none":
        return res.stamp_sim_ns
    if mode == "declared":
        return res.stamp_sim_ns + int(round(float(declared_ms) * 1e6))
    if mode == "measured":
        ms = res.host_latency_ms()
    else:
        if res.backend_kind is BackendKind.ORACLE:
            ms = float(res.counters.get("service_ms_model", 0.0) or 0.0)
        else:
            ms = res.board_response_ms()
            if ms is None:
                ms = res.interval_ms("t_infer_start_ns", "t_infer_done_ns")
        ms = (deploy or DeploymentLatency()).latency_ms(ms or 0.0)
    return res.stamp_sim_ns + int(round((ms or 0.0) * 1e6))
