"""Detector pacing in simulation time (lockstep runs).

A lockstep run pauses the simulation while the detector works, so every camera frame can be
answered however slow the detector is.  With latency injection on, that alone would describe a
detector that answers every frame (30 per second) with, say, a 3 s delay: a throughput no single
board has.  The pacer restores the physical rule: the detector takes a new frame only after its
previous result has been released in simulation time (capture + the injected latency).  Frames
captured in between are what a busy detector never sees; they are resolved at once as
``DROPPED_BUSY``, exactly as the realtime pipeline drops frames that arrive while it is busy.

Detectors faster than the camera period never drop a frame here.  A slow one (YOLO26 on the
A72 cores, seconds per frame) is answered as often as it could answer in reality, and the
episode no longer waits for frames the board would never have processed.
"""
from __future__ import annotations

import threading
from typing import Optional, Tuple

from .control.latency import DeploymentLatency, release_ns
from .results import FrameResult


class DetectorPacer:
    """Admission of frames to one detector in simulation time.

    ``admit(stamp)`` before a frame is sent; ``resolved(result)`` when its result arrives.
    ``latency_mode`` and the deployment terms are the controller's: the detector is busy until
    the controller receives the result.  A frame captured up to ``TOLERANCE_NS`` before that
    release is taken: camera stamps sit on the physics step, so a 30 Hz frame meant for 100 ms
    may carry 99.999 ms."""

    TOLERANCE_NS = 1_000_000

    def __init__(self, latency_mode: str, deploy: Optional[DeploymentLatency] = None, declared_ms: float = 0.0):
        self.latency_mode = latency_mode
        self.deploy = deploy or DeploymentLatency()
        self.declared_ms = float(declared_ms)
        self._lock = threading.Lock()
        self._busy_until_ns = 0
        self._in_flight: set = set()
        self.admitted = 0
        self.skipped = 0

    @property
    def active(self) -> bool:
        """Without latency injection a result is used at its capture time: nothing to pace."""
        return self.latency_mode != "none"

    def admit(self, camera_id: int, frame_id: int, stamp_ns: int) -> Tuple[bool, int]:
        """(send it?, busy-until in ns of simulation time)."""
        with self._lock:
            if self.active and (self._in_flight or stamp_ns < self._busy_until_ns - self.TOLERANCE_NS):
                self.skipped += 1
                return False, self._busy_until_ns
            self._in_flight.add((camera_id, frame_id))
            self.admitted += 1
            return True, self._busy_until_ns

    def resolved(self, res: FrameResult) -> bool:
        """Note a result; True when it belonged to a frame this pacer admitted."""
        key = (res.camera_id, res.frame_id)
        with self._lock:
            if key not in self._in_flight:
                return False
            self._in_flight.discard(key)
            if self.active:
                until = release_ns(res, self.latency_mode, self.deploy, self.declared_ms)
                self._busy_until_ns = max(self._busy_until_ns, until)
            return True

    @property
    def busy_until_ns(self) -> int:
        with self._lock:
            return self._busy_until_ns
