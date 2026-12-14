"""Bounded asynchronous perception: camera callbacks never wait for the detector.

``PerceptionPipeline.submit`` is called from the camera callback.  It places the frame in its
camera's latest-only slot and returns at once.  ``max_in_flight`` worker threads take frames
in the declared order and call the backend.  Every submitted frame yields exactly one call of
``on_result`` -- an inference result, or a DROPPED_BUSY / DROPPED_STALE / TIMEOUT /
DISCONNECTED / BACKEND_ERROR result -- so drops and faults are counted, never lost.

With one in-flight request the pipeline trades frame coverage for observation age: under
overload it serves the newest frame and reports the replaced ones.  A remote backend with a
1 GbE link may use ``max_in_flight = 2`` to overlap the next frame's transfer with the current
frame's service; the board's own admission queue still bounds the backlog.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Dict, Hashable, List, Optional

from .admission import AdmissionQueue
from .backends.base import Backend
from .results import FrameRequest, FrameResult, Status

log = logging.getLogger("splicev_hil.pipeline")

ResultCallback = Callable[[FrameResult, FrameRequest], None]


class PerceptionPipeline:
    def __init__(self, backend: Backend, on_result: ResultCallback, max_in_flight: int = 1, policy: str = "fifo",
                 priorities: Optional[Dict[Hashable, int]] = None, result_timeout_s: float = 0.5,
                 max_queue_ms: float = 0.0, clock=time.monotonic_ns):
        if max_in_flight < 1:
            raise ValueError("max_in_flight must be >= 1")
        self.backend = backend
        self.on_result = on_result
        self.result_timeout_s = float(result_timeout_s)
        self.max_queue_ns = int(max_queue_ms * 1e6)
        self._clock = clock
        self.queue: AdmissionQueue[FrameRequest] = AdmissionQueue(policy, priorities, clock)
        self._counts: Dict[str, int] = {}
        self._lock = threading.Lock()
        self._workers: List[threading.Thread] = []
        for i in range(max_in_flight):
            t = threading.Thread(target=self._worker, name=f"perception-{i}", daemon=True)
            t.start()
            self._workers.append(t)

    # ------------------------------------------------------------------ producer
    def submit(self, req: FrameRequest) -> None:
        if not req.t_callback_ns:
            req.t_callback_ns = self._clock()
        replaced = self.queue.offer(req.camera_id, req, req.t_callback_ns)
        if replaced is not None:
            self._emit(FrameResult.failure(replaced, Status.DROPPED_BUSY, self.backend.kind, self.backend.model_version,
                                           "replaced by a newer frame before service (host admission)"), replaced)

    # ------------------------------------------------------------------ consumers
    def _worker(self) -> None:
        while True:
            taken = self.queue.take()
            if taken is None:
                return
            req = taken.item
            if self.max_queue_ns and taken.wait_ns > self.max_queue_ns:
                self._emit(FrameResult.failure(req, Status.DROPPED_STALE, self.backend.kind, self.backend.model_version,
                                               f"waited {taken.wait_ns / 1e6:.2f} ms in host admission",
                                               {"t_dispatch_ns": taken.t_taken_ns}), req)
                continue
            t_dispatch = taken.t_taken_ns
            try:
                res = self.backend.infer(req, self.result_timeout_s)
            except Exception as exc:  # noqa: BLE001 - backends should not raise; be safe anyway
                log.exception("backend raised")
                res = FrameResult.failure(req, Status.BACKEND_ERROR, self.backend.kind, self.backend.model_version,
                                          f"{type(exc).__name__}: {exc}")
            res.times.setdefault("t_callback_ns", req.t_callback_ns)
            res.times["t_dispatch_ns"] = t_dispatch
            res.times.setdefault("t_result_ns", self._clock())
            self._emit(res, req)

    def _emit(self, res: FrameResult, req: FrameRequest) -> None:
        with self._lock:
            self._counts[res.status.name] = self._counts.get(res.status.name, 0) + 1
        try:
            self.on_result(res, req)
        except Exception:  # noqa: BLE001 - a consumer error must not kill the worker
            log.exception("on_result callback failed")

    # ------------------------------------------------------------------ lifecycle
    def counts(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._counts)

    def close(self, close_backend: bool = True) -> None:
        for _key, req in self.queue.close():
            self._emit(FrameResult.failure(req, Status.DROPPED_BUSY, self.backend.kind, self.backend.model_version,
                                           "pipeline shut down before service"), req)
        for t in self._workers:
            t.join(timeout=2.0)
        if close_backend:
            self.backend.close()
