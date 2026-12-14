"""The board inference service (runs on the VE2302 processing system, or on any host).

Threads
-------
``accept``   accepts workstation connections
``reader``   one per connection: decodes messages, answers PING/HELLO/immediate probes at
             once, places frames in the admission queue (one latest-only slot per camera)
``worker``   exactly one: owns the runner (the device), serves the queue in the declared
             order, sends every result

Every offered frame receives exactly one RESULT: OK, DROPPED_BUSY (replaced by a newer frame
of the same camera before service), DROPPED_STALE (waited beyond its admission budget),
REJECTED_FORMAT, BACKEND_ERROR or NOT_READY.  The worker never queues behind itself, so an
overloaded link or device produces counted drops, not an ever older backlog.

Board-clock timestamps in each result (``t_recv_start_ns`` ... ``t_send_ns``) separate
receive, queueing, preprocessing, device execution and postprocessing.  The device interval
``t_dev_start_ns -> t_dev_done_ns`` is the manuscript's boundary (preprocessed input in DDR to
decoded candidates in DDR) when the runner is the SPLICE-V runtime.
"""
from __future__ import annotations

import json
import logging
import platform
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, Hashable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .. import __version__
from ..admission import AdmissionQueue
from ..protocol import (FRAME_FIXED, PROTOCOL_VERSION, FrameHeader, MsgType, ProtocolError, decode_frame,
                        decode_json, decode_ping, encode_json, encode_pong, encode_result)
from ..results import Detection, FrameResult, Status
from ..transport import MessageStream, Received, monotonic_ns, tune_socket
from .affinity import cpu_inventory, pin_current_thread, set_fifo
from .frame_api import FrameRunner, NotReadyError
from .power import PowerSampler, list_hwmon
from .preprocess import boxes_to_source, prepare

log = logging.getLogger("splicev_hil.board")

IMMEDIATE_PROBES = ("identity", "stats", "power_start", "power_stop", "hwmon", "reset_stats")


@dataclass
class _Conn:
    cid: int
    stream: MessageStream
    peer: str
    hello: Dict[str, Any] = field(default_factory=dict)
    keys: Set[Hashable] = field(default_factory=set)
    alive: bool = True


@dataclass
class _Job:
    conn: _Conn
    kind: str                        # "frame" or "probe"
    fh: Optional[FrameHeader] = None
    image: Optional[np.ndarray] = None
    request: Optional[Dict[str, Any]] = None
    t_recv_start: int = 0
    t_recv_done: int = 0
    max_queue_ns: int = 0


class _Stats:
    def __init__(self, keep: int = 20000):
        self.lock = threading.Lock()
        self.by_status: Dict[str, int] = {}
        self.by_camera: Dict[int, Dict[str, int]] = {}
        self.device_ms: Deque[float] = deque(maxlen=keep)
        self.response_ms: Deque[float] = deque(maxlen=keep)
        self.queue_ms: Deque[float] = deque(maxlen=keep)
        self.pre_ms: Deque[float] = deque(maxlen=keep)
        self.completed = 0
        self.offered = 0

    def record(self, res: FrameResult) -> None:
        with self.lock:
            name = res.status.name
            self.by_status[name] = self.by_status.get(name, 0) + 1
            cam = self.by_camera.setdefault(res.camera_id, {})
            cam[name] = cam.get(name, 0) + 1
            if res.status is Status.OK:
                self.completed += 1
                t = res.times
                if t.get("t_dev_start_ns") and t.get("t_dev_done_ns"):
                    self.device_ms.append((t["t_dev_done_ns"] - t["t_dev_start_ns"]) * 1e-6)
                if t.get("t_recv_done_ns") and t.get("t_send_ns"):
                    self.response_ms.append((t["t_send_ns"] - t["t_recv_done_ns"]) * 1e-6)
                if t.get("t_recv_done_ns") and t.get("t_queue_done_ns"):
                    self.queue_ms.append((t["t_queue_done_ns"] - t["t_recv_done_ns"]) * 1e-6)
                if t.get("t_queue_done_ns") and t.get("t_pre_done_ns"):
                    self.pre_ms.append((t["t_pre_done_ns"] - t["t_queue_done_ns"]) * 1e-6)

    @staticmethod
    def _summ(x: Sequence[float]) -> Optional[Dict[str, float]]:
        if not x:
            return None
        a = np.asarray(x, dtype=np.float64)
        return {"n": int(a.size), "mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
                "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": float(a.max())}

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {"offered": self.offered, "completed": self.completed, "by_status": dict(self.by_status),
                    "by_camera": {str(k): dict(v) for k, v in self.by_camera.items()},
                    "device_ms": self._summ(self.device_ms), "response_ms": self._summ(self.response_ms),
                    "queue_ms": self._summ(self.queue_ms), "preprocess_ms": self._summ(self.pre_ms)}

    def reset(self) -> None:
        with self.lock:
            self.by_status.clear()
            self.by_camera.clear()
            for d in (self.device_ms, self.response_ms, self.queue_ms, self.pre_ms):
                d.clear()
            self.completed = 0
            self.offered = 0


class BoardServer:
    def __init__(self, runner: FrameRunner, host: str = "0.0.0.0", port: int = 9900, policy: str = "fifo",
                 priorities: Optional[Dict[int, int]] = None, max_queue_ms: float = 0.0,
                 power: Optional[PowerSampler] = None, io_cpus: Optional[Sequence[int]] = None,
                 worker_cpus: Optional[Sequence[int]] = None, worker_fifo_priority: Optional[int] = None,
                 log_path: Optional[str] = None, board_profile: Optional[Dict[str, Any]] = None,
                 max_consecutive_errors: int = 20, warmup: int = 0):
        self.runner = runner
        self.host = host
        self.port = int(port)
        self.policy = policy
        self.priorities = dict(priorities or {})
        self.max_queue_ns = int(max_queue_ms * 1e6)
        self.power = power
        self.io_cpus = io_cpus
        self.worker_cpus = worker_cpus
        self.worker_fifo_priority = worker_fifo_priority
        self.board_profile = board_profile or {}
        self.max_consecutive_errors = int(max_consecutive_errors)
        self.warmup_iters = int(warmup)
        # Keys are (connection id, camera id); priorities look up the camera id.
        self.queue: AdmissionQueue[_Job] = AdmissionQueue(policy, None)
        self.queue.priorities = _CameraPriority(self.priorities)
        self.stats = _Stats()
        self._stop = threading.Event()
        self._lsock: Optional[socket.socket] = None
        self._threads: List[threading.Thread] = []
        self._conns: Dict[int, _Conn] = {}
        self._conns_lock = threading.Lock()
        self._next_cid = 1
        self._probe_seq = 0
        self._consecutive_errors = 0
        self._unhealthy_reason = ""
        self._affinity: Dict[str, Any] = {}
        self._power_window: Optional[Tuple[int, int]] = None
        self._log_fh = open(log_path, "a", buffering=1 << 16) if log_path else None
        self._log_lock = threading.Lock()

    # ------------------------------------------------------------------ identity
    def identity(self) -> Dict[str, Any]:
        return {"service": "splicev-hil-board", "version": __version__, "protocol": PROTOCOL_VERSION,
                "host": platform.node(), "machine": platform.machine(), "python": platform.python_version(),
                "numpy": np.__version__, "kind": self.runner.kind.name, "model_version": self.runner.model_version,
                "runner": self.runner.identity(), "policy": self.policy, "priorities": self.priorities,
                "max_queue_ms": self.max_queue_ns / 1e6, "board_profile": self.board_profile,
                "power": None if self.power is None else {"scope": self.power.scope,
                                                          "rails": [r.name for r in self.power.rails]},
                "cpu": cpu_inventory(), "affinity": dict(self._affinity), "clock": "time.monotonic_ns",
                "healthy": not self._unhealthy_reason, "unhealthy_reason": self._unhealthy_reason}

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> Tuple[str, int]:
        if self.warmup_iters:
            self.runner.warmup(self.warmup_iters)
        ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        ls.bind((self.host, self.port))
        ls.listen(8)
        ls.settimeout(0.25)
        self._lsock = ls
        self.port = ls.getsockname()[1]
        if self.power is not None:
            self.power.start()
        for name, target in (("board-accept", self._accept_loop), ("board-worker", self._worker_loop)):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        log.info("board service on %s:%d (runner %s, model %s, policy %s)", self.host, self.port,
                 type(self.runner).__name__, self.runner.model_version, self.policy)
        return self.host, self.port

    def serve_forever(self) -> None:
        self.start()
        try:
            while not self._stop.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        if self._lsock is not None:
            try:
                self._lsock.close()
            except OSError:
                pass
        with self._conns_lock:
            conns = list(self._conns.values())
        for c in conns:
            c.alive = False
            c.stream.close()
        self.queue.close()
        for t in self._threads:
            t.join(timeout=2.0)
        if self.power is not None:
            self.power.stop()
        try:
            self.runner.close()
        finally:
            if self._log_fh:
                self._log_fh.close()

    # ------------------------------------------------------------------ connections
    def _accept_loop(self) -> None:
        self._affinity["io"] = pin_current_thread(self.io_cpus)
        while not self._stop.is_set():
            try:
                sock, addr = self._lsock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            tune_socket(sock)
            sock.settimeout(None)
            with self._conns_lock:
                cid = self._next_cid
                self._next_cid += 1
                conn = _Conn(cid, MessageStream(sock), f"{addr[0]}:{addr[1]}")
                self._conns[cid] = conn
            t = threading.Thread(target=self._reader, args=(conn,), name=f"board-reader-{cid}", daemon=True)
            t.start()
            self._threads.append(t)

    def _reader(self, conn: _Conn) -> None:
        pin_current_thread(self.io_cpus)
        try:
            while conn.alive and not self._stop.is_set():
                msg = conn.stream.recv()
                mt = msg.header.msg_type
                if mt is MsgType.FRAME:
                    self._on_frame(conn, msg)
                elif mt is MsgType.PING:
                    t1 = decode_ping(msg.body)
                    t2 = msg.t_done_ns
                    conn.stream.send(MsgType.PONG, encode_pong(t1, t2, monotonic_ns()))
                elif mt is MsgType.HELLO:
                    conn.hello = decode_json(msg.body)
                    ident = self.identity()
                    ident["server_time_ns"] = monotonic_ns()
                    conn.stream.send(MsgType.HELLO_ACK, encode_json(ident))
                elif mt is MsgType.PROBE:
                    self._on_probe(conn, decode_json(msg.body))
                elif mt is MsgType.BYE:
                    break
                else:
                    raise ProtocolError(f"unexpected {mt.name} from a client")
        except ProtocolError as exc:
            log.warning("protocol error from %s: %s", conn.peer, exc)
            try:
                conn.stream.send(MsgType.ERROR, encode_json({"error": str(exc)}))
            except OSError:
                pass
        except (ConnectionError, OSError):
            pass
        finally:
            self._drop_conn(conn)

    def _drop_conn(self, conn: _Conn) -> None:
        conn.alive = False
        for k in list(conn.keys):
            self.queue.discard(k)
        conn.stream.close()
        with self._conns_lock:
            self._conns.pop(conn.cid, None)

    def _on_frame(self, conn: _Conn, msg: Received) -> None:
        try:
            fh, img = decode_frame(msg.body)
        except ProtocolError as exc:
            if len(msg.body) >= FRAME_FIXED.size:
                frame_id, camera_id = FRAME_FIXED.unpack_from(msg.body, 0)[:2]
                res = FrameResult(frame_id, camera_id, Status.REJECTED_FORMAT, self.runner.kind,
                                  self.runner.model_version, 0, [], {"t_recv_start_ns": msg.t_first_ns,
                                                                     "t_recv_done_ns": msg.t_done_ns}, 0, {}, str(exc))
                self._send_result(conn, res, 0)
                return
            raise
        with self.stats.lock:
            self.stats.offered += 1
        max_q = int(fh.max_queue_ms * 1e6) if fh.max_queue_ms else self.max_queue_ns
        job = _Job(conn, "frame", fh, img, None, msg.t_first_ns, msg.t_done_ns, max_q)
        key = (conn.cid, fh.camera_id)
        conn.keys.add(key)
        replaced = self.queue.offer(key, job, msg.t_done_ns)
        if replaced is not None:
            self._send_failure(replaced, Status.DROPPED_BUSY, "replaced by a newer frame of the same camera", 0)

    def _on_probe(self, conn: _Conn, req: Dict[str, Any]) -> None:
        kind = req.get("kind", "")
        if kind in IMMEDIATE_PROBES:
            conn.stream.send(MsgType.PROBE_RESULT, encode_json(self._immediate_probe(kind, req)))
            return
        self._probe_seq += 1
        job = _Job(conn, "probe", request=req, t_recv_done=monotonic_ns())
        key = ("probe", conn.cid, self._probe_seq)
        conn.keys.add(key)
        self.queue.offer(key, job)

    def _immediate_probe(self, kind: str, req: Dict[str, Any]) -> Dict[str, Any]:
        if kind == "identity":
            return {"ok": True, "kind": kind, "identity": self.identity()}
        if kind == "stats":
            return {"ok": True, "kind": kind, "stats": self.stats.snapshot(), "queue": self.queue.stats_dict()}
        if kind == "reset_stats":
            self.stats.reset()
            return {"ok": True, "kind": kind}
        if kind == "hwmon":
            return {"ok": True, "kind": kind, "hwmon": list_hwmon()}
        if self.power is None:
            return {"ok": False, "kind": kind, "error": "no rail map: start the service with --rail-map"}
        if kind == "power_start":
            with self.stats.lock:
                self._power_window = (self.stats.completed, self.stats.offered)
            return {"ok": True, "kind": kind, "t_start_ns": self.power.start_window()}
        if self._power_window is None:
            return {"ok": False, "kind": kind, "error": "power_stop without power_start"}
        with self.stats.lock:
            done = self.stats.completed - self._power_window[0]
            offered = self.stats.offered - self._power_window[1]
        self._power_window = None
        rep = self.power.stop_window(done, offered)
        rep.update({"ok": True, "kind": kind})
        return rep

    # ------------------------------------------------------------------ device worker
    def _worker_loop(self) -> None:
        self._affinity["worker"] = pin_current_thread(self.worker_cpus)
        self._affinity["worker_sched"] = set_fifo(self.worker_fifo_priority)
        while not self._stop.is_set():
            taken = self.queue.take(timeout_s=0.25)
            if taken is None:
                if self.queue.closed:
                    break
                continue
            job: _Job = taken.item
            job.conn.keys.discard(taken.key)
            if not job.conn.alive:
                continue
            if job.kind == "probe":
                self._run_probe(job)
            else:
                self._run_frame(job, taken.t_taken_ns)

    def _run_probe(self, job: _Job) -> None:
        try:
            rep = self.runner.probe(job.request or {})
        except Exception as exc:  # noqa: BLE001 - reported to the client
            rep = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        rep.setdefault("kind", (job.request or {}).get("kind"))
        try:
            job.conn.stream.send(MsgType.PROBE_RESULT, encode_json(rep))
        except OSError:
            job.conn.alive = False

    def _run_frame(self, job: _Job, t_taken: int) -> None:
        fh = job.fh
        times = {"t_recv_start_ns": job.t_recv_start, "t_recv_done_ns": job.t_recv_done, "t_queue_done_ns": t_taken}
        if job.max_queue_ns and t_taken - job.t_recv_done > job.max_queue_ns:
            self._send_failure(job, Status.DROPPED_STALE, f"queued {(t_taken - job.t_recv_done) / 1e6:.3f} ms", t_taken)
            return
        if self._unhealthy_reason:
            self._send_failure(job, Status.NOT_READY, self._unhealthy_reason, t_taken)
            return
        try:
            model_in, lb = prepare(job.image, fh.pixel_format, self.runner.input_spec)
        except ValueError as exc:  # input contract violation (size/format)
            self._send_failure(job, Status.REJECTED_FORMAT, str(exc), t_taken)
            return
        times["t_pre_done_ns"] = monotonic_ns()
        try:
            out = self.runner.run(model_in, fh.frame_id)
            dets = out.detections
            if not lb.identity and dets:
                src = boxes_to_source(np.array([[d.x0, d.y0, d.x1, d.y1] for d in dets]), lb)
                dets = [Detection(*b, d.score, d.class_id, d.score_q15) for b, d in zip(src.tolist(), dets)]
            times["t_dev_start_ns"] = out.t_dev_start_ns
            times["t_dev_done_ns"] = out.t_dev_done_ns
            times["t_post_done_ns"] = monotonic_ns()
            res = FrameResult(fh.frame_id, fh.camera_id, Status.OK, self.runner.kind, self.runner.model_version,
                              fh.stamp_sim_ns, dets, times, out.device_cycles, out.counters, "")
            self._consecutive_errors = 0
        except NotReadyError as exc:
            self._unhealthy_reason = str(exc)
            self._send_failure(job, Status.NOT_READY, str(exc), t_taken)
            return
        except Exception as exc:  # noqa: BLE001 - every frame gets a result
            self._consecutive_errors += 1
            if self._consecutive_errors >= self.max_consecutive_errors:
                self._unhealthy_reason = f"{self._consecutive_errors} consecutive runner errors; last: {exc}"
            log.exception("runner error on frame %s", fh.frame_id)
            self._send_failure(job, Status.BACKEND_ERROR, f"{type(exc).__name__}: {exc}", t_taken)
            return
        self._send_result(job.conn, res, fh.t_host_send_ns)

    # ------------------------------------------------------------------ results
    def _send_failure(self, job: _Job, status: Status, error: str, t_taken: int) -> None:
        fh = job.fh
        times = {"t_recv_start_ns": job.t_recv_start, "t_recv_done_ns": job.t_recv_done}
        if t_taken:
            times["t_queue_done_ns"] = t_taken
        res = FrameResult(fh.frame_id, fh.camera_id, status, self.runner.kind, self.runner.model_version,
                          fh.stamp_sim_ns, [], times, 0, {}, error)
        self._send_result(job.conn, res, fh.t_host_send_ns)

    def _send_result(self, conn: _Conn, res: FrameResult, t_host_send: int) -> None:
        res.times["t_send_ns"] = monotonic_ns()
        self.stats.record(res)
        if conn.alive:
            try:
                conn.stream.send(MsgType.RESULT, encode_result(res, t_host_send))
            except OSError:
                conn.alive = False
        if self._log_fh is not None:
            rec = {"frame_id": res.frame_id, "camera_id": res.camera_id, "status": res.status.name,
                   "n_det": len(res.detections), "times": res.times, "device_cycles": res.device_cycles,
                   "counters": res.counters, "error": res.error, "peer": conn.peer}
            with self._log_lock:
                self._log_fh.write(json.dumps(rec, separators=(",", ":"), default=str) + "\n")


class _CameraPriority(dict):
    """Priority lookup for (connection, camera) keys: the camera id decides the rank."""

    def __init__(self, by_camera: Dict[int, int]):
        super().__init__()
        self.by_camera = {int(k): int(v) for k, v in by_camera.items()}

    def get(self, key, default=None):  # type: ignore[override]
        if isinstance(key, tuple) and len(key) == 2 and key[0] != "probe":
            return self.by_camera.get(int(key[1]), default)
        if isinstance(key, tuple) and key and key[0] == "probe":
            return -1  # device probes are served before the next frame
        return default
