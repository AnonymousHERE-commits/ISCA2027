"""Client of the board service: frames out, results back, clock probes alongside.

The backend's kind and model version are those the *server* reports in its HELLO_ACK, so a
result is labelled by its producer (``HARDWARE``/``H`` for the SPLICE-V runtime, ``MOCK`` for
the mock runner); the client never relabels.

Every submitted frame resolves to exactly one result:

* the server's RESULT (OK, DROPPED_BUSY, DROPPED_STALE, REJECTED_FORMAT, BACKEND_ERROR, NOT_READY);
* ``TIMEOUT`` when no result arrives within the bound (a later RESULT is counted as late and
  discarded);
* ``DISCONNECTED`` when the connection fails while the frame is in flight or before it is sent.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from ..clocksync import ClockEstimate, ClockSample, ClockSyncEstimator
from ..protocol import (FLAG_NO_BODY_CRC, MsgType, ProtocolError, decode_json, decode_pong, decode_result,
                        encode_frame, encode_json, encode_ping)
from ..results import BackendKind, FrameRequest, FrameResult, Status
from ..transport import MessageStream, connect, monotonic_ns
from .base import Backend

log = logging.getLogger("splicev_hil.remote")


@dataclass
class _Pending:
    req: FrameRequest
    future: Future
    times: Dict[str, int] = field(default_factory=dict)


class RemoteBackend(Backend):
    name = "remote"

    def __init__(self, host: str, port: int = 9900, connect_timeout_s: float = 3.0, result_timeout_s: float = 0.5,
                 frame_crc: bool = False, max_queue_ms: int = 0, reconnect: bool = True,
                 clock_probe_hz: float = 2.0, client_name: str = "splicev-hil-workstation", connect_now: bool = True):
        self.host = host
        self.port = int(port)
        self.connect_timeout_s = float(connect_timeout_s)
        self.result_timeout_s = float(result_timeout_s)
        self.frame_flags = 0 if frame_crc else FLAG_NO_BODY_CRC
        self.max_queue_ms = int(max_queue_ms)
        self.reconnect_enabled = bool(reconnect)
        self.clock_probe_period = 1.0 / clock_probe_hz if clock_probe_hz > 0 else 0.0
        self.client_name = client_name
        self.kind = BackendKind.MOCK
        self.model_version = "unknown"
        self.server_identity: Dict[str, Any] = {}
        self.clock = ClockSyncEstimator()
        self.late_results = 0
        self.connects = 0
        self.last_error = ""
        self._lock = threading.Lock()
        self._pending: Dict[Tuple[int, int], _Pending] = {}
        self._stream: Optional[MessageStream] = None
        self._connected = threading.Event()
        self._stop = threading.Event()
        self._probe_q: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._probe_lock = threading.Lock()
        self._reconnecting = False
        if connect_now:
            try:
                self.connect()
            except (OSError, ProtocolError) as exc:
                self.last_error = f"connect failed: {exc}"
                if not self.reconnect_enabled:
                    raise
                log.warning("no board service at %s:%d (%s); retrying in the background", self.host, self.port, exc)
                self._start_reconnect()

    # ------------------------------------------------------------------ connection
    def connect(self) -> None:
        sock = connect(self.host, self.port, self.connect_timeout_s)
        stream = MessageStream(sock)
        sock.settimeout(self.connect_timeout_s)
        try:
            stream.send(MsgType.HELLO, encode_json({"client": self.client_name, "protocol": 1,
                                                    "client_time_ns": monotonic_ns()}))
            msg = stream.recv()
            if msg.header.msg_type is not MsgType.HELLO_ACK:
                raise ProtocolError(f"expected HELLO_ACK, got {msg.header.msg_type.name}")
            ident = decode_json(msg.body)
        except Exception:
            stream.close()
            raise
        sock.settimeout(None)
        self.server_identity = ident
        self.kind = BackendKind[ident.get("kind", "MOCK")]
        self.model_version = ident.get("model_version", "unknown")
        with self._lock:
            self._stream = stream
        self.connects += 1
        self._connected.set()
        threading.Thread(target=self._reader, args=(stream,), name="remote-reader", daemon=True).start()
        if self.clock_probe_period > 0:
            threading.Thread(target=self._pinger, args=(stream,), name="remote-pinger", daemon=True).start()

    def _start_reconnect(self) -> None:
        with self._lock:
            if self._reconnecting or self._stop.is_set():
                return
            self._reconnecting = True
        threading.Thread(target=self._reconnect_loop, name="remote-reconnect", daemon=True).start()

    def _reconnect_loop(self) -> None:
        delay = 0.25
        last_log = time.monotonic()
        try:
            while not self._stop.is_set():
                try:
                    self.connect()
                    log.info("connected to the board service at %s:%d", self.host, self.port)
                    return
                except (OSError, ProtocolError) as exc:
                    self.last_error = f"reconnect failed: {exc}"
                    if time.monotonic() - last_log >= 10.0:
                        log.warning("still no board service at %s:%d (%s)", self.host, self.port, exc)
                        last_log = time.monotonic()
                    self._stop.wait(delay)
                    delay = min(5.0, delay * 2)
        finally:
            with self._lock:
                self._reconnecting = False

    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    def wait_connected(self, timeout_s: float) -> bool:
        """True once the server has answered HELLO (now or within ``timeout_s``)."""
        return self._connected.wait(max(0.0, timeout_s))

    def _fail_all(self, status: Status, error: str) -> None:
        with self._lock:
            items = list(self._pending.values())
            self._pending.clear()
        for p in items:
            res = FrameResult.failure(p.req, status, self.kind, self.model_version, error, p.times)
            if not p.future.done():
                p.future.set_result(res)

    def _reader(self, stream: MessageStream) -> None:
        try:
            while not self._stop.is_set():
                msg = stream.recv()
                mt = msg.header.msg_type
                if mt is MsgType.RESULT:
                    res, _t_send = decode_result(msg.body)
                    with self._lock:
                        p = self._pending.pop((res.camera_id, res.frame_id), None)
                    if p is None:
                        self.late_results += 1
                        continue
                    res.times.update(p.times)
                    res.times["t_result_ns"] = msg.t_done_ns
                    if not p.future.done():
                        p.future.set_result(res)
                elif mt is MsgType.PONG:
                    t1, t2, t3 = decode_pong(msg.body)
                    try:
                        self.clock.add(ClockSample(t1, t2, t3, msg.t_done_ns))
                    except ValueError:
                        pass
                elif mt is MsgType.PROBE_RESULT:
                    self._probe_q.put(decode_json(msg.body))
                elif mt is MsgType.ERROR:
                    self.last_error = decode_json(msg.body).get("error", "server error")
                    log.error("server error: %s", self.last_error)
                else:
                    raise ProtocolError(f"unexpected {mt.name} from the server")
        except (ConnectionError, OSError, ProtocolError) as exc:
            if not self._stop.is_set():
                self.last_error = f"connection lost: {exc}"
                log.warning("%s", self.last_error)
        finally:
            with self._lock:
                if self._stream is stream:
                    self._stream = None
                    self._connected.clear()
            stream.close()
            self._fail_all(Status.DISCONNECTED, self.last_error or "connection closed")
            if self.reconnect_enabled and not self._stop.is_set():
                self._start_reconnect()

    def _pinger(self, stream: MessageStream) -> None:
        while not self._stop.is_set() and self._stream is stream:
            try:
                stream.send(MsgType.PING, encode_ping(monotonic_ns()))
            except OSError:
                return
            self._stop.wait(self.clock_probe_period)

    # ------------------------------------------------------------------ inference
    def submit(self, req: FrameRequest) -> Future:
        fut: Future = Future()
        p = _Pending(req, fut, {"t_callback_ns": req.t_callback_ns})
        with self._lock:
            stream = self._stream
            if stream is None:
                res = FrameResult.failure(req, Status.DISCONNECTED, self.kind, self.model_version,
                                          self.last_error or "not connected", p.times)
                fut.set_result(res)
                return fut
            self._pending[(req.camera_id, req.frame_id)] = p
        t_send = monotonic_ns()
        p.times["t_send_start_ns"] = t_send
        try:
            fixed, payload = encode_frame(req, t_send, self.max_queue_ms)
            p.times["t_send_done_ns"] = stream.send(MsgType.FRAME, flags=self.frame_flags, parts=[fixed, payload])
        except OSError as exc:
            with self._lock:
                self._pending.pop((req.camera_id, req.frame_id), None)
            if not fut.done():
                fut.set_result(FrameResult.failure(req, Status.DISCONNECTED, self.kind, self.model_version,
                                                   f"send failed: {exc}", p.times))
        return fut

    def infer(self, req: FrameRequest, timeout_s: Optional[float] = None) -> FrameResult:
        timeout = self.result_timeout_s if timeout_s is None else timeout_s
        fut = self.submit(req)
        try:
            return fut.result(timeout=timeout)
        except FutureTimeout:
            with self._lock:
                p = self._pending.pop((req.camera_id, req.frame_id), None)
            times = p.times if p is not None else {"t_callback_ns": req.t_callback_ns}
            if fut.done():  # resolved between the timeout and the pop
                return fut.result()
            return FrameResult.failure(req, Status.TIMEOUT, self.kind, self.model_version,
                                       f"no result within {timeout * 1e3:.0f} ms", times)

    # ------------------------------------------------------------------ diagnostics
    def probe(self, request: Dict[str, Any], timeout_s: float = 60.0) -> Dict[str, Any]:
        with self._probe_lock:
            with self._lock:
                stream = self._stream
            if stream is None:
                return {"ok": False, "error": "not connected"}
            while not self._probe_q.empty():
                self._probe_q.get_nowait()
            stream.send(MsgType.PROBE, encode_json(request))
            try:
                return self._probe_q.get(timeout=timeout_s)
            except queue.Empty:
                return {"ok": False, "error": f"no probe result within {timeout_s} s"}

    def clock_estimate(self) -> Optional[ClockEstimate]:
        return self.clock.estimate()

    def wait_clock(self, samples: int = 8, timeout_s: float = 10.0) -> Optional[ClockEstimate]:
        t_end = time.monotonic() + timeout_s
        while len(self.clock.samples) < samples and time.monotonic() < t_end:
            time.sleep(0.05)
        return self.clock.estimate()

    def identity(self) -> Dict[str, Any]:
        est = self.clock.estimate()
        return {"backend": self.name, "kind": self.kind.name, "model_version": self.model_version,
                "host": self.host, "port": self.port, "server": self.server_identity,
                "clock": None if est is None else est.to_dict(), "frame_crc": not (self.frame_flags & FLAG_NO_BODY_CRC),
                "max_queue_ms": self.max_queue_ms, "result_timeout_s": self.result_timeout_s,
                "connects": self.connects, "late_results": self.late_results}

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            stream = self._stream
            self._stream = None
        if stream is not None:
            try:
                stream.send(MsgType.BYE)
            except OSError:
                pass
            stream.close()
        self._connected.clear()
        self._fail_all(Status.DISCONNECTED, "backend closed")


def served_release(identity: Optional[Dict[str, Any]]) -> Optional[str]:
    """The release a board service reports in its HELLO_ACK (None if it reports none)."""
    runner = (identity or {}).get("runner") or {}
    return (runner.get("release") or {}).get("release")


def release_mismatch(expected: Optional[str], identity: Optional[Dict[str, Any]], target: str) -> Optional[str]:
    """Why a run must not use this board service (None when it serves the expected release, or
    when either side names none)."""
    served = served_release(identity)
    if not expected or not served or served == expected:
        return None
    return (f"the board serves {served}, but this backend file is for {expected}; a run now would use {served}.\n"
            f"  switch the board to {expected}:  python3 scripts/versal.py deploy {target} --release releases/{expected} --start\n"
            f"  or run with the file for {served}:  configs/backends/local/board-{served}.yaml")
