"""TCP framing for the SVH1 protocol: exact reads, gathered writes, socket tuning.

The workstation and the board exchange whole frames (1,228,800 bytes for 640x640 RGB8), so
the transport avoids copies on the send path (``socket.sendmsg`` over the header and the
image buffer) and reads each body into one freshly allocated ``bytearray`` that the decoded
image then views without a copy.
"""
from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

from .protocol import (HEADER_SIZE, Header, MsgType, check_body, decode_header, encode_header)

Buffer = Union[bytes, bytearray, memoryview]
SOCKET_BUFFER_BYTES = 8 * 1024 * 1024


def monotonic_ns() -> int:
    return time.monotonic_ns()


def tune_socket(sock: socket.socket, buffer_bytes: int = SOCKET_BUFFER_BYTES) -> None:
    """TCP_NODELAY, large kernel buffers and keepalive; failures are ignored (best effort)."""
    for level, opt, val in ((socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),
                            (socket.SOL_SOCKET, socket.SO_SNDBUF, buffer_bytes),
                            (socket.SOL_SOCKET, socket.SO_RCVBUF, buffer_bytes),
                            (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)):
        try:
            sock.setsockopt(level, opt, val)
        except OSError:
            pass


def connect(host: str, port: int, timeout_s: float = 5.0) -> socket.socket:
    sock = socket.create_connection((host, port), timeout=timeout_s)
    tune_socket(sock)
    return sock


def send_parts(sock: socket.socket, parts: Sequence[Buffer]) -> None:
    """Write all parts in order; uses gathered writes where available."""
    views = [memoryview(p).cast("B") for p in parts if len(p)]
    if not views:
        return
    if hasattr(sock, "sendmsg"):
        while views:
            sent = sock.sendmsg(views)
            while sent and views:
                n = len(views[0])
                if sent >= n:
                    sent -= n
                    views.pop(0)
                else:
                    views[0] = views[0][sent:]
                    sent = 0
        return
    for v in views:  # pragma: no cover - platforms without sendmsg
        sock.sendall(v)


def recv_exact(sock: socket.socket, n: int, first_byte_time: Optional[List[int]] = None) -> bytearray:
    """Read exactly n bytes.  ``first_byte_time`` (a one-element list) receives the monotonic
    time at which the first chunk arrived.  Raises ConnectionError on end of stream."""
    buf = bytearray(n)
    view = memoryview(buf)
    pos = 0
    while pos < n:
        got = sock.recv_into(view[pos:], n - pos)
        if got == 0:
            raise ConnectionError(f"peer closed the connection after {pos} of {n} bytes")
        if pos == 0 and first_byte_time is not None:
            first_byte_time[0] = monotonic_ns()
        pos += got
    return buf


@dataclass
class Received:
    header: Header
    body: bytearray
    t_first_ns: int   # monotonic time when the first header byte arrived
    t_done_ns: int    # monotonic time when the body was complete and verified


class MessageStream:
    """One SVH1 connection.  Sends are serialised by a lock (any thread may send); receiving
    is meant for a single reader thread."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self._wlock = threading.Lock()
        self._seq = 0
        self.closed = False
        self.bytes_sent = 0
        self.bytes_received = 0

    def send(self, msg_type: MsgType, body: Buffer = b"", flags: int = 0,
             parts: Optional[Sequence[Buffer]] = None) -> int:
        """Send one message; returns the monotonic time after the last byte was handed to the
        kernel (the send-completion time; the wire may still be carrying it)."""
        body_parts = list(parts) if parts is not None else ([body] if len(body) else [])
        with self._wlock:
            seq = self._seq
            self._seq += 1
            head = encode_header(msg_type, None, seq, flags, body_parts=body_parts)
            send_parts(self.sock, [head] + body_parts)
            self.bytes_sent += HEADER_SIZE + sum(len(p) for p in body_parts)
            return monotonic_ns()

    def recv(self) -> Received:
        first = [0]
        raw = recv_exact(self.sock, HEADER_SIZE, first)
        h = decode_header(raw)
        body = recv_exact(self.sock, h.body_len) if h.body_len else bytearray()
        check_body(h, body)
        self.bytes_received += HEADER_SIZE + h.body_len
        return Received(h, body, first[0], monotonic_ns())

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass
