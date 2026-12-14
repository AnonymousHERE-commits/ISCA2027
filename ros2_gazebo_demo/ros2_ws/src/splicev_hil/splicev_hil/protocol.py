"""SVH1: the binary protocol between the workstation and the VE2302 board service.

Every message is a 32-byte header followed by a body.  All integers are little-endian.

Header ``<4sHHIQIII`` (32 bytes)::

    magic       4s   b"SVH1"
    version     u16  PROTOCOL_VERSION; a peer with another version is refused
    msg_type    u16  MsgType
    flags       u32  FLAG_* bits
    seq         u64  sender's message sequence number (diagnostics)
    body_len    u32  bytes that follow the header (<= MAX_BODY)
    body_crc    u32  zlib.crc32 of the body, or 0 with FLAG_NO_BODY_CRC
    header_crc  u32  zlib.crc32 of the first 28 header bytes

Bodies
------
HELLO / HELLO_ACK / ERROR / PROBE / PROBE_RESULT   UTF-8 JSON object
FRAME     ``FRAME_FIXED`` (40 bytes) + payload (height*width*3 bytes, RGB8 or BGR8)
RESULT    ``RESULT_FIXED`` (124 bytes) + n_det * ``DET_RECORD`` (24 bytes) + extra JSON
PING      ``<q`` t1 (client monotonic ns at send)
PONG      ``<qqq`` t1 (echo), t2 (server monotonic ns at receive), t3 (server ns at send)
BYE       empty

The FRAME payload CRC costs milliseconds on a Cortex-A72 for a 1.2 MB frame (table-driven
CRC-32); timing runs may set FLAG_NO_BODY_CRC on FRAME messages and rely on TCP's own
checksums.  The header CRC is always checked, so framing errors are always detected.
"""
from __future__ import annotations

import enum
import json
import math
import struct
import zlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .results import (BackendKind, Detection, FrameRequest, FrameResult, MODEL_VERSIONS, PIXEL_FORMAT_NAMES,
                      PIXEL_FORMATS, Status)

MAGIC = b"SVH1"
PROTOCOL_VERSION = 1
HEADER = struct.Struct("<4sHHIQIII")
HEADER_SIZE = HEADER.size  # 32
MAX_BODY = 64 * 1024 * 1024
MAX_SIDE = 4096
MAX_DETECTIONS = 4096

FLAG_NO_BODY_CRC = 0x1

FRAME_FIXED = struct.Struct("<QHBBHHqqII")          # 40 bytes
RESULT_FIXED = struct.Struct("<QHBB16sqq8qQHHI")     # 124 bytes
DET_RECORD = struct.Struct("<5fHH")                  # 24 bytes
PING_BODY = struct.Struct("<q")
PONG_BODY = struct.Struct("<qqq")
NO_Q15 = 0xFFFF

RESULT_DEV_TIME_FIELDS = ("t_recv_start_ns", "t_recv_done_ns", "t_queue_done_ns", "t_pre_done_ns",
                          "t_dev_start_ns", "t_dev_done_ns", "t_post_done_ns", "t_send_ns")


class MsgType(enum.IntEnum):
    HELLO = 1
    HELLO_ACK = 2
    FRAME = 3
    RESULT = 4
    PING = 5
    PONG = 6
    BYE = 7
    ERROR = 8
    PROBE = 9
    PROBE_RESULT = 10


class ProtocolError(RuntimeError):
    """Malformed, corrupted or incompatible message.  The connection must be closed."""


@dataclass(frozen=True)
class Header:
    msg_type: MsgType
    flags: int
    seq: int
    body_len: int
    body_crc: int


# --------------------------------------------------------------------------- header

def encode_header(msg_type: MsgType, body: bytes | memoryview | None, seq: int, flags: int = 0,
                  body_parts: Optional[List[bytes]] = None) -> bytes:
    """Header for a body given either whole (``body``) or as parts (``body_parts``)."""
    parts = body_parts if body_parts is not None else ([body] if body else [])
    length = sum(len(p) for p in parts)
    if length > MAX_BODY:
        raise ProtocolError(f"body of {length} bytes exceeds MAX_BODY")
    crc = 0
    if not flags & FLAG_NO_BODY_CRC:
        for p in parts:
            crc = zlib.crc32(p, crc)
    head = HEADER.pack(MAGIC, PROTOCOL_VERSION, int(msg_type), flags, seq & 0xFFFFFFFFFFFFFFFF, length, crc, 0)
    hcrc = zlib.crc32(head[:28])
    return head[:28] + struct.pack("<I", hcrc)


def decode_header(raw: bytes | memoryview) -> Header:
    if len(raw) != HEADER_SIZE:
        raise ProtocolError(f"header needs {HEADER_SIZE} bytes, got {len(raw)}")
    magic, version, msg_type, flags, seq, body_len, body_crc, header_crc = HEADER.unpack(raw)
    if magic != MAGIC:
        raise ProtocolError(f"bad magic {magic!r}")
    if zlib.crc32(bytes(raw[:28])) != header_crc:
        raise ProtocolError("header CRC mismatch")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"protocol version {version} != {PROTOCOL_VERSION}")
    try:
        mt = MsgType(msg_type)
    except ValueError:
        raise ProtocolError(f"unknown message type {msg_type}") from None
    if body_len > MAX_BODY:
        raise ProtocolError(f"body length {body_len} exceeds MAX_BODY")
    return Header(mt, flags, seq, body_len, body_crc)


def check_body(h: Header, body: bytes | memoryview) -> None:
    if len(body) != h.body_len:
        raise ProtocolError(f"body length {len(body)} != declared {h.body_len}")
    if not h.flags & FLAG_NO_BODY_CRC and zlib.crc32(body) != h.body_crc:
        raise ProtocolError(f"body CRC mismatch on {h.msg_type.name}")


# --------------------------------------------------------------------------- JSON bodies

def encode_json(obj: Dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default).encode("utf-8")


def decode_json(body: bytes | memoryview) -> Dict[str, Any]:
    try:
        obj = json.loads(bytes(body).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"invalid JSON body: {exc}") from None
    if not isinstance(obj, dict):
        raise ProtocolError("JSON body must be an object")
    return obj


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, enum.Enum):
        return o.name
    return str(o)


# --------------------------------------------------------------------------- FRAME

@dataclass
class FrameHeader:
    frame_id: int
    camera_id: int
    pixel_format: str
    width: int
    height: int
    stamp_sim_ns: int
    t_host_send_ns: int
    max_queue_ms: int
    payload_len: int


def encode_frame(req: FrameRequest, t_host_send_ns: int, max_queue_ms: int = 0) -> Tuple[bytes, memoryview]:
    """(fixed part, payload view) of a FRAME body; the payload is not copied."""
    img = np.ascontiguousarray(req.image)
    payload = memoryview(img).cast("B")
    fixed = FRAME_FIXED.pack(req.frame_id & 0xFFFFFFFFFFFFFFFF, req.camera_id, PIXEL_FORMATS[req.pixel_format], 0,
                             req.width, req.height, req.stamp_sim_ns, int(t_host_send_ns), int(max_queue_ms),
                             len(payload))
    return fixed, payload


def decode_frame(body: bytes | memoryview) -> Tuple[FrameHeader, np.ndarray]:
    """Validate a FRAME body; returns its header and an HxWx3 uint8 view of the payload."""
    if len(body) < FRAME_FIXED.size:
        raise ProtocolError("FRAME body shorter than its fixed part")
    (frame_id, camera_id, pix, _res, width, height, stamp, t_send, max_q, plen) = FRAME_FIXED.unpack_from(body, 0)
    if pix not in PIXEL_FORMAT_NAMES:
        raise ProtocolError(f"unknown pixel format code {pix}")
    if not (1 <= width <= MAX_SIDE and 1 <= height <= MAX_SIDE):
        raise ProtocolError(f"frame size {width}x{height} out of range")
    if plen != width * height * 3:
        raise ProtocolError(f"payload {plen} bytes != {width}x{height}x3")
    if len(body) != FRAME_FIXED.size + plen:
        raise ProtocolError("FRAME body length does not match its payload length")
    img = np.frombuffer(body, dtype=np.uint8, count=plen, offset=FRAME_FIXED.size).reshape(height, width, 3)
    fh = FrameHeader(frame_id, camera_id, PIXEL_FORMAT_NAMES[pix], width, height, stamp, t_send, max_q, plen)
    return fh, img


# --------------------------------------------------------------------------- RESULT

def encode_result(res: FrameResult, t_host_send_ns: int = 0) -> bytes:
    if len(res.detections) > MAX_DETECTIONS:
        raise ProtocolError(f"{len(res.detections)} detections exceed MAX_DETECTIONS")
    mv = res.model_version.encode("ascii")
    if len(mv) > 16:
        raise ProtocolError("model_version longer than 16 bytes")
    dev_times = [int(res.times.get(k, 0)) for k in RESULT_DEV_TIME_FIELDS]
    extra = {}
    if res.counters:
        extra["counters"] = res.counters
    if res.error:
        extra["error"] = res.error
    extra_b = encode_json(extra) if extra else b""
    fixed = RESULT_FIXED.pack(res.frame_id & 0xFFFFFFFFFFFFFFFF, res.camera_id, int(res.status), int(res.backend_kind),
                              mv, res.stamp_sim_ns, int(t_host_send_ns), *dev_times,
                              int(res.device_cycles) & 0xFFFFFFFFFFFFFFFF, len(res.detections), 0, len(extra_b))
    dets = b"".join(DET_RECORD.pack(d.x0, d.y0, d.x1, d.y1, d.score, d.class_id,
                                    NO_Q15 if d.score_q15 is None else d.score_q15) for d in res.detections)
    return fixed + dets + extra_b


def decode_result(body: bytes | memoryview) -> Tuple[FrameResult, int]:
    """(result, echoed t_host_send_ns).  Dev-clock times are stored under their field names."""
    if len(body) < RESULT_FIXED.size:
        raise ProtocolError("RESULT body shorter than its fixed part")
    vals = RESULT_FIXED.unpack_from(body, 0)
    frame_id, camera_id, status, kind, mv, stamp, t_send = vals[:7]
    dev_times = vals[7:15]
    cycles, n_det, _res, extra_len = vals[15:19]
    try:
        st = Status(status)
        bk = BackendKind(kind)
    except ValueError:
        raise ProtocolError(f"invalid status {status} or backend kind {kind}") from None
    model_version = mv.rstrip(b"\0").decode("ascii", errors="replace")
    if model_version not in MODEL_VERSIONS:
        raise ProtocolError(f"unknown model version {model_version!r}")
    if n_det > MAX_DETECTIONS:
        raise ProtocolError("too many detections")
    expect = RESULT_FIXED.size + n_det * DET_RECORD.size + extra_len
    if len(body) != expect:
        raise ProtocolError(f"RESULT body {len(body)} bytes != expected {expect}")
    if st is not Status.OK and n_det:
        raise ProtocolError("non-OK result carries detections")
    dets: List[Detection] = []
    off = RESULT_FIXED.size
    for _ in range(n_det):
        x0, y0, x1, y1, score, cls, q15 = DET_RECORD.unpack_from(body, off)
        off += DET_RECORD.size
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1, score)):
            raise ProtocolError("non-finite detection value")
        try:
            dets.append(Detection(x0, y0, x1, y1, min(1.0, max(0.0, score)), cls, None if q15 == NO_Q15 else q15))
        except ValueError as exc:
            raise ProtocolError(f"invalid detection: {exc}") from None
    extra = decode_json(body[off:off + extra_len]) if extra_len else {}
    times = {k: int(v) for k, v in zip(RESULT_DEV_TIME_FIELDS, dev_times) if v}
    res = FrameResult(frame_id, camera_id, st, bk, model_version, stamp, dets, times, cycles,
                      extra.get("counters", {}) or {}, extra.get("error", ""))
    return res, t_send


# --------------------------------------------------------------------------- PING / PONG

def encode_ping(t1: int) -> bytes:
    return PING_BODY.pack(int(t1))


def decode_ping(body: bytes | memoryview) -> int:
    if len(body) != PING_BODY.size:
        raise ProtocolError("bad PING body")
    return PING_BODY.unpack(body)[0]


def encode_pong(t1: int, t2: int, t3: int) -> bytes:
    return PONG_BODY.pack(int(t1), int(t2), int(t3))


def decode_pong(body: bytes | memoryview) -> Tuple[int, int, int]:
    if len(body) != PONG_BODY.size:
        raise ProtocolError("bad PONG body")
    return PONG_BODY.unpack(body)


# --------------------------------------------------------------------------- whole messages

def message(msg_type: MsgType, body: bytes = b"", seq: int = 0, flags: int = 0) -> bytes:
    """A complete message as one bytes object (control messages; frames use parts)."""
    return encode_header(msg_type, body, seq, flags) + body
