import struct
import zlib

import numpy as np
import pytest

from splicev_hil import protocol as P
from splicev_hil.results import BackendKind, Detection, FrameRequest, FrameResult, Status


def _frame(h=8, w=6):
    img = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
    return FrameRequest(42, 3, 1_234_567_890, img, "rgb8", 99)


def test_header_round_trip_and_crc():
    body = b"hello world"
    raw = P.message(P.MsgType.HELLO, body, seq=7)
    h = P.decode_header(raw[:P.HEADER_SIZE])
    assert h.msg_type is P.MsgType.HELLO and h.seq == 7 and h.body_len == len(body)
    P.check_body(h, raw[P.HEADER_SIZE:])
    with pytest.raises(P.ProtocolError):
        P.check_body(h, b"hello worlD")


def test_header_corruption_detected():
    raw = bytearray(P.message(P.MsgType.PING, P.encode_ping(5)))
    raw[10] ^= 0x01
    with pytest.raises(P.ProtocolError, match="header CRC"):
        P.decode_header(bytes(raw[:P.HEADER_SIZE]))


def test_bad_magic_version_type_rejected():
    head = P.encode_header(P.MsgType.BYE, b"", 0)
    bad_magic = b"XXXX" + head[4:28]
    with pytest.raises(P.ProtocolError, match="magic"):
        P.decode_header(bad_magic + struct.pack("<I", zlib.crc32(bad_magic)))
    v2 = head[:4] + struct.pack("<H", 2) + head[6:28]
    with pytest.raises(P.ProtocolError, match="version"):
        P.decode_header(v2 + struct.pack("<I", zlib.crc32(v2)))
    t99 = head[:6] + struct.pack("<H", 99) + head[8:28]
    with pytest.raises(P.ProtocolError, match="unknown message type"):
        P.decode_header(t99 + struct.pack("<I", zlib.crc32(t99)))


def test_frame_round_trip_without_copy():
    req = _frame()
    fixed, payload = P.encode_frame(req, t_host_send_ns=555, max_queue_ms=12)
    body = bytes(fixed) + bytes(payload)
    fh, img = P.decode_frame(body)
    assert (fh.frame_id, fh.camera_id, fh.width, fh.height) == (42, 3, 6, 8)
    assert fh.stamp_sim_ns == 1_234_567_890 and fh.t_host_send_ns == 555 and fh.max_queue_ms == 12
    assert fh.pixel_format == "rgb8"
    np.testing.assert_array_equal(img, req.image)


def test_frame_payload_mismatch_rejected():
    req = _frame()
    fixed, payload = P.encode_frame(req, 0)
    with pytest.raises(P.ProtocolError):
        P.decode_frame(bytes(fixed) + bytes(payload)[:-1])
    broken = bytearray(fixed)
    struct.pack_into("<H", broken, 12, 7)  # width 6 -> 7 without changing the payload
    with pytest.raises(P.ProtocolError):
        P.decode_frame(bytes(broken) + bytes(payload))


def test_result_round_trip_with_detections_and_counters():
    res = FrameResult(9, 1, Status.OK, BackendKind.HARDWARE, "H", 777,
                      [Detection(1, 2, 30, 40, 0.75, 0, 24576), Detection(5, 5, 6, 9, 0.3, 2)],
                      {"t_recv_done_ns": 10, "t_dev_start_ns": 20, "t_dev_done_ns": 2_500_020, "t_send_ns": 2_600_000},
                      123456, {"F": 103, "budget_exit": 0}, "")
    body = P.encode_result(res, t_host_send_ns=4242)
    back, echo = P.decode_result(body)
    assert echo == 4242
    assert back.status is Status.OK and back.backend_kind is BackendKind.HARDWARE and back.model_version == "H"
    assert len(back.detections) == 2 and back.detections[0].score_q15 == 24576 and back.detections[1].score_q15 is None
    assert back.counters == {"F": 103, "budget_exit": 0}
    assert back.device_cycles == 123456
    assert abs(back.device_service_ms() - 2.5) < 1e-9


def test_result_failure_cannot_carry_detections():
    with pytest.raises(ValueError):
        FrameResult(1, 0, Status.TIMEOUT, BackendKind.MOCK, "mock", 0, [Detection(0, 0, 1, 1, 0.5, 0)])


def test_result_with_unknown_model_version_rejected():
    res = FrameResult(1, 0, Status.OK, BackendKind.MOCK, "mock")
    body = bytearray(P.encode_result(res))
    body[12:28] = b"bogus".ljust(16, b"\0")
    with pytest.raises(P.ProtocolError, match="model version"):
        P.decode_result(bytes(body))


def test_ping_pong_bodies():
    assert P.decode_ping(P.encode_ping(-5)) == -5
    assert P.decode_pong(P.encode_pong(1, 2, 3)) == (1, 2, 3)
    with pytest.raises(P.ProtocolError):
        P.decode_pong(b"\0" * 8)


def test_no_body_crc_flag():
    body = b"x" * 100
    head = P.encode_header(P.MsgType.FRAME, body, 1, P.FLAG_NO_BODY_CRC)
    h = P.decode_header(head)
    assert h.body_crc == 0
    P.check_body(h, b"y" * 100)  # not checked by design


def test_detection_validation():
    with pytest.raises(ValueError):
        Detection(5, 5, 4, 10, 0.5, 0)
    with pytest.raises(ValueError):
        Detection(0, 0, 1, 1, 1.5, 0)
    with pytest.raises(ValueError):
        Detection(0, 0, float("nan"), 1, 0.5, 0)
