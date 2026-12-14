"""Detector pacing in simulation time: a lockstep run answers as many frames as the detector could."""
import numpy as np

from splicev_hil.control.latency import DeploymentLatency
from splicev_hil.pacing import DetectorPacer
from splicev_hil.results import BackendKind, FrameRequest, FrameResult, Status

FRAME_NS = 33_333_333                      # a 30 Hz camera


def board_result(frame_id: int, stamp_ns: int, board_ms: float, status: Status = Status.OK) -> FrameResult:
    """A remote result whose board response (frame received -> result sent) is ``board_ms``."""
    req = FrameRequest(frame_id, 0, stamp_ns, np.zeros((4, 4, 3), np.uint8))
    if status is not Status.OK:
        return FrameResult.failure(req, status, BackendKind.SOFTWARE, "Dpub", "no answer")
    times = {"t_recv_done_ns": 1_000_000_000, "t_send_ns": 1_000_000_000 + int(board_ms * 1e6)}
    return FrameResult(frame_id, 0, Status.OK, BackendKind.SOFTWARE, "Dpub", stamp_ns, [], times, 0, {}, "")


def run(pacer: DetectorPacer, board_ms: float, seconds: float, status: Status = Status.OK):
    """Lockstep: each admitted frame is answered before the next capture (the driver waits)."""
    sent = []
    for k in range(int(seconds * 30)):
        stamp = k * FRAME_NS
        ok, _until = pacer.admit(0, k, stamp)
        if ok:
            sent.append(stamp)
            assert pacer.resolved(board_result(k, stamp, board_ms, status))
    return sent


def test_a_detector_faster_than_the_camera_answers_every_frame():
    pacer = DetectorPacer("deployment")
    assert len(run(pacer, 8.0, 2.0)) == 60 and pacer.skipped == 0


def test_a_board_needing_3_s_answers_one_frame_in_3_s():
    pacer = DetectorPacer("deployment")
    sent = run(pacer, 3070.0, 23.7)            # YOLO26-S on the A72 cores, crowd_crossing's length
    gaps = np.diff(sent) / 1e9
    assert len(sent) == 8 and pacer.skipped == 711 - 8
    assert np.all(gaps >= 3.069) and np.all(gaps < 3.07 + 1 / 30 + 1e-9)    # the next frame after the release


def test_while_a_frame_is_in_flight_nothing_else_is_sent():
    pacer = DetectorPacer("deployment")
    assert pacer.admit(0, 1, 0)[0]
    ok, until = pacer.admit(1, 1, 0)                      # a second camera at the same instant
    assert not ok and until == 0
    assert pacer.resolved(board_result(1, 0, 100.0))
    assert not pacer.admit(0, 2, FRAME_NS)[0] and pacer.admit(0, 4, 4 * FRAME_NS)[0]
    assert not pacer.resolved(board_result(99, 0, 1.0))   # not a frame it admitted


def test_declared_latency_sets_the_detection_rate():
    pacer = DetectorPacer("declared", declared_ms=100.0)
    sent = run(pacer, 3070.0, 3.0)                         # the board's own time does not count
    assert len(sent) == 30 and np.allclose(np.diff(sent), 3 * FRAME_NS, atol=2)   # 10 frames per second


def test_deployment_terms_and_faults():
    pacer = DetectorPacer("deployment", DeploymentLatency(0.0, 5.0, 45.0))
    sent = run(pacer, 30.0, 1.0)                           # 30 + 5 + 45 ms: every third frame
    assert len(sent) == 10
    faulted = DetectorPacer("deployment")
    assert len(run(faulted, 0.0, 1.0, Status.TIMEOUT)) == 30      # no answer, no busy time
    assert not DetectorPacer("none").active
