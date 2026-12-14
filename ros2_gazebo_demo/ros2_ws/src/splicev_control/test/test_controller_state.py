"""ROS-free parts of the controller node: ego history and result release times."""
import math

import pytest

from splicev_control.state import OdomHistory, release_ns, yaw_from_quaternion
from splicev_hil.control import DeploymentLatency
from splicev_hil.results import BackendKind, FrameResult, Status

MS = 1_000_000


def test_yaw_from_quaternion():
    for yaw in (-2.5, -0.3, 0.0, 0.7, 3.0):
        q = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
        assert yaw_from_quaternion(*q) == pytest.approx(yaw)


def test_odom_history_interpolates_and_differentiates():
    h = OdomHistory()
    assert h.at(0) is None
    h.add(0, 0.0, -1.75, 0.0, v_reported=5.0)
    h.add(10 * MS, 0.1, -1.75, 0.0, v_reported=99.0)       # reported twist ignored after the first
    h.add(20 * MS, 0.3, -1.75, 0.2)
    h.add(20 * MS, 9.9, 9.9, 0.0)                         # not newer: ignored
    assert len(h) == 3 and h.latest_ns() == 20 * MS
    pose, v = h.at(0)
    assert v == pytest.approx(5.0)
    pose, v = h.at(15 * MS)
    assert pose.x == pytest.approx(0.2) and pose.yaw == pytest.approx(0.1)
    assert v == pytest.approx(15.0)                       # between 10 m/s and 20 m/s
    pose, v = h.at(99 * MS)                               # clamped at the newest sample
    assert pose.x == pytest.approx(0.3) and v == pytest.approx(20.0)
    pose, _ = h.at(-5 * MS)
    assert pose.x == pytest.approx(0.0)


def test_odom_history_wraps_yaw():
    h = OdomHistory()
    h.add(0, 0, 0, math.pi - 0.1)
    h.add(10 * MS, 0, 0, -math.pi + 0.1)
    pose, _ = h.at(5 * MS)
    assert abs(abs(pose.yaw) - math.pi) < 1e-9


def _res(times, kind=BackendKind.HARDWARE, version="H"):
    return FrameResult(1, 0, Status.OK, kind, version, 1000 * MS, [], times)


def test_release_times_per_mode():
    host = {"t_callback_ns": 10 * MS, "t_result_ns": 23 * MS}
    dev = {"t_recv_done_ns": 500 * MS, "t_send_ns": 502 * MS + 500_000}
    r = _res({**host, **dev})
    assert release_ns(r, "none") == 1000 * MS
    assert release_ns(r, "measured") == 1013 * MS                     # bench latency incl. Ethernet
    assert release_ns(r, "deployment") == 1002 * MS + 500_000         # board response only
    d = DeploymentLatency(camera_readout_ms=1.0, preprocess_ms=0.5, fixed_ms=0.25)
    assert release_ns(r, "deployment", d) == 1004 * MS + 250_000
    sw = _res({"t_callback_ns": 1, "t_infer_start_ns": 5 * MS, "t_infer_done_ns": 12 * MS,
               "t_result_ns": 13 * MS}, BackendKind.SOFTWARE, "Dpub")
    assert release_ns(sw, "deployment") == 1007 * MS                  # local inference interval
    with pytest.raises(ValueError):
        release_ns(r, "fast")


def test_odom_history_rejects_an_implausible_first_twist():
    h = OdomHistory()
    h.add(9 * MS, 0.0, -1.75, 0.0, v_reported=194.4)    # first OdometryPublisher message
    assert h.at(9 * MS)[1] == 0.0
    h.add(19 * MS, 0.0, -1.75, 0.0)
    assert h.at(19 * MS)[1] == 0.0


def test_oracle_deployment_latency_is_its_declared_service():
    slow_truth = {"t_callback_ns": 1 * MS, "t_infer_start_ns": 175 * MS, "t_infer_done_ns": 176 * MS,
                  "t_result_ns": 177 * MS}
    r = FrameResult(1, 0, Status.OK, BackendKind.ORACLE, "oracle", 1000 * MS, [], slow_truth, 0,
                    {"service_ms_model": 2.5})
    assert release_ns(r, "deployment") == 1002 * MS + 500_000
    assert release_ns(r, "measured") == 1176 * MS          # the bench as it was (truth wait included)


def test_declared_latency_is_the_same_for_every_comparator():
    for kind in (BackendKind.HARDWARE, BackendKind.SOFTWARE, BackendKind.ORACLE):
        r = _res({"t_callback_ns": 1, "t_infer_start_ns": 5 * MS, "t_infer_done_ns": 150 * MS,
                  "t_result_ns": 151 * MS}, kind)
        assert release_ns(r, "declared", declared_ms=2.515) == 1002 * MS + 515_000
