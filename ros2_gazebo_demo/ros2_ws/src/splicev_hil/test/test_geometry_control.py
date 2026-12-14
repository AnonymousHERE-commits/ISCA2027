import math

import numpy as np
import pytest

from splicev_hil.control.hazard import HazardAssessor, HazardConfig
from splicev_hil.control.latency import LatencyInjector
from splicev_hil.control.lateral import PurePursuit
from splicev_hil.control.longitudinal import LongitudinalConfig, LongitudinalController, Mode
from splicev_hil.geometry import (CameraModel, Intrinsics, Mount, Pose2D, convex_hull, cuboid_corners, iou, iou_matrix,
                                  polygon_mask)
from splicev_hil.results import BackendKind, Detection, FrameResult, Status
from splicev_hil.tracking.tracker import GroundTracker

CAM = CameraModel(Intrinsics.from_hfov(640, 640, math.radians(70)), Mount(1.2, 0.0, 1.45))


def test_intrinsics_from_hfov():
    i = Intrinsics.from_hfov(640, 640, math.radians(70))
    assert i.fx == pytest.approx(320 / math.tan(math.radians(35)))
    assert i.hfov == pytest.approx(math.radians(70))


def test_projection_of_point_ahead_and_left():
    ego = Pose2D(0, 0, 0)
    uv, ok = CAM.project_world(np.array([[21.2, 2.0, 1.45]]), ego)  # 20 m ahead of the camera, 2 m left, eye height
    assert ok[0]
    assert uv[0, 0] == pytest.approx(320 - CAM.intr.fx * 2.0 / 20.0)
    assert uv[0, 1] == pytest.approx(320.0)


def test_ground_point_round_trip_with_yaw_and_pitch():
    cam = CameraModel(CAM.intr, Mount(1.2, 0.1, 1.45, 0.0, math.radians(3.0), 0.0))
    ego = Pose2D(10.0, -1.75, math.radians(5))
    target = np.array([30.0, 0.5, 0.0])
    uv, ok = cam.project_world(target[None], ego)
    gp = cam.ground_point(uv[0, 0], uv[0, 1], ego)
    np.testing.assert_allclose(gp, target, atol=1e-6)
    assert cam.ground_point(320, 100, ego) is None  # above the horizon


def test_iou_helpers():
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    m = iou_matrix(np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10], [20, 20, 30, 30]]))
    np.testing.assert_allclose(m, [[1.0, 0.0]])


def test_polygon_mask_and_hull():
    hull = convex_hull(np.array([[0, 0], [10, 0], [10, 10], [0, 10], [5, 5]]))
    assert len(hull) == 4
    m = polygon_mask(np.array([[0, 0], [8, 0], [8, 8], [0, 8]]), 16, 16, 1)
    assert m.sum() == 64


def test_cuboid_box_projection_size():
    ego = Pose2D(0, 0, 0)
    c = cuboid_corners(31.2, 0.0, 0.0, 0.0, 0.5, 1.75)  # 30 m ahead of the camera
    b = CAM.box_of_points(c, ego)
    h = b[3] - b[1]
    assert h == pytest.approx(CAM.intr.fy * 1.45 / 30.0 + CAM.intr.fy * 0.3 / 30.0, rel=1e-6)


def _result(stamp, boxes, score=0.9):
    dets = [Detection(*b, score, 0) for b in boxes]
    return FrameResult(1, 0, Status.OK, BackendKind.ORACLE, "oracle", stamp, dets)


def _person_box(ego, x, y, h=1.75, w=0.5):
    c = cuboid_corners(x, y, 0.0, 0.3, w, h)
    return CAM.box_of_points(c, ego)


def test_hazard_confirmation_and_corridor():
    ego = Pose2D(0, -1.75, 0)
    ha = HazardAssessor(CAM, HazardConfig(confirm_k=2, confirm_n=3))
    b = _person_box(ego, 25.0, -1.5)
    ha.observe(_result(0, [b]), ego)
    hz = ha.hazards(ego, 8.0, 0)
    assert len(hz) == 1 and not hz[0].confirmed and hz[0].in_corridor
    ha.observe(_result(33_000_000, [b]), ego)
    hz = ha.hazards(ego, 8.0, 33_000_000)
    assert hz[0].confirmed and hz[0].relevant
    assert hz[0].s_m == pytest.approx(25.0 - 2.25, abs=0.15)  # ground-plane range at the box bottom


def test_hazard_predicted_crossing():
    ego = Pose2D(0, -1.75, 0)
    ha = HazardAssessor(CAM, HazardConfig(confirm_k=1, confirm_n=1))
    for k, y in enumerate((-5.2, -4.85, -4.5)):  # walking towards the lane at ~10 m/s^... (scaled times)
        t = k * 250_000_000
        ha.observe(_result(t, [_person_box(ego, 30.0, y)]), ego)
    hz = ha.hazards(ego, 8.0, 500_000_000)
    assert hz and not hz[0].in_corridor and hz[0].predicted_entry and hz[0].relevant


def test_stationary_bystander_is_not_a_hazard():
    ego = Pose2D(0, -1.75, 0)
    ha = HazardAssessor(CAM, HazardConfig(confirm_k=1, confirm_n=1))
    for k in range(4):
        ha.observe(_result(k * 33_000_000, [_person_box(ego, 30.0, 7.6)]), ego)
    hz = ha.hazards(ego, 8.0, 99_000_000)
    assert hz and not hz[0].relevant


def test_tracker_associates_and_drops():
    tr = GroundTracker(gate_m=1.5, max_misses=1)
    a = tr.update(0, [(10.0, 0.0)], [0], [0.9])
    tid = a[0]
    a2 = tr.update(100_000_000, [(10.1, 0.0)], [0], [0.9])
    assert a2[0] == tid
    tr.update(200_000_000, [], [], [])
    tr.update(300_000_000, [], [], [])
    assert tid not in tr.tracks


class _H:
    def __init__(self, s, relevant=True):
        self.s_m, self.track_id, self.relevant = s, 1, relevant


def test_longitudinal_brakes_and_stops():
    c = LongitudinalController(LongitudinalConfig(v_cruise=8.33))
    v, t = 8.33, 0.0
    modes = set()
    for _ in range(400):
        cmd = c.step(t, 0.02, v, [_H(14.0 - 0.0)], 0.03)
        v = max(0.0, min(v, cmd.v_cmd))
        t += 0.02
        modes.add(cmd.mode)
    assert Mode.BRAKE in modes and c.mode is Mode.STOPPED and v == 0.0 and c.brake_onsets == 1


def test_stale_perception_triggers_mrm_and_timeout_is_not_empty_road():
    c = LongitudinalController(LongitudinalConfig(v_cruise=8.33, max_obs_age_s=0.25))
    cmd = c.step(0.0, 0.02, 8.33, [], 0.5)
    assert cmd.mode is Mode.MRM and c.mrm_entries == 1
    c2 = LongitudinalController(LongitudinalConfig(v_cruise=8.33, fault_limit=3))
    for _ in range(3):
        c2.note_frame(False)
    assert c2.step(0.0, 0.02, 8.33, [], 0.05).mode is Mode.MRM
    c3 = LongitudinalController(LongitudinalConfig(v_cruise=8.33))
    assert c3.step(0.0, 0.02, 8.33, [], 0.05).mode is Mode.CRUISE


def test_jerk_limit_respected():
    cfg = LongitudinalConfig(v_cruise=8.33, jerk_max=10.0)
    c = LongitudinalController(cfg)
    a_prev = 0.0
    for k in range(20):
        cmd = c.step(k * 0.02, 0.02, 8.33, [_H(6.0)], 0.03)
        assert cmd.a_cmd - a_prev <= cfg.jerk_max * 0.02 + 1e-9
        a_prev = cmd.a_cmd


def test_pure_pursuit_steers_back_to_lane():
    pp = PurePursuit([(0, -1.75), (500, -1.75)])
    delta, omega = pp.steer(Pose2D(10, -1.0, 0.0), 8.0)
    assert delta < 0 and omega < 0  # right of the path? no: left of it -> steer right (negative)


def test_latency_injector_newest_due_wins():
    li = LatencyInjector()
    li.push("a", 100)
    li.push("b", 50)
    li.push("c", 300)
    assert li.pop_due(40) is None
    t, p = li.pop_due(120)
    assert p == "b" and li.superseded == 1 and len(li) == 1
    assert li.pop_due(1000)[1] == "c"
