"""Monocular ranging with the bonnet's blind zone, occluded feet and sidewalks (control.ranging),
and the tracker and hazard behaviour built on it."""
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest

from splicev_hil.control.hazard import HazardAssessor, HazardConfig, assessor_for, bonnet_clip_row, time_to_cover
from splicev_hil.control.ranging import (RangingConfig, RoadSurface, bottom_occluded, ground_clip_row, in_view,
                                         observe_box)
from splicev_hil.geometry import CameraModel, Intrinsics, Mount, Pose2D, cuboid_corners
from splicev_hil.results import BackendKind, Detection, FrameResult, Status
from splicev_hil.scenarios import load_spec
from splicev_hil.scenarios.spec import EgoSpec, RoadSpec, ScenarioSpec
from splicev_hil.tracking.tracker import GroundTracker

CAM = CameraModel(Intrinsics.from_hfov(640, 640, math.radians(70)), Mount(1.2, 0.0, 1.45))
EGO = EgoSpec()
CLIP = bonnet_clip_row(CAM, EGO)
CFG = RangingConfig(clip_row=CLIP)
REPO = Path(__file__).resolve().parents[4]
DEMO = REPO / "examples" / "data" / "gazebo_demo"


def _box(ego, x, y, h=1.7, z=0.0, w=0.5, d=0.3):
    """Image box of a pedestrian cuboid, its bottom cut at the bonnet as the camera sees it."""
    b = CAM.box_of_points(cuboid_corners(x, y, 0.0, d, w, h, z), ego)
    return (b[0], b[1], b[2], min(b[3], CLIP))


def _result(stamp, boxes, score=0.9):
    return FrameResult(1, 0, Status.OK, BackendKind.ORACLE, "oracle", stamp, [Detection(*b, score, 0) for b in boxes])


def test_bonnet_hides_the_road_closer_than_six_metres():
    # bonnet front edge 2.25 m ahead at 0.33 + 0.9 m; camera 1.2 m ahead at 1.45 m
    assert CLIP == pytest.approx(320 + CAM.intr.fy * (1.45 - 1.23) / (2.25 - 1.2), abs=1e-6)
    g = CAM.ground_point(320, CLIP, Pose2D(0, 0, 0))
    assert g[0] - EGO.front_offset == pytest.approx(5.87, abs=0.01)
    # no bonnet in view: the image's own bottom row
    assert ground_clip_row(CAM, 1.0, 1.2) == 640.0


def test_a_box_cut_by_the_bonnet_is_ranged_by_the_head():
    ego = Pose2D(0, 0, 0)
    x, h = 1.2 + 3.0, 1.70                       # 3 m ahead of the camera, feet hidden by the bonnet
    b = _box(ego, x, 0.4, h)
    o = observe_box(CAM, ego, (b[0] + b[2]) / 2, b[3], CFG, v_top=b[1])
    assert o.censored
    # the plain ground intersection of the cut bottom lands about 4 m too far
    assert o.point[0] - x > 3.5
    # with the height the track measured, the head gives the range
    z, cov = o.pseudo(np.array([20.0, 0.0]), 1.70, 0.02 ** 2)
    assert z[0] == pytest.approx(x - 0.15, abs=0.25) and z[1] == pytest.approx(0.4, abs=0.1)
    # a range outside [bumper, clip] is not believed: it is kept at the bound, loosely
    z_far, _ = o.pseudo(np.array([20.0, 0.0]), 2.20, 0.02 ** 2)
    assert np.linalg.norm(z_far - o.origin) == pytest.approx(o.r_max, abs=1e-6)


def test_an_uncensored_box_measures_the_head_height_and_a_range_dependent_covariance():
    ego = Pose2D(0, 0, 0)
    b = _box(ego, 21.2, -1.0, 1.75)                # 20 m ahead of the camera
    o = observe_box(CAM, ego, (b[0] + b[2]) / 2, b[3], CFG, v_top=b[1])
    assert not o.censored
    assert o.height == pytest.approx(1.75, abs=0.03)
    w = np.linalg.eigvalsh(o.cov)
    assert w[1] > 2 * w[0]                        # along the ray far less certain than across it
    near = observe_box(CAM, ego, *(lambda bb: ((bb[0] + bb[2]) / 2, bb[3]))(_box(ego, 9.7, -1.0)), CFG)
    assert not near.censored
    assert np.linalg.eigvalsh(near.cov)[1] < w[1]


def test_sidewalk_pedestrians_are_intersected_with_the_slab():
    surf = RoadSurface.from_road(RoadSpec())
    ego = Pose2D(0, -1.75, 0)
    x, y = 31.2, 7.3                              # 30 m ahead, on the left sidewalk (slab top 0.12 m)
    b = _box(ego, x, y, z=0.12)
    flat = observe_box(CAM, ego, (b[0] + b[2]) / 2, b[3], CFG)
    slab = observe_box(CAM, ego, (b[0] + b[2]) / 2, b[3], CFG, surf)
    assert flat.point[0] - x > 1.5                # about 8 % too far on z = 0
    assert np.linalg.norm(slab.point - [x - 0.15, y]) < 0.25


def test_feet_hidden_by_a_nearer_box():
    far = (300.0, 280.0, 320.0, 360.0)
    near = (295.0, 250.0, 330.0, 420.0)
    beside = (340.0, 250.0, 370.0, 420.0)
    assert bottom_occluded(far, [far, near])
    assert not bottom_occluded(far, [far, beside])
    assert not bottom_occluded(near, [far, near])                     # the nearer one is not hidden
    assert not bottom_occluded(far, [far, (300.5, 280.5, 320.5, 366.0)])   # a duplicate, not an occluder


def test_height_fusion_rejects_a_cut_box():
    tr = GroundTracker()
    tr.update(0, [(10.0, 0.0)], [0], [0.9])
    (t,) = tr.tracks.values()
    for h in (1.70, 1.72, 1.69, 1.71):
        assert t.fuse_height(h, 0.04 ** 2)
    assert not t.fuse_height(2.10, 0.04 ** 2)
    assert t.height == pytest.approx(1.705, abs=0.01)


def test_a_track_beside_the_bumper_coasts_instead_of_being_missed():
    tr = GroundTracker(max_misses=2, max_coast_s=1.0)
    tr.update(0, [(3.0, 0.0)], [0], [0.9])
    tid = next(iter(tr.tracks))
    for k in range(1, 6):                          # out of view: no misses for 1 s
        tr.update(k * 100_000_000, [], [], [], visible=lambda _t: False)
    assert tid in tr.tracks and tr.tracks[tid].coasting and tr.tracks[tid].misses == 0
    for k in range(6, 13):
        tr.update(k * 100_000_000, [], [], [], visible=lambda _t: False)
    assert tid not in tr.tracks                    # coasted longer than max_coast_s
    tr.update(0, [(3.0, 0.0)], [0], [0.9])
    for k in range(1, 4):                          # in view: missed and deleted after max_misses + 1
        tr.update(k * 100_000_000, [], [], [], visible=lambda _t: True)
    assert not tr.tracks


def test_view_test():
    ego = Pose2D(0, 0, 0)
    assert in_view(CAM, ego, (10.0, 0.0))
    assert not in_view(CAM, ego, (2.5, 1.6))       # beside the bumper, outside the 70 degree view
    assert not in_view(CAM, ego, (-3.0, 0.0))


def _approach(assessor, x_ped, y0, v_lat, x0, x1, dt=0.1, v_ego=None):
    """Ego driving from x0 to x1 while a pedestrian crosses at x_ped; every frame is observed."""
    n = int(round((x1 - x0) / ((v_ego or 3.0) * dt)))
    for k in range(n + 1):
        t = int(k * dt * 1e9)
        ego = Pose2D(x0 + (x1 - x0) * k / n, -1.75, 0.0)
        y = y0 + v_lat * k * dt
        assessor.observe(_result(t, [_box(ego, x_ped, y)]), ego)
    return ego, t, y


def test_bonnet_aware_ranging_follows_a_pedestrian_into_the_blind_zone():
    spec = ScenarioSpec("x", 0, {}, EGO, (), (), (), None)
    new = assessor_for(spec, CAM, {"confirm_k": 1, "confirm_n": 1})
    old = HazardAssessor(CAM, HazardConfig(confirm_k=1, confirm_n=1, clip_row=640.0, ego_front_m=EGO.front_offset))
    x_ped = 30.0
    # from 14 m to 2 m in front of the bumper while the pedestrian walks across the lane
    ego, t, y = _approach(new, x_ped, -3.2, 0.6, x_ped - 2.25 - 14.0, x_ped - 2.25 - 2.0)
    _approach(old, x_ped, -3.2, 0.6, x_ped - 2.25 - 14.0, x_ped - 2.25 - 2.0)
    (h,) = [h for h in new.hazards(ego, 3.0, t)]
    assert h.s_m == pytest.approx(2.0 - 0.15, abs=0.4) and h.l_m == pytest.approx(y + 1.75, abs=0.3)
    assert h.relevant and h.censored
    # the plain ground intersection freezes near 5.9 m and pushes the pedestrian sideways
    (o,) = [h for h in old.hazards(ego, 3.0, t)]
    assert o.s_m > 4.5 and abs(o.l_m) > abs(h.l_m) + 0.2


def test_hazard_position_is_moved_on_to_the_evaluation_time():
    ha = HazardAssessor(CAM, HazardConfig(confirm_k=1, confirm_n=1))
    ego = Pose2D(0, -1.75, 0)
    for k in range(6):
        ha.observe(_result(k * 100_000_000, [_box(ego, 20.0, -4.0 + 0.13 * k)]), ego)
    tr = next(iter(ha.tracker.tracks.values()))
    (h,) = ha.hazards(ego, 0.0, 500_000_000 + 150_000_000)
    np.testing.assert_allclose([h.x, h.y], tr.position + tr.velocity * 0.15, atol=1e-9)


def test_a_stopped_ego_still_sees_a_pedestrian_heading_into_its_path():
    cfg = HazardConfig(confirm_k=1, confirm_n=1, resume_accel=1.5, resume_speed=8.33)
    ego = Pose2D(0, -1.75, 0)
    toward, away = HazardAssessor(CAM, cfg), HazardAssessor(CAM, cfg)
    for k in range(6):                             # 7 m ahead of the bumper, 1.3 m/s sideways
        toward.observe(_result(k * 100_000_000, [_box(ego, 9.25, -5.5 + 0.13 * k)]), ego)
        away.observe(_result(k * 100_000_000, [_box(ego, 9.25, -5.5 - 0.13 * k)]), ego)
    (h,) = toward.hazards(ego, 0.0, 500_000_000)
    assert not h.in_corridor and h.predicted_entry and h.relevant
    (a,) = away.hazards(ego, 0.0, 500_000_000)
    assert not a.predicted_entry and not a.relevant


def test_time_to_cover():
    assert time_to_cover(10.0, 5.0, 0.0) == pytest.approx(2.0)
    assert time_to_cover(3.0, 0.0, 1.5) == pytest.approx(2.0)
    assert time_to_cover(30.0, 0.0, 1.5, 3.0) == pytest.approx(2.0 + (30.0 - 3.0) / 3.0)
    assert time_to_cover(5.0, 0.0, 0.0) == math.inf


def _replay_gazebo(run: str):
    """Recorded YOLO26 boxes of a Gazebo run (examples/data/gazebo_demo) through the assessor along
    the recorded ego path; errors of the nearest hazard to each crossing pedestrian, by true gap."""
    d = json.loads((DEMO / "oracle" / "scenario.json").read_text())
    d.pop("scenario_id", None)
    spec = ScenarioSpec.from_dict(d)
    c = spec.cameras[0]
    cam = CameraModel(Intrinsics.from_hfov(c.width, c.height, c.hfov), Mount(c.x, c.y, c.z, c.roll, c.pitch, c.yaw), c.near)
    ha = assessor_for(spec, cam, {"min_score": 0.35})
    rd = lambda n: [json.loads(line) for line in gzip.open(DEMO / run / f"{n}.jsonl.gz")]   # noqa: E731
    ego = np.array([[r["t_ns"], r["x"], r["y"], r["yaw"], r["v"]] for r in rd("ego")])
    peds = {}
    for r in rd("pedestrians"):
        peds.setdefault(r["name"], []).append((r["t_ns"], r["x"], r["y"]))
    peds = {k: np.array(v) for k, v in peds.items() if k.startswith("ped")}
    at = lambda a, t, k: float(np.interp(t, a[:, 0], a[:, k]))   # noqa: E731
    errs = []
    for f in sorted(rd("frames"), key=lambda f: f["result"]["stamp_sim_ns"]):
        res = FrameResult.from_dict(f["result"])
        if res.status is not Status.OK:
            continue
        t = res.stamp_sim_ns
        pose = Pose2D(at(ego, t, 1), at(ego, t, 2), at(ego, t, 3))
        ha.observe(res, pose)
        hz = ha.hazards(pose, at(ego, t, 4), t)
        for a in peds.values():
            gap = at(a, t, 1) - pose.x - spec.ego.front_offset
            lat = at(a, t, 2) - pose.y
            near = min(hz, key=lambda h: math.hypot(h.s_m - gap, h.l_m - lat), default=None)
            if near is not None and 0.0 <= gap < 15.0 and math.hypot(near.s_m - gap, near.l_m - lat) < 3.0:
                errs.append((gap, near.s_m - gap, near.l_m - lat, near.relevant, abs(lat) <= 1.15))
    return np.array(errs, dtype=float)


@pytest.mark.parametrize("run", ["dpub", "oracle"])
def test_recorded_gazebo_boxes_are_ranged_inside_the_blind_zone(run):
    """Real Gazebo renders: YOLO26-S boxes (dpub) and the bounding-box camera's (oracle) on the
    occluded_crossing world.  Inside the blind zone the cut box bottoms used to freeze the gap
    at about 5.9 m (rms error above 3 m) and push the pedestrians out of the corridor."""
    e = _replay_gazebo(run)
    blind = e[e[:, 0] < 5.9]
    assert len(blind) > 50
    assert np.sqrt((blind[:, 1] ** 2).mean()) < 1.0
    assert np.sqrt((blind[:, 2] ** 2).mean()) < 0.6
    in_path = blind[blind[:, 4] > 0]
    assert in_path[:, 3].mean() > 0.9            # in the ego's path: a relevant hazard
    mid = e[e[:, 0] >= 5.9]
    assert np.sqrt((mid[:, 1] ** 2).mean()) < 1.0


@pytest.mark.slow
def test_crowd_with_a_ten_hertz_detector_stops_waits_and_drives_on(tmp_path):
    from splicev_hil.backends.oracle import PROFILES
    from splicev_hil.sim.kinematic import Comparator, PerceptionTiming, run_episode
    spec = load_spec(str(REPO / "ros2_ws/src/splicev_gazebo/worlds/examples/crowd_crossing/scenario.json"))
    s = run_episode(spec, Comparator("robust-10hz", PROFILES["occlusion-robust"],
                                     PerceptionTiming("p100", service_ms=100.0)), str(tmp_path), seed=0)
    assert not s["collision"] and s["min_separation_m"] > 1.0
    ego = [json.loads(line) for line in open(Path(s["run_dir"]) / "ego.jsonl")]
    stops = [e for e in ego if e["v"] < 0.05]
    assert stops and ego[-1]["v"] > 3.0          # stopped for the crowd, then drove on
