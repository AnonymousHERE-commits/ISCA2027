import json
import math
from pathlib import Path

import numpy as np
import pytest
import xml.etree.ElementTree as etree

from splicev_hil.groundtruth import LabelEntry, TruthBox, pair_boxes
from splicev_hil.scenarios import load_spec, write_bundle
from splicev_hil.scenarios.families import generate, multicam, occluded_crossing, ring_cameras, smoke
from splicev_hil.scenarios.sdf import bridge_entries, world_sdf
from splicev_hil.scenarios.spec import ScenarioSpec, expand_grid
from splicev_hil.scenarios.truth import PedestrianMotion
from splicev_hil.sim import Comparator, run_episode, simulate_camera_load


def test_scenario_id_is_deterministic_and_factor_sensitive():
    a = occluded_crossing({"ttc_s": 2.0}, seed=1)
    b = occluded_crossing({"ttc_s": 2.0}, seed=1)
    c = occluded_crossing({"ttc_s": 2.5}, seed=1)
    d = occluded_crossing({"ttc_s": 2.0}, seed=2)
    assert a.scenario_id == b.scenario_id
    assert len({a.scenario_id, c.scenario_id, d.scenario_id}) == 3


def test_trigger_gap_realises_declared_ttc():
    spec = occluded_crossing({"ttc_s": 2.0, "jitter": False, "ego_speed_kmh": 36.0}, seed=0)
    p = spec.pedestrians[0]
    v0 = spec.ego.v0
    van_face = -3.7
    t_emerge = ((van_face - p.start[1]) - p.radius) / p.speed
    assert p.trigger_gap == pytest.approx(v0 * (2.0 + t_emerge))


def test_pedestrian_motion_rule():
    spec = occluded_crossing({"jitter": False}, seed=0)
    m = PedestrianMotion(spec.pedestrians[0], spec.ego.front_offset)
    assert not m.update_trigger(0.0, 0.0)
    gap_x = spec.pedestrians[0].start[0] - spec.pedestrians[0].trigger_gap - spec.ego.front_offset
    assert m.update_trigger(3.0, gap_x + 0.01)
    assert m.position(3.0) == pytest.approx(spec.pedestrians[0].start)
    x, y = m.position(4.0)
    assert y == pytest.approx(spec.pedestrians[0].start[1] + spec.pedestrians[0].speed)
    assert m.position(100.0) == pytest.approx(spec.pedestrians[0].end)


def test_spec_round_trip(tmp_path):
    spec = occluded_crossing({"overlap": "heavy", "lighting": "dusk"}, seed=4)
    d = write_bundle(spec, str(tmp_path))
    back = load_spec(str(d / "scenario.json"))
    assert back.scenario_id == spec.scenario_id
    labels = json.loads((d / "labels.json").read_text())
    assert labels["11"]["instance"] == "ped_1" and labels["12"]["instance"] == "ped_2"


@pytest.mark.parametrize("factory", [lambda: occluded_crossing({"overlap": "partial", "lighting": "night"}, 2),
                                     lambda: smoke({}, 0), lambda: multicam({"cameras": 3, "triggered": True}, 0)])
def test_world_sdf_is_well_formed_and_complete(factory):
    spec = factory()
    xml = world_sdf(spec)
    root = etree.fromstring(xml.encode())
    assert root.tag == "sdf" and root.get("version") == "1.10"
    world = root.find("world")
    systems = {p.get("name") for p in world.findall("plugin")}
    assert {"gz::sim::systems::Physics", "gz::sim::systems::Sensors", "gz::sim::systems::SceneBroadcaster"} <= systems
    assert world.find("plugin[@name='gz::sim::systems::Sensors']/render_engine").text == "ogre2"
    ego = world.find("model[@name='ego']")
    sensors = ego.findall(".//sensor")
    cams = [s for s in sensors if s.get("type") == "camera"]
    assert len(cams) == len(spec.cameras)
    for cam in spec.cameras:
        group = [s for s in sensors if s.get("name").startswith(cam.name + "_")]
        poses = {s.find("pose").text for s in group}
        assert len(poses) == 1, "RGB and ground-truth cameras must share one pose"
        assert len(group) == (3 if cam.gt_boxes else 1)
        fx = {float(s.find("camera/lens/intrinsics/fx").text) for s in group}
        assert len(fx) == 1
    boxes = {s.find("camera/box_type").text for s in sensors if s.get("type") == "boundingbox_camera"}
    if any(c.gt_boxes for c in spec.cameras):
        assert boxes == {"2d", "full_2d"}
    for p in spec.pedestrians:
        node = world.find(f"*[@name='{p.name}']")
        assert node is not None
        assert node.find("plugin[@name='gz::sim::systems::Label']/label").text == str(p.label)
        assert node.find("plugin[@name='splicev::PedestrianScript']") is not None
    joints = {j.get("name") for j in ego.findall("joint")}
    assert {"front_left_steering_joint", "rear_right_wheel_joint"} <= joints


def test_bridge_entries_cover_cameras_and_truth():
    spec = multicam({"cameras": 4, "triggered": True}, 0)
    e = bridge_entries(spec)
    topics = {x["gz_topic_name"] for x in e}
    for cam in spec.cameras:
        assert f"{cam.topic}/image" in topics and f"{cam.topic}/trigger" in topics
    assert "/ego/front/gt_visible" in topics and "/ego/cam1/gt_visible" not in topics


def test_grid_expansion_is_full_factorial():
    g = expand_grid({"a": [1, 2], "b": ["x", "y", "z"], "c": 5})
    assert len(g) == 6 and all(x["c"] == 5 for x in g)
    specs = generate("occluded_crossing", {"ttc_s": [1.5, 2.0], "overlap": ["none", "heavy"]}, seeds=[0, 1])
    assert len(specs) == 8 and len({s.scenario_id for s in specs}) == 8


def test_ring_cameras_front_first():
    cams = ring_cameras(9)
    assert cams[0].name == "front" and cams[0].gt_boxes and len({c.camera_id for c in cams}) == 9


def test_pair_boxes_visible_ratio_and_full_occlusion():
    lm = {11: LabelEntry("ped_1", 0), 12: LabelEntry("ped_2", 0)}
    t = pair_boxes([(11, (10, 10, 20, 60))], [(11, (10, 10, 30, 60)), (12, (40, 10, 50, 60)), (99, (0, 0, 5, 5))], lm)
    assert [x.instance for x in t] == ["ped_1", "ped_2"]
    assert t[0].visible_ratio == pytest.approx(0.5) and t[0].heavy
    assert t[1].visible is None and t[1].visible_ratio == 0.0


def test_load_model_reproduces_manuscript_nine_camera_schedule():
    r = simulate_camera_load(9, service_ms=2.5, periods=60)
    assert r.last_completion_in_period_ms == pytest.approx(22.5)
    assert r.device_utilisation == pytest.approx(9 * 2.5 / (1000 / 30), rel=1e-3)
    s = simulate_camera_load(9, service_ms=2.5, phase="staggered", periods=60)
    assert max(float(v.max()) for v in s.response_ms.values()) == pytest.approx(2.5)
    p = simulate_camera_load(9, service_ms=2.5, policy="priority", periods=60)
    assert float(p.response_ms[0].max()) == pytest.approx(2.5)
    hil = simulate_camera_load(3, service_ms=2.5, uplink_ms=9.8304, periods=60)
    assert hil.link_utilisation == pytest.approx(3 * 9.8304 / (1000 / 30), rel=1e-3)
    assert sum(hil.dropped_ingress.values()) == 0
    sat = simulate_camera_load(4, service_ms=2.5, uplink_ms=9.8304, periods=60)
    assert sum(sat.dropped_ingress.values()) > 0   # 4 x 9.83 ms > 33.3 ms: the link saturates first


@pytest.mark.slow
def test_kinematic_monotone_in_latency(tmp_path):
    # a critical case: 40 km/h, 1.3 s to the crossing line at emergence (with range-weighted
    # tracking and the head ranging the bonnet's blind zone, a 100 ms detector still stops at 1.4 s)
    spec = occluded_crossing({"ttc_s": 1.3, "ego_speed_kmh": 40.0, "jitter": False}, seed=0)
    fast = run_episode(spec, Comparator.of("fast", "perfect", "versal-deployment"), str(tmp_path))
    slow = run_episode(spec, Comparator.of("slow", "perfect", "slow-100ms"), str(tmp_path))
    assert fast["brake_onset_s"] is not None and slow["brake_onset_s"] is not None
    assert slow["brake_onset_s"] > fast["brake_onset_s"]
    assert slow["min_separation_m"] < fast["min_separation_m"]
    assert not fast["collision"] and slow["collision"]
    assert Path(fast["run_dir"], "frames.jsonl").exists()
