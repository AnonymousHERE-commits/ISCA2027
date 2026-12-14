"""The crowded crossing: a physically consistent scene (nobody walks through anybody or anything),
the timing promises of the family, its Gazebo world, the critical delay over every hazard
pedestrian against a brute-force contact search, and the campaign row of a crowd run."""
import itertools
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from splicev_hil import theory as th
from splicev_hil.scenarios import write_bundle
from splicev_hil.scenarios.families import (CROWD_SPACING, FACE_Y, crowd_crossing, crowd_slots,
                                            occluded_crossing)
from splicev_hil.scenarios.sdf import world_sdf
from splicev_hil.scenarios.spec import SIDEWALK_TOP, ScenarioSpec, ground_z

CASES = [({}, 0), ({}, 3), ({"spacing": "loose", "group": 6, "counter": 4}, 1),
         ({"group": 8, "counter": 8, "walkers": 8, "standing": 6, "poles": 6, "parked": 5, "far_parked": 5}, 2),
         ({"ego_speed_kmh": 40.0, "ttc_s": 1.8, "group": 8, "counter": 6, "lighting": "dusk"}, 0),
         ({"group": 1, "counter": 0, "walkers": 0, "standing": 0}, 4)]
BRAKING = th.BrakingModel(control_hz=50.0)


def tracks(spec, dt=0.05):
    """Positions of every pedestrian with the ego at v0 from its start (the triggers are distances)."""
    v = spec.ego.v0
    front0 = spec.ego.x + spec.ego.front_offset
    ts = np.arange(0.0, spec.duration_s, dt)
    out = {}
    for p in spec.pedestrians:
        if p.trigger_gap is not None:
            t_fire = max(0.0, (p.start[0] - p.trigger_gap - front0) / v)
        else:
            t_fire = p.start_delay if p.speed > 0 else math.inf
        L = p.path_length
        w = np.clip(p.speed * (ts - t_fire), 0.0, L) if p.speed > 0 else np.zeros_like(ts)
        u = ((p.end[0] - p.start[0]) / L, (p.end[1] - p.start[1]) / L) if L > 0 else (0.0, 0.0)
        out[p.name] = np.stack([p.start[0] + u[0] * w, p.start[1] + u[1] * w], 1)
    return out


@pytest.mark.parametrize("factors,seed", CASES)
def test_nobody_walks_through_anybody_or_anything(factors, seed):
    spec = crowd_crossing(factors, seed)
    pos = tracks(spec)
    for a, b in itertools.combinations(spec.pedestrians, 2):
        d = np.linalg.norm(pos[a.name] - pos[b.name], axis=1).min()
        assert d >= a.radius + b.radius - 1e-6, (a.name, b.name, d)
    for p in spec.pedestrians:
        for o in spec.occluders:
            q = pos[p.name]
            dx = np.maximum(np.abs(q[:, 0] - o.x) - o.length / 2, 0.0)
            dy = np.maximum(np.abs(q[:, 1] - o.y) - o.width / 2, 0.0)
            assert np.hypot(dx, dy).min() >= p.radius - 1e-6, (p.name, o.name)
        assert max(abs(p.start[1]), abs(p.end[1])) <= 9.05 - p.radius      # between the facades
    for o1, o2 in itertools.combinations(spec.occluders, 2):
        assert not (abs(o1.x - o2.x) < (o1.length + o2.length) / 2 and abs(o1.y - o2.y) < (o1.width + o2.width) / 2)
    labels = [p.label for p in spec.pedestrians] + [o.label for o in spec.occluders if o.label]
    assert len(labels) == len(set(labels))


@pytest.mark.parametrize("factors,seed", CASES)
def test_first_emergence_ttc_and_trigger_window(factors, seed):
    spec = crowd_crossing(factors, seed)
    v = spec.ego.v0
    group = [p for p in spec.pedestrians if p.name.startswith("ped_")]
    counter = [p for p in spec.pedestrians if p.name.startswith("cross_")]
    # ego front position when each group member emerges: ped_1 is the first, at the declared TTC
    emerge = {p.name: p.start[0] - p.trigger_gap + v * th.emergence_time(spec, p) for p in group}
    assert min(emerge, key=emerge.get) == "ped_1"
    assert (group[0].start[0] - emerge["ped_1"]) / v == pytest.approx(spec.factors["ttc_s"], abs=1e-3)
    # the group starts within the stagger window; the counter-flow no later than the group
    fire = {p.name: (p.start[0] - p.trigger_gap) / v for p in group + counter}
    gf = [fire[p.name] for p in group]
    assert max(gf) - min(gf) <= CROWD_SPACING[spec.factors["spacing"]]["stagger"] + 1e-6
    assert all(fire[p.name] <= max(gf) + 1e-6 for p in counter)
    # ... and both reach the road centre at about the same time
    if counter:
        tg = np.mean([fire[p.name] - p.start[1] / p.speed for p in group])
        tc = np.mean([fire[p.name] + p.start[1] / p.speed for p in counter])
        assert abs(tg - tc) < 1.5
    # nobody shares a lane, and neighbouring lanes are at least two radii apart
    xs = sorted(p.start[0] for p in group + counter)
    assert all(b - a >= 0.5 - 1e-9 for a, b in zip(xs, xs[1:]))


def test_slots_interleave_the_counter_flow():
    assert crowd_slots(4, 2) == ([0, 2, 4, 5], [1, 3])
    assert crowd_slots(2, 4) == ([0, 2], [1, 3, 4, 5])
    assert crowd_slots(3, 0) == ([0, 1, 2], [])
    with pytest.raises(ValueError):
        crowd_crossing({"group": 0})
    with pytest.raises(ValueError):
        crowd_crossing({"counter": 9})


def test_sidewalk_people_stand_on_the_slab():
    spec = crowd_crossing({}, 0)
    for p in spec.pedestrians:
        z = ground_z(p, spec.road)
        if p.name.startswith(("walker_", "standing_")):
            assert z == SIDEWALK_TOP
        else:
            assert z == 0.0


def test_world_has_cars_poles_and_raised_sidewalk_actors(tmp_path):
    spec = crowd_crossing({"parked": 5, "far_parked": 3, "poles": 4}, 2)
    root = ET.fromstring(world_sdf(spec))
    models = {m.get("name"): m for m in root.iter("model")}
    for o in spec.occluders:
        m = models[o.name]
        visuals = [v.get("name") for v in m.iter("visual")]
        if o.kind == "pole":
            assert m.find(".//cylinder") is not None and "pole" in visuals
        else:
            assert "body" in visuals and "windscreen" in visuals
            assert sum(v.startswith("wheel") for v in visuals) == (6 if o.kind == "truck" else 4)
    actors = {a.get("name"): a for a in root.iter("actor")}
    assert set(actors) == {p.name for p in spec.pedestrians}
    for p in spec.pedestrians:
        h = actors[p.name].find(".//height_offset")
        assert (h is not None) == (ground_z(p, spec.road) > 0)
    d = write_bundle(spec, str(tmp_path))
    assert ScenarioSpec.from_dict(__import__("json").loads((d / "scenario.json").read_text())) == spec


def test_occluder_face_ignores_the_far_side():
    spec = crowd_crossing({}, 0)
    p1 = next(p for p in spec.pedestrians if p.name == "ped_1")
    assert th.occluder_face(spec, p1) == pytest.approx(FACE_Y)
    oc = occluded_crossing({}, 0)      # unchanged for the single occluder
    assert th.occluder_face(oc, oc.pedestrians[0]) == pytest.approx(oc.occluders[0].y + oc.occluders[0].width / 2)


def brute_force_first_contact(spec, delays):
    """First brake-onset delay (after ped_1's emergence) at which the ego footprint touches any
    crossing pedestrian, by direct simulation of every pedestrian and the ego rectangle."""
    p1 = next(p for p in spec.pedestrians if p.name == "ped_1")
    v = spec.ego.v0
    x0 = (p1.start[0] - p1.trigger_gap) + v * th.emergence_time(spec, p1)
    cr = th.Crossing.from_spec(spec, "ped_1")
    prof = BRAKING.profile(v)
    ts = np.arange(-3.0, 25.0, 0.004)
    peds = []
    for p in spec.pedestrians:
        if p.speed <= 0 or p.trigger_gap is None:
            continue
        tau = ((p.start[0] - p.trigger_gap) - x0) / v
        L = p.path_length
        w = np.clip(p.speed * (ts - tau), 0.0, L)
        peds.append((p.name, p.start[0] + (p.end[0] - p.start[0]) / L * w, p.start[1] + (p.end[1] - p.start[1]) / L * w,
                     p.radius))
    E = spec.ego
    for d in delays:
        travel = np.where(ts < 0, v * ts, 0.0)
        travel[ts >= 0] = th.front_position(cr, BRAKING, d, ts[ts >= 0], prof)
        front = x0 + travel
        for name, px, py, r in peds:
            dx = np.maximum(np.maximum(front - E.length - px, px - front), 0.0)
            dy = np.maximum(np.abs(py - E.y) - E.width / 2.0, 0.0)
            if np.any(np.hypot(dx, dy) < r):
                return d, name
    return math.inf, None


@pytest.mark.parametrize("factors,seed", [({}, 0), ({"spacing": "loose", "group": 6, "counter": 4}, 2),
                                          ({"ego_speed_kmh": 50.0, "ttc_s": 1.6}, 1)])
def test_crowd_critical_delay_matches_brute_force(factors, seed):
    spec = crowd_crossing(factors, seed)
    d_all, who = th.critical_delay_hazards(spec, BRAKING)
    d_1 = th.critical_delay(th.Crossing.from_spec(spec, "ped_1"), BRAKING)
    assert d_all <= d_1 + 1e-9
    d_bf, who_bf = brute_force_first_contact(spec, np.arange(max(0.0, d_all - 0.1), d_all + 0.2, 0.002))
    assert who_bf == who
    # the band is treated as a rectangle, so the theory is the conservative side, by a little
    assert -0.002 <= d_bf - d_all <= 0.05


def test_one_pedestrian_crowd_is_the_single_crossing():
    spec = crowd_crossing({"group": 1, "counter": 0, "walkers": 0, "standing": 0}, 0)
    d_all, who = th.critical_delay_hazards(spec, BRAKING)
    assert who == "ped_1"
    assert d_all == pytest.approx(th.critical_delay(th.Crossing.from_spec(spec, "ped_1"), BRAKING))
    oc = occluded_crossing({"ego_speed_kmh": 40.0, "ttc_s": 1.4, "overlap": "heavy"}, 0)
    assert th.critical_delay_hazards(oc, BRAKING)[0] == pytest.approx(
        th.critical_delay(th.Crossing.from_spec(oc), BRAKING))


def test_campaign_row_of_a_crowd_run(tmp_path):
    from splicev_hil.evaluation.campaign import cells, report, run_row
    from splicev_hil.sim.kinematic import Comparator, run_episode
    spec = crowd_crossing({"group": 3, "counter": 1, "walkers": 0, "standing": 0, "jitter": False}, 0)
    r = run_episode(spec, Comparator.of("oracle", "perfect", "ideal"), str(tmp_path))
    row = run_row(r["run_dir"])
    assert row["scene"] == "crowd 3+1 tight"
    d_all, who = th.critical_delay_hazards(spec, BRAKING)
    assert row["delta_star"] == pytest.approx(d_all) and row["binding"] == who
    assert row["contact"] is False and row["min_sep_m"] > 0.0 and row["nearest"] is not None
    assert row["delta"] is not None and row["budget"] == pytest.approx(row["delta_star"] - row["delta"])
    assert row["margin_pred_m"] is not None
    rep = report([str(tmp_path)])
    assert cells(rep["rows"])[0]["scene"] == "crowd 3+1 tight"
