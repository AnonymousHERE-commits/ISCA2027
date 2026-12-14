"""Scenario families: factor levels -> concrete layouts.

``occluded_crossing``  (Phase 5, the primary research scene)
    The ego drives in the right lane of a straight two-lane road.  A van is parked in the
    parking strip; a pedestrian stands in front of the van, hidden from the ego, and starts
    to cross when the ego's front-bumper gap reaches the trigger distance.  The trigger is
    derived from the factor ``ttc_s``: the ego's time to the crossing line at the instant
    the pedestrian's leading edge clears the van's lane-side face (the emergence instant),
    assuming the ego keeps v0.  ``overlap`` adds a second pedestrian walking alongside and
    slightly behind, so the two persons overlap in the image -- the crowded case SPLICE
    targets.  Standing distractors on the far sidewalk test false braking.

``crowd_crossing``  dense, occluded and intertwined crossings (detection under crowding)
    A row of parked vehicles on the near side hides a group of pedestrians that starts to
    cross together; a counter-flow crosses from behind a vehicle parked on the far side, in the
    lanes between the group's, and meets it mid-road; walkers pass along both sidewalks
    (behind the parked rows and in front of the stop); a row of people stands at a stop on the
    far sidewalk; poles add thin occluders.  Neighbouring lanes are 0.6 m (tight) or 1.0 m
    (loose) apart and the walkers go at different speeds, so in the image the pedestrians pass
    in front of and behind each other all the time -- and nobody walks through anybody.
    ``ped_1`` is the group member that emerges first, and ``ttc_s`` applies to it as in
    ``occluded_crossing``; the group starts on distance triggers within 0.4 s (tight) or
    0.9 s (loose) of each other, the counter-flow earlier, timed to reach the road centre with
    the group.  The member in the nearest lane usually sets the critical delay
    (:func:`splicev_hil.theory.critical_delay_hazards`), not ``ped_1``.

``smoke``  (Phase 2) red primitive boxes and a short drive: plumbing only.

``multicam``  (Phase 6) the crossing scene with N cameras around the vehicle.

Factor levels must be JSON-serialisable; they are part of the scenario hash.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from .spec import (LIGHTING, CameraSpec, EgoSpec, OccluderSpec, PedestrianSpec, RoadSpec, ScenarioSpec,
                   expand_grid)

DEFAULTS_CROSSING: Dict[str, Any] = {
    "ego_speed_kmh": 30.0,
    "ped_speed_mps": 1.4,
    "ttc_s": 2.0,
    "occluder": "van",
    "overlap": "none",
    "lighting": "noon",
    "ped_asset": "actor",
    "distractors": 2,
    "jitter": True,
}

OCCLUDERS = {
    "van": dict(length=5.2, width=2.0, height=2.3, clearance=0.25, color=(0.92, 0.92, 0.94)),
    "suv": dict(length=4.7, width=1.9, height=1.75, clearance=0.22, color=(0.15, 0.2, 0.32)),
    "box": dict(length=3.0, width=1.0, height=2.0, clearance=0.0, color=(0.55, 0.45, 0.35)),
    "sedan": dict(length=4.5, width=1.8, height=1.45, clearance=0.18, color=(0.55, 0.08, 0.1)),
    "truck": dict(length=7.2, width=2.2, height=3.1, clearance=0.35, color=(0.85, 0.86, 0.88)),
    "pole": dict(length=0.3, width=0.3, height=3.6, clearance=0.0, color=(0.35, 0.36, 0.38)),
}

OVERLAP = {  # second pedestrian offset (dx along the road, dy across) relative to the first
    "none": None,
    "partial": (1.1, -0.35),
    "heavy": (0.7, -0.15),
}

LANE_Y = -1.75            # right lane centre (driving +x, y to the left)
CURB_Y = -3.5
VAN_X = 60.0


def _jitter(rng: np.random.Generator, enabled: bool, scale: float) -> float:
    return float(rng.uniform(-scale, scale)) if enabled else 0.0


def occluded_crossing(factors: Dict[str, Any], seed: int = 0, cameras=None) -> ScenarioSpec:
    f = dict(DEFAULTS_CROSSING)
    f.update(factors)
    rng = np.random.default_rng([seed, 7919])
    v0 = float(f["ego_speed_kmh"]) / 3.6
    vp = float(f["ped_speed_mps"]) * (1.0 + _jitter(rng, f["jitter"], 0.05))
    # In Gazebo the ego starts at rest; it gets enough run-up to reach v0 (at ~2 m/s^2) well
    # before the distance trigger, so the declared time-to-crossing holds at emergence.
    ego = EgoSpec(x=round(-(v0 * v0 / 4.0 + 15.0), 1), y=LANE_Y, v0=v0)

    occluders = []
    van_face_y = CURB_Y - 0.2   # lane-side face of the parked occluder
    if f["occluder"] != "none":
        o = OCCLUDERS[f["occluder"]]
        cy = van_face_y - o["width"] / 2.0
        occluders.append(OccluderSpec("parked_" + f["occluder"], f["occluder"], VAN_X + _jitter(rng, f["jitter"], 0.3),
                                      cy, 0.0, o["length"], o["width"], o["height"], o["clearance"], o["color"], 21))
        front_x = occluders[0].x + o["length"] / 2.0
    else:
        front_x = VAN_X + 2.6

    # pedestrian starts just beyond the occluder's front end, hidden behind it
    p_start = (front_x + 0.7 + _jitter(rng, f["jitter"], 0.2), van_face_y - 1.3)
    p_end = (p_start[0], 4.0)
    # distance walked until the leading edge (radius 0.25 m) clears the occluder face
    d_emerge = max(0.0, (van_face_y - p_start[1]) - 0.25)
    t_emerge = d_emerge / vp
    # ego front-bumper gap to the crossing line when the pedestrian starts walking
    trigger_gap = v0 * (float(f["ttc_s"]) + t_emerge)
    peds = [PedestrianSpec("ped_1", p_start, p_end, vp, trigger_gap, 0.0, 1.75, 0.25, 11, f["ped_asset"], "hazard")]
    ov = OVERLAP[f["overlap"]]
    if ov is not None:
        s2 = (p_start[0] + ov[0], p_start[1] + ov[1])
        peds.append(PedestrianSpec("ped_2", s2, (s2[0], 4.0), vp, trigger_gap + ov[0], 0.0, 1.72, 0.25, 12,
                                   f["ped_asset"], "hazard"))
    for k in range(int(f["distractors"])):
        x = VAN_X - 25.0 + 22.0 * k + _jitter(rng, f["jitter"], 4.0)
        y = 7.6 + _jitter(rng, f["jitter"], 0.6)
        peds.append(PedestrianSpec(f"bystander_{k + 1}", (x, y), (x, y), 0.0, None, 0.0, 1.7, 0.25, 31 + k,
                                   f["ped_asset"], "distractor"))

    cams = tuple(cameras) if cameras is not None else (CameraSpec(),)
    # duration: run-up (acceleration from rest) + reach the crossing line + margin for a stop
    t_cross = (peds[0].start[0] - ego.front_offset - ego.x) / v0 + v0 / 4.0
    duration = round(max(10.0, t_cross + 4.0), 1)
    road = RoadSpec(x_min=min(-30.0, ego.x - 25.0))
    return ScenarioSpec("occluded_crossing", int(seed), f, ego, cams, tuple(occluders), tuple(peds),
                        LIGHTING[f["lighting"]], road, duration)


DEFAULTS_CROWD: Dict[str, Any] = {
    "ego_speed_kmh": 30.0,
    "ped_speed_mps": 1.4,
    "ttc_s": 2.0,          # time to the crossing line when the first group member emerges
    "group": 4,            # crossing from behind the near-side parked row (near -> far)
    "counter": 2,          # crossing the other way, interleaved with the group, meeting it mid-road
    "parked": 3,           # vehicles parked on the near side; the last one hides the group
    "far_parked": 2,       # vehicles parked on the far side; the first one hides the counter-flow
    "walkers": 4,          # walking along the sidewalks, alternating sides
    "standing": 3,         # standing in a row at a stop on the far sidewalk
    "poles": 3,            # street-light poles at the sidewalk edges
    "spacing": "tight",    # tight | loose
    "lighting": "noon",
    "ped_asset": "actor",
    "jitter": True,
}
CROWD_SPACING = {  # lane: distance between walking lanes (m); depth: spread of the start positions
    "tight": dict(lane=0.6, depth=1.2, stagger=0.4),   # behind the row (m); stagger: start-time spread (s)
    "loose": dict(lane=1.0, depth=1.6, stagger=0.9),
}
CROWD_LIMITS = {"group": 8, "counter": 8, "parked": 5, "far_parked": 5, "walkers": 8, "standing": 6, "poles": 6}
CROSS_X = 70.0
FACE_Y = CURB_Y - 0.2          # lane-side face of the near parked row
FAR_KERB_Y = 5.9               # far parking strip / kerb boundary
WALKER_LANES = {-1: (-6.95, -7.6, -8.25), 1: (7.25, 7.9)}   # sidewalk lanes (the far side keeps 8.3-9.0 for the stop)
STOP_Y = 8.62                  # the row of people standing at the stop
ACCEL_RUNUP = 1.5              # controller acceleration from rest (configs/controller.yaml a_accel)


def _front_time(ego: EgoSpec, front_x: float, a: float = ACCEL_RUNUP) -> float:
    """Time at which the ego's front bumper reaches ``front_x`` when it starts at rest,
    accelerates at ``a`` to v0 and keeps v0 (the run-up of every crossing scenario)."""
    d = front_x - (ego.x + ego.front_offset)
    d_run = ego.v0 * ego.v0 / (2.0 * a)
    if d <= d_run:
        return math.sqrt(max(0.0, 2.0 * d / a))
    return ego.v0 / a + (d - d_run) / ego.v0


def crowd_slots(group: int, counter: int) -> Tuple[List[int], List[int]]:
    """Lane slots (multiples of the lane spacing beyond the crossing) of the group and of the
    counter-flow: the counter-flow takes every other slot while both last, so neighbours in the
    image walk in opposite directions, and nobody shares a lane."""
    k = min(group, counter)
    c = [2 * m + 1 for m in range(k)] + list(range(group + k, group + counter))
    g = [i for i in range(group + counter) if i not in c]
    return g, c


def crowd_crossing(factors: Dict[str, Any], seed: int = 0, cameras=None) -> ScenarioSpec:
    f = dict(DEFAULTS_CROWD)
    f.update(factors)
    for k, lim in CROWD_LIMITS.items():
        if not 0 <= int(f[k]) <= lim:
            raise ValueError(f"{k} must be in [0, {lim}]")
    if int(f["group"]) < 1:
        raise ValueError("group needs at least one pedestrian")
    sp = CROWD_SPACING[f["spacing"]]
    rng = np.random.default_rng([seed, 104729])
    jit = bool(f["jitter"])
    v0 = float(f["ego_speed_kmh"]) / 3.6
    vp0 = float(f["ped_speed_mps"])
    ego = EgoSpec(x=round(-(v0 * v0 / 4.0 + 15.0), 1), y=LANE_Y, v0=v0)
    asset = f["ped_asset"]
    r = 0.25

    # near-side parked row, the last vehicle's front end at the crossing
    occluders: List[OccluderSpec] = []
    kinds = ["van" if rng.random() < 0.6 else "truck"]
    kinds += [str(rng.choice(["sedan", "suv", "van", "sedan", "truck"])) for _ in range(int(f["parked"]) - 1)]
    x_front = CROSS_X + _jitter(rng, jit, 0.3)
    xe = x_front
    for i, kind in enumerate(kinds[:int(f["parked"])]):
        o = OCCLUDERS[kind]
        cx = xe - o["length"] / 2.0
        occluders.append(OccluderSpec(f"parked_{i + 1}_{kind}", kind, round(cx, 3), FACE_Y - o["width"] / 2.0, 0.0,
                                      o["length"], o["width"], o["height"], o["clearance"], o["color"], 21 + i))
        xe = cx - o["length"] / 2.0 - float(rng.uniform(1.0, 2.2))
    lane = sp["lane"]
    n_g, n_c = int(f["group"]), int(f["counter"])
    g_slots, c_slots = crowd_slots(n_g, n_c)
    x0_lanes = x_front + 0.55

    def slot_x(k: int) -> float:
        return x0_lanes + k * lane + _jitter(rng, jit, 0.04)

    # the crossing group: start positions spread behind the row, starts staggered in time
    group = []
    for k in g_slots:
        x = slot_x(k)
        y0 = FACE_Y - 0.9 - float(rng.uniform(0.0, sp["depth"]))
        y1 = FAR_KERB_Y + 0.3 + _jitter(rng, jit, 0.2)
        v = vp0 * (1.0 + float(rng.uniform(-0.15, 0.15)))
        s_early = float(rng.uniform(0.0, sp["stagger"]))     # starts this much before the reference instant
        emerge = -s_early + max(0.0, (FACE_Y - y0) - r) / v
        group.append(dict(x=x, y0=y0, y1=y1, v=v, s=s_early, emerge=emerge))
    lead = min(range(len(group)), key=lambda i: group[i]["emerge"])
    group = [group[lead]] + group[:lead] + group[lead + 1:]
    xl, e_lead = group[0]["x"], group[0]["emerge"]
    # ego front at the reference instant: v0 * ttc_s to the leader's lane when it emerges
    front_ref = xl - v0 * (float(f["ttc_s"]) + e_lead)

    def gap(x: float, s_early: float) -> float:   # trigger gap to start s_early before the reference
        return round(x - front_ref + v0 * s_early, 3)

    def height() -> float:
        return round(1.62 + float(rng.uniform(0.0, 0.2)), 3)

    peds: List[PedestrianSpec] = []
    for k, g in enumerate(group):
        peds.append(PedestrianSpec(f"ped_{k + 1}", (round(g["x"], 3), round(g["y0"], 3)),
                                   (round(g["x"], 3), round(g["y1"], 3)), round(g["v"], 3), gap(g["x"], g["s"]), 0.0,
                                   height(), r, 11 + k, asset, "hazard"))
    # the counter-flow: from the far sidewalk to the near side, timed to reach the road centre
    # when the group does
    t_mid = (0.0 - (FACE_Y - 0.9 - sp["depth"] / 2.0)) / vp0
    for m, k in enumerate(c_slots):
        x = slot_x(k)
        y0 = FAR_KERB_Y + 0.4 + float(rng.uniform(0.0, 0.3))
        y1 = FACE_Y - 0.8 - float(rng.uniform(0.0, 0.6))
        v = vp0 * (1.0 + float(rng.uniform(-0.15, 0.15)))
        s_early = max(0.0, y0 / v - t_mid + float(rng.uniform(-0.3, 0.3)))
        peds.append(PedestrianSpec(f"cross_{m + 1}", (round(x, 3), round(y0, 3)), (round(x, 3), round(y1, 3)),
                                   round(v, 3), gap(x, s_early), 0.0, height(), r, 41 + m, asset, "hazard"))
    # vehicles parked on the far side, leaving the crossing lanes free
    x_lanes_end = x0_lanes + (n_g + n_c) * lane
    xa, xb = x_front - 0.6, x_lanes_end + 0.9
    for i in range(int(f["far_parked"])):
        kind = str(rng.choice(["sedan", "suv", "van"]))
        o = OCCLUDERS[kind]
        if i % 2 == 0:
            cx = xa - o["length"] / 2.0
            xa = cx - o["length"] / 2.0 - float(rng.uniform(1.0, 2.5))
        else:
            cx = xb + o["length"] / 2.0
            xb = cx + o["length"] / 2.0 + float(rng.uniform(1.0, 2.5))
        occluders.append(OccluderSpec(f"far_{i + 1}_{kind}", kind, round(cx, 3), FAR_KERB_Y - 0.2 - o["width"] / 2.0,
                                      math.pi, o["length"], o["width"], o["height"], o["clearance"], o["color"], 26 + i))
    # street-light poles at the sidewalk edges, clear of the crossing lanes
    for i in range(int(f["poles"])):
        side = -1.0 if i % 2 == 0 else 1.0
        o = OCCLUDERS["pole"]
        x = CROSS_X - 18.0 + 11.0 * i + _jitter(rng, jit, 1.5)
        if x_front - 0.8 < x < x_lanes_end + 0.8:
            x = x_lanes_end + 1.2 + float(rng.uniform(0.0, 1.0))
        occluders.append(OccluderSpec(f"pole_{i + 1}", "pole", round(x, 3), round(side * (FAR_KERB_Y + 0.45), 3), 0.0,
                                      o["length"], o["width"], o["height"], o["clearance"], o["color"], 0))

    # duration: the reference instant from the ego's run-up, then the longest crossing
    t_ref = _front_time(ego, front_ref)
    t_walks = [t_ref + (p.start[0] - p.trigger_gap - front_ref) / v0 + p.path_length / p.speed for p in peds]
    duration = round(min(40.0, max(16.0, max(t_walks) + 2.5)), 1)
    # walkers on the sidewalks for the whole episode, alternating sides; walkers sharing a lane
    # keep the speed and direction of the first one in it, a few metres apart
    first_in_lane: Dict[float, tuple] = {}
    for w in range(int(f["walkers"])):
        side = -1 if w % 2 == 0 else 1
        lanes = WALKER_LANES[side]
        j = w // 2
        y = lanes[j % len(lanes)]
        if y in first_in_lane:
            v, direction, x0, delay = first_in_lane[y]
            x0 = x0 - direction * float(rng.uniform(2.5, 4.0)) * (j // len(lanes))
        else:
            v = vp0 * (0.85 + float(rng.uniform(0.0, 0.3)))
            direction = 1.0 if (j % 2 == 0) == (side < 0) else -1.0   # alternate directions across lanes
            x0 = CROSS_X - direction * 0.5 * v * duration + float(rng.uniform(-6.0, 6.0))
            delay = round(float(rng.uniform(0.0, 1.5)), 3)
            first_in_lane[y] = (v, direction, x0, delay)
        y_w = round(y + _jitter(rng, jit, 0.05), 3)
        x1 = x0 + direction * v * duration
        peds.append(PedestrianSpec(f"walker_{w + 1}", (round(x0, 3), y_w), (round(x1, 3), y_w), round(v, 3), None,
                                   delay, height(), r, 61 + w, asset, "distractor"))
    # people standing in a row at a stop on the far sidewalk, facing different ways
    x = CROSS_X + 9.0 + _jitter(rng, jit, 1.0)
    for i in range(int(f["standing"])):
        y = STOP_Y + _jitter(rng, jit, 0.12)
        yaw = float(rng.uniform(-math.pi, math.pi))
        end = (round(x + 0.01 * math.cos(yaw), 4), round(y + 0.01 * math.sin(yaw), 4))   # sets the facing only
        peds.append(PedestrianSpec(f"standing_{i + 1}", (round(x, 3), round(y, 3)), end, 0.0, None, 0.0,
                                   round(1.6 + float(rng.uniform(0.0, 0.22)), 3), r, 81 + i, asset, "distractor"))
        x += float(rng.uniform(0.55, 0.8))

    cams = tuple(cameras) if cameras is not None else (CameraSpec(),)
    road = RoadSpec(x_min=min(-30.0, ego.x - 25.0))
    return ScenarioSpec("crowd_crossing", int(seed), f, ego, cams, tuple(occluders), tuple(peds),
                        LIGHTING[f["lighting"]], road, duration)


def smoke(factors: Dict[str, Any], seed: int = 0, cameras=None) -> ScenarioSpec:
    """Red primitive 'pedestrians' that the mock detector sees; the ego drives slowly."""
    f = {"ego_speed_kmh": 10.0, "lighting": "noon"}
    f.update(factors)
    ego = EgoSpec(x=0.0, y=LANE_Y, v0=float(f["ego_speed_kmh"]) / 3.6)
    peds = (PedestrianSpec("ped_1", (35.0, -5.0), (35.0, 4.0), 1.2, 22.0, 0.0, 1.75, 0.3, 11, "primitive", "hazard"),
            PedestrianSpec("bystander_1", (50.0, 7.5), (50.0, 7.5), 0.0, None, 0.0, 1.7, 0.3, 31, "primitive",
                           "distractor"))
    occ = (OccluderSpec("parked_box", "box", 30.0, -4.7, 0.0, 3.0, 1.0, 2.0, 0.0, (0.55, 0.45, 0.35), 0),)
    cams = tuple(cameras) if cameras is not None else (CameraSpec(),)
    return ScenarioSpec("smoke", int(seed), f, ego, cams, occ, peds, LIGHTING[f["lighting"]], RoadSpec(x_max=120.0),
                        20.0)


def ring_cameras(n: int, triggered: bool = False) -> List[CameraSpec]:
    """N cameras: front first, then evenly spaced yaw around the vehicle (Phase 6)."""
    cams = [CameraSpec(name="front", camera_id=0, gt_boxes=True, triggered=triggered)]
    for i in range(1, n):
        yaw = 2.0 * math.pi * i / n
        r = 0.8   # roof ring above the cabin; the front camera keeps the single-camera mount
        cams.append(CameraSpec(name=f"cam{i}", camera_id=i, x=round(r * math.cos(yaw), 4), y=round(r * math.sin(yaw), 4),
                               z=1.95, yaw=round(yaw, 6), gt_boxes=False, triggered=triggered))
    return cams


def multicam(factors: Dict[str, Any], seed: int = 0, cameras=None) -> ScenarioSpec:
    f = dict(factors)
    n = int(f.pop("cameras", 9))
    triggered = bool(f.pop("triggered", False))
    spec = occluded_crossing(f, seed, ring_cameras(n, triggered))
    return replace(spec, family="multicam", factors=dict(spec.factors, cameras=n, triggered=triggered))


FAMILIES: Dict[str, Callable[..., ScenarioSpec]] = {
    "occluded_crossing": occluded_crossing,
    "crowd_crossing": crowd_crossing,
    "smoke": smoke,
    "multicam": multicam,
}


def generate(family: str, grid: Dict[str, Any], seeds) -> List[ScenarioSpec]:
    """All scenarios of a factor grid and seed list (deterministic order)."""
    fn = FAMILIES[family]
    out = []
    for combo in expand_grid(grid):
        for s in seeds:
            out.append(fn(combo, int(s)))
    return out
