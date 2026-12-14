"""Scenario specification: one frozen, hashable description shared by Gazebo and the
kinematic simulator.

A scenario is fully determined by its family, factor levels and seed.  The canonical JSON of
the expanded specification is hashed into ``scenario_id``; comparators are paired by this id,
so the same pedestrians, occluders, lighting and trigger distances are rendered for every
detector.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

Vec2 = Tuple[float, float]


BODY_HEIGHT = 0.9     # m: height of the ego body box (scenarios.sdf), from axle height up to the bonnet


@dataclass(frozen=True)
class EgoSpec:
    x: float = 0.0
    y: float = -1.75
    yaw: float = 0.0
    v0: float = 30 / 3.6
    length: float = 4.5
    width: float = 1.8
    height: float = 1.55
    wheelbase: float = 2.7
    track: float = 1.6
    wheel_radius: float = 0.33
    mass: float = 1200.0

    @property
    def front_offset(self) -> float:
        return self.length / 2.0

    @property
    def bonnet_z(self) -> float:
        """Height of the body's top (the bonnet the front camera looks over)."""
        return self.wheel_radius + BODY_HEIGHT


@dataclass(frozen=True)
class CameraSpec:
    name: str = "front"
    camera_id: int = 0
    width: int = 640
    height: int = 640
    hfov: float = math.radians(70.0)
    rate_hz: float = 30.0
    x: float = 1.2              # mount in the vehicle frame (origin on the ground below the centre)
    y: float = 0.0
    z: float = 1.45
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    near: float = 0.1
    far: float = 300.0
    gt_boxes: bool = True       # colocated visible/full bounding-box cameras
    triggered: bool = False     # capture on a trigger topic instead of the update rate

    @property
    def fx(self) -> float:
        return (self.width / 2.0) / math.tan(self.hfov / 2.0)

    @property
    def topic(self) -> str:
        return f"/ego/{self.name}"


@dataclass(frozen=True)
class OccluderSpec:
    name: str
    kind: str = "van"            # van | suv | box
    x: float = 60.0
    y: float = -4.7
    yaw: float = 0.0
    length: float = 5.2
    width: float = 2.0
    height: float = 2.3
    clearance: float = 0.25
    color: Tuple[float, float, float] = (0.92, 0.92, 0.94)
    label: int = 0               # 0: unlabelled scenery


@dataclass(frozen=True)
class PedestrianSpec:
    name: str
    start: Vec2
    end: Vec2
    speed: float = 1.4
    trigger_gap: Optional[float] = None   # start walking when the ego's front-bumper gap to start.x is this
    start_delay: float = 0.0              # used when trigger_gap is None
    height: float = 1.75
    radius: float = 0.25
    label: int = 11
    asset: str = "actor"                  # actor (Fuel walk.dae) | primitive (labelled mannequin)
    role: str = "hazard"                  # hazard | distractor

    @property
    def path_length(self) -> float:
        return math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])

    @property
    def heading(self) -> float:
        return math.atan2(self.end[1] - self.start[1], self.end[0] - self.start[0])


@dataclass(frozen=True)
class LightingSpec:
    name: str = "noon"
    sun_direction: Tuple[float, float, float] = (-0.35, 0.25, -0.9)
    sun_diffuse: Tuple[float, float, float] = (0.95, 0.95, 0.92)
    sun_specular: Tuple[float, float, float] = (0.3, 0.3, 0.3)
    ambient: Tuple[float, float, float] = (0.45, 0.45, 0.48)
    background: Tuple[float, float, float] = (0.62, 0.74, 0.88)
    shadows: bool = True
    street_lights: bool = False


LIGHTING: Dict[str, LightingSpec] = {
    "noon": LightingSpec(),
    "dusk": LightingSpec("dusk", (-0.9, 0.35, -0.25), (0.95, 0.62, 0.38), (0.2, 0.15, 0.1), (0.22, 0.2, 0.24),
                         (0.55, 0.42, 0.42), True, False),
    "overcast": LightingSpec("overcast", (-0.2, 0.1, -0.97), (0.45, 0.45, 0.47), (0.05, 0.05, 0.05),
                             (0.62, 0.62, 0.64), (0.7, 0.71, 0.73), False, False),
    "night": LightingSpec("night", (0.0, 0.0, -1.0), (0.04, 0.04, 0.06), (0.0, 0.0, 0.0), (0.06, 0.06, 0.08),
                          (0.02, 0.02, 0.04), False, True),
}


@dataclass(frozen=True)
class RoadSpec:
    x_min: float = -30.0
    x_max: float = 220.0
    lane_width: float = 3.5
    lanes: int = 2
    parking_width: float = 2.4
    sidewalk_width: float = 3.0
    buildings: bool = True


SIDEWALK_TOP = 0.12   # m: the sidewalk slab of the road (scenarios.sdf) is 0.12 m high


def sidewalk_inner(road: "RoadSpec") -> float:
    """|y| of the sidewalks' road-side edge (beyond the parking strip and the kerb)."""
    return road.lane_width * road.lanes / 2.0 + road.parking_width + 0.15


def ground_z(p: "PedestrianSpec", road: "RoadSpec") -> float:
    """Height of the surface a pedestrian walks on: the sidewalk top when its whole path lies
    on one sidewalk, else the road (0)."""
    inner = sidewalk_inner(road) + p.radius
    same_side = (p.start[1] > 0) == (p.end[1] > 0)
    if same_side and min(abs(p.start[1]), abs(p.end[1])) >= inner:
        return SIDEWALK_TOP
    return 0.0


@dataclass(frozen=True)
class ScenarioSpec:
    family: str
    seed: int
    factors: Dict[str, Any]
    ego: EgoSpec
    cameras: Tuple[CameraSpec, ...]
    occluders: Tuple[OccluderSpec, ...]
    pedestrians: Tuple[PedestrianSpec, ...]
    lighting: LightingSpec
    road: RoadSpec = RoadSpec()
    duration_s: float = 14.0
    physics_step_s: float = 0.001
    world_name: str = "splicev"

    def to_dict(self) -> Dict[str, Any]:
        return json.loads(json.dumps(asdict(self), sort_keys=True))

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @property
    def scenario_id(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()[:12]

    @property
    def hazards(self) -> List[PedestrianSpec]:
        return [p for p in self.pedestrians if p.role == "hazard"]

    def labels(self) -> Dict[int, Dict[str, Any]]:
        """label -> {instance, class_id}; COCO person = 0."""
        out = {p.label: {"instance": p.name, "class_id": 0, "role": p.role} for p in self.pedestrians}
        for o in self.occluders:
            if o.label:
                out[o.label] = {"instance": o.name, "class_id": 2, "role": "occluder"}
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ScenarioSpec":
        def tup(x):
            return tuple(x) if isinstance(x, list) else x

        return cls(
            family=d["family"], seed=int(d["seed"]), factors=d["factors"],
            ego=EgoSpec(**d["ego"]),
            cameras=tuple(CameraSpec(**c) for c in d["cameras"]),
            occluders=tuple(OccluderSpec(**{k: tup(v) for k, v in o.items()}) for o in d["occluders"]),
            pedestrians=tuple(PedestrianSpec(**{k: tup(v) for k, v in p.items()}) for p in d["pedestrians"]),
            lighting=LightingSpec(**{k: tup(v) for k, v in d["lighting"].items()}),
            road=RoadSpec(**d.get("road", {})), duration_s=d.get("duration_s", 14.0),
            physics_step_s=d.get("physics_step_s", 0.001), world_name=d.get("world_name", "splicev"))


def expand_grid(factors: Dict[str, Sequence[Any]]) -> List[Dict[str, Any]]:
    """Full factorial of the factor levels, in a deterministic order."""
    keys = sorted(factors)
    combos: List[Dict[str, Any]] = [{}]
    for k in keys:
        levels = factors[k] if isinstance(factors[k], (list, tuple)) else [factors[k]]
        combos = [dict(c, **{k: v}) for c in combos for v in levels]
    return combos


def with_cameras(spec: ScenarioSpec, cameras: Sequence[CameraSpec]) -> ScenarioSpec:
    return replace(spec, cameras=tuple(cameras))
