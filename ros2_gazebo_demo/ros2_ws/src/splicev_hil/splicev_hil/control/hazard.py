"""From detections to hazards in the ego lane (identical for every detector comparator).

For each OK result the assessor

1. keeps detections of the hazard classes above the control score threshold,
2. turns each box into a ground observation -- by default the ray through the bottom-centre
   pixel intersected with the road surface (monocular, calibrated camera; ``control.ranging``):
   a box whose bottom is hidden by the bonnet is a bearing with a range bound, not a range, and
   every observation carries a covariance that grows with range; optionally a declared range
   source (``range_fn``, e.g. a colocated depth camera given to *every* comparator),
3. updates the ground-plane tracker with the observations of that frame (a track predicted
   outside the camera's view coasts instead of being missed),
4. reports per track its position now (extrapolated from the last frame), the longitudinal gap
   to the front bumper ``s``, the lateral offset from the ego centreline ``l``, its lateral speed,
   and whether it is in, or predicted to enter, the ego corridor before the ego arrives, and
   whether the track is confirmed (k of the last n processed frames).

A detector whose boxes are amodal (CrowdHuman full-body targets) bottoms out at the feet even
under lower-body occlusion; a modal detector's box may not.  The monocular range is therefore
part of the fixed controller and its bias is reported per comparator
(docs/08_experiment_plan.md, "range confound"); the depth option removes it.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..geometry import CameraModel, Pose2D
from ..results import Detection, FrameResult
from ..tracking.tracker import GroundTracker, Track
from .ranging import FLAT, GroundObservation, RangingConfig, RoadSurface, bottom_occluded, in_view, observe_box

RangeFn = Callable[[Detection, int], Optional[np.ndarray]]   # (detection, stamp) -> world point


@dataclass
class HazardConfig:
    classes: Tuple[int, ...] = (0, 1)          # COCO person, bicycle
    min_score: float = 0.35
    min_box_height_px: float = 8.0
    corridor_half_width_m: float = 1.6         # ego half width 0.9 m + 0.7 m margin
    horizon_m: float = 70.0
    confirm_k: int = 2
    confirm_n: int = 3
    predict_crossing: bool = True
    max_track_age_s: float = 0.35              # a track not updated for longer is ignored
    ego_front_m: float = 2.25                  # vehicle origin -> front bumper
    # monocular ranging (control.ranging)
    clip_row: Optional[float] = None           # first image row hidden by the bonnet (None: image bottom)
    clip_tol_px: float = 3.0
    range_sigma_px: float = 1.5
    bearing_sigma_px: float = 2.0
    sigma_floor_m: float = 0.25
    # arrival time of a stopped ego for crossing prediction (it would resume at this acceleration)
    resume_accel: float = 1.5
    resume_speed: float = 0.0                  # speed it would resume to (0: no cap)

    def to_dict(self):
        return asdict(self)

    def ranging(self, camera_x: float = 1.2) -> RangingConfig:
        """Ranging terms; the nearest possible range is the bumper (plus a pedestrian radius)
        seen from a camera ``camera_x`` ahead of the vehicle origin."""
        return RangingConfig(self.clip_row, self.clip_tol_px, self.range_sigma_px, self.bearing_sigma_px,
                             self.sigma_floor_m, max(0.5, self.ego_front_m - camera_x + 0.25))


@dataclass
class Hazard:
    track_id: int
    class_id: int
    score: float
    s_m: float              # gap from the front bumper along the ego heading
    l_m: float              # lateral offset from the ego centreline (left positive)
    v_lat: float            # lateral speed towards the left (m/s, world-projected)
    in_corridor: bool
    predicted_entry: bool
    confirmed: bool
    age_s: float            # time since the track's last observation
    x: float = math.nan     # world position at the evaluation time (what s and l are measured to)
    y: float = math.nan
    censored: bool = False  # last update was a bearing only (feet hidden by the bonnet)
    coasting: bool = False  # predicted outside the camera's view, kept on its motion

    @property
    def relevant(self) -> bool:
        return self.confirmed and self.s_m > -0.5 and (self.in_corridor or self.predicted_entry)


def time_to_cover(gap: float, v: float, accel: float, v_max: float = 0.0) -> float:
    """Soonest time for the ego to cover ``gap`` metres from speed ``v`` when it accelerates at
    ``accel`` up to ``v_max`` (0: no cap)."""
    if gap <= 0.0:
        return 0.0
    v = max(0.0, v)
    if accel <= 0.0 or (v_max > 0.0 and v >= v_max):
        return gap / v if v > 1e-9 else math.inf
    if v_max > 0.0:
        d_acc = (v_max * v_max - v * v) / (2.0 * accel)
        if gap > d_acc:
            return (v_max - v) / accel + (gap - d_acc) / v_max
    return (-v + math.sqrt(v * v + 2.0 * accel * gap)) / accel


class HazardAssessor:
    def __init__(self, camera: CameraModel, cfg: Optional[HazardConfig] = None,
                 tracker: Optional[GroundTracker] = None, range_fn: Optional[RangeFn] = None,
                 surface: RoadSurface = FLAT):
        self.camera = camera
        self.cfg = cfg or HazardConfig()
        self.tracker = tracker or GroundTracker(history=max(8, self.cfg.confirm_n))
        self.range_fn = range_fn
        self.surface = surface
        self._ranging = self.cfg.ranging(camera.mount.x)
        self.last_update_ns: Optional[int] = None

    def observations(self, res: FrameResult, ego: Pose2D) -> Tuple[List[Optional[np.ndarray]],
                                                                   List[Optional[GroundObservation]], List[int], List[float]]:
        pts, obs, cls, sc = [], [], [], []
        occluders = [(d.x0, d.y0, d.x1, d.y1) for d in res.detections if d.score >= self.cfg.min_score]
        for d in res.detections:
            cls.append(d.class_id)
            sc.append(d.score)
            if d.class_id not in self.cfg.classes or d.score < self.cfg.min_score or d.height < self.cfg.min_box_height_px:
                pts.append(None)
                obs.append(None)
                continue
            if self.range_fn is not None:
                pts.append(self.range_fn(d, res.stamp_sim_ns))
                obs.append(None)
                continue
            u, v = d.bottom_center
            hidden = bottom_occluded((d.x0, d.y0, d.x1, d.y1), occluders, self.cfg.clip_tol_px)
            o = observe_box(self.camera, ego, u, v, self._ranging, self.surface, d.y0, hidden)
            obs.append(o)
            pts.append(None if o is None else o.point)
        return pts, obs, cls, sc

    def ground_points(self, res: FrameResult, ego: Pose2D) -> Tuple[List[Optional[np.ndarray]], List[int], List[float]]:
        pts, _obs, cls, sc = self.observations(res, ego)
        return pts, cls, sc

    def observe(self, res: FrameResult, ego_at_capture: Pose2D) -> Dict[int, int]:
        """Feed one OK result (with the ego pose at its capture time)."""
        if not res.is_observation:
            return {}
        pts, obs, cls, sc = self.observations(res, ego_at_capture)
        cam = self.camera

        def visible(tr: Track) -> bool:
            return in_view(cam, ego_at_capture, tr.position)

        assign = self.tracker.update(res.stamp_sim_ns, pts, cls, sc,
                                     observations=None if self.range_fn is not None else obs, visible=visible)
        self.last_update_ns = res.stamp_sim_ns
        return assign

    def hazards(self, ego: Pose2D, v_ego: float, t_now_ns: int) -> List[Hazard]:
        """Evaluate every live track against the ego state at ``t_now_ns`` (extrapolated)."""
        out = []
        c, s = math.cos(ego.yaw), math.sin(ego.yaw)
        for tr in self.tracker.tracks.values():
            if tr.class_id not in self.cfg.classes:
                continue
            age = (t_now_ns - tr.t_ns) * 1e-9
            if age > self.cfg.max_track_age_s:
                continue
            p = tr.position + tr.velocity * max(0.0, age)
            dx, dy = p[0] - ego.x, p[1] - ego.y
            lon = c * dx + s * dy
            lat = -s * dx + c * dy
            v_lat = -s * tr.velocity[0] + c * tr.velocity[1]
            gap = lon - self.cfg.ego_front_m
            if gap > self.cfg.horizon_m:
                continue
            inside = bool(abs(lat) <= self.cfg.corridor_half_width_m)
            predicted = False
            if self.cfg.predict_crossing and not inside and tr.updates >= 2 and gap > 0:
                # moving: the ego arrives at its speed; stopped: as soon as it could if it resumed
                t_arrive = (gap / v_ego if v_ego > 0.1 else
                            time_to_cover(gap, 0.0, self.cfg.resume_accel, self.cfg.resume_speed))
                if math.isfinite(t_arrive):
                    lat_at = lat + v_lat * t_arrive
                    # enters if it crosses the corridor boundary before the ego arrives
                    predicted = bool(abs(lat_at) <= self.cfg.corridor_half_width_m or (lat * lat_at < 0))
            conf = tr.confirmed(self.cfg.confirm_k, self.cfg.confirm_n)
            out.append(Hazard(tr.tid, tr.class_id, float(tr.score), float(gap), float(lat), float(v_lat), inside,
                              predicted, bool(conf), float(age), float(p[0]), float(p[1]), bool(tr.censored),
                              bool(tr.coasting)))
        out.sort(key=lambda h: h.s_m)
        return out


def bonnet_clip_row(camera: CameraModel, ego_spec) -> float:
    """First image row hidden by the scenario vehicle's bonnet (``EgoSpec``)."""
    from .ranging import ground_clip_row
    return ground_clip_row(camera, ego_spec.front_offset, ego_spec.bonnet_z, ego_spec.width / 2.0)


def assessor_for(spec, camera: CameraModel, hazard: Optional[Dict] = None, resume_accel: Optional[float] = None, tracker: Optional[GroundTracker] = None,
                 range_fn: Optional[RangeFn] = None) -> HazardAssessor:
    """The assessor of a scenario (``ScenarioSpec``): ego front, bonnet clip row, road surface and
    resume kinematics from the scenario -- one construction for the Gazebo controller node and the
    kinematic loop, so both range alike."""
    cfg = dict(hazard or {})
    cfg["ego_front_m"] = spec.ego.front_offset
    if cfg.get("clip_row") is None:
        cfg["clip_row"] = bonnet_clip_row(camera, spec.ego)
    if resume_accel is not None:
        cfg["resume_accel"] = float(resume_accel)
    if not cfg.get("resume_speed"):
        cfg["resume_speed"] = float(spec.ego.v0)
    if "classes" in cfg:
        cfg["classes"] = tuple(cfg["classes"])
    return HazardAssessor(camera, HazardConfig(**cfg), tracker or GroundTracker(), range_fn,
                          RoadSurface.from_road(spec.road))
