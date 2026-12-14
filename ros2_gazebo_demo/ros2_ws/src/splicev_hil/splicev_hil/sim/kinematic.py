"""ROS-free closed loop: scenario -> camera truth -> timed perception -> fixed controller.

The kinematic loop runs the *same* scenario specification, pedestrian rule, hazard
assessor, tracker and controller as the Gazebo experiment, and writes the same run-directory
schema, so the evaluation and statistics are exercised end to end without a simulator.  It
replaces rendering by geometry: pedestrians and occluders are cuboids projected through the
camera model; visible boxes come from rasterised silhouettes with depth ordering.

Detections come from the :class:`OracleBackend` with an explicitly *illustrative* profile, and
perception timing is a discrete-event model of the bounded pipeline (one request in flight,
one latest-only slot).  Uses:

* regression tests of control, events and metrics;
* planning: how many paired episodes resolve a given difference in first-reliable-detection
  time or in minimum separation (simulation-based power analysis);
* sensitivity of vehicle outcomes to the latency budget, e.g. the manuscript's device
  operating point with and without the HIL's 1 GbE transfer.

Nothing produced here is a detector result.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..backends.oracle import PROFILES, OracleBackend, OracleProfile
from ..control.hazard import HazardConfig, assessor_for, bonnet_clip_row
from ..control.lateral import PurePursuit
from ..control.longitudinal import LongitudinalConfig, LongitudinalController
from ..geometry import CameraModel, Intrinsics, Mount, Pose2D, cuboid_corners, mask_box, polygon_mask
from ..groundtruth import TruthBox
from ..recording import RunRecorder, new_run_id
from ..results import BackendKind, FrameResult, Status
from ..scenarios.spec import CameraSpec, ScenarioSpec, ground_z
from ..scenarios.truth import PedestrianMotion
from ..theory import emergence_time

ONE_GBE_RGB640_MS = 640 * 640 * 3 * 8 / 1e9 * 1e3   # 9.8304 ms payload serialisation at 1 Gb/s


@dataclass
class PerceptionTiming:
    """Latency model of the perception path (ms).  ``service_ms`` is the device interval; the
    path from capture to result is render + uplink + queueing + service + downlink + host."""

    name: str = "ideal"
    render_ms: float = 0.0
    uplink_ms: float = 0.0
    service_ms: float = 0.0
    service_jitter_ms: float = 0.0
    downlink_ms: float = 0.0
    host_ms: float = 0.0

    def busy_ms(self, rng: np.random.Generator) -> float:
        s = self.service_ms + (rng.normal(0.0, self.service_jitter_ms) if self.service_jitter_ms > 0 else 0.0)
        return self.uplink_ms + max(0.0, s) + self.downlink_ms


# Declared operating points (inputs to the model, not measurements).  The device interval is
# the manuscript's capped-frame latency of SPLICE-V (e), 2.532 ms (Table 3).
TIMING_PRESETS: Dict[str, PerceptionTiming] = {
    "ideal": PerceptionTiming("ideal"),
    "versal-deployment": PerceptionTiming("versal-deployment", 0.0, 0.0, 2.532, 0.0, 0.0, 0.3),
    "versal-hil-1gbe": PerceptionTiming("versal-hil-1gbe", 1.0, ONE_GBE_RGB640_MS + 0.4, 2.532, 0.0, 0.05, 0.5),
    "slow-100ms": PerceptionTiming("slow-100ms", 1.0, 0.0, 100.0, 5.0, 0.0, 0.5),
}


@dataclass
class Comparator:
    """A named (detector stand-in, timing) pair for kinematic studies."""

    name: str
    profile: OracleProfile
    timing: PerceptionTiming

    @classmethod
    def of(cls, name: str, profile: str = "perfect", timing: str = "ideal") -> "Comparator":
        return cls(name, PROFILES[profile], TIMING_PRESETS[timing])


@dataclass
class KinematicConfig:
    dt: float = 0.002
    control_hz: float = 50.0
    record_hz: float = 100.0
    raster_scale: int = 4
    ped_depth: float = 0.35
    ped_width: float = 0.55
    speed_lag_s: float = 0.15
    max_decel_phys: float = 9.0
    max_accel_phys: float = 3.0
    controller: LongitudinalConfig = field(default_factory=LongitudinalConfig)
    hazard: HazardConfig = field(default_factory=HazardConfig)


def camera_model(cam: CameraSpec) -> CameraModel:
    return CameraModel(Intrinsics.from_hfov(cam.width, cam.height, cam.hfov),
                       Mount(cam.x, cam.y, cam.z, cam.roll, cam.pitch, cam.yaw), cam.near)


class _Scene:
    """Geometry of one scenario for truth rendering."""

    def __init__(self, spec: ScenarioSpec, cam: CameraModel, cfg: KinematicConfig):
        self.spec = spec
        self.cam = cam
        self.cfg = cfg
        # the ego's bonnet hides everything below this row, as it does in the rendered camera
        self.clip_v = bonnet_clip_row(cam, spec.ego)
        self._clip_cell = int(math.ceil(self.clip_v / cfg.raster_scale - 0.5))
        self.occ = [(o.name, cuboid_corners(o.x, o.y, o.yaw, o.length, o.width, o.height - o.clearance, o.clearance),
                     np.array([o.x, o.y, (o.height + o.clearance) / 2.0])) for o in spec.occluders]
        self.ground = {p.name: ground_z(p, spec.road) for p in spec.pedestrians}

    def truth(self, ego: Pose2D, peds: List[Tuple[Any, Tuple[float, float]]]) -> List[TruthBox]:
        cam, sc = self.cam, self.cfg.raster_scale
        W, H = cam.intr.width, cam.intr.height
        items = []   # (name, kind, corners, centre depth, spec or None)
        for name, corners, centre in self.occ:
            items.append((name, "occ", corners, float(cam.world_to_cam(centre, ego)[0, 0]), None))
        for p, (x, y) in peds:
            z = self.ground[p.name]
            c = cuboid_corners(x, y, p.heading, self.cfg.ped_depth, self.cfg.ped_width, p.height, z)
            depth = float(cam.world_to_cam(np.array([x, y, z + p.height / 2.0]), ego)[0, 0])
            items.append((p.name, "ped", c, depth, p))
        masks: Dict[str, np.ndarray] = {}
        for name, kind, corners, depth, _ in items:
            uv, ok = cam.project_world(corners, ego)
            if ok.all() and cam.box_of_points(corners, ego) is not None:
                masks[name] = polygon_mask(uv, W, H, sc)
        out = []
        for name, kind, corners, depth, p in items:
            if kind != "ped" or name not in masks:
                continue
            full = cam.box_of_points(corners, ego)
            occ = np.zeros_like(masks[name])
            for n2, k2, _c2, d2, _ in items:
                if n2 != name and n2 in masks and d2 < depth:
                    occ |= masks[n2]
            vis_mask = masks[name] & ~occ
            vis_mask[self._clip_cell:, :] = False
            vb = mask_box(vis_mask, sc)
            if vb is not None:
                vb = (max(vb[0], full[0]), max(vb[1], full[1]), min(vb[2], full[2]), min(vb[3], full[3], self.clip_v))
                if vb[2] <= vb[0] or vb[3] <= vb[1]:
                    vb = None
            out.append(TruthBox(name, 0, full, vb, p.label, float(math.hypot(*(np.array(peds_pos(peds, name)) -
                                                                                  np.array([ego.x, ego.y]))))))
        return out


def peds_pos(peds, name):
    for p, xy in peds:
        if p.name == name:
            return xy
    raise KeyError(name)


def _separation(ego: Pose2D, length: float, width: float, px: float, py: float, radius: float) -> float:
    """Distance between the ego footprint rectangle and a pedestrian disc (<= 0: contact)."""
    q = ego.to_vehicle([px, py, 0.0])
    return signed_box_distance(q[0], q[1], length, width) - radius


def signed_box_distance(qx: float, qy: float, length: float, width: float) -> float:
    """Signed distance from a point (vehicle frame) to the footprint rectangle; negative inside
    (minus the depth to the nearest edge), so penetration stays measurable."""
    dx = abs(qx) - length / 2.0
    dy = abs(qy) - width / 2.0
    if dx <= 0.0 and dy <= 0.0:
        return max(dx, dy)
    return math.hypot(max(dx, 0.0), max(dy, 0.0))


def detectable_onset(spec: ScenarioSpec, profile: Optional[OracleProfile] = None,
                     cfg: Optional[KinematicConfig] = None, ped_name: str = "ped_1", dt: float = 0.002,
                     horizon: float = 3.0) -> Optional[float]:
    """Seconds after emergence at which ``profile`` can first detect the pedestrian (its
    ``p_detect`` becomes positive on the raster this loop renders), the ego holding its speed.

    The input ``t_visible`` of :class:`splicev_hil.theory.Pipeline` for this scenario."""
    cfg = cfg or KinematicConfig()
    profile = profile or PROFILES["perfect"]
    cam_spec = spec.cameras[0]
    scene = _Scene(spec, camera_model(cam_spec), cfg)
    ped = next(p for p in spec.pedestrians if p.name == ped_name)
    if ped.trigger_gap is None or ped.speed <= 0:
        raise ValueError(f"{ped_name} does not cross on a distance trigger")
    t_emerge = emergence_time(spec, ped)
    front0 = ped.start[0] - ped.trigger_gap
    for t in np.arange(max(0.0, t_emerge - 0.5), horizon, dt):
        pose = Pose2D(front0 + spec.ego.v0 * t - spec.ego.front_offset, spec.ego.y, spec.ego.yaw)
        peds = []
        for p in spec.pedestrians:
            m = PedestrianMotion(p, spec.ego.front_offset)
            if p.trigger_gap is not None:
                m.t_start = 0.0 - (p.trigger_gap - ped.trigger_gap - (p.start[0] - ped.start[0])) / spec.ego.v0
            peds.append((p, m.position(t)))
        for tb in scene.truth(pose, peds):
            if tb.instance == ped_name and profile.p_detect(tb.visible_ratio, tb.visible_height) > 0:
                return float(t - t_emerge)
    return None


def run_episode(spec: ScenarioSpec, comp: Comparator, out_root: Optional[str] = None,
                cfg: Optional[KinematicConfig] = None, run_id: Optional[str] = None, seed: int = 0) -> Dict[str, Any]:
    """Simulate one episode; writes a run directory when ``out_root`` is given.

    Returns a small summary (min separation, collision, brake onset); the evaluator derives
    every reported metric from the written streams."""
    cfg = cfg or KinematicConfig()
    cam_spec = spec.cameras[0]
    cam = camera_model(cam_spec)
    scene = _Scene(spec, cam, cfg)
    ego_s = spec.ego
    pose = Pose2D(ego_s.x, ego_s.y, ego_s.yaw)
    v = ego_s.v0
    motions = [PedestrianMotion(p, ego_s.front_offset) for p in spec.pedestrians]
    oracle = OracleBackend(lambda c, s: None, comp.profile, seed=seed, image_size=(cam_spec.width, cam_spec.height))
    rng = np.random.default_rng([seed, 99])
    ctrl = LongitudinalController(replace(cfg.controller, v_cruise=ego_s.v0))
    assessor = assessor_for(spec, cam, asdict(cfg.hazard), resume_accel=cfg.controller.a_accel)
    path = PurePursuit([(spec.road.x_min, ego_s.y), (spec.road.x_max + 200.0, ego_s.y)])

    rid = run_id or new_run_id(f"kin-{comp.name}")
    rec = RunRecorder(f"{out_root}/{rid}") if out_root else None
    if rec:
        rec.write_json("scenario.json", dict(spec.to_dict(), scenario_id=spec.scenario_id))
        rec.manifest(run_id=rid, mode="kinematic", clock="sim", scenario_id=spec.scenario_id, family=spec.family,
                     comparator={"name": comp.name, "kind": BackendKind.ORACLE.name, "model_version": "oracle",
                                 "profile": asdict(comp.profile), "timing": asdict(comp.timing)},
                     controller=ctrl.cfg.to_dict(), hazard=assessor.cfg.to_dict(), camera=cam.to_dict(),
                     cameras=[asdict(c) for c in spec.cameras], seed=seed,
                     note="kinematic loop with an illustrative oracle; not a detector result")

    period_ns = int(round(1e9 / cam_spec.rate_hz))
    dt_ns = int(round(cfg.dt * 1e9))
    ctrl_ns = int(round(1e9 / cfg.control_hz))
    rec_ns = int(round(1e9 / cfg.record_hz))
    t_end = int(spec.duration_s * 1e9)
    next_cap, next_ctrl, next_rec = 0, 0, 0
    frame_id = 0
    in_flight = None        # (frame dict, t_start_ns, t_done_ns)
    pending = None          # frame dict
    ready: List[Tuple[int, Dict[str, Any], FrameResult]] = []
    last_obs_ns: Optional[int] = None
    v_cmd, yaw_rate = v, 0.0
    min_sep, t_min_sep = float("inf"), 0
    hazard_names = {p.name for p in spec.pedestrians if p.role == "hazard"}
    brake_onset_ns = None

    def start(frame, t0):
        busy = comp.timing.busy_ms(rng)
        return (frame, t0, t0 + int(busy * 1e6))

    def resolve(frame, status, t_ready, dets=None, t_start=None, t_done=None, error=""):
        times = {"t_callback_ns": frame["arrival_ns"]}
        if t_start is not None:
            times["t_dispatch_ns"] = t_start
        if t_done is not None:
            times["t_infer_done_ns"] = t_done
        times["t_result_ns"] = t_ready
        res = FrameResult(frame["frame_id"], cam_spec.camera_id, status, BackendKind.ORACLE, "oracle", frame["stamp"],
                          dets or [], times, 0, {}, error)
        ready.append((t_ready, frame, res))

    t = 0
    while t <= t_end:
        # pedestrians
        peds = []
        for m in motions:
            if m.update_trigger(t * 1e-9, pose.x) and rec:
                rec.write("events", {"t_ns": t, "kind": "ped_trigger", "name": m.spec.name})
            peds.append((m.spec, m.position(t * 1e-9)))
        # camera capture
        if t >= next_cap:
            frame_id += 1
            truth = scene.truth(pose, peds)
            frame = {"frame_id": frame_id, "stamp": t, "pose": pose, "truth": truth,
                     "arrival_ns": t + int(comp.timing.render_ms * 1e6)}
            if rec:
                rec.write("truth", {"camera_id": cam_spec.camera_id, "frame_id": frame_id, "stamp_sim_ns": t,
                                    "boxes": [b.to_dict() for b in truth]})
            if in_flight is None:
                in_flight = start(frame, frame["arrival_ns"])
            else:
                if pending is not None:
                    resolve(pending, Status.DROPPED_BUSY, frame["arrival_ns"], error="replaced by a newer frame")
                pending = frame
            next_cap += period_ns
        # perception completions (discrete events inside the step)
        while in_flight is not None and in_flight[2] <= t:
            fr, ts, td = in_flight
            dets = oracle.detect(fr["truth"], cam_spec.camera_id, fr["stamp"])
            resolve(fr, Status.OK, td + int(comp.timing.host_ms * 1e6), dets, ts, td)
            in_flight = start(pending, max(td, pending["arrival_ns"])) if pending is not None else None
            pending = None
        # control tick: consume results that are ready
        if t >= next_ctrl:
            ready.sort(key=lambda r: r[0])
            while ready and ready[0][0] <= t:
                t_ready, fr, res = ready.pop(0)
                if not res.status.is_drop:
                    ctrl.note_frame(res.status is Status.OK)
                if res.status is Status.OK:
                    assessor.observe(res, fr["pose"])
                    last_obs_ns = res.stamp_sim_ns if last_obs_ns is None else max(last_obs_ns, res.stamp_sim_ns)
                if rec:
                    rec.write("frames", {"camera_id": res.camera_id, "frame_id": res.frame_id,
                                         "stamp_sim_ns": res.stamp_sim_ns, "t_resolved_sim_ns": t,
                                         "result": res.to_dict()})
            hz = assessor.hazards(pose, v, t)
            age = None if last_obs_ns is None else (t - last_obs_ns) * 1e-9
            cmd = ctrl.step(t * 1e-9, ctrl_ns * 1e-9, v, hz, age)
            v_cmd = cmd.v_cmd
            _, yaw_rate = path.steer(pose, v)
            if brake_onset_ns is None and cmd.mode.value == "BRAKE":
                brake_onset_ns = t
            if rec:
                rec.write("control", {"t_ns": t, "v": v, "v_cmd": cmd.v_cmd, "a_cmd": cmd.a_cmd, "mode": cmd.mode.value,
                                      "reason": cmd.reason, "hazard_id": cmd.hazard_id, "hazard_gap_m": cmd.hazard_gap_m,
                                      "obs_age_s": cmd.obs_age_s,
                                      "hazards": [{"id": h.track_id, "s": h.s_m, "l": h.l_m, "confirmed": h.confirmed,
                                                   "relevant": h.relevant, "x": h.x, "y": h.y, "censored": h.censored,
                                                   "coasting": h.coasting} for h in hz]})
            next_ctrl += ctrl_ns
        # vehicle
        a_des = (v_cmd - v) / cfg.speed_lag_s
        a = min(cfg.max_accel_phys, max(-cfg.max_decel_phys, a_des))
        v = max(0.0, v + a * cfg.dt)
        yaw = pose.yaw + yaw_rate * cfg.dt
        pose = Pose2D(pose.x + v * math.cos(yaw) * cfg.dt, pose.y + v * math.sin(yaw) * cfg.dt, yaw)
        for p, (px, py) in peds:
            if p.name in hazard_names:
                sep = _separation(pose, ego_s.length, ego_s.width, px, py, p.radius)
                if sep < min_sep:
                    min_sep, t_min_sep = sep, t
        if rec and t >= next_rec:
            rec.write("ego", {"t_ns": t, "x": pose.x, "y": pose.y, "yaw": pose.yaw, "v": v})
            for p, (px, py) in peds:
                rec.write("pedestrians", {"t_ns": t, "name": p.name, "x": px, "y": py})
            next_rec += rec_ns
        t += dt_ns
    # unresolved frames at the end of the episode still resolve (as dropped), never vanish
    for fr in [x for x in (in_flight[0] if in_flight else None, pending) if x is not None]:
        res = FrameResult(fr["frame_id"], cam_spec.camera_id, Status.DROPPED_BUSY, BackendKind.ORACLE, "oracle",
                          fr["stamp"], [], {"t_callback_ns": fr["arrival_ns"]}, 0, {}, "episode ended")
        if rec:
            rec.write("frames", {"camera_id": res.camera_id, "frame_id": res.frame_id, "stamp_sim_ns": res.stamp_sim_ns,
                                 "t_resolved_sim_ns": t, "result": res.to_dict()})
    summary = {"run_id": rid, "scenario_id": spec.scenario_id, "comparator": comp.name, "min_separation_m": min_sep,
               "t_min_separation_s": t_min_sep * 1e-9, "collision": min_sep <= 0.0,
               "brake_onset_s": None if brake_onset_ns is None else brake_onset_ns * 1e-9,
               "mrm_entries": ctrl.mrm_entries, "frames": frame_id,
               "triggers": {m.spec.name: m.t_start for m in motions if m.t_start is not None}}
    if rec:
        rec.write_json("summary_kinematic.json", summary)
        rec.close()
        summary["run_dir"] = str(rec.dir)
    return summary
