"""Episode events: when a hazard became visible, reliably detected, braked for, and how close
the ego came.

All times are simulation times (s) measured from the episode start.  Definitions
-----------------------------------------------------------------------------
trigger            the pedestrian starts to move (first displacement > 1 cm)

From the trigger on (a pedestrian waiting behind an occluder can be seen, or detected, from far
away before it moves; that is not the hazard -- ``visible_before_trigger`` and
``detected_before_trigger`` record it):

first_visible      first captured frame with visible ratio >= ``vis_min`` and visible height
                   >= ``h_min`` px (the earliest instant a detector could reasonably see it)
first_detected     first *processed* frame whose detections match the pedestrian
first_reliable     first processed frame at which at least ``k`` of the last ``n`` processed
                   frames matched it (the controller's confirmation rule, applied to truth)
reliable_available the simulation time at which that frame's result became usable by the
                   controller: in realtime runs when perception resolved it; in lockstep runs at
                   the release time of the run's latency mode (``control.latency.release_ns``:
                   capture + measured / deployment / declared latency), as the controller does
detection_delay    first_reliable - first_visible (capture times)
decision_delay     reliable_available - first_visible
gap_at_reliable    longitudinal gap ego front bumper -> pedestrian at first_reliable
brake_onset        first control step in BRAKE mode after the trigger
min_separation     minimum distance between the ego footprint and the pedestrian disc
collision          min_separation <= 0
false_brakes       BRAKE onsets earlier than every hazard's first_visible - 0.1 s
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..results import Status, detections_to_array
from .matching import match_frame
from ..sim.kinematic import signed_box_distance
from .trace import Run


def usable_time_fn(manifest: Dict[str, Any]):
    """``f(result, t_resolved_sim)`` -> when the controller could use the result (sim ns).

    Lockstep runs (latency mode measured / deployment / declared) resolve every frame no later
    than its release: the world either waits at the capture while the detector runs, or, when
    the release is known to come at least a fixed time after the capture, runs on at most to
    the release (``lockstep_driver``, ``pipelined``).  The controller releases a result at
    capture + the mode's latency (``control.latency.release_ns``), or when it arrives if the
    driver gave up waiting for it.  The terms of the mode come from the run manifest
    (``latency``; zero when absent, the launch defaults)."""
    mode = manifest.get("latency_mode") or "none"
    if mode not in ("measured", "deployment", "declared"):
        return lambda res, t_res: t_res
    from ..control.latency import DeploymentLatency, release_ns
    lat = manifest.get("latency") or {}
    deploy = DeploymentLatency(0.0, float(lat.get("deployment_preprocess_ms", 0.0) or 0.0),
                               float(lat.get("deployment_fixed_ms", 0.0) or 0.0))
    declared = float(lat.get("declared_latency_ms", 0.0) or 0.0)

    def f(res, t_res):
        rel = release_ns(res, mode, deploy, declared)
        return rel if t_res is None else max(int(t_res), rel)
    return f


def _separation(ex, ey, eyaw, L, W, px, py, radius):
    c, s = math.cos(eyaw), math.sin(eyaw)
    dx, dy = px - ex, py - ey
    qx, qy = c * dx + s * dy, -s * dx + c * dy
    return signed_box_distance(qx, qy, L, W) - radius


def episode_events(run: Run, camera_id: int = 0, vis_min: float = 0.1, h_min: float = 10.0, k: int = 2, n: int = 3,
                   target: str = "either", iou_thr: float = 0.5, score_thr: float = 0.35) -> Dict[str, Any]:
    sc = run.scenario or {}
    ego_spec = sc.get("ego", {"length": 4.5, "width": 1.8})
    L, W = float(ego_spec.get("length", 4.5)), float(ego_spec.get("width", 1.8))
    front = L / 2.0
    peds = [p for p in sc.get("pedestrians", []) if p.get("role") == "hazard"]
    t0 = run.ego[0, 0] if run.ego.size else 0.0

    usable = usable_time_fn(run.manifest or {})
    processed = []   # (stamp, t_usable, result) of OK frames in capture order
    for rec in run.frames:
        res = rec["_result"]
        if res.camera_id == camera_id and res.status is Status.OK:
            processed.append((res.stamp_sim_ns, usable(res, rec.get("t_resolved_sim_ns")), res))
    processed.sort(key=lambda x: x[0])
    truth_by_stamp = {s: b for (c, s), b in run.truth.items() if c == camera_id}

    brakes = [c for c in run.control if c.get("mode") == "BRAKE"]
    onsets = []
    prev = None
    for c in run.control:
        m = c.get("mode")
        if m == "BRAKE" and prev != "BRAKE":
            onsets.append(c["t_ns"])
        prev = m

    out: Dict[str, Any] = {"pedestrians": {}, "brake_onsets_s": [(t - t0) * 1e-9 for t in onsets]}
    first_vis_all = []
    for p in peds:
        name = p["name"]
        rec: Dict[str, Any] = {}
        tr = run.peds.get(name)
        if tr is not None and len(tr):
            disp = np.hypot(tr[:, 1] - tr[0, 1], tr[:, 2] - tr[0, 2])
            moved = np.nonzero(disp > 0.01)[0]
            rec["trigger_s"] = (tr[moved[0], 0] - t0) * 1e-9 if moved.size else None
        trig = None if rec.get("trigger_s") is None else rec["trigger_s"] * 1e9 + t0
        # first visible (from the trigger on)
        fv = None
        seen_before = False
        for stamp in sorted(truth_by_stamp):
            for b in truth_by_stamp[stamp]:
                if b.instance == name and b.visible is not None and b.visible_ratio >= vis_min and b.visible_height >= h_min:
                    if trig is not None and stamp < trig:
                        seen_before = True
                        continue
                    fv = stamp
                    break
            if fv is not None:
                break
        rec["visible_before_trigger"] = seen_before
        rec["first_visible_s"] = None if fv is None else (fv - t0) * 1e-9
        if fv is not None:
            first_vis_all.append(fv)
        # matches over processed frames (from the trigger on)
        hits = []
        detected_before = False
        for stamp, t_res, res in processed:
            if trig is not None and stamp < trig:
                if not detected_before:
                    truth = truth_by_stamp.get(stamp, [])
                    m = match_frame(detections_to_array(res.detections), truth, iou_thr=iou_thr, target=target,
                                    min_visible_height=0.0, score_thr=score_thr)
                    detected_before = any(truth[j].instance == name and m.truth_matched[j] for j in range(len(truth)))
                continue
            truth = truth_by_stamp.get(stamp, [])
            m = match_frame(detections_to_array(res.detections), truth, iou_thr=iou_thr, target=target,
                            min_visible_height=0.0, score_thr=score_thr)
            hit = any(truth[j].instance == name and m.truth_matched[j] for j in range(len(truth)))
            hits.append((stamp, t_res, hit))
        rec["detected_before_trigger"] = detected_before
        fd = next((h for h in hits if h[2]), None)
        rec["first_detected_s"] = None if fd is None else (fd[0] - t0) * 1e-9
        fr = None
        for i in range(len(hits)):
            window = hits[max(0, i - n + 1):i + 1]
            if hits[i][2] and sum(1 for h in window if h[2]) >= k:
                fr = hits[i]
                break
        rec["first_reliable_s"] = None if fr is None else (fr[0] - t0) * 1e-9
        rec["reliable_available_s"] = None if fr is None or fr[1] is None else (fr[1] - t0) * 1e-9
        rec["detection_delay_s"] = (None if fr is None or fv is None else (fr[0] - fv) * 1e-9)
        rec["decision_delay_s"] = (None if fr is None or fv is None or fr[1] is None else (fr[1] - fv) * 1e-9)
        if fr is not None and tr is not None and run.ego.size:
            ex = run.ego_at(fr[0])
            pxy = run.ped_at(name, fr[0])
            rec["gap_at_reliable_m"] = float(pxy[0] - (ex[0] + front * math.cos(ex[2])))
            rec["ego_speed_at_reliable_mps"] = float(ex[3])
        # brake onset after trigger
        bo = next((t for t in onsets if trig is None or t >= trig), None)
        rec["brake_onset_s"] = None if bo is None else (bo - t0) * 1e-9
        if bo is not None and fv is not None:
            rec["brake_after_visible_s"] = (bo - fv) * 1e-9
        if bo is not None and tr is not None and run.ego.size:
            ex = run.ego_at(bo)
            rec["gap_at_brake_m"] = float(run.ped_at(name, bo)[0] - (ex[0] + front * math.cos(ex[2])))
        # minimum separation on the ego time base
        if tr is not None and run.ego.size:
            seps = []
            for row in run.ego:
                pxy = run.ped_at(name, row[0])
                seps.append(_separation(row[1], row[2], row[3], L, W, pxy[0], pxy[1], float(p.get("radius", 0.25))))
            seps = np.asarray(seps)
            j = int(np.argmin(seps))
            rec["min_separation_m"] = float(seps[j])
            rec["t_min_separation_s"] = (run.ego[j, 0] - t0) * 1e-9
            contact = np.nonzero(seps <= 0.0)[0]
            rec["collision"] = bool(contact.size)
            # speed at first contact (0 without contact): the severity measure of a collision
            rec["impact_speed_mps"] = float(run.ego[contact[0], 4]) if contact.size else 0.0
            rec["t_contact_s"] = (run.ego[contact[0], 0] - t0) * 1e-9 if contact.size else None
        out["pedestrians"][name] = rec
    first_vis = min(first_vis_all) if first_vis_all else None
    out["false_brakes"] = sum(1 for t in onsets if first_vis is None or t < first_vis - 1e8)
    modes = [c.get("mode") for c in run.control]
    out["mrm_steps"] = sum(1 for m in modes if m == "MRM")
    out["mrm_entries"] = sum(1 for a, b in zip([None] + modes, modes) if b == "MRM" and a != "MRM")
    if run.control:
        dt = np.diff([c["t_ns"] for c in run.control]).mean() * 1e-9 if len(run.control) > 1 else 0.0
        out["mrm_time_s"] = out["mrm_steps"] * dt
    if run.ego.size:
        stopped = np.nonzero(run.ego[:, 4] < 0.15)[0]
        out["stopped_at_s"] = None if not stopped.size else (run.ego[stopped[0], 0] - t0) * 1e-9
    primary = out["pedestrians"].get("ped_1", next(iter(out["pedestrians"].values()), {}))
    out["primary"] = primary
    # the outcome over every hazard pedestrian (a crowd: the group and the counter-flow)
    hz = out["pedestrians"]
    seps = {k: v["min_separation_m"] for k, v in hz.items() if v.get("min_separation_m") is not None}
    if seps:
        nearest = min(seps, key=seps.get)
        out["all_hazards"] = {"min_separation_m": seps[nearest], "nearest": nearest,
                              "collision": any(bool(v.get("collision")) for v in hz.values()),
                              "contacts": sorted(k for k, v in hz.items() if v.get("collision")),
                              "impact_speed_mps": max(float(v.get("impact_speed_mps") or 0.0) for v in hz.values())}
    return out


def hazard_position_errors(run: Run, bands: Sequence[Tuple[float, float]] = ((0.0, 6.0), (6.0, 15.0), (15.0, 30.0)),
                           match_m: float = 3.0, every_ns: int = 100_000_000) -> Optional[Dict[str, Any]]:
    """Where the controller placed the pedestrians against where they were.

    The control stream's hazards carry the world position the controller evaluated (recorded
    since the bonnet-aware ranging; older runs give None).  Every ``every_ns`` of simulation time,
    each pedestrian within the bands of true gap from the front bumper is paired with the nearest
    hazard within ``match_m``; the errors are split into the gap (along the ego heading) and the
    lateral offset.  "In path" pedestrians overlap the ego's width (|offset| <= half width +
    radius); for them the share covered by a *relevant* hazard is what the brake acts on.  The
    first band is the road the bonnet hides from the camera (closer than about 5.9 m)."""
    recs = [c for c in run.control if c.get("hazards") and "x" in c["hazards"][0]]
    if not recs or not run.peds or run.ego.size == 0:
        return None
    sc = run.scenario or {}
    ego_spec = sc.get("ego", {})
    front = float(ego_spec.get("length", 4.5)) / 2.0
    half_w = float(ego_spec.get("width", 1.8)) / 2.0
    radius = {p["name"]: float(p.get("radius", 0.25)) for p in sc.get("pedestrians", [])}
    acc = {b: {"n": 0, "matched": 0, "ds": [], "dl": [], "in_path": 0, "in_path_relevant": 0} for b in bands}
    last = None
    for c in recs:
        t = c["t_ns"]
        if last is not None and t - last < every_ns:
            continue
        last = t
        ex, ey, eyaw, _v = run.ego_at(t)
        cs, sn = math.cos(eyaw), math.sin(eyaw)
        hz = [(float(h["x"]), float(h["y"]), bool(h.get("relevant"))) for h in c["hazards"]
              if h.get("x") is not None and math.isfinite(float(h["x"]))]
        for name, arr in run.peds.items():
            if t < arr[0, 0] or t > arr[-1, 0]:
                continue
            px, py = run.ped_at(name, t)
            gap = cs * (px - ex) + sn * (py - ey) - front
            lat = -sn * (px - ex) + cs * (py - ey)
            band = next((b for b in bands if b[0] <= gap < b[1]), None)
            if band is None:
                continue
            a = acc[band]
            a["n"] += 1
            in_path = abs(lat) <= half_w + radius.get(name, 0.25)
            a["in_path"] += int(in_path)
            near = [(math.hypot(hx - px, hy - py), hx, hy, rel) for hx, hy, rel in hz]
            near = [x for x in near if x[0] <= match_m]
            if not near:
                continue
            _d, hx, hy, rel = min(near)
            a["matched"] += 1
            a["ds"].append(cs * (hx - px) + sn * (hy - py))
            a["dl"].append(-sn * (hx - px) + cs * (hy - py))
            if in_path and any(r for _d2, _x, _y, r in near):
                a["in_path_relevant"] += 1
    out = {}
    for (lo, hi), a in acc.items():
        ds, dl = np.asarray(a["ds"]), np.asarray(a["dl"])
        out[f"{lo:g}-{hi:g} m"] = {
            "samples": a["n"], "matched": a["matched"],
            "gap_err_mean_m": float(ds.mean()) if ds.size else None,
            "gap_err_rms_m": float(np.sqrt((ds ** 2).mean())) if ds.size else None,
            "lat_err_mean_m": float(dl.mean()) if dl.size else None,
            "lat_err_rms_m": float(np.sqrt((dl ** 2).mean())) if dl.size else None,
            "in_path": a["in_path"], "in_path_relevant": a["in_path_relevant"]}
    return out
