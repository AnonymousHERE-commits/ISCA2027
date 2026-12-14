"""02 - Anatomy of the occluded crossing: the scene, the clock and the camera view.

One ``occluded_crossing`` scenario (40 km/h, declared time-to-crossing 1.6 s, heavy overlap of
two pedestrians behind a parked van), drawn three ways:

(a) top view at the moment of emergence: the ego, its camera wedge, the line of sight past the
    van, the pedestrians' paths, the band the ego sweeps, and the decision budget -- the ego
    can travel ``v delta*`` before braking and still stop (``d(v)``) at the pedestrian;
(b) the clock after the distance trigger: visible share of each pedestrian, emergence, the
    latest brake onset ``delta*``, the time the pedestrian occupies the ego's band;
(c) the front camera 0.2 s after emergence: amodal (full) and visible ground-truth boxes.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict

import numpy as np

import _common  # noqa: F401
from splicev_hil import plotting as P
from splicev_hil import theory as th
from splicev_hil.geometry import Pose2D, convex_hull, cuboid_corners, polygon_mask
from splicev_hil.scenarios.families import occluded_crossing
from splicev_hil.sim.kinematic import KinematicConfig, _Scene, camera_model

FACTORS = {"ego_speed_kmh": 40.0, "ttc_s": 1.6, "overlap": "heavy", "jitter": False, "distractors": 0}


def main(out: Path, quick: bool = False) -> Dict[str, Any]:
    spec = occluded_crossing(FACTORS, seed=0)
    ego, cam_spec = spec.ego, spec.cameras[0]
    ped = spec.pedestrians[0]
    van = spec.occluders[0]
    braking = th.BrakingModel(control_hz=50.0)
    crossing = th.Crossing.from_spec(spec)
    d_star = th.critical_delay(crossing, braking)
    d_stop = braking.stopping_distance(ego.v0)
    em = th.emergence(spec, dt=0.004 if quick else 0.002)
    em2 = th.emergence(spec, "ped_2", dt=0.004 if quick else 0.002)
    v = ego.v0
    x_line = ped.start[0]
    front_em = x_line - v * crossing.ttc             # ego front at emergence
    front_trig = x_line - ped.trigger_gap

    plt = P.use()
    fig = plt.figure(figsize=(11.0, 7.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.45, 1.0])
    ax = fig.add_subplot(gs[0, :])
    # ---------------------------------------------------------------- (a) top view
    ax.set_aspect("equal")
    ax.grid(False)
    x0, x1 = front_trig - 9.0, x_line + 9.0
    road = spec.road
    half = road.lane_width * road.lanes / 2.0
    ax.axhspan(-half, half, color="#ecebe6", zorder=0)
    for s in (-1, 1):
        ax.axhspan(s * half, s * (half + road.parking_width), color="#f3f2ee", zorder=0)
        ax.axhline(s * half, color=P.BASELINE, lw=0.8)
    ax.axhline(0.0, color=P.BASELINE, lw=0.8, ls=(0, (6, 6)))
    # band swept by the ego (pedestrian contact band)
    hb = ego.width / 2.0 + ped.radius
    ax.fill_between([front_em, x_line + 1.0], ego.y - hb, ego.y + hb, color=P.SEQ[0], zorder=1, lw=0)
    P.label_end(ax, x_line + 1.0, ego.y + hb, "band swept by the ego (+ r)", dx=4, dy=-2, va="top", fontsize=8)
    # van
    ax.add_patch(plt.Rectangle((van.x - van.length / 2, van.y - van.width / 2), van.length, van.width,
                               color=P.ROLE["occluder"], zorder=3))
    ax.text(van.x, van.y, "parked van", ha="center", va="center", fontsize=8, color=P.INK, zorder=4)
    # ego at the trigger (ghost) and at emergence
    for fx, alpha, name in ((front_trig, 0.25, "trigger"), (front_em, 1.0, "emergence")):
        ax.add_patch(plt.Rectangle((fx - ego.length, ego.y - ego.width / 2), ego.length, ego.width,
                                   color=P.ROLE["ego"], alpha=alpha, zorder=3, lw=0))
        ax.text(fx - ego.length / 2, ego.y - ego.width / 2 - 0.5, name, ha="center", va="top", fontsize=8,
                color=P.INK2)
    # camera wedge and line of sight past the van corner
    cx = front_em - ego.front_offset + cam_spec.x
    cy = ego.y + cam_spec.y
    for sgn in (-1, 1):
        a = sgn * cam_spec.hfov / 2.0
        ax.plot([cx, cx + 7 * math.cos(a)], [cy, cy + 7 * math.sin(a)], color=P.MUTED, lw=0.7, zorder=2)
    P.label_end(ax, cx + 7 * math.cos(cam_spec.hfov / 2), cy + 7 * math.sin(cam_spec.hfov / 2),
                f"camera, {math.degrees(cam_spec.hfov):.0f}° field of view", dx=3, fontsize=8)
    corner = (van.x + van.length / 2, van.y + van.width / 2)
    k = (x_line + 1.5 - cx) / (corner[0] - cx)
    ax.plot([cx, cx + k * (corner[0] - cx)], [cy, cy + k * (corner[1] - cy)], color=P.INK2, lw=0.9,
            ls=(0, (2, 2)), zorder=4)
    P.label_end(ax, cx + 0.62 * (corner[0] - cx), cy + 0.62 * (corner[1] - cy), "line of sight past the van",
                dx=0, dy=-9, ha="center", fontsize=8)
    # pedestrians and their paths
    for p, shade in zip(spec.pedestrians, (1.0, 0.55)):
        ax.add_patch(plt.Circle(p.start, p.radius, color=P.ROLE["pedestrian"], alpha=shade, zorder=5))
        ax.annotate("", xy=(p.start[0], 3.2), xytext=(p.start[0], p.start[1] + p.radius),
                    arrowprops=dict(arrowstyle="-|>", color=P.ROLE["pedestrian"], lw=1.0, alpha=shade))
    P.label_end(ax, ped.start[0] + 1.2, ped.start[1], "2 pedestrians\n(heavy overlap)", dx=6, fontsize=8)
    # the decision budget along the lane
    yb = ego.y + 2.6
    x_brake = front_em + v * d_star
    ax.annotate("", xy=(x_brake, yb), xytext=(front_em, yb),
                arrowprops=dict(arrowstyle="-|>", color=P.INK2, lw=1.4, ls=(0, (3, 2)), shrinkA=0, shrinkB=0))
    ax.annotate("", xy=(x_brake + d_stop, yb), xytext=(x_brake, yb),
                arrowprops=dict(arrowstyle="-|>", color=P.INK, lw=1.6, shrinkA=0, shrinkB=0))
    ax.text((front_em + x_brake) / 2, yb + 0.35, f"v·δ* = {v * d_star:.1f} m  (δ* = {d_star * 1000:.0f} ms)",
            ha="center", va="bottom", fontsize=8.5, color=P.INK)
    ax.text(x_brake + d_stop / 2, yb + 0.35, f"stop d(v) = {d_stop:.1f} m", ha="center", va="bottom", fontsize=8.5,
            color=P.INK)
    ax.axvline(x_line, color=P.INK2, lw=0.8, ls=(0, (1, 2)))
    ax.text(x_line, half + road.parking_width + 0.2, "crossing line", ha="center", va="bottom", fontsize=8,
            color=P.INK2)
    ax.set_xlim(x0, x1)
    ax.set_ylim(-7.8, 6.6)
    ax.set_xlabel("x along the road (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"(a) Top view at emergence: {FACTORS['ego_speed_kmh']:.0f} km/h, TTC {crossing.ttc:.1f} s — "
                 f"the budget is the travel before braking that still stops in time")

    # ---------------------------------------------------------------- (b) the clock
    bx = fig.add_subplot(gs[1, 0])
    t_e = em.t_emerge
    t_arrive = t_e + crossing.ttc        # the top-view model holds the speed: cut at the arrival
    keep = em.times <= t_arrive
    bx.plot(em.times[keep], em.visible[keep], color=P.SERIES[1], label="pedestrian 1")
    bx.plot(em2.times[keep], em2.visible[keep], color=P.SERIES[0], label="pedestrian 2 (behind 1)")
    bx.axvspan(t_e + crossing.t_in, t_e + crossing.t_out, color=P.SEQ[0], lw=0)
    bx.text(t_e + 0.5 * (crossing.t_in + crossing.t_out), 1.03, "pedestrian 1 in the ego's band", ha="center",
            va="bottom", fontsize=8, color=P.INK2)
    for t, name, side in ((t_e, "emergence", "right"), (t_e + d_star, "latest brake\nonset δ*", "left"),
                          (t_arrive, "arrival\nwithout braking", "right")):
        bx.axvline(t, color=P.INK2, lw=0.8, ls=(0, (2, 2)))
        P.label_end(bx, t, 0.5, name, dx=-4 if side == "right" else 4, ha=side, fontsize=8)
    bx.set_xlim(0.3, t_arrive + 0.15)
    bx.set_ylim(0, 1.15)
    bx.set_xlabel("time since the distance trigger (s)")
    bx.set_ylabel("visible share (top view)")
    bx.set_title("(b) The clock: visibility, budget and contact window")
    bx.legend(loc="upper left")

    # ---------------------------------------------------------------- (c) camera view
    cxv = fig.add_subplot(gs[1, 1])
    cam = camera_model(cam_spec)
    t_view = em.t_emerge + 0.20
    front = front_trig + v * t_view
    pose = Pose2D(front - ego.front_offset, ego.y, 0.0)
    peds = []
    for p in spec.pedestrians:
        walked = min(p.path_length, p.speed * t_view)
        peds.append((p, (p.start[0], p.start[1] + walked)))
    W, H = cam.intr.width, cam.intr.height
    cxv.add_patch(plt.Rectangle((0, cam.horizon_v()), W, H - cam.horizon_v(), color="#ecebe6", lw=0))
    items = [(van.x, cuboid_corners(van.x, van.y, van.yaw, van.length, van.width, van.height - van.clearance,
                                    van.clearance),
              P.ROLE["occluder"])]
    for p, (px, py) in peds:
        items.append((px, cuboid_corners(px, py, p.heading, 0.35, 0.55, p.height), P.ROLE["pedestrian"]))
    for _, corners, color in sorted(items, key=lambda it: -it[0]):
        uv, ok = cam.project_world(corners, pose)
        if ok.all():
            hull = convex_hull(uv)
            cxv.add_patch(plt.Polygon(hull, color=color, lw=0, alpha=0.95))
    truth = [tb for tb in _Scene(spec, cam, KinematicConfig(raster_scale=1)).truth(pose, peds)
             if tb.instance == ped.name]
    # visible pixels of pedestrian 1: its silhouette minus the nearer silhouettes
    sil = {}
    for name, corners in [(van.name, items[0][1])] + [(p.name, it[1]) for (p, _), it in zip(peds, items[1:])]:
        uv, ok = cam.project_world(corners, pose)
        if ok.all():
            sil[name] = polygon_mask(uv, W, H, 1)
    vis_px = 0.0
    if ped.name in sil:
        hidden = sil.get(van.name, np.zeros_like(sil[ped.name]))
        vis_px = float((sil[ped.name] & ~hidden).sum() / max(1, sil[ped.name].sum()))
    for tb in truth:
        x0b, y0b, x1b, y1b = tb.full
        cxv.add_patch(plt.Rectangle((x0b, y0b), x1b - x0b, y1b - y0b, fill=False, ec=P.INK, lw=1.0,
                                    ls=(0, (3, 2))))
        P.label_end(cxv, x0b, y0b, f"amodal box (dashed): the full-body target\n"
                    f"visible pixels (orange): {100 * vis_px:.0f} %", dx=-6, dy=4, ha="right", va="bottom", fontsize=8)
    if truth:
        fx0, fy0, fx1, fy1 = truth[0].full
        hgt = fy1 - fy0
        cu, cvv = (fx0 + fx1) / 2.0, (fy0 + fy1) / 2.0
        cxv.set_xlim(cu - 1.9 * hgt, cu + 1.5 * hgt)
        cxv.set_ylim(cvv + 1.25 * hgt, cvv - 1.25 * hgt)
    cxv.set_aspect("equal")
    cxv.grid(False)
    cxv.set_xticks([])
    cxv.set_yticks([])
    cxv.set_title(f"(c) Camera, {(t_view - em.t_emerge) * 1000:.0f} ms after emergence")
    rows = [[float(t), float(a), float(b)] for t, a, b in zip(em.times[::5], em.visible[::5], em2.visible[::5])]
    P.save(fig, out / "02_scenario_anatomy.png", (["t_after_trigger_s", "ped1_visible", "ped2_visible"], rows))
    return {"visible_pixels_at_view": vis_px, "v_mps": v, "ttc_s": crossing.ttc, "t_emerge_s": em.t_emerge, "visibility_offset_s": em.visibility_offset,
            "delta_star_s": d_star, "stopping_distance_m": d_stop, "t_in_s": crossing.t_in, "t_out_s": crossing.t_out}


if __name__ == "__main__":
    _common.run(main, __doc__)
