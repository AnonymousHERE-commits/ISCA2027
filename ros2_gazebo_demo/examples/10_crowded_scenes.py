"""10 - Crowded, occluded, intertwined crossings: the scene, the crowd over time, the budget.

``crowd_crossing`` puts a group of pedestrians behind a row of parked vehicles, a counter-flow
crossing through it in interleaved lanes, walkers on both sidewalks and a row of people at a
stop.  One episode of the shipped ``crowd_intertwined`` world (kinematic simulator, perfect
detector: the vehicle brakes and stops), drawn five ways:

(a) top view when the first pedestrian emerges: who walks where, what hides whom, and the
    pedestrian that sets the critical delay -- the nearest lane, not the first to emerge;
(b) the front camera at the most crowded frame: every person's amodal box over the scene;
(c) the crowd over the episode: persons in view, heavily occluded (visible box < 65 % of the
    full box), in a crowd (full-box IoU >= 0.3 with another person);
(d) the shipped crowd worlds next to the occluded crossing: shares heavily occluded and in a
    crowd;
(e) the critical delay of the first pedestrian alone and over every hazard pedestrian.

Everything here is geometry of the scenarios (kinematic render, theory); no detector result.
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import _common
from splicev_hil import plotting as P
from splicev_hil import theory as th
from splicev_hil.evaluation.detection_metrics import crowd_overlap
from splicev_hil.evaluation.trace import load
from splicev_hil.geometry import Pose2D, convex_hull, cuboid_corners
from splicev_hil.groundtruth import HEAVY_OCCLUSION_VISIBLE_RATIO
from splicev_hil.scenarios import FAMILIES
from splicev_hil.scenarios.families import FACE_Y, _front_time
from splicev_hil.scenarios.spec import ground_z
from splicev_hil.sim.kinematic import Comparator, KinematicConfig, camera_model, run_episode

sys.path.insert(0, str(_common.ROOT / "scripts"))
from make_example_worlds import EXAMPLES  # noqa: E402

FOCUS = "crowd_intertwined"
WORLDS = ("crossing_demo", "crowd_crossing", "crowd_intertwined", "crowd_night", "crowd_dusk_dense")
QUICK_WORLDS = ("crossing_demo", "crowd_intertwined")
CROWD_IOU = 0.3
H_MIN = 10.0
VIS_MIN = 0.1
ROLE_COLOR = {"group": P.ROLE["pedestrian"], "counter": P.SERIES[2], "distractor": P.MUTED}


def role(p) -> str:
    if p.role != "hazard":
        return "distractor"
    return "counter" if p.name.startswith("cross_") else "group"


def crowd_series(run) -> Dict[str, np.ndarray]:
    """Per front-camera frame: persons in view, heavily occluded, in a crowd."""
    t0 = run.ego[0, 0]
    rows = []
    for (cam, stamp), truth in sorted(run.truth.items(), key=lambda kv: kv[0][1]):
        if cam != 0:
            continue
        persons = [b for b in truth if b.class_id == 0 and b.visible_ratio >= VIS_MIN and b.visible_height >= H_MIN]
        co = crowd_overlap(persons) if len(persons) > 1 else np.zeros(len(persons))
        rows.append(((stamp - t0) * 1e-9, len(persons), sum(b.visible_ratio < HEAVY_OCCLUSION_VISIBLE_RATIO for b in persons),
                     int((co >= CROWD_IOU).sum()), stamp))
    a = np.array(rows, dtype=np.float64).reshape(-1, 5)
    return {"t": a[:, 0], "in_view": a[:, 1], "heavy": a[:, 2], "crowd": a[:, 3], "stamp": a[:, 4].astype(np.int64)}


def world_stats(spec, run_dir: str, braking: th.BrakingModel) -> Dict[str, Any]:
    run = load(run_dir)
    s = crowd_series(run)
    n = s["in_view"].sum()
    d1 = th.critical_delay(th.Crossing.from_spec(spec, "ped_1"), braking)
    dall, binding = th.critical_delay_hazards(spec, braking)
    return {"run": run, "series": s, "persons_mean": float(s["in_view"].mean()), "persons_max": int(s["in_view"].max()),
            "heavy_share": float(s["heavy"].sum() / n) if n else 0.0,
            "crowd_share": float(s["crowd"].sum() / n) if n else 0.0,
            "delta_ped1": d1, "delta_all": dall, "binding": binding, "pedestrians": len(spec.pedestrians)}


def emergence_state(spec):
    """Ego front, absolute time and every pedestrian's position when ped_1 emerges."""
    v = spec.ego.v0
    p1 = next(p for p in spec.pedestrians if p.name == "ped_1")
    x_front = (p1.start[0] - p1.trigger_gap) + v * th.emergence_time(spec, p1)
    t_abs = _front_time(spec.ego, x_front)
    pos = {}
    for p in spec.pedestrians:
        if p.speed <= 0:
            pos[p.name] = p.start
            continue
        if p.trigger_gap is not None:
            dt = (x_front - (p.start[0] - p.trigger_gap)) / v
        else:
            dt = t_abs - p.start_delay
        w = min(p.path_length, max(0.0, p.speed * dt))
        L = p.path_length
        pos[p.name] = (p.start[0] + (p.end[0] - p.start[0]) * w / L, p.start[1] + (p.end[1] - p.start[1]) * w / L)
    return x_front, pos


def draw_top(ax, plt, spec, binding: str, d_all: float, d1: float) -> None:
    road = spec.road
    half = road.lane_width * road.lanes / 2.0
    x_front, pos = emergence_state(spec)
    p1 = next(p for p in spec.pedestrians if p.name == "ped_1")
    x0, x1 = x_front - 7.0, p1.start[0] + 16.0
    ax.set_aspect("equal")
    ax.grid(False)
    ax.axhspan(-half, half, color="#e4e3dd", zorder=0)
    for s in (-1, 1):
        ax.axhspan(s * half, s * (half + road.parking_width), color="#efeee9", zorder=0)
        ax.axhspan(s * (half + road.parking_width + 0.15), s * (half + road.parking_width + 0.15 + road.sidewalk_width),
                   color="#f6f5f1", zorder=0)
        ax.axhline(s * half, color=P.BASELINE, lw=0.8)
    ax.axhline(0.0, color=P.BASELINE, lw=0.8, ls=(0, (6, 6)))
    for o in spec.occluders:
        if o.kind == "pole":
            ax.add_patch(plt.Circle((o.x, o.y), 0.22, color=P.INK2, zorder=3, lw=0))
            continue
        c = cuboid_corners(o.x, o.y, o.yaw, o.length, o.width, 1.0)[::2, :2]
        ax.add_patch(plt.Polygon(c, closed=True, color=P.ROLE["occluder"], zorder=3, lw=0))
        if x0 < o.x < x1:
            ax.text(o.x, o.y, o.kind, ha="center", va="center", fontsize=7.5, color=P.INK, zorder=4)
    # ego and camera wedge at the first emergence
    e = spec.ego
    ax.add_patch(plt.Rectangle((x_front - e.length, e.y - e.width / 2), e.length, e.width, color=P.ROLE["ego"],
                               zorder=3, lw=0))
    ax.text(x_front - e.length / 2, e.y - e.width / 2 - 0.35, "ego", ha="center", va="top", fontsize=8, color=P.INK2)
    # pedestrians, paths, and the two that matter
    for p in spec.pedestrians:
        col = ROLE_COLOR[role(p)]
        x, y = pos[p.name]
        if not (x0 - 1 < x < x1 + 1):
            continue
        ax.add_patch(plt.Circle((x, y), p.radius, color=col, zorder=6, lw=0))
        if p.speed > 0:
            end = p.end if p.trigger_gap is not None else (min(max(p.end[0], x0), x1), p.end[1])
            ax.annotate("", xy=end, xytext=(x, y), zorder=5,
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8, alpha=0.75, shrinkA=3, shrinkB=0))
    lanes_x = [pos[p.name][0] for p in spec.pedestrians if p.trigger_gap is not None]
    labels = (("ped_1", f"first to emerge\n(alone: δ* = {d1 * 1000:.0f} ms)", max(lanes_x) + 2.5, -0.9, "left"),
              (binding, f"nearest lane:\nsets δ* = {d_all * 1000:.0f} ms", min(lanes_x) - 2.5, 1.4, "right"))
    for name, text, tx, ty, ha in labels:
        x, y = pos[name]
        ax.annotate(text, xy=(x, y), xytext=(tx, ty), fontsize=8, color=P.INK, ha=ha, va="center", zorder=7,
                    arrowprops=dict(arrowstyle="-", color=P.INK2, lw=0.7, shrinkA=2, shrinkB=4))
    handles = [plt.Line2D([], [], marker="o", ls="", color=ROLE_COLOR[k], label=lbl) for k, lbl in
               (("group", "group, near side → far"), ("counter", "counter-flow, far → near"),
                ("distractor", "walkers and people at the stop"))]
    handles.append(plt.Line2D([], [], marker="s", ls="", color=P.ROLE["occluder"], label="parked vehicles"))
    ax.legend(handles=handles, loc="upper left", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.0, 1.0))
    ax.set_xlim(x0, x1)
    ax.set_ylim(-9.3, 10.6)
    ax.set_xlabel("x along the road (m)")
    ax.set_ylabel("y (m)")


def draw_camera(ax, plt, spec, run, stamp: int) -> int:
    cam_spec = spec.cameras[0]
    cam = camera_model(cam_spec)
    W, H = cam.intr.width, cam.intr.height
    ex = run.ego_at(stamp)
    pose = Pose2D(float(ex[0]), float(ex[1]), float(ex[2]))
    ax.add_patch(plt.Rectangle((0, cam.horizon_v()), W, H - cam.horizon_v(), color="#e4e3dd", lw=0))
    items = []
    for o in spec.occluders:
        c = cuboid_corners(o.x, o.y, o.yaw, o.length, o.width, o.height - o.clearance, o.clearance)
        items.append((math.hypot(o.x - pose.x, o.y - pose.y), c, P.ROLE["occluder"] if o.kind != "pole" else P.INK2))
    for p in spec.pedestrians:
        x, y = run.ped_at(p.name, stamp)[:2]
        c = cuboid_corners(x, y, p.heading, 0.35, 0.55, p.height, ground_z(p, spec.road))
        items.append((math.hypot(x - pose.x, y - pose.y), c, ROLE_COLOR[role(p)]))
    for _, corners, color in sorted(items, key=lambda it: -it[0]):
        uv, ok = cam.project_world(corners, pose)
        if ok.all():
            ax.add_patch(plt.Polygon(convex_hull(uv), color=color, lw=0, alpha=0.95))
    boxes = [b for b in run.truth.get((0, stamp), []) if b.class_id == 0 and b.visible_height >= H_MIN]
    for b in boxes:
        x0b, y0b, x1b, y1b = b.full
        ax.add_patch(plt.Rectangle((x0b, y0b), x1b - x0b, y1b - y0b, fill=False, ec=P.INK, lw=0.8, ls=(0, (3, 2))))
    if boxes:   # zoom to the people, keeping the panel's aspect
        f = np.array([b.full for b in boxes])
        u0, u1 = f[:, 0].min(), f[:, 2].max()
        v0, v1 = f[:, 1].min(), f[:, 3].max()
        hgt = v1 - v0
        u0, u1 = max(0.0, u0 - 0.6 * hgt), min(float(W), u1 + 0.6 * hgt)
        cv, half_v = (v0 + v1) / 2.0, max(hgt * 0.9, (u1 - u0) * 0.42)
        ax.set_xlim(u0, u1)
        ax.set_ylim(cv + half_v, cv - half_v)
    else:
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    return len(boxes)


def main(out: Path, quick: bool = False) -> Dict[str, Any]:
    braking = th.BrakingModel(control_hz=50.0)
    worlds = QUICK_WORLDS if quick else WORLDS
    stats: Dict[str, Dict[str, Any]] = {}
    specs = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in worlds:
            fam, fac, seed, _ = EXAMPLES[name]
            spec = FAMILIES[fam](fac, seed)
            specs[name] = spec
            r = run_episode(spec, Comparator.of("oracle", "perfect", "ideal"), tmp,
                            cfg=KinematicConfig(raster_scale=8 if quick else 4), run_id=name)
            stats[name] = world_stats(spec, r["run_dir"], braking)

    plt = P.use()
    fig = plt.figure(figsize=(12.0, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0], width_ratios=[1.0, 1.0, 1.0])
    focus = stats[FOCUS]
    spec = specs[FOCUS]
    # ---------------------------------------------------------------- (a) top view
    ax = fig.add_subplot(gs[0, :2])
    draw_top(ax, plt, spec, focus["binding"], focus["delta_all"], focus["delta_ped1"])
    ax.set_title(f"(a) {FOCUS}: top view when the first pedestrian emerges "
                 f"({spec.factors['ego_speed_kmh']:.0f} km/h, TTC {spec.factors['ttc_s']:.1f} s)")
    # ---------------------------------------------------------------- (b) camera
    s = focus["series"]
    i = int(np.argmax(s["crowd"] + 0.01 * s["in_view"]))   # the most intertwined frame
    bx = fig.add_subplot(gs[0, 2])
    n_boxes = draw_camera(bx, plt, spec, focus["run"], int(s["stamp"][i]))
    bx.set_title(f"(b) Front camera at {s['t'][i]:.1f} s:\n{n_boxes} persons, amodal boxes")
    # ---------------------------------------------------------------- (c) crowd over time
    cx = fig.add_subplot(gs[1, 0])
    lines = (("in_view", "in view", P.SERIES[0]), ("heavy", "heavily occluded", P.SERIES[1]),
             ("crowd", "in a crowd", P.SERIES[2]))
    k = 9   # 0.3 s centred moving average of the per-frame counts
    for key, label, color in lines:
        sm = np.convolve(s[key], np.ones(k) / k, mode="same")
        cx.plot(s["t"], sm, color=color, lw=1.4, label=label)
    p1 = focus["run"].peds.get("ped_1")
    t_trig = None
    if p1 is not None and len(p1):
        moved = np.nonzero(np.hypot(p1[:, 1] - p1[0, 1], p1[:, 2] - p1[0, 2]) > 0.01)[0]
        if moved.size:
            t_trig = (p1[moved[0], 0] - focus["run"].ego[0, 0]) * 1e-9
    stop = np.nonzero(focus["run"].ego[:, 4] < 0.15)[0]
    marks = []
    if t_trig is not None:
        marks.append((t_trig + th.emergence_time(spec, next(p for p in spec.pedestrians if p.name == "ped_1")),
                      "first\nemergence"))
    late = stop[stop > len(focus["run"].ego) // 3] if stop.size else stop
    if late.size:
        marks.append(((focus["run"].ego[late[0], 0] - focus["run"].ego[0, 0]) * 1e-9, "ego\nstopped"))
    top = max(1.0, float(np.convolve(s["in_view"], np.ones(k) / k, mode="same").max()))
    for (t, text), ha in zip(marks, ("right", "left")):
        cx.axvline(t, color=P.INK2, lw=0.8, ls=(0, (2, 2)))
        cx.text(t + (-0.25 if ha == "right" else 0.25), top * 1.05, text, ha=ha, va="bottom", fontsize=7.5,
                color=P.INK2)
    cx.set_ylim(0, top * 1.3)
    cx.set_xlabel("time since start (s)")
    cx.set_ylabel("persons in the front camera (0.3 s mean)")
    cx.set_title("(c) The crowd over time")
    cx.legend(loc="upper left", fontsize=8)
    # ---------------------------------------------------------------- (d) worlds: occlusion and crowding
    dx = fig.add_subplot(gs[1, 1])
    names = list(worlds)
    y = np.arange(len(names))
    hgt = 0.36
    dx.barh(y - hgt / 2, [stats[n]["heavy_share"] for n in names], height=hgt - 0.04, color=P.SERIES[1],
            label="heavily occluded")
    dx.barh(y + hgt / 2, [stats[n]["crowd_share"] for n in names], height=hgt - 0.04, color=P.SERIES[2],
            label="in a crowd")
    for k, n in enumerate(names):
        dx.text(max(stats[n]["heavy_share"], stats[n]["crowd_share"]) + 0.02, k,
                f"{stats[n]['persons_mean']:.1f} / frame, ≤ {stats[n]['persons_max']}", va="center", fontsize=7.5,
                color=P.INK2)
    dx.set_yticks(y)
    dx.set_yticklabels(names, fontsize=8)
    dx.invert_yaxis()
    dx.set_xlim(0, 1.0)
    dx.set_xlabel("share of the persons in view")
    dx.set_title("(d) Occlusion and crowding")
    dx.legend(loc="lower right", fontsize=8)
    # ---------------------------------------------------------------- (e) critical delay
    ex = fig.add_subplot(gs[1, 2])
    for k, n in enumerate(names):
        a, b = stats[n]["delta_ped1"] * 1000, stats[n]["delta_all"] * 1000
        ex.plot([b, a], [k, k], color=P.BASELINE, lw=2.0, zorder=1)
        ex.scatter([a], [k], s=40, color=P.SERIES[0], zorder=3, label="first pedestrian alone" if k == 0 else None)
        ex.scatter([b], [k], s=40, color=P.SERIES[1], zorder=3, label="every hazard pedestrian" if k == 0 else None)
        ex.text(min(a, b) - 30, k, stats[n]["binding"], ha="right", va="center", fontsize=7.5, color=P.INK2)
    ex.set_yticks(y)
    ex.set_yticklabels(names, fontsize=8)
    ex.set_ylim(len(names) - 0.5, -1.4)
    ex.set_xlim(-200, 1450)
    ex.set_xlabel("δ* after the first emergence (ms)")
    ex.set_title("(e) Critical delay δ*")
    ex.legend(loc="upper right", fontsize=7.5)

    rows = [[n, stats[n]["pedestrians"], round(stats[n]["persons_mean"], 3), stats[n]["persons_max"],
             round(stats[n]["heavy_share"], 4), round(stats[n]["crowd_share"], 4), round(stats[n]["delta_ped1"] * 1000, 1),
             round(stats[n]["delta_all"] * 1000, 1), stats[n]["binding"]] for n in names]
    P.save(fig, out / "10_crowded_scenes.png",
           (["world", "pedestrians", "persons_per_frame", "persons_max", "heavy_share", "crowd_share",
             "delta_star_ped1_ms", "delta_star_all_ms", "binding"], rows))
    summary: Dict[str, Any] = {}
    for n in names:
        for k in ("persons_mean", "persons_max", "heavy_share", "crowd_share", "delta_ped1", "delta_all"):
            summary[f"{n}.{k}"] = stats[n][k]
        summary[f"{n}.binding"] = stats[n]["binding"]
    summary["camera_boxes"] = n_boxes
    return summary


if __name__ == "__main__":
    _common.run(main, __doc__)
