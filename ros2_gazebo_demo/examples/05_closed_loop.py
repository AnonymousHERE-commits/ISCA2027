"""05 - Closed loop: the detector reaches the outcome only through the decision delay.

Kinematic closed loop (the repository's scenario, tracker, hazard assessor and controller;
geometry instead of rendering) in one critical cell, 40 km/h with TTC 1.35 s.  Two detector
stand-ins with a *constant* per-frame recall once the pedestrian is visible -- p = 0.377 and
p = 0.489, the illustrative values of examples 03-04 -- run on the same episodes: same
scenario seed, camera phase and per-frame random draw (common random numbers, so a frame
detected at 0.377 is also detected at 0.489).  Device latency: the manuscript's 2.532 ms.

(a) paired decision delays against ``delta*``: the quadrants are McNemar's table;
(b) decision-delay distributions, simulated (steps) against the theory's bracket (bands):
    confirmation and the tracker's verdict combined in parallel (lower) or in series (upper),
    the visibility onset from the scene, the tracker's timing calibrated on perfect-detector
    episodes of the same cell;
(c) minimum separation against the decision delay for every episode: one curve, whatever the
    detector -- the theory's full-braking margin where the controller saturates.

Also writes ``05_closed_loop.gif``: a top view of one pair, side by side.
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import _common
from splicev_hil import plotting as P
from splicev_hil import theory as th
from splicev_hil.backends.oracle import PROFILES, OracleProfile
from splicev_hil.evaluation.statistics import mcnemar_exact, wilson
from splicev_hil.scenarios.families import occluded_crossing
from splicev_hil.sim.kinematic import TIMING_PRESETS, Comparator, detectable_onset, run_episode

CELL = {"ego_speed_kmh": 40.0, "ttc_s": 1.35, "overlap": "none", "jitter": True}
TIMING = TIMING_PRESETS["versal-deployment"]
LATENCY = (TIMING.service_ms + TIMING.host_ms) * 1e-3


def constant_recall(name: str, p: float) -> Comparator:
    base = PROFILES["perfect"]
    prof = OracleProfile(name, a=math.log(p / (1 - p)), b_vis=0.0, c_logh=0.0,
                         min_visible_px=base.min_visible_px, min_visible_ratio=base.min_visible_ratio)
    return Comparator(name, prof, TIMING)


COMPARATORS = {"YOLO26-S-like": constant_recall("p0.377", th.recall_from_miss_rate(62.3)),
               "SPLICE-V-like": constant_recall("p0.489", th.recall_from_miss_rate(51.1))}


def emergence_time(spec, summary) -> float:
    ped = spec.pedestrians[0]
    face = max(o.y + o.width / 2.0 for o in spec.occluders)
    return summary["triggers"]["ped_1"] + ((face - ped.start[1]) - ped.radius) / ped.speed


def episode(seed: int, comp: Comparator, out_root=None) -> Dict[str, Any]:
    spec = occluded_crossing(CELL, seed=seed)
    s = run_episode(spec, comp, out_root=out_root, seed=seed, run_id=f"{comp.name}_{seed}" if out_root else None)
    onset = s["brake_onset_s"]
    s["delay_s"] = math.inf if onset is None else onset - emergence_time(spec, s)
    s["delta_star_s"] = th.critical_delay(th.Crossing.from_spec(spec), th.BrakingModel(control_hz=50.0))
    return s


def top_view_gif(pair: Dict[str, Path], spec, path: Path, d_star: float) -> Path:
    from PIL import Image
    plt = P.use()
    streams = {}
    for name, run_dir in pair.items():
        ego = [json.loads(l) for l in (run_dir / "ego.jsonl").read_text().splitlines()]
        peds = [json.loads(l) for l in (run_dir / "pedestrians.jsonl").read_text().splitlines()]
        summ = json.loads((run_dir / "summary_kinematic.json").read_text())
        streams[name] = (ego, peds, summ)
    t_em = emergence_time(spec, next(iter(streams.values()))[2])
    van = spec.occluders[0]
    frames = []
    for t in np.arange(t_em - 0.6, t_em + 3.0, 0.08):
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.5))
        for ax, (name, (ego, peds, summ)) in zip(axes, streams.items()):
            e = min(ego, key=lambda r: abs(r["t_ns"] * 1e-9 - t))
            ax.set_aspect("equal")
            ax.grid(False)
            ax.axhspan(-3.5, 3.5, color="#ecebe6", lw=0)
            ax.axhline(0, color=P.BASELINE, lw=0.6, ls=(0, (6, 6)))
            ax.add_patch(plt.Rectangle((van.x - van.length / 2, van.y - van.width / 2), van.length, van.width,
                                       color=P.ROLE["occluder"]))
            ax.add_patch(plt.Rectangle((e["x"] - spec.ego.length / 2, e["y"] - spec.ego.width / 2), spec.ego.length,
                                       spec.ego.width, color=P.ROLE["ego"]))
            for p in [r for r in peds if abs(r["t_ns"] * 1e-9 - t) < 0.006]:
                ax.add_patch(plt.Circle((p["x"], p["y"]), 0.25, color=P.ROLE["pedestrian"]))
            onset = summ["brake_onset_s"]
            state = "braking" if onset is not None and t >= onset else "cruising"
            if summ["collision"] and t >= summ["t_min_separation_s"]:
                state = "contact"
            ax.set_xlim(van.x - 22, van.x + 8)
            ax.set_ylim(-6.5, 4.5)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{name}: {state}, {e['v'] * 3.6:4.1f} km/h", fontsize=9)
        fig.suptitle(f"t = {t - t_em:+.2f} s from emergence   (latest brake onset δ* = {d_star:.2f} s)",
                     fontsize=9, color=P.INK2)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).convert(
            "P", palette=Image.ADAPTIVE, colors=64))
        plt.close(fig)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=True)
    return path


def main(out: Path, quick: bool = False) -> Dict[str, Any]:
    T, tick = _common.FRAME_PERIOD, _common.TICK
    seeds = list(range(4 if quick else 40))
    perfect = Comparator("perfect", PROFILES["perfect"], TIMING)
    cal_seeds = range(2 if quick else 10)
    cal = [episode(s, perfect)["delay_s"] for s in cal_seeds]
    t_vis = float(np.median([detectable_onset(occluded_crossing(CELL, seed=s), dt=0.004) for s in cal_seeds]))
    pipe = th.Pipeline.calibrate(cal, T, LATENCY, tick, t_visible=t_vis, mode="parallel")
    pipes = {"parallel": pipe, "serial": pipe.other()}
    res: Dict[str, List[Dict[str, Any]]] = {k: [episode(s, c) for s in seeds] for k, c in COMPARATORS.items()}
    d_star = float(np.mean([r["delta_star_s"] for r in res["YOLO26-S-like"]]))
    ya, yb = "YOLO26-S-like", "SPLICE-V-like"
    coll = {k: [r["collision"] for r in v] for k, v in res.items()}
    mc = mcnemar_exact(coll[ya], coll[yb])
    pmfs = {k: th.confirmation_pmf(c.profile.p_detect(1.0, 100.0), 2, 3, 0.0, 150) for k, c in COMPARATORS.items()}
    pred = {k: {m: pp.contact_probability(d_star, pmfs[k]) for m, pp in pipes.items()} for k in COMPARATORS}

    plt = P.use()
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12.6, 4.1))
    # (a) paired delays
    da = np.array([r["delay_s"] for r in res[ya]])
    db = np.array([r["delay_s"] for r in res[yb]])
    lim = (min(da.min(), db.min()) - 0.03, max(da.max(), db.max(), d_star) + 0.06)
    a1.plot(lim, lim, color=P.BASELINE, lw=0.8)
    a1.axvline(d_star, color=P.INK2, lw=0.8, ls=(0, (2, 2)))
    a1.axhline(d_star, color=P.INK2, lw=0.8, ls=(0, (2, 2)))
    a1.scatter(da, db, s=26, color=P.SERIES[0], edgecolor=P.SURFACE, linewidth=0.8, zorder=3)
    ca, cb = np.array(coll[ya]), np.array(coll[yb])
    quad = {"both stop": int((~ca & ~cb).sum()), f"only {yb} stops": int((ca & ~cb).sum()),
            f"only {ya} stops": int((~ca & cb).sum()), "both make contact": int((ca & cb).sum())}
    pos = {"both stop": (0.03, 0.03, "left", "bottom"), f"only {yb} stops": (0.97, 0.03, "right", "bottom"),
           f"only {ya} stops": (0.03, 0.97, "left", "top"), "both make contact": (0.97, 0.97, "right", "top")}
    for k, n in quad.items():
        x, y, ha, va = pos[k]
        a1.text(x, y, f"{k}: {n}", transform=a1.transAxes, ha=ha, va=va, fontsize=8, color=P.INK2)
    a1.set_xlim(*lim)
    a1.set_ylim(*lim)
    a1.set_xlabel(f"decision delay, {ya} (s)")
    a1.set_ylabel(f"decision delay, {yb} (s)")
    a1.set_title(f"(a) Paired outcomes; dashed: δ* = {d_star:.3f} s")
    # (b) delay distributions: simulation vs theory
    xs = np.linspace(lim[0], lim[1] + 0.1, 160)
    for k, c in ((ya, P.ROLE["reference"]), (yb, P.ROLE["splicev"])):
        d = np.sort([r["delay_s"] for r in res[k]])
        a2.step(d, np.arange(1, d.size + 1) / d.size, where="post", color=c, lw=1.2, label=f"{k}, simulated")
        lo, hi = pipes["serial"].delay_cdf(xs, pmfs[k]), pipes["parallel"].delay_cdf(xs, pmfs[k])
        a2.fill_between(xs, lo, hi, color=c, alpha=0.2, lw=0, label=f"{k}, theory bracket")
    a2.axvline(d_star, color=P.INK2, lw=0.8, ls=(0, (2, 2)))
    P.label_end(a2, d_star, 0.08, "δ*", dx=4, fontsize=8.5)
    a2.set_xlabel("decision delay after emergence (s)")
    a2.set_ylabel("share of episodes")
    a2.set_title("(b) Simulated delays inside the theory's bracket")
    a2.legend(loc="lower right", fontsize=7.5)
    # (c) one curve for every detector
    crossing = th.Crossing.from_spec(occluded_crossing(CELL, seed=0))
    braking = th.BrakingModel(control_hz=50.0)
    grid = np.linspace(lim[0], lim[1] + 0.05, 80)
    a3.plot(grid, [th.outcome(crossing, braking, g)["margin_m"] for g in grid], color=P.INK2, lw=1.0,
            label="theory: full-braking margin")
    for k, c, mk in ((ya, P.ROLE["reference"], "o"), (yb, P.ROLE["splicev"], "s")):
        a3.scatter([r["delay_s"] for r in res[k]], [r["min_separation_m"] for r in res[k]], s=22, marker=mk,
                   color=c, edgecolor=P.SURFACE, linewidth=0.6, label=k, zorder=3)
    a3.axhline(0.0, color=P.STATUS["critical"], lw=0.9)
    P.label_end(a3, grid[-1], 0.0, "contact", dx=-2, dy=-7, ha="right", fontsize=8)
    a3.axhline(2.0, color=P.MUTED, lw=0.8, ls=(0, (1, 2)))
    P.label_end(a3, grid[0], 2.0, "controller's 2 m buffer", dx=2, dy=7, fontsize=8)
    a3.set_ylim(-1.5, 3.2)
    a3.set_xlabel("decision delay after emergence (s)")
    a3.set_ylabel("minimum separation (m)")
    a3.set_title("(c) The outcome depends on the delay only")
    a3.legend(loc="upper right", fontsize=7.5)
    rows = [[s, k, r["delay_s"], r["min_separation_m"], int(r["collision"])] for k, v in res.items()
            for s, r in zip(seeds, v)]
    P.save(fig, out / "05_closed_loop.png", (["seed", "comparator", "delay_s", "min_separation_m", "collision"], rows))

    summary = {"episodes_per_comparator": len(seeds), "t_visible_s": pipe.t_visible,
               "tracker_relevance_s": pipe.relevance, "delta_star_s": d_star,
               "contact_rate_yolo26s_like": float(np.mean(coll[ya])), "contact_rate_splicev_like": float(np.mean(coll[yb])),
               "wilson95_yolo26s_like": wilson(int(np.sum(coll[ya])), len(seeds)),
               "wilson95_splicev_like": wilson(int(np.sum(coll[yb])), len(seeds)),
               "theory_contact_yolo26s_like": (pred[ya]["parallel"], pred[ya]["serial"]),
               "theory_contact_splicev_like": (pred[yb]["parallel"], pred[yb]["serial"]),
               "mcnemar_discordant": mc["discordant"], "mcnemar_p": mc["p_value"]}
    if not quick:
        disc = [s for s in seeds if coll[ya][s] and not coll[yb][s]] or seeds[:1]
        with tempfile.TemporaryDirectory() as tmp:
            dirs = {}
            for k in (ya, yb):
                r = episode(disc[0], COMPARATORS[k], out_root=tmp)
                dirs[k] = Path(r["run_dir"])
            top_view_gif(dirs, occluded_crossing(CELL, seed=disc[0]), out / "05_closed_loop.gif", d_star)
        summary["gif_seed"] = disc[0]
    return summary


if __name__ == "__main__":
    _common.run(main, __doc__)
