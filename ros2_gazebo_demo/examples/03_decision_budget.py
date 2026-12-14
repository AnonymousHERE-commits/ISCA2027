"""03 - When can a detector change the outcome?  The decision budget over speed and TTC.

For every (speed, declared time-to-crossing) cell of the occluded-crossing family:

1. ``delta*`` -- the latest brake onset after emergence that still stops (controller's own
   jerk-limited 50 Hz law + speed-loop lag, pedestrian geometry of the family);
2. the detector-independent timing of the decision (``theory.Pipeline``): the visibility onset
   on the simulator's raster and the time the fixed tracker needs to declare a confirmed
   pedestrian a hazard in the path, calibrated on kinematic episodes with a perfect detector;
3. ``P(contact)`` for a perfect detector and two per-frame recalls, through the exact 2-of-3
   confirmation distribution, the camera phase, the device latency and the control tick --
   bracketed by the parallel (lower) and serial (upper) combination of confirmation and the
   tracker's verdict.  The regimes use the serial, conservative, bound.

Regimes: *infeasible* (even a perfect detector makes contact more often than not), *critical*
(detectors can differ), *slack* (even the weaker recall stops).  The recalls ``p = 1 - MR``
use the manuscript's heavy-occlusion log-average miss rates (YOLO26-S 62.3 %, SPLICE-V
51.1 %) under an explicitly *illustrative* bridge: independent frames at the log-average
operating point.  The hardware-in-the-loop runs replace it by measured per-frame recall.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np

import _common
from splicev_hil import plotting as P
from splicev_hil import theory as th
from splicev_hil.scenarios.families import occluded_crossing
from splicev_hil.sim.kinematic import Comparator, detectable_onset, run_episode

RECALLS = {"YOLO26-S": th.recall_from_miss_rate(62.3), "SPLICE-V": th.recall_from_miss_rate(51.1)}
LATENCY = 2.532e-3          # SPLICE-V (e) capped-frame latency, Table 3 (device interval)
DESIGN = [(v, t) for v in (40.0, 50.0) for t in (1.4, 1.6, 2.0)]   # Phase 5 campaign cells


def calibrate(quick: bool) -> th.Pipeline:
    """Perfect-detector episodes at a few cells: visibility onsets and decision delays."""
    cells = [(40.0, 1.4), (40.0, 1.8)] if quick else [(v, t) for v in (30.0, 40.0, 50.0) for t in (1.4, 1.8)]
    seeds = (0,) if quick else (0, 1)
    onsets, relevant = [], []
    for v, ttc in cells:
        for seed in seeds:
            spec = occluded_crossing({"ego_speed_kmh": v, "ttc_s": ttc, "overlap": "none", "jitter": True}, seed=seed)
            ped = spec.pedestrians[0]
            face = max(o.y + o.width / 2.0 for o in spec.occluders)
            t_emerge = ((face - ped.start[1]) - ped.radius) / ped.speed
            s = run_episode(spec, Comparator.of("perfect", "perfect", "ideal"), seed=seed)
            onsets.append(detectable_onset(spec, dt=0.004))
            if s["brake_onset_s"] is not None:
                relevant.append(s["brake_onset_s"] - (s["triggers"]["ped_1"] + t_emerge) - _common.TICK / 2.0)
    par = th.Pipeline(_common.FRAME_PERIOD, LATENCY, _common.TICK, float(np.median(onsets)), float(np.mean(relevant)),
                      "parallel")
    return par.other()          # serial: the conservative reading


def main(out: Path, quick: bool = False) -> Dict[str, Any]:
    braking = th.BrakingModel(control_hz=50.0)
    pipe = calibrate(quick)
    speeds = np.arange(20.0, 60.01, 10.0 if quick else 2.5)
    ttcs = np.arange(0.8, 2.801, 0.1 if quick else 0.05)
    regime = np.zeros((speeds.size, ttcs.size), dtype=int)
    budget = np.full((speeds.size, ttcs.size), np.nan)
    pc = {k: np.zeros((speeds.size, ttcs.size)) for k in list(RECALLS) + ["perfect"]}
    lower = {k: np.zeros(ttcs.size) for k in RECALLS}          # parallel bound at 40 km/h
    rows = []
    codes = {"infeasible": 0, "critical": 1, "slack": 2}
    for i, v in enumerate(speeds):
        for j, ttc in enumerate(ttcs):
            cell = th.regime_point(th.crossing_family(v, ttc), braking, RECALLS, pipe)
            regime[i, j] = codes[cell.regime]
            budget[i, j] = cell.budget_frames if np.isfinite(cell.budget_frames) else np.nan
            for k in pc:
                pc[k][i, j] = cell.p_contact[k]
            if abs(v - 40.0) < 1e-9:
                low = th.regime_point(th.crossing_family(v, ttc), braking, RECALLS, pipe.other())
                for k in RECALLS:
                    lower[k][j] = low.p_contact[k]
            rows.append([v, ttc, cell.delta_star_s, cell.budget_frames, cell.regime] +
                        [cell.p_contact[k] for k in ("perfect", "SPLICE-V", "YOLO26-S")])

    plt = P.use()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.6), gridspec_kw={"width_ratios": [1.1, 1.0]})
    # (a) regime map
    from matplotlib.colors import ListedColormap
    tint = lambda h, a: tuple(a * c + (1 - a) * s for c, s in zip(  # noqa: E731
        (int(h[1:3], 16) / 255, int(h[3:5], 16) / 255, int(h[5:7], 16) / 255), (0.988, 0.988, 0.984)))
    cmap = ListedColormap([tint(P.REGIME["infeasible"], 0.35), tint(P.REGIME["critical"], 0.45),
                           tint(P.REGIME["slack"], 0.30)])
    dt_, dv_ = (ttcs[1] - ttcs[0]) / 2, (speeds[1] - speeds[0]) / 2
    a1.imshow(regime, origin="lower", aspect="auto", cmap=cmap, vmin=-0.5, vmax=2.5, interpolation="nearest",
              extent=(ttcs[0] - dt_, ttcs[-1] + dt_, speeds[0] - dv_, speeds[-1] + dv_))
    cs = a1.contour(ttcs, speeds, budget, levels=[0, 5, 10, 20], colors=[P.INK2], linewidths=0.7)
    a1.clabel(cs, fmt=lambda x: f"{x:.0f} fr", fontsize=7.5)
    for v, t in DESIGN:
        a1.plot(t, v, "o", ms=6, mfc=P.SURFACE, mec=P.INK, mew=1.2)
    P.label_end(a1, 2.0, 50.0, "Phase 5 cells", dx=8, dy=6, fontsize=8, color=P.INK)
    for name, (tx, vy) in (("infeasible", (0.95, 52)), ("critical", (1.55, 57)), ("slack", (2.45, 27))):
        a1.text(tx, vy, name, ha="center", va="center", fontsize=9, color=P.INK, fontweight="bold")
    a1.grid(False)
    a1.set_xlabel("declared time to crossing at emergence, TTC (s)")
    a1.set_ylabel("ego speed (km/h)")
    a1.set_title("Regimes; contours: frames of budget left for confirmation")
    # (b) contact probability at 40 km/h
    i40 = int(np.argmin(np.abs(speeds - 40.0)))
    for k, c in (("perfect", P.ROLE["perfect"]), ("SPLICE-V", P.ROLE["splicev"]), ("YOLO26-S", P.ROLE["reference"])):
        label = k if k == "perfect" else f"{k}-like, p = {RECALLS[k]:.3f}"
        a2.plot(ttcs, pc[k][i40], color=c, label=label)
        if k in lower:
            a2.fill_between(ttcs, lower[k], pc[k][i40], color=c, alpha=0.18, lw=0)
    diff = pc["YOLO26-S"][i40] - pc["SPLICE-V"][i40]
    jm = int(np.argmax(diff))
    a2.annotate("", xy=(ttcs[jm], pc["SPLICE-V"][i40][jm]), xytext=(ttcs[jm], pc["YOLO26-S"][i40][jm]),
                arrowprops=dict(arrowstyle="<->", color=P.INK, lw=0.9, shrinkA=0, shrinkB=0))
    P.label_end(a2, ttcs[jm], (pc["SPLICE-V"][i40][jm] + pc["YOLO26-S"][i40][jm]) / 2,
                f"largest difference\n{diff[jm]:.2f} at TTC {ttcs[jm]:.2f} s", dx=6, fontsize=8)
    crit = regime[i40] == 1
    if crit.any():
        a2.axvspan(ttcs[crit].min() - dt_, ttcs[crit].max() + dt_, color=tint(P.REGIME["critical"], 0.25), lw=0,
                   zorder=0)
        a2.text(ttcs[crit].mean(), 1.03, "critical band", ha="center", va="bottom", fontsize=8, color=P.INK2)
    a2.set_ylim(-0.02, 1.1)
    a2.set_xlim(ttcs[0], ttcs[-1])
    a2.set_xlabel("TTC (s)")
    a2.set_ylabel("P(contact)")
    a2.set_title("At 40 km/h: detectors differ only inside the band")
    a2.legend(loc="upper right")
    a2.text(0.98, 0.72, f"lines: serial bound; bands: down to the parallel bound\n"
            f"visible {pipe.t_visible * 1000:.0f} ms after emergence, tracker lag {pipe.relevance * 1000:.0f} ms\n"
            f"(calibrated); L = {LATENCY * 1000:.3f} ms; 2-of-3, independent frames\n(illustrative recalls)",
            transform=a2.transAxes, ha="right", va="top", fontsize=8, color=P.MUTED)
    P.save(fig, out / "03_decision_budget.png",
           (["speed_kmh", "ttc_s", "delta_star_s", "budget_frames", "regime", "p_contact_perfect",
             "p_contact_splicev_like", "p_contact_yolo26s_like"], rows))
    design = {f"{v:.0f}km/h TTC {t}": th.regime_point(th.crossing_family(v, t), braking, RECALLS, pipe).regime
              for v, t in DESIGN}
    return {"t_visible_s": pipe.t_visible, "tracker_lag_s": pipe.relevance,
            "critical_cells_share": float((regime == 1).mean()),
            "largest_difference_40kmh": float(diff[jm]), "at_ttc_s": float(ttcs[jm]), **design}


if __name__ == "__main__":
    _common.run(main, __doc__)
