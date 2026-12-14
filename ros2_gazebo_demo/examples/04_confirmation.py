"""04 - From per-frame recall to decision delay: the confirmation arithmetic.

The tracker confirms a pedestrian when 2 of the last 3 processed frames detect it.  The exact
distribution of the confirmation frame ``J`` (``theory.confirmation_pmf``) turns a per-frame
recall ``p`` into a delay, and the delay into metres at the ego's speed (``v J T``).

(a) ``P(J = j)`` for the two illustrative recalls and a perfect detector;
(b) the mean confirmation delay against recall, independent and correlated frames (lag-1
    correlation ``rho``): correlation makes misses come in runs;
(c) what each effect is worth in stopping margin at 40 km/h -- the manuscript's latency saving
    of the split (0.297 ms), one control tick, one camera frame, and the confirmation gain of
    the higher recall.  A dot plot on a log axis: the effects span three orders of magnitude.

The recalls ``p = 1 - MR`` (heavy occlusion, YOLO26-S 62.3 %, SPLICE-V 51.1 %) assume
independent frames at the log-average operating point -- an illustration, not a measurement.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np

import _common
from splicev_hil import plotting as P
from splicev_hil import theory as th

P_REF, P_TEST = th.recall_from_miss_rate(62.3), th.recall_from_miss_rate(51.1)
V40 = 40.0 / 3.6


def main(out: Path, quick: bool = False) -> Dict[str, Any]:
    T = _common.FRAME_PERIOD
    horizon = 200
    pmfs = {name: th.confirmation_pmf(p, 2, 3, 0.0, horizon) for name, p in
            (("YOLO26-S-like", P_REF), ("SPLICE-V-like", P_TEST), ("perfect", 1.0))}
    stats = {k: th.pmf_summary(v, T) for k, v in pmfs.items()}
    gain_s = stats["YOLO26-S-like"]["mean_s"] - stats["SPLICE-V-like"]["mean_s"]

    plt = P.use()
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12.6, 3.9), gridspec_kw={"width_ratios": [1.0, 1.0, 1.15]})
    # (a) distribution of the confirmation frame
    j = np.arange(0, 21)
    for name, c in (("perfect", P.ROLE["perfect"]), ("SPLICE-V-like", P.ROLE["splicev"]),
                    ("YOLO26-S-like", P.ROLE["reference"])):
        a1.plot(j, pmfs[name][: j.size], "o-", color=c, ms=4, lw=1.2,
                label=f"{name}" + ("" if name == "perfect" else f", p = {P_TEST if 'SPLICE' in name else P_REF:.3f}"))
    for name in ("SPLICE-V-like", "YOLO26-S-like"):
        m = stats[name]["mean_frames"]
        a1.axvline(m, color=P.ROLE["splicev" if "SPLICE" in name else "reference"], lw=0.8, ls=(0, (2, 2)))
    P.label_end(a1, stats["SPLICE-V-like"]["mean_frames"], 0.42, "means", dx=4, fontsize=8)
    a1.set_xlabel("confirmation frame J (frames after the first visible capture)")
    a1.set_ylabel("P(J = j)")
    a1.set_ylim(0, 1.05)
    a1.set_title("(a) When does 2-of-3 confirm?")
    a1.legend(loc="upper right")
    # (b) mean delay against recall
    ps = np.linspace(0.12 if quick else 0.1, 1.0, 19 if quick else 46)
    for rho, c in ((0.0, P.SERIES[0]), (0.3, P.SERIES[2]), (0.6, P.SERIES[3])):
        means = [th.pmf_summary(th.confirmation_pmf(p, 2, 3, rho, horizon), T)["mean_s"] * 1000 for p in ps]
        a2.plot(ps, means, color=c, label=f"frame correlation ρ = {rho:.1f}")
    for p, name in ((P_REF, "YOLO26-S-like"), (P_TEST, "SPLICE-V-like")):
        y = stats[name]["mean_s"] * 1000
        a2.plot(p, y, "o", color=P.ROLE["reference" if "YOLO" in name else "splicev"], ms=7, mec=P.SURFACE, mew=1.2,
                zorder=5)
        P.label_end(a2, p, y, f"{name}\n{y:.0f} ms", dx=7, dy=6, va="bottom", fontsize=8)
    a2.set_yscale("log")
    a2.set_xlabel("per-frame recall p")
    a2.set_ylabel("mean confirmation delay J·T (ms, log)")
    a2.set_title(f"(b) Recall to delay: Δ = {gain_s * 1000:.0f} ms")
    a2.legend(loc="upper right")
    # (c) what each effect is worth at 40 km/h
    effects = [("split latency saving\n(0.297 ms, manuscript)", 0.297e-3),
               ("one control tick (20 ms)", 0.020),
               ("one camera frame (33.3 ms)", T),
               ("confirmation gain\n(recall 0.377 -> 0.489)", gain_s)]
    ys = np.arange(len(effects))[::-1]
    for y, (name, dt) in zip(ys, effects):
        m = V40 * dt
        a3.plot([1e-3, m], [y, y], color=GRIDLINE, lw=1.0, zorder=1)
        a3.plot(m, y, "o", color=P.SERIES[1] if "confirmation" in name else P.SERIES[0], ms=8, zorder=3)
        P.label_end(a3, m, y, f"{100 * m:.1f} cm" if m >= 0.01 else f"{1000 * m:.1f} mm", dx=8, fontsize=8.5,
                    color=P.INK)
    a3.set_yticks(ys)
    a3.set_yticklabels([e[0] for e in effects])
    a3.set_xscale("log")
    a3.set_xlim(1e-3, 3.0)
    a3.set_xlabel("stopping margin at 40 km/h (m, log)")
    a3.set_title("(c) What each effect is worth")
    a3.grid(axis="y", visible=False)
    P.save(fig, out / "04_confirmation.png",
           (["j", "pmf_perfect", "pmf_splicev_like", "pmf_yolo26s_like"],
            [[int(k), float(pmfs["perfect"][k]), float(pmfs["SPLICE-V-like"][k]), float(pmfs["YOLO26-S-like"][k])]
             for k in range(40)]))
    return {"p_yolo26s_like": P_REF, "p_splicev_like": P_TEST,
            "mean_frames_yolo26s_like": stats["YOLO26-S-like"]["mean_frames"],
            "mean_frames_splicev_like": stats["SPLICE-V-like"]["mean_frames"],
            "p90_frames_yolo26s_like": stats["YOLO26-S-like"]["p90_frames"],
            "p90_frames_splicev_like": stats["SPLICE-V-like"]["p90_frames"],
            "confirmation_gain_ms": gain_s * 1000, "confirmation_gain_m_at_40": V40 * gain_s,
            "latency_saving_m_at_40": V40 * 0.297e-3}


GRIDLINE = P.GRID

if __name__ == "__main__":
    _common.run(main, __doc__)
