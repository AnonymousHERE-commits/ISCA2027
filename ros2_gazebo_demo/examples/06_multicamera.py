"""06 - Nine cameras on one device: aligned triggers queue, staggered triggers do not.

One VE2302 serves every camera of the vehicle with the deterministic array interval
A = 2.499 ms.  With nine cameras triggered together, the ninth result completes at 9 A = 22.5 ms
(67.5 % of the 33.3 ms frame period); staggering the triggers by T/9 gives every camera the
single-camera response A.  A shared 1 GbE uplink adds 9.83 ms of serialisation per 640x640 RGB
frame and saturates beyond three cameras -- the HIL link, not the device, is then the
bottleneck (the deployment camera interface is not a 1 GbE link).

(a) aligned triggers, device only;  (b) staggered triggers, device only;
(c) worst response against the number of cameras, with and without the 1 GbE uplink, up to
    each resource's capacity (utilisation 1).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np

import _common
from splicev_hil import plotting as P
from splicev_hil import theory as th
from splicev_hil.sim.kinematic import ONE_GBE_RGB640_MS

A = 2.499e-3
U = ONE_GBE_RGB640_MS * 1e-3


def main(out: Path, quick: bool = False) -> Dict[str, Any]:
    T = _common.FRAME_PERIOD
    n = 9
    plt = P.use()
    fig = plt.figure(figsize=(11.6, 4.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.05], height_ratios=[1, 1])
    for row, (phase, title) in enumerate((("aligned", "(a) Aligned triggers: the ninth waits 8 A"),
                                          ("staggered", "(b) Staggered by T/9: every camera gets A"))):
        ax = fig.add_subplot(gs[row, 0])
        cap = np.zeros(n) if phase == "aligned" else np.arange(n) * T / n
        resp = th.camera_responses(n, A, T, phase=phase)
        done = cap + resp
        for i in range(n):
            ax.barh(i, A * 1e3, left=(done[i] - A) * 1e3, height=0.7, color=P.SERIES[0], edgecolor=P.SURFACE, lw=0.8)
            if phase == "aligned" and done[i] - A > cap[i]:
                ax.barh(i, (done[i] - A - cap[i]) * 1e3, left=cap[i] * 1e3, height=0.18, color=P.MUTED, lw=0)
            ax.plot(cap[i] * 1e3, i, "|", color=P.INK, ms=7, mew=1.2)
        ax.axvline(T * 1e3, color=P.INK2, lw=0.8, ls=(0, (2, 2)))
        P.label_end(ax, T * 1e3, -1.0, "next frame", dx=-4, ha="right", fontsize=8)
        if phase == "aligned":
            P.label_end(ax, done[-1] * 1e3, n - 1, f"done at {done[-1] * 1e3:.1f} ms", dx=5, fontsize=8)
            P.label_end(ax, 0, -1.0, "| capture   ▬ waiting   ■ device (A = 2.499 ms)", dx=0, ha="left", fontsize=8)
        ax.set_yticks(range(n))
        ax.set_yticklabels([f"cam {i + 1}" for i in range(n)], fontsize=7)
        ax.set_ylim(n - 0.4, -1.5)
        ax.set_xlim(0, 35)
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
        if row == 1:
            ax.set_xlabel("time within one frame period (ms)")
    # (c) scaling
    ax = fig.add_subplot(gs[:, 1])
    ns = np.arange(1, 15)
    cases = [("device, aligned", dict(phase="aligned"), A, P.SERIES[0], "-"),
             ("device, staggered", dict(phase="staggered"), A, P.SERIES[0], (0, (3, 2))),
             ("+ 1 GbE uplink, aligned", dict(phase="aligned", uplink=U), U, P.SERIES[1], "-"),
             ("+ 1 GbE uplink, staggered", dict(phase="staggered", uplink=U), U, P.SERIES[1], (0, (3, 2)))]
    rows = []
    for name, kw, per, c, ls in cases:
        ok = [k for k in ns if th.utilization(k, per, T) <= 1.0]
        worst = [th.camera_responses(int(k), A, T, **kw).max() * 1e3 for k in ok]
        ax.plot(ok, worst, color=c, ls=ls, marker="o", ms=3.5, label=name)
        ax.plot(ok[-1], worst[-1], "o", color=c, ms=6)
        rows += [[name, int(k), w] for k, w in zip(ok, worst)]
    ax.axhline(T * 1e3, color=P.INK2, lw=0.8, ls=(0, (2, 2)))
    P.label_end(ax, 5.0, T * 1e3, "frame period 33.3 ms", dx=0, dy=-7, fontsize=8)
    ax.axvline(9, color=P.MUTED, lw=0.7, ls=(0, (1, 2)))
    P.label_end(ax, 9, 44.0, "nine cameras", dx=3, fontsize=8)
    P.label_end(ax, 3, 3 * U * 1e3 + A * 1e3, "1 GbE full\n(3 cameras)", dx=6, fontsize=8)
    ax.annotate("device full (T/A = 13.3)", xy=(13, 13 * A * 1e3), xytext=(9.6, 39.5), fontsize=8, color=P.INK2,
                arrowprops=dict(arrowstyle="-", color=P.MUTED, lw=0.7))
    ax.set_xlabel("cameras on one VE2302")
    ax.set_ylabel("worst capture-to-result time (ms)")
    ax.set_title("(c) Lines end where a resource is fully used")
    ax.set_xlim(0.5, 14.5)
    ax.set_ylim(0, 45)
    ax.legend(loc="upper left", fontsize=8, handlelength=3.0)
    P.save(fig, out / "06_multicamera.png", (["case", "cameras", "worst_ms"], rows))
    return {"aligned_9_ms": th.camera_responses(9, A, T).max() * 1e3,
            "aligned_9_share_of_period": th.camera_responses(9, A, T).max() / T,
            "staggered_9_ms": th.camera_responses(9, A, T, phase="staggered").max() * 1e3,
            "device_capacity_cameras": T / A, "gbe_capacity_cameras": T / U,
            "gbe_aligned_3_ms": th.camera_responses(3, A, T, uplink=U).max() * 1e3}


if __name__ == "__main__":
    _common.run(main, __doc__)
