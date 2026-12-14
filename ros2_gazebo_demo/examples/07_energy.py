"""07 - Energy per frame: the idle floor, and how thin the 5 % non-inferiority margin is.

``E(R) = 1000 P_idle / R + E_dyn`` (mJ per frame at R frames/s) with the manuscript's values:
P_idle = 7 W, E_dyn = 21.09 mJ (SPLICE-V) and 20.45 mJ (native int8 on the same array).

(a) per-frame energy against the frame rate: at one camera (30 fr/s) idle power is 92 % of the
    energy of a frame; at nine cameras (270 fr/s) 55 %; the device's maximum rate is 1/A.
(b) the manuscript's energy margin (Table 6, test 7)
    ``M(R) = (E_test - E_ref) - 0.05 E_ref + 1000 dP_idle / R`` against an idle-power difference
    between the two bitstreams: ``M = -0.379 mJ`` assumes equal idle power and turns positive
    at +11.4 mW (30 fr/s) or +102 mW (270 fr/s) -- differences of the size of a power monitor's
    offset, so the idle power of each bitstream has to be measured, not assumed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np

import _common
from splicev_hil import plotting as P
from splicev_hil import theory as th

P_IDLE, E_TEST, E_REF, M_PAPER = 7.0, 21.09, 20.45, -0.379
KNEE = 400.2


def main(out: Path, quick: bool = False) -> Dict[str, Any]:
    plt = P.use()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.0))
    R = np.geomspace(5, KNEE, 200)
    for e, name, c in ((E_TEST, "SPLICE-V", P.ROLE["splicev"]), (E_REF, "native int8", P.ROLE["reference"])):
        a1.plot(R, th.energy_per_frame_mj(R, P_IDLE, e), color=c, label=f"{name}, E_dyn = {e} mJ")
    a1.axhline(E_TEST, color=P.MUTED, lw=0.8, ls=(0, (2, 2)))
    P.label_end(a1, 6, E_TEST, "dynamic energy alone", dx=0, dy=-7, fontsize=8)
    for r, name in ((30, "one camera"), (270, "nine cameras")):
        e = th.energy_per_frame_mj(r, P_IDLE, E_TEST)
        a1.plot(r, e, "o", color=P.ROLE["splicev"], ms=6, zorder=4)
        P.label_end(a1, r, e, f"{name}: {e:.2f} mJ\nidle share {100 * th.idle_share(r, P_IDLE, E_TEST):.0f} %",
                    dx=7, dy=4, va="bottom", fontsize=8)
    a1.axvline(KNEE, color=P.INK2, lw=0.8, ls=(0, (1, 2)))
    P.label_end(a1, KNEE, 600, "1/A = 400 fr/s", dx=-4, ha="right", fontsize=8)
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlabel("frames per second on one device (log)")
    a1.set_ylabel("energy per frame (mJ, log)")
    a1.set_title("(a) Idle power dominates the energy of a frame")
    a1.legend(loc="upper right")
    # (b) margin against an idle-power difference
    dp = np.linspace(-20, 160, 200)            # mW
    rows = []
    for r, c in ((30, P.SERIES[0]), (270, P.SERIES[1])):
        m = M_PAPER + dp / r
        a2.plot(dp, m, color=c, label=f"{r} fr/s")
        be = th.break_even_idle_w(r, M_PAPER) * 1e3
        a2.plot(be, 0, "o", color=c, ms=6, zorder=4)
        P.label_end(a2, be, 0, f"+{be:.1f} mW", dx=5, dy=-9, fontsize=8.5, color=P.INK)
        rows += [[r, float(x), float(y)] for x, y in zip(dp[::10], m[::10])]
    a2.axhline(0, color=P.BASELINE, lw=1.0)
    a2.axvline(0, color=P.MUTED, lw=0.7, ls=(0, (1, 2)))
    a2.plot(0, M_PAPER, "o", color=P.INK, ms=5, zorder=5)
    P.label_end(a2, 0, M_PAPER, f"manuscript: M = {M_PAPER} mJ\n(equal idle power assumed)", dx=6, dy=-4,
                va="top", fontsize=8)
    a2.text(150, 0.6, "M > 0: not within 5 %", ha="right", fontsize=8, color=P.INK2)
    a2.text(150, -0.62, "M < 0: within 5 % of native", ha="right", fontsize=8, color=P.INK2)
    a2.set_ylim(-0.8, 1.0)
    a2.set_xlabel("idle-power difference between the bitstreams (mW)")
    a2.set_ylabel("energy margin M (mJ per frame)")
    a2.set_title("(b) The margin vanishes at a few milliwatts")
    a2.legend(loc="upper left")
    P.save(fig, out / "07_energy.png", (["rate_fps", "idle_power_difference_mW", "margin_mJ"], rows))
    return {"E30_mJ": th.energy_per_frame_mj(30, P_IDLE, E_TEST), "E270_mJ": th.energy_per_frame_mj(270, P_IDLE, E_TEST),
            "idle_share_30": th.idle_share(30, P_IDLE, E_TEST), "idle_share_270": th.idle_share(270, P_IDLE, E_TEST),
            "margin_from_rounded_values_mJ": th.energy_margin_mj(30, E_TEST, E_REF),
            "break_even_30_mW": th.break_even_idle_w(30, M_PAPER) * 1e3,
            "break_even_270_mW": th.break_even_idle_w(270, M_PAPER) * 1e3}


if __name__ == "__main__":
    _common.run(main, __doc__)
