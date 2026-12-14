"""08 - How many paired episodes does a comparison need?

Paired design: both detectors run the same episodes (scenario, seed, camera phase); only the
detector differs.  Two questions decide the campaign size:

(a) binary outcome (contact): pairs needed by the exact McNemar test (two-sided alpha 0.05,
    power 0.8) against the difference in contact probability, for outcome correlations
    phi = 0, 0.3, 0.6 between the two detectors on the same episode.  Pairing pays: the more
    the outcomes agree, the fewer discordant pairs carry the noise;
(b) continuous outcome (decision delay or first reliable detection): smallest mean paired
    difference resolvable with n pairs (one-sided alpha 0.05, power 0.8) for three spreads of
    the paired differences.  The manuscript's latency saving (0.297 ms) is far below anything a
    vehicle campaign resolves -- it is a device-boundary quantity, measured by traces.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np

import _common
from splicev_hil import plotting as P
from splicev_hil.evaluation import power as pw

P_REF = 0.40          # contact probability of the weaker detector in a critical cell (cf. example 05)


def main(out: Path, quick: bool = False) -> Dict[str, Any]:
    plt = P.use()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.1))
    deltas = np.linspace(0.06, 0.34, 8 if quick else 15)
    rows = []
    for phi, c in ((0.0, P.SERIES[0]), (0.3, P.SERIES[2]), (0.6, P.SERIES[3])):
        ns = []
        for d in deltas:
            try:
                p10, p01 = pw.discordant_probabilities(P_REF, P_REF - d, phi)
            except ValueError:
                ns.append(np.nan)
                continue
            n = pw.pairs_for_mcnemar(p10, p01, power=0.8)["n_pairs"]
            ns.append(n)
            rows.append([phi, float(d), n])
        a1.plot(deltas, ns, "o-", color=c, ms=3.5, label=f"outcome correlation φ = {phi:.1f}")
        k = int(np.flatnonzero(np.isfinite(ns))[-1])
        P.label_end(a1, deltas[k], ns[k], f"φ = {phi:.1f}", dx=5, fontsize=8)
    a1.axhline(40, color=P.MUTED, lw=0.8, ls=(0, (2, 2)))
    P.label_end(a1, deltas[0], 40, "40 pairs (example 05)", dx=0, dy=6, fontsize=8)
    a1.set_yscale("log")
    a1.set_xlim(deltas[0] - 0.01, deltas[-1] + 0.05)
    a1.set_xlabel(f"difference in contact probability (weaker detector at {P_REF:.2f})")
    a1.set_ylabel("paired episodes for power 0.8 (log)")
    a1.set_title("(a) Contact: exact McNemar sample size")
    a1.legend(loc="upper right")
    # (b) detectable mean difference
    n = np.arange(5, 401)
    for sd, c in ((0.020, P.SERIES[0]), (0.050, P.SERIES[2]), (0.100, P.SERIES[3])):
        mde = np.array([pw.detectable_difference(int(k), sd) for k in n]) * 1000
        a2.plot(n, mde, color=c, label=f"spread of paired differences σ = {sd * 1000:.0f} ms")
        P.label_end(a2, n[-1], mde[-1], f"σ = {sd * 1000:.0f} ms", dx=4, fontsize=8)
    for y, name in ((1000 / 30, "one camera frame (33 ms)"), (72.5, "confirmation gain, example 04 (72 ms)"),
                    (0.297, "split latency saving (0.297 ms)")):
        a2.axhline(y, color=P.INK2, lw=0.8, ls=(0, (2, 2)))
        P.label_end(a2, n[0], y, name, dx=2, dy=6, fontsize=8)
    a2.legend(loc="lower right", fontsize=8)
    a2.set_yscale("log")
    a2.set_ylim(0.1, 300)
    a2.set_xlim(0, 460)
    a2.set_xlabel("paired episodes")
    a2.set_ylabel("smallest resolvable mean difference (ms, log)")
    a2.set_title("(b) Delay: what a campaign can resolve")
    P.save(fig, out / "08_power.png", (["phi", "contact_difference", "pairs_needed"], rows))
    ind = pw.discordant_probabilities(P_REF, P_REF - 0.2, 0.0)
    cor = pw.discordant_probabilities(P_REF, P_REF - 0.2, 0.6)
    return {"pairs_for_0.20_independent": pw.pairs_for_mcnemar(*ind)["n_pairs"],
            "pairs_for_0.20_phi0.6": pw.pairs_for_mcnemar(*cor)["n_pairs"],
            "mde_ms_100_pairs_sd50": pw.detectable_difference(100, 0.05) * 1000,
            "pairs_to_resolve_0.297ms_sd20": pw.paired_n(0.297e-3, 0.020)}


if __name__ == "__main__":
    _common.run(main, __doc__)
