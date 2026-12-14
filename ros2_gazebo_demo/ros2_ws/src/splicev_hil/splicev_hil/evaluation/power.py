"""Planning the paired comparisons: power, sample sizes and equivalence (numpy only).

The experiment compares detectors on *paired* episodes (same scenario, seed and phase; only the
detector differs), so the tests are paired:

* binary outcomes (contact, missed hazard) -- exact McNemar test on the discordant pairs;
* continuous outcomes (first reliable detection time, minimum separation, latency) -- paired
  mean difference with a bootstrap interval, one-sided for non-inferiority, two one-sided
  tests (TOST) for equivalence.

This module answers the design question *before* running: how many paired episodes resolve a
given difference, and what difference a given campaign can resolve.

Everything is exact (binomial sums) or stated as an approximation; normal quantiles come from
the standard library.
"""
from __future__ import annotations

import math
from statistics import NormalDist
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

_N = NormalDist()


def norm_cdf(x: float) -> float:
    return _N.cdf(x)


def norm_ppf(p: float) -> float:
    """Inverse of the standard normal distribution function (``statistics.NormalDist``)."""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    return _N.inv_cdf(p)


# =========================================================================== binary outcomes

def discordant_probabilities(p_a: float, p_b: float, phi: float = 0.0) -> Tuple[float, float]:
    """``(p10, p01)`` of paired binary outcomes with marginals ``p_a``, ``p_b`` and correlation
    ``phi`` (``p10``: a positive, b negative).  Pairing on the scenario and phase makes outcomes
    positively correlated, which removes concordant noise: higher ``phi``, fewer pairs."""
    s = math.sqrt(p_a * (1 - p_a) * p_b * (1 - p_b))
    p11 = p_a * p_b + phi * s
    lo, hi = max(0.0, p_a + p_b - 1.0), min(p_a, p_b)
    if not (lo - 1e-12 <= p11 <= hi + 1e-12):
        raise ValueError("phi outside the range these marginals allow")
    p11 = min(max(p11, lo), hi)
    return p_a - p11, p_b - p11


_LOGFACT = np.zeros(1)


def _logfact(n: int) -> np.ndarray:
    global _LOGFACT
    if _LOGFACT.size <= n:
        _LOGFACT = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, max(n, 2 * _LOGFACT.size) + 1)))])
    return _LOGFACT


def _binom_pmf(m: int, q: float) -> np.ndarray:
    lf = _logfact(m)
    k = np.arange(m + 1)
    logc = lf[m] - lf[k] - lf[m - k]
    with np.errstate(divide="ignore", invalid="ignore"):
        tk = np.where(k > 0, k * (math.log(q) if q > 0 else -np.inf), 0.0)
        tm = np.where(m - k > 0, (m - k) * (math.log1p(-q) if q < 1 else -np.inf), 0.0)
    return np.exp(logc + tk + tm)


def _mcnemar_critical(m: int, alpha: float) -> int:
    """Largest ``k`` with two-sided exact p ``2 P(Bin(m, 1/2) <= k) <= alpha`` (-1: none)."""
    if m == 0:
        return -1
    cdf = np.cumsum(_binom_pmf(m, 0.5))
    ok = np.flatnonzero(2.0 * cdf <= alpha + 1e-15)
    return int(ok[-1]) if ok.size else -1


def mcnemar_power(n_pairs: int, p10: float, p01: float, alpha: float = 0.05) -> float:
    """Exact power of the two-sided exact (conditional) McNemar test with ``n_pairs`` pairs.

    ``M ~ Bin(n, p10 + p01)`` discordant pairs; given ``m``, ``B01 ~ Bin(m, p01 / (p10 + p01))``;
    the test rejects when ``min(B01, m - B01) <= k_c(m)``."""
    pd = p10 + p01
    if pd <= 0 or n_pairs <= 0:
        return 0.0
    q = p01 / pd
    pm = _binom_pmf(n_pairs, min(pd, 1.0))
    support = np.flatnonzero(pm > 1e-13)
    power = 0.0
    for m in support:
        m = int(m)
        kc = _mcnemar_critical(m, alpha)
        if kc < 0:
            continue
        pb = _binom_pmf(m, q)
        power += pm[m] * min(1.0, float(pb[: kc + 1].sum() + pb[m - kc:].sum()))
    return float(power)


def pairs_for_mcnemar(p10: float, p01: float, power: float = 0.8, alpha: float = 0.05,
                      n_max: int = 20000) -> Dict[str, float]:
    """Smallest number of pairs whose exact power reaches ``power`` (the exact power is a
    saw-tooth in ``n``; the normal approximation of Connor (1987) seeds the search)."""
    pd, delta = p10 + p01, abs(p01 - p10)
    if delta <= 0:
        return {"n_pairs": math.inf, "n_normal": math.inf, "power": 0.0}
    za, zb = norm_ppf(1 - alpha / 2), norm_ppf(power)
    n_norm = ((za * math.sqrt(pd) + zb * math.sqrt(max(pd - delta ** 2, 0.0))) / delta) ** 2
    start = max(2, int(0.6 * n_norm))
    n = start
    while n <= n_max:
        pw = mcnemar_power(n, p10, p01, alpha)
        if pw >= power:
            # step back in case the seed overshot
            while n > 2 and mcnemar_power(n - 1, p10, p01, alpha) >= power:
                n -= 1
            return {"n_pairs": n, "n_normal": n_norm, "power": mcnemar_power(n, p10, p01, alpha)}
        n += max(1, n // 50)
    return {"n_pairs": math.inf, "n_normal": n_norm, "power": float("nan")}


# =========================================================================== continuous outcomes

def paired_n(delta: float, sd_diff: float, power: float = 0.8, alpha: float = 0.05, sided: int = 1) -> float:
    """Pairs needed to detect a mean paired difference ``delta`` (normal approximation)::

        n = ((z_{1 - alpha / sided} + z_{power}) sd_d / delta)^2

    A t-based design needs one or two pairs more for n below about 30."""
    if delta == 0:
        return math.inf
    za = norm_ppf(1 - alpha / sided)
    zb = norm_ppf(power)
    return ((za + zb) * sd_diff / abs(delta)) ** 2


def detectable_difference(n_pairs: int, sd_diff: float, power: float = 0.8, alpha: float = 0.05,
                          sided: int = 1) -> float:
    """Smallest mean paired difference resolvable with ``n_pairs`` (inverse of :func:`paired_n`)."""
    return (norm_ppf(1 - alpha / sided) + norm_ppf(power)) * sd_diff / math.sqrt(n_pairs)


def tost_bootstrap(a: Sequence[Optional[float]], b: Sequence[Optional[float]], margin: float, alpha: float = 0.05,
                   n_boot: int = 10000, seed: int = 0) -> Dict[str, float]:
    """Two one-sided tests for paired equivalence of ``b - a`` within ``(-margin, margin)``:
    equivalent when the bootstrap ``1 - 2 alpha`` interval lies inside the margin."""
    pa = np.array([np.nan if x is None else float(x) for x in a])
    pb = np.array([np.nan if x is None else float(x) for x in b])
    ok = np.isfinite(pa) & np.isfinite(pb)
    d = pb[ok] - pa[ok]
    if d.size == 0:
        return {"n": 0, "mean": math.nan, "lo": math.nan, "hi": math.nan, "equivalent": False}
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha, 100 * (1 - alpha)])
    return {"n": int(d.size), "mean": float(d.mean()), "lo": float(lo), "hi": float(hi),
            "equivalent": bool(-margin < lo and hi < margin)}
