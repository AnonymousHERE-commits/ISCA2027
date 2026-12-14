"""Paired statistics at the episode level.

The unit of replication of a driving experiment is the *episode* (scenario x seed), not the
frame: thousands of neighbouring frames of one episode are not thousands of independent
trials.  Comparators are therefore paired by ``scenario_id`` and compared with

* ``paired_bootstrap``  percentile bootstrap of the mean paired difference (10,000 replicates
  by default, as in the manuscript's image-paired plan), with one-sided bounds;
* ``mcnemar_exact``     exact test on discordant pairs of a binary outcome (e.g. collision);
* ``wilson``            score interval of a proportion;
* ``holm``              Holm step-down adjustment of a declared test family (manuscript
                        Sec. 4 uses Holm at 0.05 for its decision family).

Missing values (e.g. a pedestrian never reliably detected) are not imputed: such pairs are
excluded from the continuous comparison and counted, and the binary "detected at all" outcome
is tested separately with McNemar.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class PairedResult:
    n_pairs: int
    n_excluded: int
    mean_a: Optional[float]
    mean_b: Optional[float]
    mean_diff: Optional[float]          # b - a
    ci_low: Optional[float]
    ci_high: Optional[float]
    lower_one_sided: Optional[float]    # bound at level alpha (one-sided)
    upper_one_sided: Optional[float]
    alpha: float

    def to_dict(self):
        return self.__dict__.copy()


def paired_bootstrap(a: Sequence[Optional[float]], b: Sequence[Optional[float]], n_boot: int = 10000,
                     alpha: float = 0.05, seed: int = 0) -> PairedResult:
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    pa = np.array([np.nan if x is None else float(x) for x in a])
    pb = np.array([np.nan if x is None else float(x) for x in b])
    ok = np.isfinite(pa) & np.isfinite(pb)
    pa, pb = pa[ok], pb[ok]
    n = int(ok.sum())
    excluded = int((~ok).sum())
    if n == 0:
        return PairedResult(0, excluded, None, None, None, None, None, None, None, alpha)
    d = pb - pa
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return PairedResult(n, excluded, float(pa.mean()), float(pb.mean()), float(d.mean()), float(lo), float(hi),
                        float(np.percentile(boots, 100 * alpha)), float(np.percentile(boots, 100 * (1 - alpha))), alpha)


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> Dict[str, float]:
    """Two-sided exact McNemar test.  b01: a false & b true; b10: a true & b false."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    b01 = sum(1 for x, y in zip(a, b) if (not x) and y)
    b10 = sum(1 for x, y in zip(a, b) if x and not y)
    m = b01 + b10
    if m == 0:
        p = 1.0
    else:
        k = min(b01, b10)
        tail = sum(math.comb(m, i) for i in range(0, k + 1)) / 2 ** m
        p = min(1.0, 2.0 * tail)
    return {"b01": b01, "b10": b10, "discordant": m, "p_value": p}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> Tuple[Optional[float], Optional[float]]:
    if n == 0:
        return (None, None)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def holm(p_values: Dict[str, float], alpha: float = 0.05) -> Dict[str, Dict[str, float]]:
    """Holm step-down: returns per test the adjusted level and the rejection decision."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    still = True
    for i, (name, p) in enumerate(items):
        level = alpha / (m - i)
        reject = still and p <= level
        if not reject:
            still = False
        out[name] = {"p_value": p, "level": level, "reject": reject}
    return out


def holm_levels(names: Sequence[str], p_order: Optional[Sequence[str]] = None, alpha: float = 0.05) -> Dict[str, float]:
    """Holm levels for one-sided interval decisions (most significant first)."""
    order = list(p_order or names)
    m = len(order)
    return {name: alpha / (m - i) for i, name in enumerate(order)}


def bootstrap_p_one_sided(a: Sequence[Optional[float]], b: Sequence[Optional[float]], margin: float = 0.0,
                          direction: str = "greater", n_boot: int = 10000, seed: int = 0) -> Optional[float]:
    """Bootstrap p-value for H1: mean(b - a) > -margin ('greater') or < +margin ('less')."""
    pa = np.array([np.nan if x is None else float(x) for x in a])
    pb = np.array([np.nan if x is None else float(x) for x in b])
    ok = np.isfinite(pa) & np.isfinite(pb)
    d = (pb - pa)[ok]
    if d.size == 0:
        return None
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    if direction == "greater":
        return float(np.mean(boots <= -margin))
    return float(np.mean(boots >= margin))
