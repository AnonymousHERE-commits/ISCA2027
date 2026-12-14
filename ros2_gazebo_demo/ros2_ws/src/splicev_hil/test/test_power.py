"""Exact McNemar power against simulation; sample-size formulas against their definitions."""
import math
from statistics import NormalDist

import numpy as np
import pytest

from splicev_hil.evaluation import power as pw
from splicev_hil.evaluation.statistics import mcnemar_exact


def test_normal_quantiles():
    for p in (1e-9, 0.025, 0.2, 0.5, 0.8, 0.975):
        assert pw.norm_ppf(p) == pytest.approx(NormalDist().inv_cdf(p), abs=1e-12)
        assert pw.norm_cdf(pw.norm_ppf(p)) == pytest.approx(p, rel=1e-9)
    assert pw.norm_ppf(0.0) == -math.inf and pw.norm_ppf(1.0) == math.inf


def test_discordant_probabilities():
    p10, p01 = pw.discordant_probabilities(0.6, 0.3)
    assert (p10, p01) == pytest.approx((0.6 * 0.7, 0.3 * 0.4))
    c10, c01 = pw.discordant_probabilities(0.6, 0.3, phi=0.5)
    assert c10 - c01 == pytest.approx(p10 - p01)          # the marginal difference is preserved
    assert c10 + c01 < p10 + p01                          # pairing removes discordance
    with pytest.raises(ValueError):
        pw.discordant_probabilities(0.9, 0.1, phi=0.9)


def test_mcnemar_critical_values():
    # n = 6 discordant pairs: 2 * P(Bin(6, 1/2) <= 0) = 0.03125 <= 0.05; <= 1 gives 0.21875
    assert pw._mcnemar_critical(6, 0.05) == 0
    assert pw._mcnemar_critical(5, 0.05) == -1         # five discordant pairs can never reject
    assert pw._mcnemar_critical(20, 0.05) == 5


def test_exact_power_matches_simulation():
    n, p10, p01 = 60, 0.08, 0.25
    rng = np.random.default_rng(0)
    rejections = 0
    trials = 4000
    for _ in range(trials):
        u = rng.random(n)
        a = u < p10                     # a positive, b negative
        b = (u >= p10) & (u < p10 + p01)
        rejections += mcnemar_exact(list(a), list(b))["p_value"] <= 0.05
    assert pw.mcnemar_power(n, p10, p01) == pytest.approx(rejections / trials, abs=0.025)


def test_pairs_for_mcnemar_reaches_the_target():
    r = pw.pairs_for_mcnemar(0.05, 0.15, power=0.8)
    assert r["power"] >= 0.8
    assert pw.mcnemar_power(r["n_pairs"] - 1, 0.05, 0.15) < 0.8
    assert 0.8 * r["n_normal"] < r["n_pairs"] < 1.3 * r["n_normal"]
    assert pw.pairs_for_mcnemar(0.1, 0.1)["n_pairs"] == math.inf


def test_paired_n_and_detectable_difference_are_inverse():
    n = pw.paired_n(0.03, 0.08, power=0.8, alpha=0.05, sided=1)
    assert n == pytest.approx(((1.6448536 + 0.8416212) * 0.08 / 0.03) ** 2, rel=1e-6)
    assert pw.detectable_difference(n, 0.08) == pytest.approx(0.03, rel=1e-9)


def test_tost_bootstrap():
    rng = np.random.default_rng(2)
    a = rng.normal(0.30, 0.05, 80)
    same = a + rng.normal(0.0, 0.01, 80)
    shifted = a + 0.05 + rng.normal(0.0, 0.01, 80)
    assert pw.tost_bootstrap(a, same, margin=0.01)["equivalent"]
    assert not pw.tost_bootstrap(a, shifted, margin=0.01)["equivalent"]
    assert pw.tost_bootstrap([None, 1.0], [2.0, None], margin=1.0)["n"] == 0
