# Statistics: how a comparison is decided

The experiment compares detectors on **paired episodes**: every comparator runs the same
scenario ids — geometry, seed, lighting and camera phase — under the same controller, so the
only difference within a pair is the detector. Every test below is paired. Implementations:
`splicev_hil/evaluation/statistics.py` (paired bootstrap, exact McNemar, Wilson, Holm) and
`splicev_hil/evaluation/power.py` (power, sample sizes, TOST); tests in
`ros2_ws/src/splicev_hil/test/test_power.py` and `test_evaluation.py`.

## 1. Unit, outcomes, families

* **Unit of analysis:** the scenario id (one episode per comparator and timing mode).
  Frames within an episode are not independent and are never the unit for an outcome test.
* **Primary outcomes** (per episode, `evaluation/events.py`): decision delay (reliable result
  available − first visible), minimum separation, contact.
* **Families:** H1 (heavy-occlusion cells: delay, separation), H1c (contact), H2 (latency
  equivalence), H3–H5 as in the [plan](08_experiment_plan.md#hypotheses-and-tests). Holm's step-down
  procedure controls the family-wise error within a family (`holm`, `holm_levels`).

## 2. Binary outcome: exact McNemar

For contact, only discordant pairs carry information. With $b_{01}$ pairs where only the test
detector stops and $b_{10}$ where only the reference stops, $m = b_{01} + b_{10}$, the exact
two-sided p-value is

$$p = \min\Big(1,\ 2 \sum_{i=0}^{\min(b_{01}, b_{10})} \binom{m}{i}\, 2^{-m}\Big).$$

Per-comparator contact rates carry Wilson intervals. In the kinematic validation
(`examples/05_closed_loop.py`, 40 pairs) the contact rates were 0.30 [0.18, 0.45] and
0.10 [0.04, 0.23]; all 8 discordant pairs favoured the higher recall, $p = 0.0078$.

## 3. Continuous outcomes: bootstrap, non-inferiority, equivalence

* **Paired bootstrap** of the mean difference (10,000 resamples of scenario ids, percentile
  interval; `paired_bootstrap`), reported with the number of pairs and of excluded pairs
  (an outcome missing in either arm excludes the pair, it is never imputed).
* **One-sided / non-inferiority**: bootstrap p-value of $\bar d \le \text{margin}$
  (`bootstrap_p_one_sided`), the margin declared before the run.
* **Equivalence (TOST)**: equivalent within $\pm\Delta$ when the $1 - 2\alpha$ bootstrap interval
  lies inside $(-\Delta, \Delta)$ (`tost_bootstrap`). H2 — "the latency difference between the
  device designs does not change outcomes" — is an equivalence claim and is tested this way, not
  by a non-significant difference.

## 4. Power and sample size

**Contact (exact).** With discordance probabilities $p_{10}, p_{01}$, the number of discordant
pairs is $M \sim \text{Bin}(n, p_{10} + p_{01})$ and, given $m$, $B_{01} \sim \text{Bin}(m, q)$
with $q = p_{01}/(p_{10} + p_{01})$. The exact power of the conditional test is

$$\text{power}(n) = \sum_{m} P(M = m)\, P\big(\min(B_{01}, m - B_{01}) \le k_c(m)\big),$$

where $k_c(m)$ is the largest count whose exact two-sided p-value is $\le \alpha$
(`mcnemar_power`; validated against simulation). `pairs_for_mcnemar` finds the smallest $n$
reaching the target, seeded by Connor's normal approximation. The marginal contact
probabilities alone do not fix $p_{10}, p_{01}$: the **outcome correlation** $\varphi$ within
pairs does (`discordant_probabilities`), and pairing on scenario and phase is what makes it
large.

**Delays and separations.** For a paired mean difference $\delta$ with spread $\sigma_d$ of the
differences,

$$n = \Big(\frac{(z_{1-\alpha} + z_{1-\beta})\,\sigma_d}{\delta}\Big)^2, \qquad
\delta_{\min}(n) = \frac{(z_{1-\alpha} + z_{1-\beta})\,\sigma_d}{\sqrt n}$$

(one-sided; `paired_n`, `detectable_difference`; a t-based design adds one or two pairs below
about 30).

![How many paired episodes](figures/examples/08_power.png)

| design question | answer (α = 0.05, power 0.8) |
|---|---|
| contact 0.40 vs 0.20, independent outcomes | 91 pairs |
| the same with outcome correlation φ = 0.6 | 39 pairs |
| smallest mean delay difference with 100 pairs, σ_d = 50 ms | 12.4 ms |

The Phase 5 grid has 180 scenarios per comparator and timing mode, five seeds per cell; the
seed count is fixed after Phase 3 has measured the per-frame recalls that set $p_{10}, p_{01}$
and $\sigma_d$ — the kinematic loop and these formulas are re-run with them first.

## 5. What the vehicle loop cannot resolve

The split's latency saving (0.297 ms) shifts every decision by 0.297 ms. Even with a spread of
paired delay differences as small as 20 ms, resolving it needs

$$n = \big((1.645 + 0.842)\cdot 20 / 0.297\big)^2 \approx 28{,}000 \ \text{pairs},$$

and its effect on separation is 3.3 mm at 40 km/h. It is a device-boundary quantity: the board
service measures it on the board's clock (`t_dev_start` → `t_dev_done`, B1/B2 distributions in
the [measurement boundaries](05_measurement_boundaries.md)) with run-to-run intervals, and the
vehicle loop re-applies it on the simulation clock.

## 6. Assumptions on the record

| assumption | where | status |
|---|---|---|
| per-frame recall $p = 1 - \text{MR}^{-2}$ (heavy), independent frames | examples 03–05, theory §4 | illustrative; replaced by measured per-frame recall (Phase 3) |
| constant recall once visible | example 05 | illustrative stand-in; the oracle profiles in `backends/oracle.py` make recall depend on visibility and height |
| decision delay between the parallel and serial combination | theory §5 | bracket validated on the kinematic loop; Gazebo episodes re-measure the tracker's timing |
| equal idle power of the bitstreams | manuscript Table 6, test 7 | not assumed here: H4 measures idle and dynamic power separately |

## 7. Reporting

`splicev-hil evaluate <runs>` writes `metrics.json` and `report.md` per run;
`splicev-hil compare <runs> --baseline <comparator>` pairs runs by scenario id and writes, per
comparator, the number of pairs and, per metric, both means, the mean difference with its 95 %
bootstrap interval and the excluded pairs; contact counts with Wilson intervals and the exact
McNemar test; reliable-detection counts with McNemar. One-sided and equivalence decisions over a
family use `bootstrap_p_one_sided`, `tost_bootstrap` and `holm` on those paired samples. Margins,
α and families are fixed in the experiment file before the campaign runs.
