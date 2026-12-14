# Theory: from a detector to a stop

Closed-form models, or exact small programs, for every link of the chain
detector → decision delay → stopping margin → outcome, with the controller's own parameters.
Implementation: `ros2_ws/src/splicev_hil/splicev_hil/theory.py`; checks:
`ros2_ws/src/splicev_hil/test/test_theory.py` (integration, Monte Carlo, the manuscript's
numbers, the kinematic closed loop). Nothing here is a measurement.

| symbol | meaning | value in this repository |
|---|---|---|
| $v$ | ego speed before braking | 40 km/h = 11.11 m/s (reference case) |
| $a$, $j$ | maximum deceleration and jerk of the controller | 8 m/s², 30 m/s³ (`configs/controller.yaml`) |
| $\tau$ | first-order lag of the speed loop | 0.15 s (kinematic simulator) |
| $T$, $t_c$ | frame period, control period | 1/30 s, 1/50 s |
| $r$ | pedestrian radius | 0.25 m |
| $k$-of-$n$ | tracker confirmation | 2 of the last 3 processed frames |

## 1. Braking

The controller raises the commanded deceleration at jerk $j$ up to $a$, integrates it into a
speed command, and the vehicle follows the command with the lag $\tau$. For $v > a^2/(2j)$ the
command covers

$$d_{\text{cmd}}(v) = \frac{v^2}{2a} + \frac{v\,a}{2j} - \frac{a^3}{24\,j^2},$$

and the lag adds exactly $\tau v$: for $\dot v = (v_{\text{cmd}} - v)/\tau$,
$\int_0^\infty (v - v_{\text{cmd}})\,dt = \tau\,(v(0) - v(\infty)) = \tau v$ whatever the
command's shape. Hence

$$d(v) = \frac{v^2}{2a} + \frac{v\,a}{2j} - \frac{a^3}{24\,j^2} + \tau v .$$

| speed | $v^2/2a$ | ramp $va/2j - a^3/24j^2$ | lag $\tau v$ | $d(v)$ | 50 Hz discrete law |
|---|---|---|---|---|---|
| 30 km/h | 4.34 m | 1.09 m | 1.25 m | 6.68 m | 6.51 m |
| 40 km/h | 7.72 m | 1.46 m | 1.67 m | 10.84 m | 10.62 m |
| 50 km/h | 12.06 m | 1.83 m | 2.08 m | 15.97 m | 15.69 m |

The discrete controller updates the command at each 20 ms tick and starts braking within the
onset tick, so it stops about $v\,t_c$ shorter (`BrakingModel(control_hz=50)` sums the held
command exactly). The vehicle's own deceleration never exceeds the command's, so the
simulator's 9 m/s² limit is never reached.

## 2. The decision budget

At emergence ($t = 0$) the ego front is $v\,\text{TTC}$ from the pedestrian's centreline. If
braking starts $\delta$ later, the ego travels $v\delta + d(v)$ and stops before the pedestrian
iff $v\delta + d(v) \le v\,\text{TTC} - r$. The **critical delay** is

$$\delta^\ast = \text{TTC} - \frac{r + d(v)}{v},$$

and the stopping margin is linear in the delay,

$$m(\delta) = v\,(\delta^\ast - \delta) \qquad\Rightarrow\qquad \frac{\partial m}{\partial \delta} = -v
\;\;(11.1\ \text{mm per ms at 40 km/h}).$$

**The pedestrian leaves.** In the occluded-crossing family the pedestrian walks across at
1.4 m/s and occupies the band swept by the ego ($|y - y_{\text{ego}}| \le w/2 + r$) only from
$t_{\text{in}} = 0.75$ s to $t_{\text{out}} = 2.39$ s after emergence. Contact needs the front at
the pedestrian while it is in the band, so in general

$$\text{contact} \iff x_{\text{front}}\!\big(\min(t_{\text{out}},\, t_{\text{stop}});\ \delta\big) \ge v\,\text{TTC} - r ,$$

which `theory.critical_delay` solves by bisection on the integrated braking profile. It equals
the closed form while the stop ends before $t_{\text{out}}$ and grows beyond it otherwise
(40 km/h, TTC 2.0 s: 1.002 s closed form, 1.050 s exact). A crossing with
$\text{TTC} > t_{\text{out}} + r/v$ is passed behind the pedestrian even without braking.

![Anatomy of the occluded crossing](figures/examples/02_scenario_anatomy.png)

**A crowd.** In the `crowd_crossing` family several hazard pedestrians cross in lanes $x_j$
(the group from the near side, a counter-flow from the far side), each on its own distance
trigger. On the clock of the first emergence (pedestrian 1, $t = 0$, ego front at $x_0$),
pedestrian $j$ is a crossing of its own: $\text{TTC}_j = (x_j - x_0)/v$ and band times
$t_{\text{in},j}, t_{\text{out},j}$ shifted by its start. The ego front position
$x_{\text{front}}(t;\delta)$ is non-decreasing in $\delta$ at every $t$, so each pedestrian's
contact set is an interval $(\delta^\ast_j, \infty)$ and the first contact as the delay grows is
with the smallest one:

$$\delta^\ast_{\text{crowd}} = \min_j \delta^\ast_j \;\le\; \delta^\ast_1 .$$

`theory.critical_delay_hazards` returns it and the pedestrian that sets it. In the shipped crowd
worlds that is a member of the group in a nearer lane who emerges after pedestrian 1, not the
first to emerge: in `crowd_intertwined` (30 km/h, TTC 2.0 s to pedestrian 1) $\delta^\ast_1$ =
1257 ms but $\delta^\ast_{\text{crowd}}$ = 538 ms; in `crowd_dusk_dense` (40 km/h, TTC 1.8 s),
828 ms against 174 ms. A brute-force search over every pedestrian's track and the ego rectangle
finds the first contact 0–14 ms later than the theory (the band is a rectangle, the conservative
side).

![Crowded crossings](figures/examples/10_crowded_scenes.png)

## 3. Visibility

A pedestrian emerging behind a tall occluder becomes visible as the line of sight past the
occluder's corner sweeps over it. `theory.visible_fraction` computes the uncovered share of the
target's angular extent in the top view; `theory.emergence` follows it in time for a
scenario. The kinematic simulator's raster gives the same onset to within a frame
(`sim.kinematic.detectable_onset`, the input $t_{\text{vis}}$ below). Visible boxes are the
bounding boxes of visible pixels, so feet seen under a van's clearance can make a mostly hidden
pedestrian's *visible box* almost as large as the full one — the reason the evaluation stratifies
by visible-pixel share, not box ratio.

## 4. Confirmation

Let $D_t \in \{0, 1\}$ be the detection of the pedestrian in the $t$-th frame after the first
visible capture, with recall $p_t$. The tracker confirms at

$$J = \min\{\, t : \textstyle\sum_{s=t-n+1}^{t} D_s \ge k \,\}.$$

`theory.confirmation_pmf` computes $P(J = j)$ exactly by a dynamic program over the last $n-1$
outcomes (at most $2^{n-1}$ states), for independent frames or a Markov chain with lag-1
correlation $\rho$:

$$P(D_t = 1 \mid D_{t-1} = 1) = p + \rho(1 - p), \qquad P(D_t = 1 \mid D_{t-1} = 0) = p(1 - \rho).$$

Closed cases check it: a perfect detector confirms 2-of-3 at $J = 1$; independent 2-of-3 gives
$P(J{=}1) = p^2$ and $P(J{=}2) = 2p^2(1-p)$; 1-of-1 is geometric. Monte Carlo agrees to 0.015 in
the CDF for constant, time-varying and correlated recall.

| per-frame recall | mean $J$ | 90th percentile | mean $JT$ |
|---|---|---|---|
| 1.0 (perfect) | 1.00 | 1 | 33 ms |
| 0.489 (SPLICE-V-like) | 3.81 | 8 | 127 ms |
| 0.377 (YOLO26-S-like) | 5.99 | 13 | 200 ms |

The recalls are the complements of the manuscript's heavy-occlusion log-average miss rates,
$p = 1 - \text{MR}^{-2}$ (62.3 % and 51.1 %): an **illustrative bridge** that assumes frames are
independent draws at the log-average operating point. The hardware-in-the-loop runs measure the
per-frame recall on rendered frames instead.

## 5. The decision delay

The brake needs the detector's confirmation *and* the fixed tracker's verdict that the confirmed
pedestrian is heading into the path (a velocity estimate and a corridor test). Write
$\varphi \sim U[0, T)$ for the camera phase, $L$ for the capture-to-result latency and
$U \sim U[0, t_c)$ for the wait for the control tick. Two combinations bracket the closed loop
(`theory.Pipeline`):

$$\delta_{\parallel} = \max\big(t_{\text{vis}} + \varphi + JT,\ t_{\text{rel}}\big) + L + U
\qquad\text{(the verdict needs time only: lower bound)}$$

$$\delta_{\text{s}} = t_{\text{vis}} + \varphi + JT + \ell + L + U
\qquad\text{(the verdict needs a fixed lag after confirmation: upper bound)}$$

Sparse detections still carry velocity information, so a detector that misses frames lies
between the two. Both are calibrated on the *same* perfect-detector episodes (which fix
$t_{\text{rel}}$ or $\ell$; $t_{\text{vis}}$ comes from the scene), so the bracket has no free
parameter for the detectors being compared. `Pipeline.delay_cdf` integrates the phase, the
confirmation distribution and the tick exactly (quadrature over $U$), and

$$P(\text{contact}) = P(\delta > \delta^\ast) = 1 - F_\delta(\delta^\ast).$$

**Validation** (`examples/05_closed_loop.py`, 40 paired kinematic episodes at 40 km/h,
TTC 1.35 s, constant recall 0.377 and 0.489 once visible): simulated contact rates 0.30 and
0.10 fall inside the brackets [0.17, 0.44] and [0.05, 0.25]; the simulated delay distributions
lie inside the bands; and every episode's minimum separation sits on the full-braking margin
line of §2.

![Kinematic closed loop against the theory](figures/examples/05_closed_loop.png)

The same experiment exposed a property of the controller that the model makes explicit: with a
sliding 2-of-3 window, a detector with modest recall *un*-confirmed the pedestrian at every
second miss, and the controller relaxed to its holding deceleration — every episode of both
detectors ended in contact. Confirmation is now latched until the track is deleted and braking is
held at the reached deceleration through dropouts (`tracking/tracker.py`,
`control/longitudinal.py`, `test_dropouts.py`).

## 6. Regimes

With the pipeline calibrated, every (speed, TTC) cell falls in one regime:

| regime | rule | meaning |
|---|---|---|
| infeasible | $P_{\text{perfect}}(\text{contact}) \ge 0.5$ | no detector can stop |
| critical | otherwise, and $P_{\text{weakest}}(\text{contact}) > 0.01$ | detectors can differ |
| slack | $P_{\text{weakest}}(\text{contact}) \le 0.01$ | every detector stops |

The budget contours count the frames between the pipeline's floor and $\delta^\ast$:
$(\delta^\ast - \text{floor} - L)/T$. See [the regime map](figures/examples/03_decision_budget.png)
and the table in [the core idea](01_core_idea.md#3-when-does-it-make-sense-three-regimes).

## 7. What a millisecond and a frame are worth

$$\Delta m = v\,\Delta L, \qquad P(\text{onset moves one tick}) = \frac{\Delta L}{t_c}, \qquad
\Delta m_{\text{frame}} = vT .$$

At 40 km/h: the split's latency saving (0.297 ms) is 3.3 mm and moves the onset by a tick with
probability 1.5 %; one tick is 22 cm, one frame 37 cm, the illustrative confirmation gain
(72 ms) 81 cm.

## 8. Several cameras on one device

With deterministic service $A$ (2.499 ms), $N$ cameras and an idle device at the start of a
period:

$$r_i^{\text{aligned}} = (i+1)\,A, \qquad r_i^{\text{staggered}} = A \quad (A \le T/N),$$

and with a shared uplink of serialisation $U$ per frame (1 GbE, 640×640 RGB: 9.83 ms)

$$r_i^{\text{aligned}} = (i+1)\,U + A \quad (U \ge A), \qquad r_i^{\text{staggered}} = U + A \quad (U \le T/N).$$

Utilisation $\rho = N x / T$ bounds what fits: the device carries $T/A = 13.3$ cameras at
30 fr/s, a 1 GbE link $T/U = 3.4$. `theory.camera_responses` simulates the general case
(priority order, overload) and reproduces the closed forms.

![Nine cameras on one device](figures/examples/06_multicamera.png)

## 9. Energy per frame

$$E(R) = \frac{1000\,P_{\text{idle}}}{R} + E_{\text{dyn}} \quad [\text{mJ}],$$

254.4 mJ at 30 fr/s and 47.0 mJ at 270 fr/s for SPLICE-V ($P_{\text{idle}} = 7$ W,
$E_{\text{dyn}} = 21.09$ mJ): idle power is 92 % and 55 % of a frame. The manuscript's
non-inferiority quantity (Table 6, test 7),

$$M(R) = (E_{\text{test}} - E_{\text{ref}}) - 0.05\,E_{\text{ref}} + \frac{1000\,\Delta P_{\text{idle}}}{R},$$

is $-0.379$ mJ with equal idle power (the rounded published $E_{\text{dyn}}$ give $-0.383$) and
turns positive at $\Delta P_{\text{idle}} = -M R/1000$: **11.4 mW at 30 fr/s, 102 mW at
270 fr/s**. The idle power of each bitstream therefore has to be measured.

![Energy per frame and the margin](figures/examples/07_energy.png)

## 10. Validation ledger

| claim | test |
|---|---|
| closed-form $d(v)$ = integrated model; lag adds $\tau v$; ramp-only stops | `test_closed_form_stopping_distance_matches_integration`, `test_lag_adds_exactly_tau_v`, `test_short_stop_inside_the_jerk_ramp` |
| discrete law stops about one tick shorter | `test_discrete_controller_stops_about_one_tick_shorter` |
| crossing geometry of the family; exact $\delta^\ast$ reduces to the closed form | `test_crossing_geometry_of_the_family`, `test_critical_delay_reduces_to_the_closed_form_when_the_pedestrian_stays` |
| margin linear in delay | `test_margin_is_linear_in_delay` |
| theory predicts contact and margin of the kinematic loop | `test_theory_predicts_the_kinematic_closed_loop` |
| confirmation DP = Monte Carlo (independent, correlated, time-varying) | `test_confirmation_dp_matches_monte_carlo`, `test_time_varying_recall`, `test_confirmation_closed_cases` |
| pipeline CDF = Monte Carlo, both combinations; calibration brackets a weaker detector | `test_pipeline_cdf_matches_simulation`, `test_calibrations_bracket_a_weaker_detector` |
| queueing closed forms; 22.5 ms for nine cameras; 1 GbE carries three | `test_queue_closed_forms` |
| 254.43 / 47.02 mJ, −0.379 mJ, 11.4 / 102 mW | `test_energy_numbers_of_the_manuscript` |
| a dropout does not release the brake | `test_dropouts.py` |
| critical delay of a crowd = first contact of a brute-force search over every pedestrian; one-pedestrian crowd = the single crossing | `test_crowd_critical_delay_matches_brute_force`, `test_one_pedestrian_crowd_is_the_single_crossing` |
