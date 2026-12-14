"""The closed-form models agree with numerical integration, Monte Carlo, the manuscript's
published numbers, and the kinematic closed loop."""
import math

import numpy as np
import pytest

from splicev_hil import theory as th
from splicev_hil.control.longitudinal import LongitudinalConfig
from splicev_hil.scenarios.families import occluded_crossing


# ------------------------------------------------------------------ braking

@pytest.mark.parametrize("kmh", [10, 30, 40, 50, 70])
def test_closed_form_stopping_distance_matches_integration(kmh):
    b = th.BrakingModel()
    v = kmh / 3.6
    _, x, speed = b.profile(v, dt=2e-4)
    assert x[-1] == pytest.approx(b.stopping_distance(v), abs=0.01)
    assert speed[-1] < 1e-3


def test_short_stop_inside_the_jerk_ramp():
    b = th.BrakingModel(tau=0.0)
    v = 0.5          # below a^2 / (2 j) = 1.07 m/s: the command stops during the ramp
    assert b.command_distance(v) == pytest.approx(2.0 / 3.0 * v * math.sqrt(2.0 * v / b.jerk))
    assert b.profile(v, dt=1e-5)[1][-1] == pytest.approx(b.command_distance(v), rel=1e-3)


def test_lag_adds_exactly_tau_v():
    v = 40 / 3.6
    lagged, rigid = th.BrakingModel(tau=0.15), th.BrakingModel(tau=0.0)
    assert lagged.stopping_distance(v) - rigid.stopping_distance(v) == pytest.approx(0.15 * v)
    assert lagged.profile(v)[1][-1] - rigid.profile(v)[1][-1] == pytest.approx(0.15 * v, abs=0.02)


def test_discrete_controller_stops_about_one_tick_shorter():
    v = 40 / 3.6
    cont, disc = th.BrakingModel(), th.BrakingModel(control_hz=50.0)
    gain = cont.stopping_distance(v) - disc.stopping_distance(v)
    assert 0.5 * v / 50.0 < gain < 1.5 * v / 50.0
    assert disc.profile(v)[1][-1] == pytest.approx(disc.stopping_distance(v), abs=0.01)


def test_braking_model_reads_the_controller_configuration():
    cfg = LongitudinalConfig()
    b = th.BrakingModel.from_controller(cfg, control_hz=50.0)
    assert (b.a_max, b.jerk, b.control_hz) == (cfg.a_max, cfg.jerk_max, 50.0)


# ------------------------------------------------------------------ decision budget

def test_crossing_geometry_of_the_family():
    c = th.crossing_family(40, 1.6)
    assert c.v == pytest.approx(40 / 3.6)
    assert c.ttc == pytest.approx(1.6, abs=1e-9)
    # walks 1.05 m to emerge, then 1.05 m to the band edge and 2.3 m across it at 1.4 m/s
    assert c.t_in == pytest.approx(1.05 / 1.4, abs=1e-6)
    assert c.t_out == pytest.approx((1.05 + 2.3) / 1.4, abs=1e-6)


def test_critical_delay_reduces_to_the_closed_form_when_the_pedestrian_stays():
    b = th.BrakingModel()
    v = 40 / 3.6
    c = th.Crossing(v, 1.6, 0.25, 0.0, math.inf)
    assert th.critical_delay(c, b) == pytest.approx(th.critical_delay_closed_form(v, 1.6, b), abs=2e-3)
    # the brake onset exactly at delta* stops at the pedestrian's near edge
    o = th.outcome(c, b, th.critical_delay(c, b))
    assert abs(o["margin_m"]) < 0.02


def test_margin_is_linear_in_delay():
    b = th.BrakingModel()
    v = 50 / 3.6
    c = th.Crossing(v, 1.8, 0.25, 0.0, math.inf)
    m1, m2 = th.outcome(c, b, 0.20)["margin_m"], th.outcome(c, b, 0.30)["margin_m"]
    assert m1 - m2 == pytest.approx(0.1 * v, rel=1e-3)
    assert th.stopping_margin(v, 1.8, 0.2, b) == pytest.approx(m1, abs=0.02)


def test_pedestrian_leaving_the_path_extends_the_budget():
    b = th.BrakingModel()
    stays = th.crossing_family(50, 2.0)
    assert th.critical_delay(stays, b) > th.critical_delay_closed_form(stays.v, 2.0, b) + 0.05
    # a late crossing is passed behind the pedestrian even without braking
    assert th.critical_delay(th.crossing_family(40, 2.6), b) == math.inf
    # far too close: even immediate braking cannot avoid contact
    assert th.critical_delay(th.crossing_family(50, 0.8), b) == -math.inf


@pytest.mark.parametrize("ttc", [1.0, 1.2, 1.4])
def test_theory_predicts_the_kinematic_closed_loop(ttc):
    """Brake onset from the simulator -> theory margin; contact agrees and the margin matches
    in the critical band (where the controller saturates)."""
    from splicev_hil.sim.kinematic import Comparator, run_episode
    spec = occluded_crossing({"ego_speed_kmh": 40, "ttc_s": ttc, "jitter": False, "overlap": "none"}, seed=0)
    ped = spec.pedestrians[0]
    face = max(o.y + o.width / 2.0 for o in spec.occluders)
    t_emerge = ((face - ped.start[1]) - ped.radius) / ped.speed
    s = run_episode(spec, Comparator.of("perfect", "perfect", "ideal"), seed=0)
    delay = s["brake_onset_s"] - (s["triggers"]["ped_1"] + t_emerge)
    braking = th.BrakingModel(control_hz=50.0)
    o = th.outcome(th.Crossing.from_spec(spec), braking, delay)
    assert o["contact"] == s["collision"]
    if -0.5 < o["margin_m"] < 1.5:   # saturated: the realised margin is the full-braking margin
        assert s["min_separation_m"] == pytest.approx(o["margin_m"], abs=0.3)


# ------------------------------------------------------------------ visibility

def test_visible_fraction_of_simple_layouts():
    cam = (0.0, 0.0)
    target = th._rect(10.0, 0.0, 0.4, 0.4)
    assert th.visible_fraction(cam, target, []) == pytest.approx(1.0)
    wall = th._rect(5.0, 0.0, 0.2, 2.0)
    assert th.visible_fraction(cam, target, [wall]) == pytest.approx(0.0)
    half = th._rect(5.0, -0.5, 0.2, 1.0)            # covers the right half of the view
    assert 0.3 < th.visible_fraction(cam, target, [half]) < 0.7
    behind = th._rect(15.0, 0.0, 0.2, 4.0)
    assert th.visible_fraction(cam, target, [behind]) == pytest.approx(1.0)


def test_emergence_of_the_family():
    spec = occluded_crossing({"ego_speed_kmh": 40, "ttc_s": 1.6, "jitter": False}, seed=0)
    e = th.emergence(spec)
    assert e.t_emerge == pytest.approx(0.75, abs=1e-6)
    assert abs(e.visibility_offset) < 0.1       # visible within a few frames of emergence
    assert e.visible[0] == 0.0 and e.visible.max() > 0.9


# ------------------------------------------------------------------ confirmation

@pytest.mark.parametrize("p,rho", [(0.5, 0.0), (0.377, 0.0), (0.489, 0.4), (0.8, 0.7)])
def test_confirmation_dp_matches_monte_carlo(p, rho):
    exact = th.confirmation_pmf(p, 2, 3, rho, 40)
    mc = th.simulate_confirmation(p, 2, 3, rho, 40, trials=20000, seed=3)
    assert np.abs(np.cumsum(exact) - np.cumsum(mc)).max() < 0.015


def test_confirmation_closed_cases():
    # perfect detector: the second frame confirms 2-of-3
    pmf = th.confirmation_pmf(1.0, 2, 3)
    assert pmf[1] == pytest.approx(1.0)
    # 1-of-1 is geometric
    p = 0.3
    pmf = th.confirmation_pmf(p, 1, 1, 0.0, 50)
    assert pmf[:5] == pytest.approx([p * (1 - p) ** j for j in range(5)])
    # independent 2-of-3: P(J = 1) = p^2, P(J = 2) = 2 p^2 (1 - p)
    p = 0.6
    pmf = th.confirmation_pmf(p, 2, 3)
    assert pmf[1] == pytest.approx(p * p) and pmf[2] == pytest.approx(2 * p * p * (1 - p))


def test_correlation_concentrates_or_delays_confirmation():
    p = 0.5
    ind = th.pmf_summary(th.confirmation_pmf(p, 2, 3, 0.0), 1 / 30)
    cor = th.pmf_summary(th.confirmation_pmf(p, 2, 3, 0.6), 1 / 30)
    # positive correlation: more immediate confirmations but a heavier tail
    assert th.confirmation_pmf(p, 2, 3, 0.6)[1] > th.confirmation_pmf(p, 2, 3, 0.0)[1]
    assert cor["p90_frames"] > ind["p90_frames"]


def test_time_varying_recall():
    ramp = np.linspace(0.1, 0.9, 10)
    pmf = th.confirmation_pmf(ramp, 2, 3, 0.0, 60)
    mc = th.simulate_confirmation(ramp, 2, 3, 0.0, 60, trials=20000, seed=5)
    assert np.abs(np.cumsum(pmf) - np.cumsum(mc)).max() < 0.015


def test_miss_rate_bridge_is_the_complement():
    assert th.recall_from_miss_rate(62.3) == pytest.approx(0.377)
    assert th.recall_from_miss_rate(51.1) == pytest.approx(0.489)


# ------------------------------------------------------------------ outcome

@pytest.mark.parametrize("mode", ["parallel", "serial"])
def test_pipeline_cdf_matches_simulation(mode):
    rng = np.random.default_rng(1)
    rel = 0.24 if mode == "parallel" else 0.15
    pipe = th.Pipeline(1 / 30, 0.0028, 0.02, t_visible=0.03, relevance=rel, mode=mode)
    pmf = th.confirmation_pmf(0.45, 2, 3, 0.0, 150)
    j = rng.choice(len(pmf), size=200000, p=pmf / pmf.sum())
    T = pipe.frame_period
    conf = pipe.t_visible + rng.uniform(0, T, j.size) + j * T
    core = np.maximum(conf, rel) if mode == "parallel" else conf + rel
    delta = core + pipe.latency + rng.uniform(0, pipe.tick, j.size)
    for x in (0.2, 0.25, 0.3, 0.37, 0.5):
        assert pipe.delay_cdf(x, pmf)[0] == pytest.approx((delta <= x).mean(), abs=0.006)
    assert pipe.contact_probability(0.37, pmf) == pytest.approx((delta > 0.37).mean(), abs=0.006)
    assert pipe.mean_delay(pmf) == pytest.approx(delta.mean(), abs=0.002)


def test_relevance_floor_hides_confirmation_differences():
    """Below the tracker's floor, every detector that confirms in time looks the same."""
    pipe = th.Pipeline(1 / 30, 0.0, 0.02, t_visible=0.0, relevance=0.30)
    fast, slow = th.confirmation_pmf(1.0, 2, 3), th.confirmation_pmf(0.6, 2, 3)
    assert pipe.contact_probability(0.35, fast) == pytest.approx(0.0)
    assert pipe.contact_probability(0.35, slow) > 0.0
    assert pipe.contact_probability(0.29, fast) == pytest.approx(1.0)


def test_calibrations_bracket_a_weaker_detector():
    perfect, weak = th.confirmation_pmf(1.0, 2, 3), th.confirmation_pmf(0.4, 2, 3, 0.0, 150)
    observed = th.Pipeline(1 / 30, 0.003, 0.02, t_visible=0.02, relevance=0.25).mean_delay(perfect)
    par = th.Pipeline.calibrate([observed], 1 / 30, 0.003, 0.02, t_visible=0.02, mode="parallel")
    ser = th.Pipeline.calibrate([observed], 1 / 30, 0.003, 0.02, t_visible=0.02, mode="serial")
    assert par.relevance == pytest.approx(0.25, abs=1e-3)
    # both reproduce the perfect detector; they differ for the weaker one, serial above parallel
    assert par.mean_delay(perfect) == pytest.approx(ser.mean_delay(perfect), abs=2e-3)
    assert ser.mean_delay(weak) > par.mean_delay(weak) + 0.05
    assert ser.contact_probability(0.37, weak) > par.contact_probability(0.37, weak)
    assert par.other().mode == "serial" and par.other().relevance == pytest.approx(ser.relevance, abs=1e-9)
    # no tracker floor: the calibration falls back to the visibility offset
    fast = th.Pipeline(1 / 30, 0.0, 0.02, t_visible=0.05, relevance=0.0)
    cal = th.Pipeline.calibrate([fast.mean_delay(perfect)], 1 / 30, 0.0, 0.02, t_visible=0.05)
    assert cal.relevance == 0.0 and cal.t_visible == pytest.approx(0.05, abs=1e-3)


def test_regimes_order_with_ttc():
    b = th.BrakingModel(control_hz=50.0)
    recalls = {"weak": 0.377, "strong": 0.489}
    pipe = th.Pipeline(1 / 30, 0.0028, 0.02, t_visible=0.03, relevance=0.24)
    kinds = [th.regime_point(th.crossing_family(40, ttc), b, recalls, pipe).regime for ttc in (1.0, 1.3, 2.2)]
    assert kinds == ["infeasible", "critical", "slack"]
    cell = th.regime_point(th.crossing_family(40, 1.35), b, recalls, pipe)
    assert cell.p_contact["perfect"] <= cell.p_contact["strong"] <= cell.p_contact["weak"]


def test_detectable_onset_is_near_emergence():
    from splicev_hil.sim.kinematic import detectable_onset
    spec = occluded_crossing({"ego_speed_kmh": 40, "ttc_s": 1.4, "jitter": False, "overlap": "none"}, seed=0)
    assert -0.05 < detectable_onset(spec, dt=0.004) < 0.15


# ------------------------------------------------------------------ multi-camera

def test_queue_closed_forms():
    A, T, U = 2.499e-3, 1 / 30, 9.8304e-3
    aligned = th.camera_responses(9, A, T)
    assert aligned == pytest.approx([(i + 1) * A for i in range(9)])
    assert aligned[-1] == pytest.approx(0.022491)           # nine cameras: 22.5 ms, 67.5 % of T
    assert th.camera_responses(9, A, T, phase="staggered") == pytest.approx([A] * 9)
    assert th.camera_responses(3, A, T, uplink=U) == pytest.approx([(i + 1) * U + A for i in range(3)])
    assert th.camera_responses(3, A, T, uplink=U, phase="staggered") == pytest.approx([U + A] * 3)
    assert th.utilization(9, A, T) == pytest.approx(0.6747, abs=1e-4)
    # 1 GbE carries three 640x640 RGB streams at 30 fr/s, not nine
    assert th.utilization(3, U, T) < 1.0 < th.utilization(4, U, T)
    # priority: camera 4 is served first among aligned frames
    pr = th.camera_responses(9, A, T, priority=[4])
    assert pr[4] == pytest.approx(A) and pr.max() == pytest.approx(9 * A)


# ------------------------------------------------------------------ energy

def test_energy_numbers_of_the_manuscript():
    assert th.energy_per_frame_mj(30, 7.0, 21.09) == pytest.approx(254.43, abs=0.01)
    assert th.energy_per_frame_mj(270, 7.0, 21.09) == pytest.approx(47.02, abs=0.01)
    assert th.energy_margin_mj(30, 21.09, 20.45) == pytest.approx(-0.379, abs=0.005)
    assert th.break_even_idle_w(30, -0.379) * 1e3 == pytest.approx(11.4, abs=0.05)
    assert th.break_even_idle_w(270, -0.379) * 1e3 == pytest.approx(102.3, abs=0.1)
    assert th.idle_share(30, 7.0, 21.09) == pytest.approx(233.33 / 254.43, abs=1e-3)


def test_value_of_latency_and_frames():
    v = 40 / 3.6
    val = th.value_of_latency(v, 0.297e-3)
    assert val["margin_m"] == pytest.approx(3.3e-3, abs=1e-4)
    assert val["p_tick_shift"] == pytest.approx(0.297e-3 / 0.02)
    assert th.value_of_frame(v) == pytest.approx(0.370, abs=1e-3)
