import math

import numpy as np
import pytest

from splicev_hil.evaluation.detection_metrics import (EvalFrame, average_precision, log_average_miss_rate,
                                                       recall_by_stratum)
from splicev_hil.evaluation.matching import match_frame
from splicev_hil.evaluation.report import compare, evaluate_run
from splicev_hil.evaluation.statistics import holm, mcnemar_exact, paired_bootstrap, wilson
from splicev_hil.groundtruth import TruthBox
from splicev_hil.scenarios.families import occluded_crossing
from splicev_hil.sim import Comparator, run_episode


def T(name, full, vis):
    return TruthBox(name, 0, full, vis)


def test_greedy_matching_highest_score_first():
    truth = [T("a", (0, 0, 10, 20), (0, 0, 10, 20))]
    dets = np.array([[0, 0, 10, 20, 0.5, 0], [1, 0, 11, 20, 0.9, 0]])
    m = match_frame(dets, truth)
    assert m.det_tp.tolist() == [True, False] and m.det_scores.tolist() == [0.9, 0.5]


def test_ignored_truth_absorbs_detection():
    truth = [T("occluded", (0, 0, 10, 20), None)]
    m = match_frame(np.array([[0, 0, 10, 20, 0.9, 0]]), truth)
    assert not m.det_tp[0] and m.det_ignored[0] and m.n_fp == 0 and not m.truth_counted[0]


def test_match_target_modal_vs_amodal():
    truth = [T("p", (0, 0, 10, 40), (0, 0, 10, 15))]   # lower body hidden
    amodal = np.array([[0, 0, 10, 40, 0.9, 0]])
    assert not match_frame(amodal, truth, target="visible").det_tp[0]
    assert match_frame(amodal, truth, target="full").det_tp[0]
    assert match_frame(amodal, truth, target="either").det_tp[0]


def test_ap_perfect_and_half():
    truth = [T("a", (0, 0, 10, 20), (0, 0, 10, 20)), T("b", (50, 0, 60, 20), (50, 0, 60, 20))]
    perfect = [EvalFrame(np.array([[0, 0, 10, 20, 0.9, 0], [50, 0, 60, 20, 0.8, 0]]), truth)]
    assert average_precision(perfect) == pytest.approx(1.0)
    half = [EvalFrame(np.array([[0, 0, 10, 20, 0.9, 0]]), truth)]
    assert average_precision(half) == pytest.approx(51 / 101)
    assert log_average_miss_rate(perfect) < 1e-6
    assert log_average_miss_rate(half) == pytest.approx(0.5)


def test_coverage_variants_expose_lost_frames():
    truth = [T("a", (0, 0, 10, 20), (0, 0, 10, 20))]
    frames = [EvalFrame(np.array([[0, 0, 10, 20, 0.9, 0]]), truth, True), EvalFrame(np.zeros((0, 6)), truth, False)]
    assert recall_by_stratum(frames, coverage="completed")["all"]["recall"] == 1.0
    assert recall_by_stratum(frames, coverage="offered")["all"]["recall"] == 0.5


def test_recall_strata_visibility():
    truth = [T("heavy", (0, 0, 10, 40), (0, 0, 10, 10)), T("bare", (50, 0, 60, 40), (50, 0, 60, 40))]
    frames = [EvalFrame(np.array([[50, 0, 60, 40, 0.9, 0]]), truth)]
    r = recall_by_stratum(frames, target="visible")
    assert r["vis:heavy"]["recall"] == 0.0 and r["vis:bare"]["recall"] == 1.0


def test_paired_bootstrap_and_exclusions():
    a = [1.0, 2.0, 3.0, None]
    b = [1.5, 2.5, 3.5, 4.0]
    r = paired_bootstrap(a, b, n_boot=500)
    assert r.n_pairs == 3 and r.n_excluded == 1 and r.mean_diff == pytest.approx(0.5)
    assert r.ci_low == pytest.approx(0.5) and r.ci_high == pytest.approx(0.5)


def test_mcnemar_wilson_holm():
    assert mcnemar_exact([True] * 10, [True] * 10)["p_value"] == 1.0
    r = mcnemar_exact([True] * 8 + [False] * 2, [False] * 8 + [False] * 2)
    assert r["b10"] == 8 and r["p_value"] == pytest.approx(2 / 256)
    lo, hi = wilson(0, 20)
    assert lo == 0.0 and 0.1 < hi < 0.2
    h = holm({"t1": 0.001, "t2": 0.04, "t3": 0.03})
    assert h["t1"]["reject"] and not h["t2"]["reject"] and h["t3"]["level"] == pytest.approx(0.025)


@pytest.mark.slow
def test_end_to_end_kinematic_evaluation(tmp_path):
    specs = [occluded_crossing({"ttc_s": 1.5, "jitter": False}, seed=s) for s in (0, 1)]
    metrics = []
    for spec in specs:
        for name, prof, timing in (("ideal", "perfect", "ideal"), ("slow", "perfect", "slow-100ms")):
            s = run_episode(spec, Comparator.of(name, prof, timing), str(tmp_path))
            metrics.append(evaluate_run(s["run_dir"]))
    m = metrics[0]
    p = m["events"]["primary"]
    assert p["first_visible_s"] is not None and p["first_reliable_s"] >= p["first_visible_s"] - 1e-9
    assert m["timing"]["coverage"] == 1.0
    c = compare(metrics, "ideal", n_boot=500)
    r = c["comparisons"]["slow"]
    assert r["pairs"] == 2  # the seed is part of the scenario (facades), so two paired episodes
    assert r["metrics"]["decision_delay_s"]["mean_diff"] > 0.0


def test_vehicles_in_the_truth_are_not_persons_to_find():
    """The labelled parked vehicles share the frames' truth with the pedestrians; person scores
    count only persons: a vehicle is not a missed person, and a person box on a vehicle is a
    false positive, not an ignored match."""
    from splicev_hil.evaluation.detection_metrics import (EvalFrame, average_precision, log_average_miss_rate,
                                                          recall_by_stratum)
    from splicev_hil.evaluation.matching import match_frame
    from splicev_hil.groundtruth import TruthBox
    person = TruthBox("ped_1", 0, (100, 100, 130, 190), (100, 100, 130, 190), 11, 20.0)
    van = TruthBox("parked_van", 2, (200, 90, 320, 200), (200, 90, 320, 200), 21, None)
    hidden_van = TruthBox("far_van", 2, (400, 90, 520, 200), None, 26, None)
    on_person = [100, 100, 130, 190, 0.9, 0]
    on_van = [200, 90, 320, 200, 0.8, 0]
    m = match_frame(np.array([on_person, on_van]), [person, van, hidden_van])
    assert list(m.truth_counted) == [True, False, False]
    assert list(m.det_tp) == [True, False] and not m.det_ignored.any() and m.n_fp == 1
    frames = [EvalFrame(np.array([on_person]), [person, van, hidden_van])] * 5
    assert average_precision(frames) == pytest.approx(1.0)
    assert log_average_miss_rate(frames) == pytest.approx(1e-10)
    rec = recall_by_stratum(frames)
    assert rec["all"]["n"] == 5 and rec["all"]["recall"] == 1.0
    assert rec["crowd:no"]["n"] == 5      # the vehicles do not make the person part of a crowd
