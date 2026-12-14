"""The campaign report on kinematic runs: the links add up to the decision delay, the theory
columns are filled, injected latency lands in the latency link, and the files are written."""
import pytest

from splicev_hil.evaluation.campaign import cells, find_runs, report
from splicev_hil.scenarios.families import occluded_crossing
from splicev_hil.sim.kinematic import Comparator, run_episode


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("campaign")
    for s in (0, 1):
        spec = occluded_crossing({"ttc_s": 1.5, "jitter": False}, seed=s)
        for name, timing in (("ideal", "ideal"), ("slow", "slow-100ms")):
            run_episode(spec, Comparator.of(name, "perfect", timing), str(out))
    return out


def test_links_add_up_and_theory_is_filled(runs):
    r = report([str(runs)], out=str(runs / "report"))
    rows = r["rows"]
    assert len(rows) == 4 and len(find_runs([str(runs)])) == 4
    for row in rows:
        links = [row[k] for k in ("vis", "det", "lat", "ctl")]
        assert None not in links
        assert sum(links) == pytest.approx(row["delta"], abs=1e-9)
        assert row["delta_star"] is not None and row["budget"] == pytest.approx(row["delta_star"] - row["delta"])
        assert row["margin_pred_m"] is not None and row["residual_m"] is not None
        assert row["seed"] in (0, 1)
    by = {(row["comparator"], row["seed"]): row for row in rows}
    for s in (0, 1):
        assert by[("slow", s)]["lat"] - by[("ideal", s)]["lat"] == pytest.approx(0.1, abs=0.025)
        assert by[("slow", s)]["delta_star"] == pytest.approx(by[("ideal", s)]["delta_star"])
    for f in ("campaign.md", "campaign.csv", "campaign.json"):
        assert (runs / "report" / f).exists()


def test_cells_and_pooled_summary(runs):
    r = report([str(runs)])
    cs = r["cells"]
    assert {c["comparator"] for c in cs} == {"ideal", "slow"} and all(c["n"] == 2 for c in cs)
    assert all(c["contacts"] == 0 and c["contact_ci"][0] == 0.0 for c in cs)
    pool = {p["comparator"]: p for p in r["comparators"]}
    assert pool["ideal"]["detection"]["completed"]["AP50"] == pytest.approx(1.0)
    assert pool["slow"]["latency_ms"]["sim_resolution"]["p50"] > pool["ideal"]["latency_ms"]["sim_resolution"]["p50"]
    assert cells(r["rows"], keys=("comparator",))[0]["n"] == 2


def test_campaign_cli(runs, capsys):
    from splicev_hil.cli import main
    assert main(["campaign", str(runs), "--no-pooled", "--out", str(runs / "cli")]) == 0
    out = capsys.readouterr().out
    assert "| ideal |" in out and "δ* theory" in out
    assert (runs / "cli" / "campaign.md").exists()


def test_detector_stage_split_is_pooled():
    from splicev_hil.evaluation.campaign import stages_markdown
    from splicev_hil.evaluation.timing import interval_values
    from splicev_hil.results import BackendKind, FrameResult, Status

    class _Run:
        manifest = {}
        frames = [{"_result": FrameResult(i, 0, Status.OK, BackendKind.SOFTWARE, "Dpub", i, [],
                                          {"t_infer_start_ns": 1_000_000, "t_infer_done_ns": 5_000_000}, 0,
                                          {"ultralytics_speed_ms": {"preprocess": 1.0, "inference": 2.5 + i,
                                                                    "postprocess": 0.5}}),
                   "t_resolved_sim_ns": i + 5_000_000} for i in range(3)]

    v = interval_values(_Run())
    assert v["stage:inference"] == [2.5, 3.5, 4.5] and v["host_infer"] == [4.0, 4.0, 4.0]
    md = stages_markdown([{"comparator": "dpub", "latency_mode": "deployment",
                           "latency_ms": {"stage:inference": {"p50": 3.5, "p99": 4.48}}}])
    assert "| inference |" in md and "3.50 / 4.48" in md


def test_usable_time_follows_the_lockstep_release_rule():
    from splicev_hil.evaluation.events import usable_time_fn
    from splicev_hil.results import BackendKind, FrameResult, Status
    S = 10_000_000_000
    res = FrameResult(1, 0, Status.OK, BackendKind.SOFTWARE, "Dpub", S, [],
                      {"t_infer_start_ns": 1_000_000, "t_infer_done_ns": 10_000_000})
    assert usable_time_fn({"latency_mode": "none"})(res, S + 5) == S + 5            # realtime: as resolved
    assert usable_time_fn({"latency_mode": "deployment"})(res, S) == S + 9_000_000  # local inference interval
    dec = usable_time_fn({"latency_mode": "declared", "latency": {"declared_latency_ms": 40.0}})
    assert dec(res, S) == S + 40_000_000
    assert usable_time_fn({"latency_mode": "deployment", "latency": {"deployment_fixed_ms": 2.0}})(res, S) == S + 11_000_000


def test_reachable_stratum_and_strata_table():
    import numpy as np
    from splicev_hil.evaluation.campaign import strata_markdown
    from splicev_hil.evaluation.detection_metrics import EvalFrame, recall_by_stratum
    from splicev_hil.groundtruth import TruthBox
    sliver = TruthBox("a", 0, (0, 0, 100, 200), (0, 0, 5, 200))      # 5 % visible: no detector can be asked to see it
    bare = TruthBox("b", 0, (200, 0, 300, 200), (200, 0, 300, 200))
    dets = np.array([[200, 0, 300, 200, 0.9, 0]], dtype=float)
    r = recall_by_stratum([EvalFrame(dets, [sliver, bare])], score_thr=0.35, vis_min=0.1)
    assert r["all"]["n"] == 2 and r["all"]["recall"] == 0.5
    assert r["reachable"]["n"] == 1 and r["reachable"]["recall"] == 1.0
    md = strata_markdown([{"comparator": "x", "latency_mode": "deployment",
                           "detection": {"completed": {"recall": r}}}])
    lines = md.splitlines()
    assert lines[2].startswith("| all |") and lines[3].startswith("| reachable |") and "1.000 (1/1)" in lines[3]
