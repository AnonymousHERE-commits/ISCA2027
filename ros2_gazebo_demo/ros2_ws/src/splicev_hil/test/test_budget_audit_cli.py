import json

import pytest

from splicev_hil import budget, manuscript
from splicev_hil.cli import main


def test_ingress_arithmetic():
    assert budget.frame_bytes() == 1_228_800
    assert budget.payload_mbps(1) == pytest.approx(294.912)
    assert budget.payload_mbps(3) == pytest.approx(884.736)
    assert budget.payload_mbps(9) == pytest.approx(2654.208)
    assert budget.serialisation_ms(1.0) == pytest.approx(9.8304)


def test_device_and_energy_model_match_manuscript_statements():
    assert budget.max_cameras() == 13
    rows = budget.device_table([9])
    assert rows[0]["utilisation"] == pytest.approx(0.675, abs=1e-3)   # Table 9
    assert budget.energy_mj(30) == pytest.approx(254.43, abs=0.02)    # Table 3 mJ30
    assert budget.energy_mj(270) == pytest.approx(47.02, abs=0.01)    # Table 3 mJ270
    e1 = budget.energy_table([1])[0]
    assert e1["idle_share"] * e1["mJ_per_frame"] == pytest.approx(233.3, abs=0.1)  # "233 of 254.43 mJ is idle"


def test_latency_budget_separates_bench_transport():
    b = budget.latency_budget(link_gbps=1.0)
    assert b["hil"]["total_ms"] - b["deployment"]["total_ms"] == pytest.approx(9.8304 + 0.05, abs=1e-6)


def test_manuscript_values_are_tagged():
    kinds = {v.kind for v in manuscript.VALUES}
    assert kinds <= {"doc", "board", "model", "gpu", "ref", "fp32", "design"}
    assert manuscript.get("latency_cap_e") == 2.532 and manuscript.get("knee_e") == 400.2
    assert sum(manuscript.get("idle_power")) == pytest.approx(7.0)


def test_cli_budget_and_load(capsys):
    assert main(["budget"]) == 0
    assert "Energy per frame" in capsys.readouterr().out
    assert main(["load", "--cameras", "9", "--periods", "30"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["aligned_last_completion_ms"] == pytest.approx(9 * 2.499, abs=1e-6)


def test_cli_smoke():
    assert main(["smoke", "--frames", "5", "--service-ms", "1.0"]) == 0


def test_cli_scenarios(tmp_path):
    exp = tmp_path / "exp.json"
    exp.write_text(json.dumps({"scenarios": {"family": "occluded_crossing", "grid": {"ttc_s": [1.5, 2.0]}, "seeds": [0]}}))
    assert main(["scenarios", str(exp), "--out", str(tmp_path / "w")]) == 0
    idx = json.loads((tmp_path / "w" / "index.json").read_text())
    assert len(idx) == 2 and all((tmp_path / "w" / r["scenario_id"] / "world.sdf").exists() for r in idx)
