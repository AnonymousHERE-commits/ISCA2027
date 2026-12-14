"""Smoke tests: every example runs in quick mode, writes its figure and its data table, and
reports the numbers the documentation quotes."""
import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def load(name: str):
    path = HERE / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"example_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(name: str, tmp_path: Path):
    summary = load(name).main(tmp_path, True)
    png = tmp_path / f"{name}.png"
    assert png.is_file() and png.stat().st_size > 10_000
    assert png.with_suffix(".csv").is_file()
    return summary


@pytest.mark.smoke
def test_01_board_loopback(tmp_path):
    s = run("01_board_loopback", tmp_path)
    assert s["frames"] >= 20
    # the emulated interval sleeps A = 2.499 ms: never shorter; a shared CI runner can overshoot
    assert s["device_p50_ms"] > 2.4
    assert s["end_to_end_p50_ms"] > s["device_p50_ms"]


@pytest.mark.smoke
def test_02_scenario_anatomy(tmp_path):
    s = run("02_scenario_anatomy", tmp_path)
    assert s["ttc_s"] == pytest.approx(1.6)
    assert 0.5 < s["delta_star_s"] < 0.7
    assert s["t_in_s"] < s["t_out_s"]


@pytest.mark.smoke
def test_03_decision_budget(tmp_path):
    s = run("03_decision_budget", tmp_path)
    assert 0.0 < s["critical_cells_share"] < 1.0
    assert s["largest_difference_40kmh"] > 0.05
    assert s["tracker_lag_s"] > 0.0


@pytest.mark.smoke
def test_04_confirmation(tmp_path):
    s = run("04_confirmation", tmp_path)
    assert s["mean_frames_yolo26s_like"] == pytest.approx(5.99, abs=0.01)
    assert s["mean_frames_splicev_like"] == pytest.approx(3.81, abs=0.01)
    assert s["confirmation_gain_m_at_40"] > 200 * s["latency_saving_m_at_40"]


@pytest.mark.smoke
def test_05_closed_loop(tmp_path):
    s = run("05_closed_loop", tmp_path)
    assert s["episodes_per_comparator"] == 4
    lo_b, hi_b = s["theory_contact_splicev_like"]
    lo_a, hi_a = s["theory_contact_yolo26s_like"]
    assert 0.0 <= lo_b <= hi_b <= 1.0 and 0.0 <= lo_a <= hi_a <= 1.0 and lo_b <= lo_a and hi_b <= hi_a


@pytest.mark.smoke
def test_06_multicamera(tmp_path):
    s = run("06_multicamera", tmp_path)
    assert s["aligned_9_ms"] == pytest.approx(22.491, abs=1e-3)
    assert s["staggered_9_ms"] == pytest.approx(2.499, abs=1e-3)
    assert 3.0 < s["gbe_capacity_cameras"] < 4.0


@pytest.mark.smoke
def test_07_energy(tmp_path):
    s = run("07_energy", tmp_path)
    assert s["E30_mJ"] == pytest.approx(254.42, abs=0.01)
    assert s["break_even_30_mW"] == pytest.approx(11.4, abs=0.05)


@pytest.mark.smoke
def test_08_power(tmp_path):
    s = run("08_power", tmp_path)
    assert s["pairs_for_0.20_phi0.6"] < s["pairs_for_0.20_independent"]
    assert s["pairs_to_resolve_0.297ms_sd20"] > 10_000


@pytest.mark.smoke
def test_09_gazebo_tour(tmp_path):
    mod = load("09_gazebo_tour")
    if not mod.available():
        pytest.skip("recorded Gazebo run not present")
    s = run("09_gazebo_tour", tmp_path)
    assert s["brake_onset_s"] > 0


@pytest.mark.smoke
def test_10_crowded_scenes(tmp_path):
    s = run("10_crowded_scenes", tmp_path)
    # a crowd puts far more people in view than the two-pedestrian crossing
    assert s["crowd_intertwined.persons_max"] >= 3 * s["crossing_demo.persons_max"]
    assert s["crowd_intertwined.persons_mean"] > 2 * s["crossing_demo.persons_mean"]
    # the first pedestrian to emerge does not set the budget: a nearer lane does
    assert s["crowd_intertwined.binding"] != "ped_1"
    assert s["crowd_intertwined.delta_all"] < s["crowd_intertwined.delta_ped1"]
    assert s["crossing_demo.delta_all"] == pytest.approx(s["crossing_demo.delta_ped1"])
    assert s["camera_boxes"] >= 6
