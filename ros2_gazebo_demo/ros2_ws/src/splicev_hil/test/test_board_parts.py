import json
from pathlib import Path

import numpy as np
import pytest

from conftest import red_frame
from splicev_hil.board.power import PowerSampler, integrate, list_hwmon
from splicev_hil.board.preprocess import InputSpec, Letterbox, boxes_to_source, letterbox, prepare
from splicev_hil.vision import color_blobs, draw_boxes, label_components


def test_prepare_passthrough_is_identity_and_no_copy_for_rgb():
    img = red_frame([(1, 2, 3, 4)])
    out, lb = prepare(img, "rgb8", InputSpec())
    assert lb.identity and out.shape == (640, 640, 3) and np.shares_memory(out, img)


def test_prepare_bgr_to_rgb_and_chw_int8():
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    img[..., 0] = 255  # blue channel in BGR
    out, _ = prepare(img, "bgr8", InputSpec(layout="CHW", dtype="int8", scale=1 / 127.0, zero_point=0))
    assert out.shape == (3, 640, 640) and out.dtype == np.int8
    assert out[2].min() == 127 and out[0].max() == 0  # blue lands in channel 2 (RGB) at full scale


def test_exact_mode_refuses_other_sizes():
    with pytest.raises(ValueError):
        prepare(np.zeros((480, 640, 3), np.uint8), "rgb8", InputSpec())


def test_letterbox_inverse_maps_boxes_back():
    img = red_frame([(100, 50, 200, 150)], size=(480, 800))
    out, lb = letterbox(img, 640, 640)
    assert out.shape == (640, 640, 3)
    assert lb.ratio == pytest.approx(0.8) and lb.pad_y == pytest.approx((640 - 384) // 2)
    model_box = np.array([[100 * 0.8 + lb.pad_x, 50 * 0.8 + lb.pad_y, 200 * 0.8 + lb.pad_x, 150 * 0.8 + lb.pad_y]])
    np.testing.assert_allclose(boxes_to_source(model_box, lb), [[100, 50, 200, 150]], atol=1e-9)


def test_label_components_matches_simple_cases():
    m = np.zeros((10, 10), bool)
    m[1:3, 1:3] = True
    m[5:9, 6] = True
    m[0, 9] = True
    lab, n = label_components(m)
    assert n == 3
    assert len({lab[1, 1], lab[2, 2]}) == 1 and lab[1, 1] != lab[6, 6] != lab[0, 9]
    lab2, n2 = label_components(np.zeros((4, 4), bool))
    assert n2 == 0 and not lab2.any()


def test_color_blobs_find_rectangles():
    img = red_frame([(100, 200, 140, 300), (400, 100, 480, 120)])
    blobs = color_blobs(img)
    assert [(b[0], b[1], b[2], b[3]) for b in blobs] == [(400, 100, 480, 120), (100, 200, 140, 300)]


def test_draw_boxes_changes_pixels():
    img = np.zeros((50, 50, 3), np.uint8)
    draw_boxes(img, [(5, 5, 20, 30)], (0, 255, 0), 1)
    assert img[5, 10, 1] == 255 and img[15, 15, 1] == 0


def _fake_hwmon(tmp_path: Path, watts=(1.5, 2.0)):
    d = tmp_path / "hwmon0"
    d.mkdir()
    (d / "name").write_text("ina226\n")
    (d / "power1_input").write_text(str(int(watts[0] * 1e6)))
    (d / "power1_label").write_text("VCCINT\n")
    (d / "curr1_input").write_text("1000")   # mA
    (d / "in1_input").write_text(str(int(watts[1] * 1000)))  # mV -> 2 W at 1 A
    return d


def test_power_sampler_window_energy(tmp_path):
    d = _fake_hwmon(tmp_path)
    rail_map = {"scope": "soc-rails", "rails": {"VCCINT": {"power": str(d / "power1_input")},
                                                "AUX": {"current": str(d / "curr1_input"), "voltage": str(d / "in1_input")}}}
    t = [0]
    ps = PowerSampler(rail_map, clock=lambda: t[0])
    ps.start_window()
    for k in range(11):          # 10 intervals of 0.1 s = 1 s
        t[0] = k * 100_000_000
        ps.sample_once()
    rep = ps.stop_window(frames_completed=30, frames_offered=31)
    assert rep["energy_J"]["VCCINT"] == pytest.approx(1.5)
    assert rep["energy_J"]["AUX"] == pytest.approx(2.0)
    assert rep["mJ_per_completed_frame"] == pytest.approx(3500 / 30)
    assert rep["coverage_ok"] and rep["scope"] == "soc-rails"
    inv = list_hwmon(tmp_path)
    assert inv[0]["name"] == "ina226" and "power1_input" in inv[0]["inputs"]


def test_integrate_handles_empty_window():
    rep = integrate([], ["a"], 0, 10, 0)
    assert rep["mJ_per_completed_frame"] is None and not rep["coverage_ok"]
