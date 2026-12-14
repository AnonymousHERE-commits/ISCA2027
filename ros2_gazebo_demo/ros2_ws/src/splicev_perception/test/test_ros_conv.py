"""ROS message conversions with plain stand-in objects (no rclpy needed)."""
import array
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from splicev_hil.groundtruth import LabelEntry
from splicev_hil.results import Detection
from splicev_perception.ros_conv import (TruthCache, detection_fields, gt_boxes, image_fields, image_to_array,
                                         load_label_map, ns_to_stamp, stamp_to_ns)


def _img_msg(img: np.ndarray, encoding: str, pad: int = 0):
    h, w, c = img.shape
    step = w * c + pad
    buf = np.zeros((h, step), dtype=np.uint8)
    buf[:, : w * c] = img.reshape(h, w * c)
    return NS(height=h, width=w, step=step, encoding=encoding, data=array.array("B", buf.tobytes()))


def test_stamp_round_trip():
    ns = 12 * 1_000_000_000 + 345_678_901
    sec, nsec = ns_to_stamp(ns)
    assert (sec, nsec) == (12, 345_678_901)
    assert stamp_to_ns(NS(sec=sec, nanosec=nsec)) == ns


@pytest.mark.parametrize("encoding,fmt", [("rgb8", "rgb8"), ("bgr8", "bgr8")])
def test_image_to_array_three_channels_with_row_padding(encoding, fmt):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (5, 7, 3), dtype=np.uint8)
    out, f = image_to_array(_img_msg(img, encoding, pad=3))
    assert f == fmt
    np.testing.assert_array_equal(out, img)


@pytest.mark.parametrize("encoding,fmt", [("rgba8", "rgb8"), ("bgra8", "bgr8")])
def test_image_to_array_drops_alpha(encoding, fmt):
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (4, 6, 4), dtype=np.uint8)
    out, f = image_to_array(_img_msg(img, encoding))
    assert f == fmt and out.shape == (4, 6, 3) and out.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(out, img[..., :3])


def test_image_to_array_rejects_bad_input():
    img = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        image_to_array(_img_msg(img, "mono8"))
    m = _img_msg(img, "rgb8")
    m.data = m.data[:-1]
    with pytest.raises(ValueError):
        image_to_array(m)


def test_image_fields_round_trip():
    img = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    f = image_fields(img)
    assert isinstance(f["data"], array.array) and f["data"].typecode == "B"
    out, fmt = image_to_array(NS(**f))
    assert fmt == "rgb8"
    np.testing.assert_array_equal(out, img)


def _det2d(label, cx, cy, sx, sy):
    hyp = NS(hypothesis=NS(class_id=str(label), score=1.0))
    return NS(results=[hyp], bbox=NS(center=NS(position=NS(x=cx, y=cy)), size_x=sx, size_y=sy))


def test_gt_boxes_parses_bridge_output():
    msg = NS(detections=[_det2d(11, 100.0, 200.0, 20.0, 60.0), _det2d("12", 10.0, 10.0, 4.0, 4.0),
                         NS(results=[], bbox=None), _det2d("tree", 1, 1, 1, 1)])
    boxes = gt_boxes(msg)
    assert boxes == [(11, (90.0, 170.0, 110.0, 230.0)), (12, (8.0, 8.0, 12.0, 12.0))]


def test_detection_fields():
    d = Detection(10.0, 20.0, 30.0, 60.0, 0.8, 0)
    f = detection_fields(d, {0: "person"})
    assert f == {"cx": 20.0, "cy": 40.0, "sx": 20.0, "sy": 40.0, "class_id": "person", "score": 0.8}


def test_truth_cache_pairs_and_waits():
    labels = load_label_map({"11": {"instance": "ped_1", "class_id": 0, "role": "hazard"}})
    assert labels == {11: LabelEntry("ped_1", 0)}
    cache = TruthCache(labels)
    cache.add(0, 1000, "full", [(11, (10.0, 10.0, 30.0, 70.0)), (99, (0, 0, 5, 5))])
    assert cache.get(0, 1000) is None                      # visible half not there yet

    def late():
        time.sleep(0.05)
        cache.add(0, 1000, "visible", [(11, (10.0, 10.0, 30.0, 40.0))])

    th = threading.Thread(target=late)
    th.start()
    boxes = cache.get(0, 1000, wait_s=1.0)
    th.join()
    assert boxes is not None and len(boxes) == 1             # unlabelled 99 is dropped
    assert boxes[0].instance == "ped_1" and boxes[0].visible_ratio == pytest.approx(0.5)
    assert cache.get(0, 1001) is None
    assert cache.get(0, 1001, tolerance_ns=5)[0].instance == "ped_1"
    assert [(c, s) for c, s, _ in cache.pop_ready()] == [(0, 1000)]
    assert cache.pop_ready() == []


def test_truth_cache_fully_occluded_and_bounded():
    cache = TruthCache({11: LabelEntry("ped_1", 0)}, keep=3)
    cache.add(0, 1, "visible", [])
    cache.add(0, 1, "full", [(11, (10.0, 10.0, 30.0, 70.0))])
    tb = cache.get(0, 1)[0]
    assert tb.visible is None and tb.visible_ratio == 0.0 and tb.heavy
    for t in range(2, 10):
        cache.add(0, t, "visible", [])
        cache.add(0, t, "full", [])
    assert len(cache.pop_ready()) == 3
    with pytest.raises(ValueError):
        cache.add(0, 1, "depth", [])
