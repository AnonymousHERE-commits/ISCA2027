"""ROS message <-> numpy/HIL conversions that need no rclpy (unit-testable with plain objects).

* ``image_to_array``      sensor_msgs/Image (rgb8, bgr8, rgba8, bgra8) -> HxWx3 uint8 view
* ``image_fields``        HxWx3 uint8 -> the fields of an rgb8 sensor_msgs/Image
* ``stamp_to_ns`` / ``ns_to_stamp``
* ``gt_boxes``            vision_msgs/Detection2DArray from Gazebo's bounding-box camera
                          (via ros_gz_bridge) -> [(label, (x0, y0, x1, y1))]
* ``detection_fields``    one HIL Detection -> Detection2D field values
* ``TruthCache``          pairs the visible and full ground-truth boxes of a capture stamp
"""
from __future__ import annotations

import array
import threading
import time
from collections import OrderedDict
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from splicev_hil.groundtruth import LabelEntry, TruthBox, pair_boxes
from splicev_hil.results import Detection

ENCODINGS = {"rgb8": (3, "rgb8", False), "bgr8": (3, "bgr8", False), "rgba8": (4, "rgb8", True),
             "bgra8": (4, "bgr8", True)}


def stamp_to_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def ns_to_stamp(ns: int) -> Tuple[int, int]:
    return int(ns // 1_000_000_000), int(ns % 1_000_000_000)


def image_to_array(msg) -> Tuple[np.ndarray, str]:
    """(HxWx3 uint8, pixel_format).  A view of the message buffer when no conversion is needed."""
    enc = str(msg.encoding).lower()
    if enc not in ENCODINGS:
        raise ValueError(f"unsupported image encoding {msg.encoding!r}")
    ch, fmt, alpha = ENCODINGS[enc]
    h, w, step = int(msg.height), int(msg.width), int(msg.step)
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if buf.size < h * step:
        raise ValueError("image data shorter than height * step")
    rows = buf[: h * step].reshape(h, step)[:, : w * ch].reshape(h, w, ch)
    if alpha:
        rows = np.ascontiguousarray(rows[..., :3])
    return rows, fmt


def image_fields(img: np.ndarray) -> Dict[str, object]:
    """Field values of an rgb8 sensor_msgs/Image.  ``data`` is an ``array('B')`` because the
    generated setter accepts it without the per-element check it applies to other sequences."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    h, w = img.shape[:2]
    return {"height": h, "width": w, "encoding": "rgb8", "is_bigendian": 0, "step": w * 3,
            "data": array.array("B", img.tobytes())}


def gt_boxes(msg) -> List[Tuple[int, Tuple[float, float, float, float]]]:
    out = []
    for det in msg.detections:
        if not det.results:
            continue
        cid = det.results[0].hypothesis.class_id
        try:
            label = int(float(cid))
        except (TypeError, ValueError):
            continue
        cx, cy = float(det.bbox.center.position.x), float(det.bbox.center.position.y)
        sx, sy = float(det.bbox.size_x), float(det.bbox.size_y)
        out.append((label, (cx - sx / 2.0, cy - sy / 2.0, cx + sx / 2.0, cy + sy / 2.0)))
    return out


def detection_fields(d: Detection, class_names: Optional[Mapping[int, str]] = None) -> Dict[str, object]:
    return {"cx": 0.5 * (d.x0 + d.x1), "cy": 0.5 * (d.y0 + d.y1), "sx": d.width, "sy": d.height,
            "class_id": (class_names or {}).get(d.class_id, str(d.class_id)), "score": d.score}


def load_label_map(labels: Mapping[str, Mapping[str, object]]) -> Dict[int, LabelEntry]:
    return {int(k): LabelEntry(str(v["instance"]), int(v["class_id"])) for k, v in labels.items()}


class TruthCache:
    """Visible/full box pairs per (camera, capture stamp); bounded; thread-safe."""

    def __init__(self, label_map: Mapping[int, LabelEntry], image_size=(640, 640), keep: int = 256):
        self.label_map = dict(label_map)
        self.image_size = image_size
        self.keep = keep
        self._raw: "OrderedDict[Tuple[int, int], Dict[str, list]]" = OrderedDict()
        self._paired: "OrderedDict[Tuple[int, int], List[TruthBox]]" = OrderedDict()
        self._cv = threading.Condition()

    def add(self, camera_id: int, stamp_ns: int, kind: str, boxes: List[Tuple[int, Tuple[float, float, float, float]]]):
        if kind not in ("visible", "full"):
            raise ValueError("kind must be visible or full")
        key = (int(camera_id), int(stamp_ns))
        with self._cv:
            slot = self._raw.setdefault(key, {})
            slot[kind] = boxes
            if "visible" in slot and "full" in slot:
                self._paired[key] = pair_boxes(slot["visible"], slot["full"], self.label_map, self.image_size)
                del self._raw[key]
                self._cv.notify_all()
            while len(self._raw) > self.keep:
                self._raw.popitem(last=False)
            while len(self._paired) > self.keep:
                self._paired.popitem(last=False)

    def get(self, camera_id: int, stamp_ns: int, wait_s: float = 0.0, tolerance_ns: int = 0) -> Optional[List[TruthBox]]:
        key = (int(camera_id), int(stamp_ns))
        deadline = time.monotonic() + wait_s
        with self._cv:
            while True:
                if key in self._paired:
                    return self._paired[key]
                if tolerance_ns:
                    near = [k for k in self._paired if k[0] == key[0] and abs(k[1] - key[1]) <= tolerance_ns]
                    if near:
                        return self._paired[min(near, key=lambda k: abs(k[1] - key[1]))]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cv.wait(remaining)

    def pop_ready(self) -> List[Tuple[int, int, List[TruthBox]]]:
        """Drain the paired entries (for the recorder)."""
        with self._cv:
            out = [(k[0], k[1], v) for k, v in self._paired.items()]
            self._paired.clear()
            return out
