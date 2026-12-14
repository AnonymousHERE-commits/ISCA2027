"""Ground-truth boxes of one camera frame, and their construction from Gazebo's
bounding-box cameras.

Gazebo's ``boundingbox_camera`` sensor (gz-sensors) publishes, for every *labelled* object in
view, either the visible 2-D box (``box_type 2d``) or the full 2-D box including occluded
parts (``full_2d``).  The experiment mounts two such cameras with the RGB camera's exact pose
and intrinsics, so for every pedestrian the evaluator has both boxes and the CrowdHuman-style
visible ratio ``area(visible) / area(full)``; heavy occlusion is a visible ratio below 0.65,
the stratum of the manuscript's heavy MR^-2 (Table 7).

A box carries only the integer label of the ``Label`` system, so every instance gets its own
label (``scenarios.labels``); the label map turns labels back into (instance, class).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

HEAVY_OCCLUSION_VISIBLE_RATIO = 0.65   # CrowdHuman / manuscript Table 7 convention


@dataclass
class TruthBox:
    instance: str                 # e.g. "ped_1"
    class_id: int                 # COCO id (person = 0)
    full: Tuple[float, float, float, float]
    visible: Optional[Tuple[float, float, float, float]]   # None: fully occluded
    label: int = 0
    distance_m: Optional[float] = None      # camera-to-object range (from scenario truth)
    ignore: bool = False                    # e.g. truncated beyond the evaluation domain

    @property
    def visible_ratio(self) -> float:
        if self.visible is None:
            return 0.0
        fa = _area(self.full)
        return float(min(1.0, _area(self.visible) / fa)) if fa > 0 else 0.0

    @property
    def heavy(self) -> bool:
        return self.visible_ratio < HEAVY_OCCLUSION_VISIBLE_RATIO

    @property
    def visible_height(self) -> float:
        return 0.0 if self.visible is None else self.visible[3] - self.visible[1]

    @property
    def full_height(self) -> float:
        return self.full[3] - self.full[1]

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["visible_ratio"] = self.visible_ratio
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "TruthBox":
        vis = d.get("visible")
        return cls(d["instance"], int(d["class_id"]), tuple(d["full"]), None if vis is None else tuple(vis),
                   int(d.get("label", 0)), d.get("distance_m"), bool(d.get("ignore", False)))


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


@dataclass(frozen=True)
class LabelEntry:
    instance: str
    class_id: int


def pair_boxes(visible: Iterable[Tuple[int, Tuple[float, float, float, float]]],
               full: Iterable[Tuple[int, Tuple[float, float, float, float]]],
               label_map: Mapping[int, LabelEntry],
               image_size: Tuple[int, int] = (640, 640)) -> List[TruthBox]:
    """Combine the two bounding-box camera outputs of one frame.

    ``visible`` / ``full`` are (label, (x0, y0, x1, y1)) lists.  An instance with a full box but
    no visible box is fully occluded (visible ratio 0); labels missing from the label map
    (unlabelled scenery) are ignored.  Full boxes are clipped to the image."""
    w, h = image_size
    vis = {int(lab): tuple(map(float, b)) for lab, b in visible}
    out = []
    for lab, b in full:
        lab = int(lab)
        entry = label_map.get(lab)
        if entry is None:
            continue
        fb = (max(0.0, b[0]), max(0.0, b[1]), min(float(w), b[2]), min(float(h), b[3]))
        if fb[2] <= fb[0] or fb[3] <= fb[1]:
            continue
        out.append(TruthBox(entry.instance, entry.class_id, fb, vis.get(lab), lab))
    return sorted(out, key=lambda t: t.instance)


def boxes_array(truth: List[TruthBox], which: str = "visible") -> np.ndarray:
    rows = []
    for t in truth:
        b = t.visible if which == "visible" else t.full
        rows.append([0.0, 0.0, 0.0, 0.0] if b is None else list(b))
    return np.asarray(rows, dtype=np.float64).reshape(-1, 4)
