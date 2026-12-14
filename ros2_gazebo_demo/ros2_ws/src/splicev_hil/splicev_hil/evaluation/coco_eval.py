"""Official COCO evaluation (pycocotools) of recorded frames.

Rendered frames become a COCO ground-truth set (person category, visible or full boxes as
declared) and the recorded detections a result list; ``pycocotools.cocoeval.COCOeval``
computes AP/AR.  This module only converts and invokes; it never re-implements the official
metric.  Requires ``pip install pycocotools`` (extra ``coco``).
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

from ..results import detections_to_array
from .detection_metrics import EvalFrame
from .matching import truth_ignore


def to_coco(frames: Sequence[EvalFrame], target: str = "visible", min_visible_height: float = 10.0,
            width: int = 640, height: int = 640) -> Dict[str, Any]:
    images, anns, dets = [], [], []
    aid = 1
    for i, f in enumerate(frames, start=1):
        images.append({"id": i, "width": width, "height": height, "file_name": f"frame_{i:06d}.png"})
        for t in f.truth:
            b = t.full if target == "full" or t.visible is None else t.visible
            ign = truth_ignore(t, min_visible_height, 0.0)
            anns.append({"id": aid, "image_id": i, "category_id": 1, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                         "area": (b[2] - b[0]) * (b[3] - b[1]), "iscrowd": int(ign)})
            aid += 1
        if f.completed:
            for d in f.dets:
                if int(d[5]) != 0:
                    continue
                dets.append({"image_id": i, "category_id": 1, "bbox": [d[0], d[1], d[2] - d[0], d[3] - d[1]],
                             "score": float(d[4])})
    gt = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "person"}]}
    return {"gt": gt, "dets": dets}


def coco_eval(frames: Sequence[EvalFrame], target: str = "visible") -> Dict[str, float]:
    try:
        from pycocotools.coco import COCO  # type: ignore
        from pycocotools.cocoeval import COCOeval  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("coco_eval needs `pip install pycocotools`") from exc
    data = to_coco(frames, target)
    gt = COCO()
    gt.dataset = data["gt"]
    gt.createIndex()
    if not data["dets"]:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0}
    dt = gt.loadRes(data["dets"])
    ev = COCOeval(gt, dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats
    return {"AP": float(s[0]), "AP50": float(s[1]), "AP75": float(s[2]), "AP_small": float(s[3]),
            "AP_medium": float(s[4]), "AP_large": float(s[5]), "AR100": float(s[8])}
