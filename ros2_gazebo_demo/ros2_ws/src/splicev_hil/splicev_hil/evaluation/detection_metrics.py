"""Frame-level detection quality on rendered vehicle scenes.

* ``average_precision``  101-point interpolated AP at one IoU threshold (COCO-style
  interpolation, single class).  For the official COCO protocol use ``coco_eval``.
* ``log_average_miss_rate``  MR^-2: the miss rate at nine FPPI points evenly spaced in log
  space over [1e-2, 1e0], averaged geometrically -- the definition used by CrowdHuman and the
  manuscript (Sec. 4, "MR^-2 = 100 exp(1/9 sum_j log m_j)"), here on globally ranked detections.
* ``recall_by_stratum``  recall at a fixed score threshold, split by visible ratio
  (heavy < 0.65, partial < 0.9, bare), by distance, by visible height and by crowd overlap;
  ``reachable`` keeps only instances a detector could see at all (visible ratio >= ``vis_min``
  and visible height >= ``h_min``), the denominator of a perfect detector.

Two coverage variants keep frame loss visible: ``completed`` evaluates only frames whose
inference completed; ``offered`` evaluates every captured frame and counts a dropped or failed
frame as one with no detections.  A detector that improves accuracy on completed frames while
losing difficult frames is exposed by the gap between the two.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..geometry import iou_matrix
from ..groundtruth import HEAVY_OCCLUSION_VISIBLE_RATIO, TruthBox
from .matching import match_frame, truth_ignore

VIS_BINS = ((0.0, HEAVY_OCCLUSION_VISIBLE_RATIO, "heavy"), (HEAVY_OCCLUSION_VISIBLE_RATIO, 0.9, "partial"),
            (0.9, 1.01, "bare"))
DIST_BINS = ((0.0, 15.0, "<15m"), (15.0, 30.0, "15-30m"), (30.0, 50.0, "30-50m"), (50.0, 1e9, ">50m"))


@dataclass
class EvalFrame:
    """One evaluated frame: detections (N, 6) and truth; ``completed`` False for a frame whose
    inference did not complete (it then contributes truth but no detections)."""

    dets: np.ndarray
    truth: List[TruthBox]
    completed: bool = True


def _ranked(frames: Sequence[EvalFrame], coverage: str, **mk) -> Tuple[np.ndarray, np.ndarray, int, int]:
    scores, tps = [], []
    n_gt, n_img = 0, 0
    for f in frames:
        if coverage == "completed" and not f.completed:
            continue
        n_img += 1
        dets = f.dets if f.completed else np.zeros((0, 6))
        m = match_frame(dets, f.truth, **mk)
        n_gt += int(np.count_nonzero(m.truth_counted))
        keep = ~m.det_ignored
        scores.append(m.det_scores[keep])
        tps.append(m.det_tp[keep])
    s = np.concatenate(scores) if scores else np.zeros(0)
    t = np.concatenate(tps) if tps else np.zeros(0, dtype=bool)
    order = np.argsort(-s, kind="stable")
    return s[order], t[order], n_gt, n_img


def average_precision(frames: Sequence[EvalFrame], coverage: str = "completed", **mk) -> Optional[float]:
    _s, tp, n_gt, _ = _ranked(frames, coverage, **mk)
    if n_gt == 0:
        return None
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1)
    # precision envelope (monotone non-increasing from the right)
    env = np.maximum.accumulate(precision[::-1])[::-1] if precision.size else precision
    pts = np.linspace(0.0, 1.0, 101)
    out = []
    for r in pts:
        idx = np.searchsorted(recall, r, side="left")
        out.append(env[idx] if idx < env.size else 0.0)
    return float(np.mean(out))


def log_average_miss_rate(frames: Sequence[EvalFrame], coverage: str = "completed", **mk) -> Optional[float]:
    _s, tp, n_gt, n_img = _ranked(frames, coverage, **mk)
    if n_gt == 0 or n_img == 0:
        return None
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    mr = 1.0 - ctp / n_gt
    fppi = cfp / n_img
    refs = np.power(10.0, np.linspace(-2.0, 0.0, 9))
    vals = []
    for ref in refs:
        idx = np.nonzero(fppi <= ref)[0]
        vals.append(mr[idx[-1]] if idx.size else 1.0)
    vals = np.maximum(np.asarray(vals), 1e-10)
    return float(math.exp(np.mean(np.log(vals))))


def crowd_overlap(truth: Sequence[TruthBox]) -> np.ndarray:
    """Per truth box, the largest full-box IoU with another box of the list (pass the frame's
    persons: the largest overlap with another person)."""
    if len(truth) < 2:
        return np.zeros(len(truth))
    full = np.array([t.full for t in truth], dtype=np.float64)
    m = iou_matrix(full, full)
    np.fill_diagonal(m, 0.0)
    return m.max(axis=1)


def recall_by_stratum(frames: Sequence[EvalFrame], score_thr: float = 0.35, coverage: str = "completed",
                      crowd_iou: float = 0.3, vis_min: float = 0.1, **mk) -> Dict[str, Dict[str, object]]:
    """Recall (matched / counted) per visibility, distance and crowd stratum at ``score_thr``."""
    acc: Dict[str, List[int]] = {}

    def add(key, hit):
        a = acc.setdefault(key, [0, 0])
        a[0] += int(hit)
        a[1] += 1

    min_h = mk.get("min_visible_height", 10.0)
    cls = mk.get("class_id", 0)
    for f in frames:
        if coverage == "completed" and not f.completed:
            continue
        dets = f.dets if f.completed else np.zeros((0, 6))
        m = match_frame(dets, f.truth, score_thr=score_thr, **mk)
        persons = [j for j, t in enumerate(f.truth) if t.class_id == cls]
        crowd = dict(zip(persons, crowd_overlap([f.truth[j] for j in persons])))
        for j, t in enumerate(f.truth):
            if t.class_id != cls or truth_ignore(t, min_h, 0.0):
                continue
            hit = bool(m.truth_matched[j])
            add("all", hit)
            if t.visible_ratio >= vis_min:
                add("reachable", hit)
            for lo, hi, name in VIS_BINS:
                if lo <= t.visible_ratio < hi:
                    add(f"vis:{name}", hit)
            if t.distance_m is not None:
                for lo, hi, name in DIST_BINS:
                    if lo <= t.distance_m < hi:
                        add(f"dist:{name}", hit)
            add("crowd:yes" if crowd.get(j, 0.0) >= crowd_iou else "crowd:no", hit)
            add("height:<32px" if t.visible_height < 32 else "height:>=32px", hit)
    return {k: {"hits": v[0], "n": v[1], "recall": v[0] / v[1] if v[1] else None} for k, v in sorted(acc.items())}


def summarize(frames: Sequence[EvalFrame], score_thr: float = 0.35, vis_min: float = 0.1, **mk) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for cov in ("completed", "offered"):
        out[cov] = {"frames": sum(1 for f in frames if cov == "offered" or f.completed),
                    "AP50": average_precision(frames, cov, **mk),
                    "MR-2": log_average_miss_rate(frames, cov, **mk),
                    "recall": recall_by_stratum(frames, score_thr, cov, vis_min=vis_min, **mk)}
    return out
