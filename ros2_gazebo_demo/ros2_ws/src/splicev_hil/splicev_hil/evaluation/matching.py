"""Per-frame matching of detections to ground-truth persons.

Greedy by descending score: each detection takes the unmatched truth box with the highest
IoU at or above the threshold.  Truth boxes marked ``ignore`` (fully occluded, below the
minimum height, or flagged by the scenario) absorb matching detections without counting them
as true or false positives, and are never counted as misses -- the usual crowd-detection
convention.  Only truth of the evaluated class (``class_id``, person) takes part: the labelled
parked vehicles in the same frames are neither misses nor absorbers of person detections.

The matching *target* is declared, because detectors differ in what they box:
``visible`` (modal boxes, COCO-style), ``full`` (amodal full-body boxes, CrowdHuman-style), or
``either`` (the larger IoU of the two; symmetric across comparators, the default here).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..geometry import iou_matrix
from ..groundtruth import TruthBox

TARGETS = ("visible", "full", "either")


@dataclass
class FrameMatch:
    det_tp: np.ndarray        # (D,) bool: detection matched a counted truth box
    det_ignored: np.ndarray   # (D,) bool: detection matched an ignored truth box (neither TP nor FP)
    det_scores: np.ndarray    # (D,)
    det_truth: np.ndarray     # (D,) index of the matched truth box or -1
    truth_matched: np.ndarray  # (T,) bool
    truth_counted: np.ndarray  # (T,) bool (not ignored)

    @property
    def n_fp(self) -> int:
        return int(np.count_nonzero(~self.det_tp & ~self.det_ignored))


def truth_ignore(t: TruthBox, min_visible_height: float, min_visible_ratio: float) -> bool:
    return t.ignore or t.visible is None or t.visible_height < min_visible_height or t.visible_ratio < min_visible_ratio


def _iou_target(dets: np.ndarray, truth: Sequence[TruthBox], target: str) -> np.ndarray:
    full = np.array([t.full for t in truth], dtype=np.float64).reshape(-1, 4)
    if target == "full":
        return iou_matrix(dets, full)
    vis = np.array([t.visible if t.visible is not None else (0, 0, 0, 0) for t in truth], dtype=np.float64).reshape(-1, 4)
    iv = iou_matrix(dets, vis)
    if target == "visible":
        return iv
    return np.maximum(iv, iou_matrix(dets, full))


def match_frame(dets: np.ndarray, truth: Sequence[TruthBox], iou_thr: float = 0.5, target: str = "either",
                min_visible_height: float = 10.0, min_visible_ratio: float = 0.0,
                score_thr: float = 0.0, class_id: int = 0) -> FrameMatch:
    """``dets``: (N, 6) [x0, y0, x1, y1, score, class]; only ``class_id`` detections are scored."""
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    d = np.asarray(dets, dtype=np.float64).reshape(-1, 6)
    d = d[(d[:, 5] == class_id) & (d[:, 4] >= score_thr)]
    order = np.argsort(-d[:, 4], kind="stable")
    d = d[order]
    T = len(truth)
    same = np.array([t.class_id == class_id for t in truth], dtype=bool)
    counted = np.array([same[j] and not truth_ignore(t, min_visible_height, min_visible_ratio)
                        for j, t in enumerate(truth)], dtype=bool)
    tp = np.zeros(len(d), dtype=bool)
    ign = np.zeros(len(d), dtype=bool)
    which = np.full(len(d), -1, dtype=np.int64)
    matched = np.zeros(T, dtype=bool)
    if len(d) and T:
        ious = _iou_target(d[:, :4], truth, target)
        for i in range(len(d)):
            # prefer counted truth boxes; ignored ones only absorb otherwise-unmatched detections
            best, best_j = iou_thr, -1
            for j in range(T):
                if matched[j] or not counted[j]:
                    continue
                if ious[i, j] >= best:
                    best, best_j = ious[i, j], j
            if best_j >= 0:
                tp[i] = True
                matched[best_j] = True
                which[i] = best_j
                continue
            for j in range(T):
                if same[j] and not counted[j] and ious[i, j] >= iou_thr:
                    ign[i] = True
                    which[i] = j
                    break
    return FrameMatch(tp, ign, d[:, 4].copy(), which, matched, counted)


def matched_instances(dets: np.ndarray, truth: Sequence[TruthBox], **kw) -> List[str]:
    """Instance names of counted truth boxes matched in this frame."""
    m = match_frame(dets, truth, **kw)
    return [truth[j].instance for j in range(len(truth)) if m.truth_matched[j]]
