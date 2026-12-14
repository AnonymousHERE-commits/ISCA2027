"""Small image utilities with a numpy-only fallback (the board may have no OpenCV/SciPy).

* ``label_components``  4-connected component labelling by vectorised min-label propagation
* ``color_blobs``       boxes of saturated colour blobs (the mock detector)
* ``draw_detections``   overlay of detections and truth on the *source* frame
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

# RGB colours of the overlay
COLOR_DET = (0, 220, 0)
COLOR_HAZARD = (255, 40, 40)
COLOR_TRUTH = (60, 140, 255)
COLOR_TEXT_BG = (0, 0, 0)


def label_components(mask: np.ndarray, max_iter: int = 10_000) -> Tuple[np.ndarray, int]:
    """4-connected labelling of a boolean mask.  Returns (labels, count); background = 0.

    Each foreground pixel starts with its own index and repeatedly takes the minimum label of
    its 4-neighbourhood until nothing changes (about the blob diameter in iterations); labels
    are then renumbered 1..count.  Exact, deterministic and fast enough on downsampled masks.
    """
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    big = np.iinfo(np.int64).max
    lab = np.where(mask, np.arange(h * w, dtype=np.int64).reshape(h, w), big)
    for _ in range(max_iter):
        cur = lab
        nb = cur.copy()
        nb[1:, :] = np.minimum(nb[1:, :], cur[:-1, :])
        nb[:-1, :] = np.minimum(nb[:-1, :], cur[1:, :])
        nb[:, 1:] = np.minimum(nb[:, 1:], cur[:, :-1])
        nb[:, :-1] = np.minimum(nb[:, :-1], cur[:, 1:])
        nb = np.where(mask, nb, big)
        if np.array_equal(nb, cur):
            break
        lab = nb
    out = np.zeros((h, w), dtype=np.int32)
    roots = np.unique(lab[mask])
    if roots.size:
        out[mask] = np.searchsorted(roots, lab[mask]) + 1
    return out, int(roots.size)


def _components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    try:
        from scipy import ndimage  # type: ignore
        lab, n = ndimage.label(mask)
        return lab.astype(np.int32), int(n)
    except ImportError:
        return label_components(mask)


def color_blobs(rgb: np.ndarray, rgb_lo: Sequence[int] = (150, 0, 0), rgb_hi: Sequence[int] = (255, 90, 90),
                stride: int = 4, min_cells: int = 2, min_margin: int = 100) -> List[Tuple[float, float, float, float, float]]:
    """Boxes (x0, y0, x1, y1, fill) of blobs whose pixels lie inside the RGB range and whose red
    channel exceeds both others by at least ``min_margin`` (a chroma test: shaded brick or
    brown scenery fails it, the emissive red mannequins of the smoke family pass it).

    The mask is evaluated on a ``stride``-subsampled grid; box edges are expanded to full
    cells so the boxes cover the blob.  ``fill`` is the blob's share of its box (used as a
    deterministic pseudo-score)."""
    lo = np.asarray(rgb_lo, dtype=np.int16)
    hi = np.asarray(rgb_hi, dtype=np.int16)
    sub = np.asarray(rgb[::stride, ::stride], dtype=np.int16)
    mask = np.all((sub >= lo) & (sub <= hi), axis=2)
    if min_margin > 0:
        mask &= (sub[..., 0] - np.maximum(sub[..., 1], sub[..., 2])) >= int(min_margin)
    if not mask.any():
        return []
    lab, n = _components(mask)
    out = []
    h, w = rgb.shape[:2]
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        if ys.size < min_cells:
            continue
        y0, y1 = ys.min() * stride, min(h, (ys.max() + 1) * stride)
        x0, x1 = xs.min() * stride, min(w, (xs.max() + 1) * stride)
        fill = ys.size / float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
        out.append((float(x0), float(y0), float(x1), float(y1), float(fill)))
    out.sort(key=lambda b: (b[1], b[0]))
    return out


def _rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color, t: int) -> None:
    h, w = img.shape[:2]
    x0, x1 = max(0, min(w - 1, x0)), max(0, min(w - 1, x1))
    y0, y1 = max(0, min(h - 1, y0)), max(0, min(h - 1, y1))
    img[y0:min(h, y0 + t), x0:x1 + 1] = color
    img[max(0, y1 - t + 1):y1 + 1, x0:x1 + 1] = color
    img[y0:y1 + 1, x0:min(w, x0 + t)] = color
    img[y0:y1 + 1, max(0, x1 - t + 1):x1 + 1] = color


def draw_boxes(img: np.ndarray, boxes: Iterable[Sequence[float]], color, thickness: int = 2,
               labels: Optional[Sequence[str]] = None) -> np.ndarray:
    """Draw boxes (and labels when OpenCV is available) in place on an RGB uint8 image."""
    try:
        import cv2  # type: ignore
    except ImportError:
        cv2 = None
    boxes = list(boxes)
    for i, b in enumerate(boxes):
        x0, y0, x1, y1 = (int(round(v)) for v in b[:4])
        if cv2 is not None:
            cv2.rectangle(img, (x0, y0), (x1, y1), tuple(int(c) for c in color), thickness)
            if labels is not None and i < len(labels) and labels[i]:
                (tw, th), base = cv2.getTextSize(labels[i], cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                ty = max(th + 2, y0)
                cv2.rectangle(img, (x0, ty - th - 2), (x0 + tw + 2, ty + base - 2), COLOR_TEXT_BG, -1)
                cv2.putText(img, labels[i], (x0 + 1, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            tuple(int(c) for c in color), 1, cv2.LINE_AA)
        else:
            _rect(img, x0, y0, x1, y1, np.asarray(color, dtype=np.uint8), thickness)
    return img


def put_banner(img: np.ndarray, text: str, color=(255, 255, 255)) -> np.ndarray:
    """A one-line status banner at the top of the image (no-op without OpenCV)."""
    try:
        import cv2  # type: ignore
    except ImportError:
        return img
    cv2.rectangle(img, (0, 0), (img.shape[1], 16), COLOR_TEXT_BG, -1)
    cv2.putText(img, text, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return img
