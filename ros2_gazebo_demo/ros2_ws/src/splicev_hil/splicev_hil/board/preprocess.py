"""Camera frame -> detector input, and the inverse box mapping.

The manuscript's latency boundary begins at *preprocessed input in DDR* (Table 3).  Any work
between the received camera frame and that input is therefore outside the paper's interval
and is timed separately by the board service (``t_pre_done_ns``).

The default experiment avoids preprocessing almost entirely: the Gazebo camera renders the
detector's native 640 x 640 RGB input, so no resize, letterbox or inverse mapping is needed
and the payload can be handed to the runtime as is (``InputSpec()`` = uint8 HWC RGB pass
through).  The general path (letterbox, channel reorder, int8 quantisation, CHW) exists for
other cameras and other input contracts, and its inverse mapping is tested.

A release may also name a region of interest (``InputSpec.roi``): the detector then sees only
that part of the frame, cropped before the resize.  With the front camera behind the bonnet,
rows below 415.8 of the 640 x 640 frame show the vehicle's own bonnet and the top rows show sky;
a band of rows 64-416 keeps every place a pedestrian can be seen (the head of a 2 m pedestrian
touching the bumper is at row 81) and drops 45 % of the pixels the detector would otherwise
compute on.  Boxes are mapped back to full-frame pixels.

The input contract of a deployed release (layout, dtype, scale and zero point of the first
layer) must come from that release's export manifest, never from defaults.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import numpy as np

LAYOUTS = ("HWC", "CHW")
DTYPES = ("uint8", "int8")
RESIZE_MODES = ("exact", "letterbox")


@dataclass(frozen=True)
class InputSpec:
    width: int = 640
    height: int = 640
    channel_order: str = "RGB"
    layout: str = "HWC"
    dtype: str = "uint8"
    scale: float = 1.0 / 255.0     # real value = scale * (code - zero_point), for int8 inputs
    zero_point: int = 0
    resize: str = "exact"
    pad_value: int = 114           # Ultralytics' letterbox grey
    roi: Optional[Tuple[int, int, int, int]] = None   # (x0, y0, x1, y1) of the frame the detector sees

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS or self.dtype not in DTYPES or self.resize not in RESIZE_MODES:
            raise ValueError(f"invalid input spec {self}")
        if self.channel_order not in ("RGB", "BGR"):
            raise ValueError("channel_order must be RGB or BGR")
        if self.width <= 0 or self.height <= 0 or self.scale <= 0:
            raise ValueError("width, height and scale must be positive")
        if self.roi is not None:
            r = tuple(int(v) for v in self.roi)
            if len(r) != 4 or r[0] < 0 or r[1] < 0 or r[2] <= r[0] or r[3] <= r[1]:
                raise ValueError(f"invalid region of interest {self.roi}")
            object.__setattr__(self, "roi", r)

    @property
    def passthrough(self) -> bool:
        return self.layout == "HWC" and self.dtype == "uint8"

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "InputSpec":
        keys = cls.__dataclass_fields__.keys()
        kw = {k: v for k, v in d.items() if k in keys}
        if kw.get("roi") is not None:
            kw["roi"] = tuple(int(v) for v in kw["roi"])
        return cls(**kw)


@dataclass(frozen=True)
class Letterbox:
    """Forward map: model = ratio * (camera - (off_x, off_y)) + (pad_x, pad_y); the offsets are
    the origin of the region of interest (zero without one), src_* the size of the region."""

    ratio: float = 1.0
    pad_x: float = 0.0
    pad_y: float = 0.0
    src_width: int = 0
    src_height: int = 0
    off_x: float = 0.0
    off_y: float = 0.0

    @property
    def identity(self) -> bool:
        return self.ratio == 1.0 and self.pad_x == 0.0 and self.pad_y == 0.0 and self.off_x == 0.0 \
            and self.off_y == 0.0


def _resize_nearest(img: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    h, w = img.shape[:2]
    ys = (np.arange(new_h) * (h / new_h)).astype(np.int64).clip(0, h - 1)
    xs = (np.arange(new_w) * (w / new_w)).astype(np.int64).clip(0, w - 1)
    return img[ys][:, xs]


def _halve(img: np.ndarray) -> np.ndarray:
    """Exactly ``_resize_bilinear`` at half size: with the pixel-centre convention every output
    pixel is the mean of a 2 x 2 block (weights 1/2, 1/2 on both axes); integer sums, rounded
    half to even like ``np.rint``.  About twice as fast in numpy as the general path."""
    a = img.astype(np.uint16)
    s = a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]
    q, r = s >> 2, s & 3
    q += (r > 2) | ((r == 2) & ((q & 1) == 1))
    return q.astype(img.dtype)


def _resize_bilinear(img: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Bilinear resize with OpenCV's INTER_LINEAR pixel-centre convention
    (src = (dst + 0.5) * scale - 0.5, edges clamped); uint8 in, uint8 out (rounded)."""
    h, w = img.shape[:2]
    if img.dtype == np.uint8 and 2 * new_h == h and 2 * new_w == w:
        return _halve(img)

    def axis(n_out: int, n_in: int):
        s = (np.arange(n_out, dtype=np.float64) + 0.5) * (n_in / n_out) - 0.5
        s = np.clip(s, 0.0, n_in - 1)
        i0 = np.floor(s).astype(np.int64)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, (s - i0).astype(np.float32)

    y0, y1, fy = axis(new_h, h)
    x0, x1, fx = axis(new_w, w)
    a = img.astype(np.float32)
    top = a[y0] * (1.0 - fy)[:, None, None] + a[y1] * fy[:, None, None]
    out = top[:, x0] * (1.0 - fx)[None, :, None] + top[:, x1] * fx[None, :, None]
    return np.clip(np.rint(out), 0, 255).astype(img.dtype)


def _resize(img: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    try:
        import cv2  # type: ignore
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    except ImportError:  # the board runtime has no OpenCV: the same interpolation in numpy
        return _resize_bilinear(img, new_h, new_w)


def letterbox(img: np.ndarray, width: int, height: int, pad_value: int = 114) -> Tuple[np.ndarray, Letterbox]:
    """Resize preserving aspect ratio and pad to (height, width), centred."""
    h, w = img.shape[:2]
    r = min(width / w, height / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    out = np.full((height, width, img.shape[2]), pad_value, dtype=img.dtype)
    px, py = (width - nw) // 2, (height - nh) // 2
    out[py:py + nh, px:px + nw] = img if (nw, nh) == (w, h) else _resize(img, nh, nw)
    return out, Letterbox(nw / w, float(px), float(py), w, h)


def boxes_to_source(boxes: np.ndarray, lb: Letterbox) -> np.ndarray:
    """Map (N, 4) [x0, y0, x1, y1] boxes from model input pixels back to camera pixels (clipped
    to the region the detector saw)."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    if lb.identity:
        return b
    b[:, [0, 2]] = (b[:, [0, 2]] - lb.pad_x) / lb.ratio
    b[:, [1, 3]] = (b[:, [1, 3]] - lb.pad_y) / lb.ratio
    if lb.src_width and lb.src_height:
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, lb.src_width)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, lb.src_height)
    b[:, [0, 2]] += lb.off_x
    b[:, [1, 3]] += lb.off_y
    return b


def prepare(image: np.ndarray, pixel_format: str, spec: InputSpec) -> Tuple[np.ndarray, Letterbox]:
    """Convert a camera frame (HxWx3 uint8 in ``pixel_format``) to the model input."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected a uint8 HxWx3 frame")
    src_order = "RGB" if pixel_format == "rgb8" else "BGR"
    img = image if src_order == spec.channel_order else image[..., ::-1]
    ox = oy = 0
    if spec.roi is not None:
        x0, y0, x1, y1 = spec.roi
        if x1 > img.shape[1] or y1 > img.shape[0]:
            raise ValueError(f"region of interest {spec.roi} lies outside the {img.shape[1]}x{img.shape[0]} frame")
        img, ox, oy = img[y0:y1, x0:x1], x0, y0
    h, w = img.shape[:2]
    if (h, w) == (spec.height, spec.width):
        lb = Letterbox(1.0, 0.0, 0.0, w, h, float(ox), float(oy))
    elif spec.resize == "exact":
        raise ValueError(f"frame {w}x{h} does not match the model input {spec.width}x{spec.height} "
                         "and the input spec forbids resizing")
    else:
        img, lb = letterbox(img, spec.width, spec.height, spec.pad_value)
        lb = Letterbox(lb.ratio, lb.pad_x, lb.pad_y, lb.src_width, lb.src_height, float(ox), float(oy))
    if spec.dtype == "int8":
        # code = round(x / 255 / scale) + zero_point, saturated to int8
        q = np.rint(img.astype(np.float32) * np.float32(1.0 / (255.0 * spec.scale))) + spec.zero_point
        img = np.clip(q, -128, 127).astype(np.int8)
    if spec.layout == "CHW":
        img = np.transpose(img, (2, 0, 1))
    return np.ascontiguousarray(img), lb
