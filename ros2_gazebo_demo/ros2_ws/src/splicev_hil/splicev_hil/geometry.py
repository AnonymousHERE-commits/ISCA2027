"""Camera geometry in Gazebo conventions, ground-plane ranging and box utilities.

Frames
------
world     Gazebo ENU: x along the road, y to the left, z up (metres)
vehicle   origin on the ground below the ego's geometric centre, x forward, y left, z up
camera    Gazebo sensor frame: x along the optical axis, y left, z up
image     pixels: u to the right, v down; the principal point is (cx, cy)

Projection of a camera-frame point (x, y, z), x > 0::

    u = cx - fx * y / x,      v = cy - fy * z / x

Gazebo's pitch rotates about +y, so a positive mount pitch tilts the optical axis *down*.
The scenario generator writes these exact intrinsics into the SDF (``<lens><intrinsics>``),
so the rendered camera, the bounding-box ground-truth cameras and this model agree.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np


def rot_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """R = Rz(yaw) Ry(pitch) Rx(roll) (SDF/Gazebo fixed-axis convention)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_hfov(cls, width: int, height: int, hfov_rad: float) -> "Intrinsics":
        f = (width / 2.0) / math.tan(hfov_rad / 2.0)
        return cls(width, height, f, f, width / 2.0, height / 2.0)

    @property
    def hfov(self) -> float:
        return 2.0 * math.atan((self.width / 2.0) / self.fx)


@dataclass(frozen=True)
class Mount:
    """Camera pose in the vehicle frame."""

    x: float = 1.2
    y: float = 0.0
    z: float = 1.45
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0

    def rotation(self) -> np.ndarray:
        return rot_rpy(self.roll, self.pitch, self.yaw)


@dataclass(frozen=True)
class Pose2D:
    """Planar vehicle pose in the world (ground plane)."""

    x: float
    y: float
    yaw: float

    def rotation(self) -> np.ndarray:
        return rot_rpy(0.0, 0.0, self.yaw)

    def to_world(self, p_vehicle: Sequence[float]) -> np.ndarray:
        return self.rotation() @ np.asarray(p_vehicle, dtype=np.float64) + np.array([self.x, self.y, 0.0])

    def to_vehicle(self, p_world: Sequence[float]) -> np.ndarray:
        return self.rotation().T @ (np.asarray(p_world, dtype=np.float64) - np.array([self.x, self.y, 0.0]))


@dataclass(frozen=True)
class CameraModel:
    intr: Intrinsics
    mount: Mount = Mount()
    near: float = 0.1

    # ------------------------------------------------------------------ transforms
    def cam_to_world(self, ego: Pose2D) -> Tuple[np.ndarray, np.ndarray]:
        """(R_wc, t_wc): world = R_wc @ camera + t_wc."""
        r_wv = ego.rotation()
        r_wc = r_wv @ self.mount.rotation()
        t_wc = ego.to_world([self.mount.x, self.mount.y, self.mount.z])
        return r_wc, t_wc

    def world_to_cam(self, pts_world: np.ndarray, ego: Pose2D) -> np.ndarray:
        r_wc, t_wc = self.cam_to_world(ego)
        p = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
        return (p - t_wc) @ r_wc  # = (R^T (p - t))^T

    def project_cam(self, pc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Pixels (N, 2) and validity (point in front of the near plane)."""
        pc = np.asarray(pc, dtype=np.float64).reshape(-1, 3)
        valid = pc[:, 0] > self.near
        x = np.where(valid, pc[:, 0], 1.0)
        u = self.intr.cx - self.intr.fx * pc[:, 1] / x
        v = self.intr.cy - self.intr.fy * pc[:, 2] / x
        return np.stack([u, v], axis=1), valid

    def project_world(self, pts_world: np.ndarray, ego: Pose2D) -> Tuple[np.ndarray, np.ndarray]:
        return self.project_cam(self.world_to_cam(pts_world, ego))

    def pixel_ray_world(self, u: float, v: float, ego: Pose2D) -> Tuple[np.ndarray, np.ndarray]:
        d_cam = np.array([1.0, -(u - self.intr.cx) / self.intr.fx, -(v - self.intr.cy) / self.intr.fy])
        r_wc, t_wc = self.cam_to_world(ego)
        d = r_wc @ d_cam
        return t_wc, d / np.linalg.norm(d)

    def ground_point(self, u: float, v: float, ego: Pose2D, ground_z: float = 0.0) -> Optional[np.ndarray]:
        """Intersection of the pixel's ray with the plane z = ground_z (None above the horizon)."""
        o, d = self.pixel_ray_world(u, v, ego)
        if d[2] >= -1e-9:
            return None
        t = (ground_z - o[2]) / d[2]
        if t <= 0:
            return None
        return o + t * d

    def horizon_v(self) -> float:
        """Image row of the horizon for roll = 0 (rays parallel to the ground)."""
        return self.intr.cy + self.intr.fy * math.tan(self.mount.pitch)

    def box_of_points(self, pts_world: np.ndarray, ego: Pose2D, clip: bool = True) -> Optional[Tuple[float, float, float, float]]:
        """Axis-aligned image box of a 3-D point set (None when nothing is in front)."""
        uv, ok = self.project_world(pts_world, ego)
        if not ok.any():
            return None
        if not ok.all():
            return None  # straddles the near plane: the experiment never needs this case
        x0, y0 = uv.min(axis=0)
        x1, y1 = uv.max(axis=0)
        if clip:
            x0, x1 = max(0.0, x0), min(float(self.intr.width), x1)
            y0, y1 = max(0.0, y0), min(float(self.intr.height), y1)
            if x1 <= x0 or y1 <= y0:
                return None
        return (float(x0), float(y0), float(x1), float(y1))

    def to_dict(self):
        return {"intrinsics": asdict(self.intr), "mount": asdict(self.mount), "near": self.near}


def cuboid_corners(cx: float, cy: float, yaw: float, length: float, width: float, height: float,
                   z0: float = 0.0) -> np.ndarray:
    """(8, 3) world corners of an upright box standing on z0, centred at (cx, cy)."""
    hl, hw = length / 2.0, width / 2.0
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for dx, dy in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)):
        x = cx + c * dx - s * dy
        y = cy + s * dx + c * dy
        pts.append((x, y, z0))
        pts.append((x, y, z0 + height))
    return np.asarray(pts, dtype=np.float64)


# ---------------------------------------------------------------------- 2-D boxes

def box_area(b: Sequence[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]))
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    aa = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    ab = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = aa[:, None] + ab[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def ioa_matrix(a: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """Intersection over the area of ``a`` (detections inside ignore regions)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    r = np.asarray(regions, dtype=np.float64).reshape(-1, 4)
    if a.size == 0 or r.size == 0:
        return np.zeros((a.shape[0], r.shape[0]))
    ix0 = np.maximum(a[:, None, 0], r[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], r[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], r[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], r[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    aa = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    return np.where(aa[:, None] > 0, inter / np.where(aa[:, None] > 0, aa[:, None], 1), 0.0)


def polygon_mask(poly_uv: np.ndarray, width: int, height: int, scale: int = 1) -> np.ndarray:
    """Rasterise a convex polygon (pixel coords) on a grid of cell size ``scale`` pixels."""
    h, w = height // scale, width // scale
    poly = np.asarray(poly_uv, dtype=np.float64) / scale
    if poly.shape[0] < 3:
        return np.zeros((h, w), dtype=bool)
    # order the vertices counter-clockwise around their centroid (convex hull of the corners)
    hull = convex_hull(poly)
    ys, xs = np.mgrid[0:h, 0:w]
    px, py = xs + 0.5, ys + 0.5
    inside = np.ones((h, w), dtype=bool)
    n = len(hull)
    for i in range(n):
        x0, y0 = hull[i]
        x1, y1 = hull[(i + 1) % n]
        inside &= (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0) >= 0
    return inside


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain; returns hull vertices in counter-clockwise order (y down)."""
    pts = sorted(set(map(tuple, np.asarray(points, dtype=np.float64))))
    if len(pts) <= 2:
        return np.asarray(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1])


def mask_box(mask: np.ndarray, scale: int = 1) -> Optional[Tuple[float, float, float, float]]:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return (float(xs.min() * scale), float(ys.min() * scale), float((xs.max() + 1) * scale), float((ys.max() + 1) * scale))
