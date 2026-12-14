"""Monocular ground ranging of detection boxes (identical for every detector comparator).

A pedestrian's ground point is where the ray through the bottom-centre pixel of its box meets
the surface it stands on.  Three properties of the vehicle and the street decide what that
point means, and each is handled here rather than left to the tracker:

* **The bonnet hides the near road.**  The front camera sits behind the bonnet (camera 1.2 m
  ahead of the vehicle origin at 1.45 m; bonnet front edge 2.25 m ahead at 1.23 m), so the road
  closer than about 7 m to the camera never appears in the image: everything below the
  *clip row* (row 415.8 of the 640 x 640 camera) is bonnet.  A box whose bottom lies on that row,
  or on the image's lower edge, ends where the view ends, not at the feet: the feet are only
  known to be *nearer* than the clip row's ground distance.  Reading that row as a range (as a
  plain ground intersection does) freezes the estimate at about 5.9 m from the bumper while the
  pedestrian keeps getting closer, and inflates the lateral offset by the same factor, so a
  pedestrian in the ego path drifts out of the corridor.  Such an observation is
  *range-censored*.  Its bearing is still exact and its top edge still sees the head: with the
  pedestrian's height, learnt by the track while the feet were visible (the box top at a known
  range gives it), the head's elevation gives the range (``GroundObservation.pseudo``); without a
  height it is a bearing with a range bound.
* **The street is not one plane.**  Sidewalks are 0.12 m slabs beyond the kerbs; a pedestrian
  on them intersected with z = 0 comes out about 8 % too far (``RoadSurface``).
* **Nearer objects hide feet too.**  In a crowd a pedestrian's legs disappear behind a nearer
  one; a modal box then ends on the occluder, above the feet, and its bottom row is a range
  bound like the bonnet's (``bottom_occluded``).  Only clean boxes teach a track its height.
* **Pixel errors grow with range.**  A box-bottom error of ``range_sigma_px`` pixels moves the
  ground point along the ray by d^2 / (f h) per pixel and a centre error moves it across by d / f
  per pixel, so each observation carries its own 2-D covariance instead of one fixed radius.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..geometry import CameraModel, Pose2D

FREE_SIGMA_M = 1.0e3        # along-ray sigma carrying no range information
BOUND_SIGMA_M = 0.5         # along-ray sigma pulling a censored track back inside its range bounds
HEIGHT_PRIOR_M = (1.70, 0.12)     # pedestrian height (mean, sigma) before a track has measured it
HEIGHT_LIMITS_M = (0.9, 2.3)      # a measured height outside this is not a standing pedestrian's
HEIGHT_SIGMA_FLOOR_M = 0.04       # per-frame head-height noise floor (gait bob, head pose)


def ground_clip_row(cam: CameraModel, bonnet_front_x: float, bonnet_top_z: float, half_width: float = 0.9) -> float:
    """Image row below which the vehicle's own bonnet hides the road (the image height if it
    never does).  The bonnet's front top edge runs across the vehicle at ``bonnet_front_x``
    (vehicle frame, ahead of the origin) and height ``bonnet_top_z``."""
    h = float(cam.intr.height)
    if bonnet_front_x <= cam.mount.x or bonnet_top_z >= cam.mount.z:
        return h
    pts = np.array([[bonnet_front_x, y, bonnet_top_z] for y in np.linspace(-half_width, half_width, 9)])
    uv, ok = cam.project_world(pts, Pose2D(0.0, 0.0, 0.0))
    inside = ok & (uv[:, 0] >= 0.0) & (uv[:, 0] <= cam.intr.width)
    if not inside.any():
        return h
    return float(min(h, uv[inside, 1].min()))


@dataclass(frozen=True)
class RoadSurface:
    """Road at z = 0, kerbs and sidewalk slabs at ``sidewalk_z`` for |y| >= ``inner``
    (the scenario's ``RoadSpec``: lanes, parking strips, 0.15 m kerb, 0.12 m slab)."""

    inner: float = math.inf
    sidewalk_z: float = 0.0

    @classmethod
    def from_road(cls, road) -> "RoadSurface":
        from ..scenarios.spec import SIDEWALK_TOP, sidewalk_inner
        return cls(float(sidewalk_inner(road)), float(SIDEWALK_TOP))

    def z(self, x: float, y: float) -> float:
        return self.sidewalk_z if abs(y) >= self.inner else 0.0

    def intersect(self, cam: CameraModel, u: float, v: float, ego: Pose2D) -> Optional[np.ndarray]:
        """Where the pixel's ray first meets the surface (None above the horizon)."""
        g = cam.ground_point(u, v, ego, 0.0)
        if g is None or self.sidewalk_z <= 0.0 or abs(g[1]) < self.inner:
            return g
        s = cam.ground_point(u, v, ego, self.sidewalk_z)
        if s is not None and abs(s[1]) >= self.inner:
            return s
        # the ray meets the kerb face between the road and the slab
        o, d = cam.pixel_ray_world(u, v, ego)
        if abs(d[1]) < 1e-9:
            return g
        t = (math.copysign(self.inner, g[1]) - o[1]) / d[1]
        return o + t * d if t > 0 else g


FLAT = RoadSurface()


@dataclass
class GroundObservation:
    """One box as a ground observation.

    Uncensored: ``point``/``cov`` are the measurement, and ``height``/``height_var`` the head
    height it implies (box top at the measured range).  Censored (bottom on the clip row): a
    bearing ``direction`` from the camera's ground position ``origin``, a range in
    [``r_min``, ``r_max``] (``point`` is the farthest possible position, the ground at the clip
    row), and the top edge's elevation ``top_slope`` (tan of the ray's elevation)."""

    point: np.ndarray
    cov: np.ndarray
    origin: np.ndarray
    direction: np.ndarray
    censored: bool = False
    r_min: float = 0.0
    r_max: float = math.inf
    across_px_m: float = 0.0          # across-ray sigma per metre of range (bearing pixels / f)
    sigma_floor: float = 0.25
    cam_z: float = 0.0                # camera height above the surface the pedestrian stands on
    top_slope: float = math.nan       # tan(elevation) of the ray through the box top
    slope_sigma: float = 0.0          # its sigma (top-edge pixels / f)
    height: Optional[float] = None    # uncensored: implied head height above the surface
    height_var: float = 0.0

    @property
    def range_m(self) -> float:
        return float(np.linalg.norm(self.point - self.origin))

    def _frame(self) -> Tuple[np.ndarray, np.ndarray]:
        e = self.direction
        return e, np.array([-e[1], e[0]])

    def head_range(self, height: float, height_var: float) -> Optional[Tuple[float, float]]:
        """Range (and sigma) at which a pedestrian of this height shows its head on the box top."""
        dz = height - self.cam_z
        if not math.isfinite(self.top_slope) or abs(dz) < 0.05 or abs(self.top_slope) < 1e-3 \
                or (dz > 0) != (self.top_slope > 0):
            return None
        r = dz / self.top_slope
        rel = math.hypot(math.sqrt(max(height_var, 0.0)) / dz, self.slope_sigma / self.top_slope)
        return r, max(self.sigma_floor, r * rel)

    def _censored_measurement(self, r: float, s_r: float) -> Tuple[np.ndarray, np.ndarray]:
        e, n = self._frame()
        s_t = max(self.sigma_floor, r * self.across_px_m)
        return self.origin + r * e, s_r ** 2 * np.outer(e, e) + s_t ** 2 * np.outer(n, n)

    def pseudo(self, p_pred: np.ndarray, height: Optional[float] = None,
               height_var: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Measurement and covariance for a track predicted at ``p_pred`` with measured head
        height ``height`` (None: not measured yet, the population height is assumed with its
        spread).  Uncensored: the box's ground point.  Censored: the point on the observed
        bearing at the range the head gives, kept inside [r_min, r_max]; if the head gives none
        (head at camera height, or cut by the image's top), at the track's own range, which then
        carries no range information unless the track lies outside the bounds."""
        if not self.censored:
            return self.point, self.cov
        if height is None:
            height, height_var = HEIGHT_PRIOR_M[0], HEIGHT_PRIOR_M[1] ** 2
        hr = self.head_range(height, height_var)
        if hr is not None:
            r, s_r = hr
            if not self.r_min <= r <= self.r_max:
                r, s_r = min(max(r, self.r_min), self.r_max), max(s_r, BOUND_SIGMA_M)
            return self._censored_measurement(r, s_r)
        e, _ = self._frame()
        r = float((np.asarray(p_pred[:2]) - self.origin) @ e)
        if self.r_min <= r <= self.r_max:
            return self._censored_measurement(r, FREE_SIGMA_M)
        return self._censored_measurement(min(max(r, self.r_min), self.r_max), BOUND_SIGMA_M)

    def initial(self) -> Tuple[np.ndarray, np.ndarray]:
        """Position and covariance of a new track started from this observation.  A censored one
        starts where the head puts a pedestrian of the population height, if that lies inside
        its range bounds, else mid-way through them, spread over the interval."""
        if not self.censored:
            return self.point, self.cov
        hr = self.head_range(HEIGHT_PRIOR_M[0], HEIGHT_PRIOR_M[1] ** 2)
        if hr is not None and self.r_min <= hr[0] <= self.r_max:
            return self._censored_measurement(hr[0], min(hr[1], 0.5 * (self.r_max - self.r_min)))
        return self._censored_measurement(0.5 * (self.r_min + self.r_max),
                                          max(self.sigma_floor, 0.5 * (self.r_max - self.r_min)))


@dataclass(frozen=True)
class RangingConfig:
    clip_row: Optional[float] = None      # image row where the bonnet starts (None: image bottom)
    clip_tol_px: float = 3.0              # a box bottom this close to the clip row is censored
    range_sigma_px: float = 1.5           # box bottom/top edge error (pixels)
    bearing_sigma_px: float = 2.0         # box-centre error (pixels) -> across-ray sigma
    sigma_floor_m: float = 0.25           # no observation is better than the pedestrian's radius
    near_m: float = 1.3                   # nearest range from the camera a pedestrian can have (bumper + radius)


def observe_box(cam: CameraModel, ego: Pose2D, u: float, v_bottom: float, cfg: RangingConfig,
                surface: RoadSurface = FLAT, v_top: Optional[float] = None,
                occluded: bool = False) -> Optional[GroundObservation]:
    """Ground observation of a box (bottom-centre pixel (u, v_bottom), top row ``v_top``) seen
    from ``ego`` (the vehicle pose at the frame's capture).  ``occluded``: the box bottom lies on a
    nearer object's box, so it bounds the range from above like the bonnet does (a modal box of a
    pedestrian whose legs are hidden ends above the feet).  None above the horizon."""
    clip = min(float(cam.intr.height), cfg.clip_row if cfg.clip_row is not None else float(cam.intr.height))
    censored = occluded or v_bottom >= clip - cfg.clip_tol_px
    v = min(v_bottom, clip)
    g = surface.intersect(cam, u, v, ego)
    if g is None:
        return None
    _, t_wc = cam.cam_to_world(ego)
    origin = np.array([t_wc[0], t_wc[1]])
    delta = g[:2] - origin
    r = float(np.linalg.norm(delta))
    if r < 1e-6:
        return None
    e = delta / r
    n = np.array([-e[1], e[0]])
    across = cfg.bearing_sigma_px / cam.intr.fx
    cam_z = float(t_wc[2] - g[2])
    slope, slope_sigma = math.nan, cfg.range_sigma_px / cam.intr.fy
    if v_top is not None and v_top > 0.5:          # a top cut by the image's upper edge is not the head
        _o, d = cam.pixel_ray_world(u, v_top, ego)
        slope = float(d[2] / max(math.hypot(d[0], d[1]), 1e-9))
    if censored:
        r_max = max(r, cfg.near_m)
        return GroundObservation(g[:2].copy(), np.diag([FREE_SIGMA_M ** 2, FREE_SIGMA_M ** 2]), origin, e, True,
                                 min(cfg.near_m, r_max), r_max, across, cfg.sigma_floor_m, cam_z, slope, slope_sigma)
    s_r = max(cfg.sigma_floor_m, r * r / (cam.intr.fy * max(0.2, cam_z)) * cfg.range_sigma_px)
    s_t = max(cfg.sigma_floor_m, r * across)
    cov = s_r ** 2 * np.outer(e, e) + s_t ** 2 * np.outer(n, n)
    height, height_var = None, 0.0
    if math.isfinite(slope):
        h = cam_z + r * slope
        if HEIGHT_LIMITS_M[0] <= h <= HEIGHT_LIMITS_M[1]:
            height = h
            height_var = max(HEIGHT_SIGMA_FLOOR_M ** 2, (slope * s_r) ** 2 + (r * slope_sigma) ** 2)
    return GroundObservation(g[:2].copy(), cov, origin, e, False, 0.0, math.inf, across, cfg.sigma_floor_m, cam_z,
                             slope, slope_sigma, height, height_var)


def bottom_occluded(box: Tuple[float, float, float, float], others, tol_px: float = 3.0,
                    min_overlap: float = 0.3, duplicate_iou: float = 0.7) -> bool:
    """Whether a box's bottom edge lies on another, nearer object's box: one that reaches lower in
    the image (nearer on the ground), covers the bottom edge vertically and overlaps at least
    ``min_overlap`` of its width.  Near-identical boxes (IoU >= ``duplicate_iou``) are the same
    object, not occluders."""
    x0, y0, x1, y1 = box
    w = max(x1 - x0, 1e-6)
    for b in others:
        bx0, by0, bx1, by1 = b
        if (bx0, by0, bx1, by1) == (x0, y0, x1, y1):
            continue
        if not (by1 > y1 + tol_px and by0 < y1 - tol_px):
            continue
        ov = min(x1, bx1) - max(x0, bx0)
        if ov < min_overlap * w:
            continue
        inter = ov * max(0.0, min(y1, by1) - max(y0, by0))
        union = w * (y1 - y0) + (bx1 - bx0) * (by1 - by0) - inter
        if union > 0 and inter / union >= duplicate_iou:
            continue
        return True
    return False


def in_view(cam: CameraModel, ego: Pose2D, p_world_xy, height: float = 1.0, margin_px: float = 0.0) -> bool:
    """Whether a pedestrian standing at ``p_world_xy`` is inside the camera's view (its body
    centre at ``height`` projects in front of the camera and within the image columns)."""
    uv, ok = cam.project_world(np.array([[float(p_world_xy[0]), float(p_world_xy[1]), height]]), ego)
    if not ok[0]:
        return False
    u = float(uv[0, 0])
    return -margin_px <= u <= cam.intr.width + margin_px
