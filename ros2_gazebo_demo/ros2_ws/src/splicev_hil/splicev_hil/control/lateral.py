"""Pure-pursuit lane keeping on a known centreline (ego-state input declared to all comparators).

The lateral task is not under study; it only keeps the ego in its lane so that the
longitudinal response to perception is comparable.  The path is a polyline in the world.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence, Tuple

import numpy as np

from ..geometry import Pose2D


@dataclass
class LateralConfig:
    lookahead_min_m: float = 5.0
    lookahead_gain_s: float = 0.8
    wheelbase_m: float = 2.7
    max_steer_rad: float = 0.5

    def to_dict(self):
        return asdict(self)


class PurePursuit:
    def __init__(self, path_xy: Sequence[Tuple[float, float]], cfg: LateralConfig = LateralConfig()):
        self.path = np.asarray(path_xy, dtype=np.float64).reshape(-1, 2)
        if len(self.path) < 2:
            raise ValueError("the path needs at least two points")
        self.cfg = cfg
        seg = np.diff(self.path, axis=0)
        self.seg_len = np.hypot(seg[:, 0], seg[:, 1])
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])

    def _project(self, p: np.ndarray) -> float:
        best, best_s = float("inf"), 0.0
        for i, (a, b) in enumerate(zip(self.path[:-1], self.path[1:])):
            ab = b - a
            t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))
            q = a + t * ab
            d = float(np.hypot(*(p - q)))
            if d < best:
                best, best_s = d, self.cum[i] + t * self.seg_len[i]
        return best_s

    def _point_at(self, s: float) -> np.ndarray:
        s = float(np.clip(s, 0.0, self.cum[-1]))
        i = int(np.searchsorted(self.cum, s, side="right") - 1)
        i = min(i, len(self.seg_len) - 1)
        t = (s - self.cum[i]) / max(self.seg_len[i], 1e-12)
        return self.path[i] + t * (self.path[i + 1] - self.path[i])

    def steer(self, ego: Pose2D, v: float) -> Tuple[float, float]:
        """(steering angle, yaw rate) for the current pose and speed."""
        ld = max(self.cfg.lookahead_min_m, self.cfg.lookahead_gain_s * v)
        s = self._project(np.array([ego.x, ego.y]))
        goal = self._point_at(s + ld)
        dx, dy = goal[0] - ego.x, goal[1] - ego.y
        alpha = math.atan2(dy, dx) - ego.yaw
        alpha = math.atan2(math.sin(alpha), math.cos(alpha))
        kappa = 2.0 * math.sin(alpha) / ld
        delta = max(-self.cfg.max_steer_rad, min(self.cfg.max_steer_rad, math.atan(kappa * self.cfg.wheelbase_m)))
        omega = v * math.tan(delta) / self.cfg.wheelbase_m
        return delta, omega
