"""ROS-free pieces of the controller node (unit-tested without rclpy).

* ``OdomHistory``    ego poses on the simulation clock; pose and speed at any stamp
                     (linear interpolation, clamped at both ends), so each perception result is
                     projected to the ground with the ego pose *at its capture time*
* ``release_ns``     when a result becomes usable by the controller in lockstep runs (defined in
                     ``splicev_hil.control.latency``, so the evaluation applies the same rule)
"""
from __future__ import annotations

import math
from bisect import bisect_left
from collections import deque
from typing import Deque, Optional, Tuple

from splicev_hil.control.latency import LATENCY_MODES, DeploymentLatency, release_ns  # noqa: F401
from splicev_hil.geometry import Pose2D


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class OdomHistory:
    """(t_ns, x, y, yaw, v) samples in increasing time order."""

    def __init__(self, maxlen: int = 4000, max_speed: float = 70.0):
        self._s: Deque[Tuple[int, float, float, float, float]] = deque(maxlen=maxlen)
        self._t: Deque[int] = deque(maxlen=maxlen)
        self.max_speed = float(max_speed)

    def __len__(self) -> int:
        return len(self._s)

    def add(self, t_ns: int, x: float, y: float, yaw: float, v_reported: float = 0.0) -> None:
        """Add a sample.  The speed is the world-frame finite difference to the previous sample
        (independent of the frame the odometry twist is expressed in); the reported speed is
        used for the first sample only, and only when plausible (Gazebo's OdometryPublisher
        differentiates its first pose against the origin, which can report hundreds of m/s).
        Samples not newer than the last are ignored."""
        t_ns = int(t_ns)
        v = float(v_reported) if abs(float(v_reported)) <= self.max_speed else 0.0
        if self._s:
            t0, x0, y0, _, _ = self._s[-1]
            if t_ns <= t0:
                return
            v = math.hypot(x - x0, y - y0) / ((t_ns - t0) * 1e-9)
        self._s.append((t_ns, float(x), float(y), float(yaw), v))
        self._t.append(t_ns)

    def at(self, t_ns: int) -> Optional[Tuple[Pose2D, float]]:
        if not self._s:
            return None
        i = bisect_left(self._t, int(t_ns))
        if i <= 0:
            o = self._s[0]
        elif i >= len(self._t):
            o = self._s[-1]
        else:
            a, b = self._s[i - 1], self._s[i]
            w = (t_ns - a[0]) / max(b[0] - a[0], 1)
            dyaw = math.atan2(math.sin(b[3] - a[3]), math.cos(b[3] - a[3]))
            o = (int(t_ns), a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w, a[3] + dyaw * w,
                 a[4] + (b[4] - a[4]) * w)
        return Pose2D(o[1], o[2], o[3]), o[4]

    def latest_ns(self) -> Optional[int]:
        return self._t[-1] if self._t else None
