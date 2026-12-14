"""Exact pedestrian kinematics shared by the Gazebo plugin and the kinematic simulator.

The ``splicev::PedestrianScript`` Gazebo system and :class:`PedestrianMotion` implement the
same rule, so the evaluator can reconstruct every pedestrian position from the scenario file
and the recorded trigger time:

* before the trigger the pedestrian stands at ``start``;
* the trigger fires at the first simulation step at which the ego's front-bumper gap to
  ``start.x`` is at most ``trigger_gap`` (or at ``start_delay`` when no gap is given);
* afterwards the pedestrian moves along the straight segment start -> end at ``speed`` and
  stops at ``end``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from .spec import PedestrianSpec


@dataclass
class PedestrianMotion:
    spec: PedestrianSpec
    ego_front_offset: float = 2.25
    t_start: Optional[float] = None

    def update_trigger(self, t: float, ego_x: float) -> bool:
        """Advance the trigger state at simulation time ``t``; returns True when it fires now."""
        if self.t_start is not None or self.spec.speed <= 0:
            return False
        if self.spec.trigger_gap is None:
            fire = t >= self.spec.start_delay
        else:
            fire = self.spec.start[0] - (ego_x + self.ego_front_offset) <= self.spec.trigger_gap
        if fire:
            self.t_start = t
        return fire

    def walked(self, t: float) -> float:
        if self.t_start is None or t <= self.t_start:
            return 0.0
        return min(self.spec.path_length, self.spec.speed * (t - self.t_start))

    def position(self, t: float) -> Tuple[float, float]:
        L = self.spec.path_length
        if L <= 0:
            return self.spec.start
        a = self.walked(t) / L
        sx, sy = self.spec.start
        ex, ey = self.spec.end
        return (sx + a * (ex - sx), sy + a * (ey - sy))

    def velocity(self, t: float) -> Tuple[float, float]:
        if self.t_start is None or t < self.t_start or self.walked(t) >= self.spec.path_length:
            return (0.0, 0.0)
        h = self.spec.heading
        return (self.spec.speed * math.cos(h), self.spec.speed * math.sin(h))

    @property
    def started(self) -> bool:
        return self.t_start is not None
