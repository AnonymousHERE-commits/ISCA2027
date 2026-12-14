"""The fixed longitudinal controller (one law for every comparator).

States
------
CRUISE    track the cruise speed (acceleration limited)
BRAKE     a confirmed hazard requires deceleration; decelerate with the braking law
STOPPED   speed below ``v_stop``; hold zero speed while the hazard persists
MRM       minimal-risk manoeuvre: perception is stale or faulted; decelerate to a stop

Braking law (constant-deceleration stopping model)::

    gap      = s - d_margin                 (front bumper to hazard, minus a safety margin)
    a_req    = v^2 / (2 * max(gap, eps))
    enter BRAKE if a_req >= a_trigger  or  s / v <= ttc_trigger
    stay in BRAKE while a relevant hazard remains (stop before it); hold when stopped
    a_cmd    = clip(max(a_req, a_min_brake), 0, a_max)   rate-limited by jerk_max

Perception health is part of the law, not an afterthought: an observation older than
``max_obs_age_s`` or ``fault_limit`` consecutive failed frames (TIMEOUT, DISCONNECTED,
BACKEND_ERROR, NOT_READY) triggers the declared ``degraded_policy`` -- by default a controlled
stop at ``a_mrm``.  A timeout is never interpreted as "no pedestrian".
"""
from __future__ import annotations

import enum
from dataclasses import asdict, dataclass
from typing import List, Optional

from .hazard import Hazard


class Mode(enum.Enum):
    CRUISE = "CRUISE"
    BRAKE = "BRAKE"
    STOPPED = "STOPPED"
    MRM = "MRM"


@dataclass
class LongitudinalConfig:
    v_cruise: float = 30 / 3.6
    a_accel: float = 1.5
    a_trigger: float = 2.0
    ttc_trigger: float = 2.5
    a_min_brake: float = 3.0
    a_max: float = 8.0
    jerk_max: float = 30.0
    d_margin: float = 2.0
    v_stop: float = 0.15
    hold_distance_m: float = 25.0
    hold_after_clear_s: float = 1.0
    max_obs_age_s: float = 0.25
    fault_limit: int = 3
    degraded_policy: str = "stop"      # "stop" | "slow" | "hold"
    a_mrm: float = 3.0
    v_slow: float = 10 / 3.6

    def __post_init__(self) -> None:
        if self.degraded_policy not in ("stop", "slow", "hold"):
            raise ValueError("degraded_policy must be stop, slow or hold")

    def to_dict(self):
        return asdict(self)


@dataclass
class Command:
    v_cmd: float
    a_cmd: float              # positive = deceleration
    mode: Mode
    reason: str
    hazard_id: Optional[int] = None
    hazard_gap_m: Optional[float] = None
    obs_age_s: Optional[float] = None


class LongitudinalController:
    def __init__(self, cfg: Optional[LongitudinalConfig] = None):
        self.cfg = cfg or LongitudinalConfig()
        self.mode = Mode.CRUISE
        # The command starts from rest and ramps at a_accel from the measured speed, so a run-up
        # from standstill is identical whether or not perception was ready at the first tick.
        self.v_cmd = 0.0
        self.a_cmd = 0.0
        self._clear_since: Optional[float] = None
        self._hold_a: Optional[float] = None
        self.faults = 0
        self.mrm_entries = 0
        self.brake_onsets = 0

    def note_frame(self, ok: bool) -> None:
        """Called once per resolved frame: OK resets, a fault increments the counter.
        Drops (busy/stale) are neither: they are expected under overload and covered by the
        observation-age bound."""
        self.faults = 0 if ok else self.faults + 1

    def note_fault(self) -> None:
        self.faults += 1

    def _degraded(self, obs_age_s: Optional[float]) -> Optional[str]:
        if obs_age_s is None:
            return "no observation yet"
        if obs_age_s > self.cfg.max_obs_age_s:
            return f"observation age {obs_age_s * 1e3:.0f} ms > {self.cfg.max_obs_age_s * 1e3:.0f} ms"
        if self.faults >= self.cfg.fault_limit:
            return f"{self.faults} consecutive perception faults"
        return None

    def step(self, t: float, dt: float, v: float, hazards: List[Hazard], obs_age_s: Optional[float]) -> Command:
        c = self.cfg
        relevant = [h for h in hazards if h.relevant]
        target = min(relevant, key=lambda h: h.s_m) if relevant else None
        a_req = None
        if target is not None:
            gap = max(target.s_m - c.d_margin, 1e-3)
            a_req = v * v / (2.0 * gap)
            ttc = target.s_m / v if v > 0.1 else float("inf")
            # entering BRAKE needs the trigger; once braking for a hazard the controller keeps
            # braking while a relevant hazard remains (stop before it, not mere mitigation), and
            # a stopped vehicle holds while a relevant hazard stays within reach
            enter = a_req >= c.a_trigger or ttc <= c.ttc_trigger
            latched = self.mode in (Mode.BRAKE, Mode.STOPPED)
            holding = v <= c.v_stop and target.s_m <= c.hold_distance_m
            braking_needed = enter or latched or holding
        else:
            braking_needed = False
        degraded = self._degraded(obs_age_s)

        reason = ""
        a_des = 0.0
        if braking_needed:
            if self.mode not in (Mode.BRAKE, Mode.STOPPED):
                self.brake_onsets += 1
            self.mode = Mode.BRAKE if v > c.v_stop else Mode.STOPPED
            a_des = min(c.a_max, max(a_req, c.a_min_brake)) if v > c.v_stop else 0.0
            reason = f"hazard {target.track_id} gap {target.s_m:.1f} m"
            self._clear_since = None
            self._hold_a = None
        elif self.mode in (Mode.BRAKE, Mode.STOPPED):
            if self._clear_since is None:
                self._clear_since = t
            if t - self._clear_since < c.hold_after_clear_s:
                # a hazard that vanishes during a stop is more often a perception dropout than
                # a pedestrian who left: keep the deceleration reached so far for the hold time
                if self._hold_a is None:
                    self._hold_a = max(self.a_cmd, c.a_min_brake)
                a_des = self._hold_a if v > c.v_stop else 0.0
                reason = "hazard cleared, holding"
            else:
                self.mode = Mode.CRUISE
                reason = "resume"
        if not braking_needed and degraded is not None and self.mode is not Mode.STOPPED:
            if self.mode is not Mode.MRM:
                self.mrm_entries += 1
            self.mode = Mode.MRM
            reason = "degraded: " + degraded
        elif self.mode is Mode.MRM and degraded is None:
            self.mode = Mode.CRUISE
            reason = "perception recovered"

        if self.mode is Mode.MRM:
            if c.degraded_policy == "stop":
                a_des = c.a_mrm
            elif c.degraded_policy == "slow":
                a_des = c.a_mrm if v > c.v_slow else 0.0
            else:
                a_des = 0.0

        # jerk-limited deceleration command
        da = max(-c.jerk_max * dt, min(c.jerk_max * dt, a_des - self.a_cmd))
        self.a_cmd = max(0.0, self.a_cmd + da)
        if self.a_cmd > 0.0:
            self.v_cmd = max(0.0, min(self.v_cmd, v) - self.a_cmd * dt)
        elif self.mode is Mode.CRUISE:
            self.v_cmd = min(c.v_cruise, max(self.v_cmd, v) + c.a_accel * dt)
        elif self.mode is Mode.MRM and c.degraded_policy == "hold":
            self.v_cmd = max(self.v_cmd, 0.0)
        if self.mode is Mode.BRAKE and v <= c.v_stop:
            self.mode = Mode.STOPPED
        if self.mode is Mode.STOPPED:
            self.v_cmd = 0.0
        return Command(self.v_cmd, self.a_cmd, self.mode, reason or self.mode.value,
                       None if target is None else target.track_id, None if target is None else target.s_m, obs_age_s)
