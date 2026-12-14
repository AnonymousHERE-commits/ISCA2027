"""Lockstep bookkeeping (ROS-free, unit-tested).

Rule enforced by the lockstep driver: the world never advances past a camera capture until
that frame is resolved by the perception node, and never past a control tick until the
controller has ticked.  Perception delay is then re-applied on the simulation clock by the
controller's latency injector (``deployment`` or ``measured``), so the wall-clock speed of the
detector (workstation GPU, or the VE2302 behind 1 GbE) cannot change what the vehicle
experiences.

Boundaries are therefore the union of
* predicted capture stamps: Gazebo renders a free-running camera at the first physics step at
  or after each period boundary; a learned per-camera offset absorbs a one-step convention
  difference (observed on the first frames),
* control ticks: multiples of the control period (the controller's sim-time timer),
* an optional maximum chunk.

Waiting is driven by observation: a capture counts once its camera_info stamp has been seen,
and it is resolved once the perception node has published its FrameTiming.

When every result is released a known minimum time after its capture (the *result horizon*:
``declared`` latency, or the fixed part of ``deployment``), the rule relaxes without changing
what the vehicle experiences: the world may run on while the detector works, up to the
earliest release, and must not reach ``capture + horizon`` before the controller holds the
result (``note_acked``).  The detector then works while the world renders and the controller
ticks, instead of the world standing still for every frame; ``StepPacer`` spreads the steps
over the detector's round trip so that the scene moves at one steady pace.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple


class LockstepBook:
    def __init__(self, camera_rates_hz: Dict[int, float], control_period_ns: int, step_ns: int = 1_000_000,
                 max_chunk_ns: int = 0, tolerance_ns: Optional[int] = None):
        if control_period_ns <= 0 or step_ns <= 0:
            raise ValueError("periods must be positive")
        self.step_ns = int(step_ns)
        self.control_period_ns = int(control_period_ns)
        self.max_chunk_ns = int(max_chunk_ns)
        self.tolerance_ns = int(tolerance_ns if tolerance_ns is not None else 2 * self.step_ns)
        self.periods = {int(c): int(round(1e9 / r)) for c, r in camera_rates_hz.items()}
        self.offset_ns: Dict[int, int] = {c: 0 for c in self.periods}
        self.captured: Dict[int, Set[int]] = {c: set() for c in self.periods}
        self.resolved: Dict[int, Set[int]] = {c: set() for c in self.periods}
        self.acked: Dict[int, Set[int]] = {c: set() for c in self.periods}
        self.last_control_ns = -1

    # ---------------------------------------------------------------- predictions
    def _ceil_step(self, t: int) -> int:
        return -(-int(t) // self.step_ns) * self.step_ns

    def predicted_captures(self, camera: int, t_from: int, t_to: int) -> List[int]:
        """Predicted capture stamps of a camera in (t_from, t_to]."""
        p, off = self.periods[camera], self.offset_ns.get(camera, 0)
        out: List[int] = []
        k = max(0, (t_from - off) // p - 1)
        while True:
            t = self._ceil_step(k * p) + off
            if t > t_to:
                return out
            if t > t_from:
                out.append(t)
            k += 1

    def next_capture(self, camera: int, t: int) -> int:
        p = self.periods[camera]
        nxt = self.predicted_captures(camera, t, t + 2 * p + 2 * self.step_ns)
        return nxt[0]

    def next_tick(self, t: int) -> int:
        return self._ceil_step((t // self.control_period_ns + 1) * self.control_period_ns)

    def next_boundary(self, t: int) -> int:
        cands = [self.next_tick(t)] + [self.next_capture(c, t) for c in self.periods]
        if self.max_chunk_ns > 0:
            cands.append(t + self.max_chunk_ns)
        return max(min(cands), t + self.step_ns)

    def captures_in(self, t_from: int, t_to: int) -> List[Tuple[int, int]]:
        return [(c, s) for c in self.periods for s in self.predicted_captures(c, t_from, t_to)]

    # ---------------------------------------------------------------- observations
    def note_captured(self, camera: int, stamp_ns: int) -> None:
        self.captured.setdefault(int(camera), set()).add(int(stamp_ns))

    def note_resolved(self, camera: int, stamp_ns: int) -> None:
        self.resolved.setdefault(int(camera), set()).add(int(stamp_ns))

    def note_control(self, t_ns: int) -> None:
        self.last_control_ns = max(self.last_control_ns, int(t_ns))

    def note_acked(self, camera: int, stamp_ns: int) -> None:
        """The controller holds the result of this frame (it acknowledged it)."""
        self.acked.setdefault(int(camera), set()).add(int(stamp_ns))

    def observed(self, camera: int, predicted_ns: int, after_ns: Optional[int] = None) -> Optional[int]:
        """The observed capture stamp matching a predicted one (within tolerance), if any."""
        lo = predicted_ns - self.tolerance_ns
        hi = predicted_ns + (after_ns if after_ns is not None else self.tolerance_ns)
        hits = [s for s in self.captured.get(camera, ()) if lo <= s <= hi]
        return min(hits, key=lambda s: abs(s - predicted_ns)) if hits else None

    def learn_offset(self, camera: int, predicted_ns: int, observed_ns: int) -> int:
        """Shift later predictions of this camera so that they land on observed stamps."""
        self.offset_ns[camera] = self.offset_ns.get(camera, 0) + int(observed_ns) - int(predicted_ns)
        return self.offset_ns[camera]

    def unresolved(self, up_to_ns: int) -> List[Tuple[int, int]]:
        """Captured frames stamped at or before ``up_to_ns`` without a FrameTiming yet."""
        return sorted((c, s) for c, caps in self.captured.items() for s in caps
                      if s <= up_to_ns and s not in self.resolved.get(c, ()))

    def unacked(self, up_to_ns: int) -> List[Tuple[int, int]]:
        """Captured frames stamped at or before ``up_to_ns`` whose result the controller does not
        hold yet."""
        return sorted((c, s) for c, caps in self.captured.items() for s in caps
                      if s <= up_to_ns and s not in self.acked.get(c, ()))

    def held_before(self, target_ns: int, horizon_ns: int) -> bool:
        """Whether the world may advance to ``target_ns``: every frame whose earliest release
        (capture + horizon) is at or before the target has its result held by the controller."""
        return not self.unacked(target_ns - int(horizon_ns))

    def give_up(self, items: List[Tuple[int, int]]) -> None:
        """Stop waiting for these frames (the perception node still resolves them, e.g. as
        TIMEOUT; the driver reports them as late)."""
        for c, s in items:
            self.note_resolved(c, s)
            self.note_acked(c, s)

    def control_ready(self, t_ns: int) -> bool:
        """The controller has ticked for the latest tick at or before ``t_ns``."""
        last_tick = (t_ns // self.control_period_ns) * self.control_period_ns
        if last_tick <= 0:
            return True
        return self.last_control_ns >= last_tick

    def prune(self, before_ns: int) -> None:
        for d in (self.captured, self.resolved, self.acked):
            for c in d:
                d[c] = {s for s in d[c] if s >= before_ns}


class StepPacer:
    """When the world may run on while the detector works, hold each step until the wall clock is
    due, so that the scene advances at one steady rate rather than rushing to the next release
    and standing there until the result comes.

    The rate is the simulated time between frames the detector took over its round trip (wall
    time from the capture to the controller holding the result), times ``margin`` so that the
    world reaches the release just after the result, and never more than ``max_rtf`` times real
    time.  Behind schedule by more than ``behind_s`` (a slow step, a late result) the schedule
    restarts from now instead of rushing to catch up."""

    def __init__(self, max_rtf: float = 1.0, margin: float = 0.95, alpha: float = 0.3, min_samples: int = 2,
                 behind_s: float = 0.25):
        self.max_rtf = float(max_rtf)
        self.margin = float(margin)
        self.alpha = float(alpha)
        self.min_samples = int(min_samples)
        self.behind_s = float(behind_s)
        self.rtt_s: Optional[float] = None
        self.cycle_s: Optional[float] = None
        self.samples = 0
        self._last_stamp: Optional[int] = None
        self._anchor: Optional[Tuple[int, float, float]] = None     # (sim ns, wall s, rate)

    def note_round_trip(self, stamp_ns: int, rtt_s: float) -> None:
        """A frame the detector took: its capture stamp and its round trip in wall seconds."""
        if rtt_s <= 0.0:
            return
        a = self.alpha
        self.rtt_s = rtt_s if self.rtt_s is None else (1.0 - a) * self.rtt_s + a * rtt_s
        if self._last_stamp is not None and stamp_ns > self._last_stamp:
            gap = (stamp_ns - self._last_stamp) * 1e-9
            self.cycle_s = gap if self.cycle_s is None else (1.0 - a) * self.cycle_s + a * gap
        self._last_stamp = int(stamp_ns)
        self.samples += 1

    def rate(self) -> Optional[float]:
        """Simulated seconds per wall second (None until the round trip has been measured)."""
        if self.samples < self.min_samples or not self.rtt_s or not self.cycle_s:
            return None
        return min(self.max_rtf, self.margin * self.cycle_s / self.rtt_s)

    def due(self, sim_now_ns: int, target_ns: int, wall_now: float) -> float:
        """Wall time at which the world may be stepped from ``sim_now_ns`` to ``target_ns``."""
        r = self.rate()
        if r is None or r <= 0.0:
            self._anchor = None
            return wall_now
        if self._anchor is None or abs(r - self._anchor[2]) > 0.1 * self._anchor[2]:
            self._anchor = (int(sim_now_ns), wall_now, r)
        t0, w0, ra = self._anchor
        if wall_now - (w0 + (sim_now_ns - t0) * 1e-9 / ra) > self.behind_s:
            self._anchor = (int(sim_now_ns), wall_now, ra)
            t0, w0 = int(sim_now_ns), wall_now
        return w0 + (target_ns - t0) * 1e-9 / ra
