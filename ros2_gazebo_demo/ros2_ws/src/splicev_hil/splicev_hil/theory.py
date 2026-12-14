"""Closed-form models of the vehicle experiment: when, and by how much, a detector's
properties can change what the vehicle does.

The experiment asks one chained question::

    detector property  ->  decision delay  ->  stopping margin  ->  outcome
    per-frame recall        frames, latency,     metres               stop / contact
    under occlusion,        control tick
    latency, service

This module gives every link in closed form, or as an exact small dynamic program, with the
controller's own parameters.  The simulators and the hardware-in-the-loop runs are checked
against it (``test_theory.py``), and it shows a reader *where* in the scenario space a detector
can change the outcome at all.

1. Braking           jerk-limited stopping distance ``d(v)`` including the actuation lag
2. Decision budget   critical delay ``delta* = TTC - (r + d(v)) / v`` (and its exact version when the
                     pedestrian leaves the ego's path first); margin ``v (delta* - delta)``
3. Visibility        top-view visible share of a pedestrian emerging behind an occluder
4. Confirmation      exact distribution of the k-of-n confirmation frame (independent or
                     Markov-correlated detections, time-varying recall)
5. Outcome           ``P(contact) = P(delta > delta*)``, the decision delay bracketed by a
                     parallel and a serial combination of confirmation and the tracker's verdict
6. Regimes           infeasible / critical / slack for a scenario
7. Multi-camera      deterministic service of N cameras (aligned, staggered, priority, uplink)
8. Energy            ``E(R)``, idle share, the manuscript's non-inferiority margin and its
                     break-even idle-power difference
9. Scale             what a millisecond of latency and a frame of recall are worth in metres

Every function states its assumptions; nothing here is a measurement.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

ArrayLike = Union[float, Sequence[float], np.ndarray]


# =========================================================================== 1. braking

@dataclass(frozen=True)
class BrakingModel:
    """Brake response from onset to standstill.

    The controller raises the commanded deceleration at ``jerk`` up to ``a_max`` (the critical
    case: the required deceleration exceeds the cap), integrates it into the speed command, and
    the vehicle follows the speed command with a first-order lag ``tau``
    (``dv/dt = (v_cmd - v) / tau``).  Defaults are the repository's controller
    (``configs/controller.yaml``: a_max 8 m/s^2, jerk 30 m/s^3, 50 Hz) and the kinematic
    simulator's speed loop (``tau`` 0.15 s).

    ``control_hz = None`` is the continuous-time model with the closed form below; a rate makes
    the command the controller's own discrete law (update at each tick, held in between), which
    starts braking within the onset tick and therefore stops about ``v / control_hz`` shorter.
    """

    a_max: float = 8.0
    jerk: float = 30.0
    tau: float = 0.15
    control_hz: Optional[float] = None

    @classmethod
    def from_controller(cls, lon_cfg, tau: float = 0.15, control_hz: Optional[float] = None) -> "BrakingModel":
        return cls(float(lon_cfg.a_max), float(lon_cfg.jerk_max), float(tau), control_hz)

    def continuous(self) -> "BrakingModel":
        return BrakingModel(self.a_max, self.jerk, self.tau, None)

    def command_distance(self, v: float) -> float:
        """Distance covered by the speed command from onset to zero.

        Continuous: with ``v > a^2/(2j)`` it is ``v^2/(2a) + v a/(2j) - a^3/(24 j^2)``; otherwise the
        command reaches zero during the ramp after ``sqrt(2v/j)`` having covered ``2/3 v t``.
        Discrete: the exact sum of the held command over the ticks."""
        a, j = self.a_max, self.jerk
        if v <= 0.0:
            return 0.0
        if self.control_hz:
            dt = 1.0 / self.control_hz
            v_cmd, a_cmd, x = v, 0.0, 0.0
            while v_cmd > 0.0:
                a_cmd = min(a, a_cmd + j * dt)
                v_cmd = max(0.0, v_cmd - a_cmd * dt)
                x += v_cmd * dt
            return x
        if v <= a * a / (2.0 * j):
            return 2.0 / 3.0 * v * math.sqrt(2.0 * v / j)
        return v * v / (2.0 * a) + v * a / (2.0 * j) - a ** 3 / (24.0 * j * j)

    def command_time(self, v: float) -> float:
        a, j = self.a_max, self.jerk
        if v <= 0.0:
            return 0.0
        if v <= a * a / (2.0 * j):
            return math.sqrt(2.0 * v / j)
        return a / j + (v - a * a / (2.0 * j)) / a

    def stopping_distance(self, v: float) -> float:
        """``command_distance(v) + tau v``.  For a first-order loop
        ``int (v - v_cmd) dt = tau (v(0) - v(inf)) = tau v``, whatever the command's shape, so the
        lag adds exactly ``tau v`` (the vehicle's own deceleration never exceeds the command's)."""
        return self.command_distance(v) + self.tau * v

    def profile(self, v0: float, dt: float = 1e-3, horizon: float = 30.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Onset-relative trajectory ``(t, distance, speed)`` by integrating the model; the end
        point equals :meth:`stopping_distance` up to the integration step."""
        ts, xs, vs = [0.0], [0.0], [v0]
        v_cmd, v, a_cmd, x, t = v0, v0, 0.0, 0.0, 0.0
        tick = 1.0 / self.control_hz if self.control_hz else None
        next_tick = 0.0
        while t < horizon and (v > 1e-4 or v_cmd > 0.0):
            if tick is None:
                a_cmd = min(self.a_max, a_cmd + self.jerk * dt)
                v_cmd = max(0.0, v_cmd - a_cmd * dt)
            elif t >= next_tick - 1e-12:
                a_cmd = min(self.a_max, a_cmd + self.jerk * tick)
                v_cmd = max(0.0, v_cmd - a_cmd * tick)
                next_tick += tick
            if self.tau > 0:
                # exact step of the first-order lag towards the held command
                v = v_cmd + (v - v_cmd) * math.exp(-dt / self.tau)
                x += v_cmd * dt + (vs[-1] - v_cmd) * self.tau * (1.0 - math.exp(-dt / self.tau))
            else:
                v = v_cmd
                x += v * dt
            t += dt
            ts.append(t)
            xs.append(x)
            vs.append(v)
        return np.asarray(ts), np.asarray(xs), np.asarray(vs)


# =========================================================================== 2. decision budget

def occluder_face(spec, ped) -> Optional[float]:
    """``y`` of the lane-side face a pedestrian walking towards the ego's lane (``+y``) steps out
    from behind: the highest face among the occluders between its start and the ego's lane
    (``None``: nothing hides it).  Occluders beyond the lane -- the far-side parked vehicles and
    poles of ``crowd_crossing`` -- do not hide a pedestrian on the near side."""
    sy = ped.start[1]
    faces = [o.y + o.width / 2.0 for o in spec.occluders if sy < o.y + o.width / 2.0 <= spec.ego.y]
    return max(faces) if faces else None


def emergence_time(spec, ped) -> float:
    """Seconds after a pedestrian starts walking until its leading edge clears the occluder face
    (0 when it walks away from the near side or nothing hides it)."""
    L = math.hypot(ped.end[0] - ped.start[0], ped.end[1] - ped.start[1])
    uy = (ped.end[1] - ped.start[1]) / L if L > 0 else 0.0
    face = occluder_face(spec, ped)
    if uy <= 0 or face is None or ped.speed <= 0:
        return 0.0
    return max(0.0, (face - ped.start[1]) - ped.radius) / (ped.speed * uy)


@dataclass(frozen=True)
class Crossing:
    """A pedestrian crossing the ego's path, on a clock that starts at emergence (``t = 0``).

    ``v``      ego speed at emergence, held until brake onset (m/s)
    ``ttc``    time for the ego front to reach the pedestrian's centreline at speed ``v`` (s)
    ``r_ped``  pedestrian radius (m): contact when the front comes within ``r_ped`` of it
    ``t_in``   when the pedestrian enters the band swept by the ego, ``|y - y_ego| <= w/2 + r``
    ``t_out``  when it leaves that band (``inf``: it stays)

    Contact happens if the ego front reaches ``gap = v ttc - r_ped`` while the pedestrian is in
    the band.  Treating the band as a rectangle slightly overstates contact at the corners."""

    v: float
    ttc: float
    r_ped: float = 0.25
    t_in: float = 0.0
    t_out: float = math.inf

    @property
    def gap(self) -> float:
        return self.v * self.ttc - self.r_ped

    @classmethod
    def from_spec(cls, spec, ped_name: str = "ped_1") -> "Crossing":
        """The crossing of one hazard pedestrian of an ``occluded_crossing`` or ``crowd_crossing``
        spec (or any spec whose pedestrian walks straight across the ego lane after a distance
        trigger)."""
        ped = next(p for p in spec.pedestrians if p.name == ped_name)
        ego = spec.ego
        v = ego.v0
        sx, sy = ped.start
        ex, ey = ped.end
        L = math.hypot(ex - sx, ey - sy)
        uy = (ey - sy) / L if L > 0 else 0.0
        t_emerge = emergence_time(spec, ped)
        half = ego.width / 2.0 + ped.radius
        lo, hi = ego.y - half, ego.y + half
        if ped.speed <= 0 or uy == 0:
            t_in, t_out = 0.0, math.inf
        else:
            vy = ped.speed * uy
            ta, tb = sorted(((lo - sy) / vy, (hi - sy) / vy))
            t_in, t_out = max(0.0, ta - t_emerge), max(0.0, tb - t_emerge)
        gap_at_emergence = ped.trigger_gap - v * t_emerge if ped.trigger_gap is not None else math.nan
        return cls(v, gap_at_emergence / v, ped.radius, t_in, t_out)


def critical_delay_closed_form(v: float, ttc: float, braking: BrakingModel, r_ped: float = 0.25) -> float:
    """``delta* = TTC - (r_ped + d(v)) / v``: the latest brake onset after emergence that still
    stops before a pedestrian who stays in the path (``t_out`` beyond the stop)."""
    if v <= 0:
        return math.inf
    return ttc - (r_ped + braking.stopping_distance(v)) / v


def front_position(crossing: Crossing, braking: BrakingModel, delay: float, t: ArrayLike,
                   _profile: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None) -> np.ndarray:
    """Ego-front travel since emergence at times ``t`` for a brake onset at ``delay``."""
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    pt, px, _ = _profile if _profile is not None else braking.profile(crossing.v)
    after = np.interp(np.clip(t - delay, 0.0, None), pt, px, right=px[-1])
    return np.where(t <= delay, crossing.v * t, crossing.v * delay + after)


def outcome(crossing: Crossing, braking: BrakingModel, delay: float,
            _profile: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None) -> Dict[str, float]:
    """Contact and the stopping margin for a brake onset ``delay`` s after emergence.

    ``margin_m`` is the distance between the ego front and the pedestrian's near edge when the
    pedestrian leaves the band or the ego stops, whichever is first (negative: contact)."""
    prof = _profile if _profile is not None else braking.profile(crossing.v)
    t_stop = delay + float(prof[0][-1])
    t_end = min(crossing.t_out, t_stop)
    x_end = float(front_position(crossing, braking, delay, t_end, prof)[0])
    margin = crossing.gap - x_end
    return {"contact": bool(margin < 0.0), "margin_m": margin, "t_end_s": t_end, "stops": bool(t_stop <= crossing.t_out)}


def critical_delay(crossing: Crossing, braking: BrakingModel, tol: float = 1e-4) -> float:
    """Largest brake-onset delay without contact (``-inf``: contact even when braking at
    emergence; ``inf``: no contact even without braking).

    Equals :func:`critical_delay_closed_form` when the pedestrian is still in the band at the
    stop; when it leaves the band first, the pedestrian's exit buys extra delay."""
    prof = braking.profile(crossing.v)
    no_brake = outcome(crossing, braking, 1e9, prof)
    if not no_brake["contact"]:
        return math.inf
    if outcome(crossing, braking, 0.0, prof)["contact"]:
        return -math.inf
    lo, hi = 0.0, max(crossing.ttc, min(crossing.t_out, 60.0)) + 1.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if outcome(crossing, braking, mid, prof)["contact"]:
            hi = mid
        else:
            lo = mid
    return lo


def hazard_crossings(spec, ref: str = "ped_1") -> Dict[str, Crossing]:
    """Every hazard pedestrian's crossing of the ego's band on the clock and distances of
    ``ref``'s emergence (``crowd_crossing``: the group, the counter-flow).

    For pedestrian ``j``: ``ttc`` is the time the ego needs at ``v0`` to reach ``j``'s lane from
    where its front is when ``ref`` emerges; ``t_in``/``t_out`` are ``j``'s band entry and exit
    after that instant (its own trigger fires when the ego front passes ``x_j - trigger_gap_j``).
    Pedestrians whose path misses the band, or who have left it by that instant, are omitted."""
    pref = next(p for p in spec.pedestrians if p.name == ref)
    v = spec.ego.v0
    if pref.trigger_gap is None or v <= 0:
        raise ValueError(f"{ref} does not cross on a distance trigger")
    x0 = (pref.start[0] - pref.trigger_gap) + v * emergence_time(spec, pref)   # ego front at emergence
    out: Dict[str, Crossing] = {}
    for p in spec.pedestrians:
        if p.role != "hazard" or p.trigger_gap is None or p.speed <= 0:
            continue
        L = math.hypot(p.end[0] - p.start[0], p.end[1] - p.start[1])
        uy = (p.end[1] - p.start[1]) / L if L > 0 else 0.0
        if uy == 0.0:
            continue
        half = spec.ego.width / 2.0 + p.radius
        vy = p.speed * uy
        ta, tb = sorted(((spec.ego.y - half - p.start[1]) / vy, (spec.ego.y + half - p.start[1]) / vy))
        t_walk = L / p.speed
        if tb <= 0.0 or ta >= t_walk:
            continue
        tau = ((p.start[0] - p.trigger_gap) - x0) / v                 # its start after ref's emergence
        t_in, t_out = tau + max(ta, 0.0), (tau + tb if tb <= t_walk else math.inf)
        if t_out <= 0.0:
            continue
        out[p.name] = Crossing(v, (p.start[0] - x0) / v, p.radius, max(0.0, t_in), t_out)
    return out


def critical_delay_hazards(spec, braking: BrakingModel, ref: str = "ped_1") -> Tuple[float, Optional[str]]:
    """Largest brake-onset delay after ``ref``'s emergence that avoids every hazard pedestrian,
    and the pedestrian that sets it: the minimum of :func:`critical_delay` over
    :func:`hazard_crossings`.  The front position at any time grows with the delay, so each
    pedestrian's contact set is an interval ``(delta*_j, inf)`` and the first contact as the
    delay grows is with the pedestrian of the smallest ``delta*_j``."""
    best: Tuple[float, Optional[str]] = (math.inf, None)
    for name, cr in hazard_crossings(spec, ref).items():
        d = critical_delay(cr, braking)
        if d < best[0]:
            best = (d, name)
    return best


def stopping_margin(v: float, ttc: float, delay: float, braking: BrakingModel, r_ped: float = 0.25) -> float:
    """Margin left by full braking for a pedestrian who stays in the path:
    ``v (delta* - delta)`` -- linear in the delay, ``v`` millimetres per millisecond.

    A controller that plans a comfortable stop with a buffer (``d_margin``) brakes less than
    fully when this exceeds the buffer, so its realised margin is about ``min(v (delta* - delta),
    d_margin)`` or more; it is exactly this one in the critical band where it saturates."""
    return v * (critical_delay_closed_form(v, ttc, braking, r_ped) - delay)


# =========================================================================== 3. visibility

def _rect(cx: float, cy: float, along_x: float, along_y: float) -> np.ndarray:
    hx, hy = along_x / 2.0, along_y / 2.0
    return np.array([[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy]])


def _interval(cam: Tuple[float, float], pts: np.ndarray) -> Tuple[float, float]:
    ang = np.arctan2(pts[:, 1] - cam[1], pts[:, 0] - cam[0])
    return float(ang.min()), float(ang.max())


def visible_fraction(cam: Tuple[float, float], target: np.ndarray, occluders: Sequence[np.ndarray]) -> float:
    """Share of a target's horizontal angular extent not covered by nearer occluders (top view).

    Valid for occluders taller than the line of sight to the target (a van in front of a
    pedestrian); targets and occluders are rectangles given by their four corners, all ahead of
    the camera."""
    a0, a1 = _interval(cam, target)
    width = a1 - a0
    if width <= 0:
        return 0.0
    d_target = float(np.min(np.hypot(target[:, 0] - cam[0], target[:, 1] - cam[1])))
    covered: List[Tuple[float, float]] = []
    for occ in occluders:
        if float(np.min(np.hypot(occ[:, 0] - cam[0], occ[:, 1] - cam[1]))) >= d_target:
            continue
        b0, b1 = _interval(cam, occ)
        lo, hi = max(a0, b0), min(a1, b1)
        if hi > lo:
            covered.append((lo, hi))
    covered.sort()
    total, cur_lo, cur_hi = 0.0, None, None
    for lo, hi in covered:
        if cur_hi is None or lo > cur_hi:
            if cur_hi is not None:
                total += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
        else:
            cur_hi = max(cur_hi, hi)
    if cur_hi is not None:
        total += cur_hi - cur_lo
    return max(0.0, 1.0 - total / width)


@dataclass
class Emergence:
    """When the first hazard pedestrian of a crossing scenario emerges and becomes visible."""
    t_emerge: float          # s after the trigger: leading edge clears the occluder face
    t_visible: float         # s after the trigger: visible share first reaches v_min
    v: float                 # ego speed (m/s), assumed constant until the decision
    ttc: float               # declared time to the crossing line at emergence (s)
    times: np.ndarray        # sample times after the trigger
    visible: np.ndarray      # visible share of the pedestrian at those times

    @property
    def visibility_offset(self) -> float:
        """``t_visible - t_emerge`` (negative: visible before the edge clears the face)."""
        return self.t_visible - self.t_emerge


def emergence(spec, ped_name: str = "ped_1", v_min: float = 0.1, ped_depth: float = 0.35, ped_width: float = 0.55,
              dt: float = 0.002, horizon: float = 6.0) -> Emergence:
    """Top-view visibility of the first hazard pedestrian of an ``occluded_crossing`` spec.

    The ego drives at ``v0`` from the trigger (it has reached ``v0`` by then, see the family's
    run-up); the camera is the front camera's mount; the pedestrian is the kinematic simulator's
    box (``ped_depth`` along the walking direction, ``ped_width`` across); occluders are the
    spec's (tall) occluders and, for the second pedestrian, the first one."""
    ped = next(p for p in spec.pedestrians if p.name == ped_name)
    if ped.trigger_gap is None:
        raise ValueError(f"{ped_name} has no distance trigger")
    cam = spec.cameras[0]
    v = spec.ego.v0
    x_front0 = ped.start[0] - ped.trigger_gap
    x_cam0 = x_front0 - spec.ego.front_offset + cam.x
    y_cam = spec.ego.y + cam.y
    dirx, diry = ped.end[0] - ped.start[0], ped.end[1] - ped.start[1]
    L = math.hypot(dirx, diry)
    ux, uy = (dirx / L, diry / L) if L > 0 else (0.0, 1.0)
    occ_rects = [_rect(o.x, o.y, o.length, o.width) for o in spec.occluders]
    others = [p for p in spec.pedestrians if p.role == "hazard" and p.name != ped_name]
    # each starts on its own distance trigger: this many seconds after ``ped`` (ego at v0)
    t_others = [((o.start[0] - o.trigger_gap) - x_front0) / v if o.trigger_gap is not None and v > 0 else 0.0
                for o in others]
    times = np.arange(0.0, horizon, dt)
    vis = np.zeros_like(times)
    for i, t in enumerate(times):
        cx = x_cam0 + v * t
        walked = min(L, ped.speed * t)
        px, py = ped.start[0] + ux * walked, ped.start[1] + uy * walked
        target = _rect(px, py, ped_width, ped_depth)
        occl = list(occ_rects)
        for o, t0 in zip(others, t_others):   # another walker occludes only if nearer (handled inside)
            ow = min(math.hypot(o.end[0] - o.start[0], o.end[1] - o.start[1]), o.speed * max(0.0, t - t0))
            oL = max(math.hypot(o.end[0] - o.start[0], o.end[1] - o.start[1]), 1e-9)
            ox = o.start[0] + (o.end[0] - o.start[0]) / oL * ow
            oy = o.start[1] + (o.end[1] - o.start[1]) / oL * ow
            occl.append(_rect(ox, oy, ped_width, ped_depth))
        vis[i] = visible_fraction((cx, y_cam), target, occl)
    t_emerge = emergence_time(spec, ped) if ped.speed > 0 else math.inf
    idx = np.flatnonzero(vis >= v_min)
    t_vis = float(times[idx[0]]) if idx.size else math.inf
    return Emergence(t_emerge, t_vis, v, float(spec.factors.get("ttc_s", math.nan)), times, vis)


# =========================================================================== 4. confirmation

def _per_frame(p: ArrayLike, horizon: int) -> np.ndarray:
    arr = np.atleast_1d(np.asarray(p, dtype=np.float64))
    if arr.size == 1:
        arr = np.full(horizon, float(arr[0]))
    elif arr.size < horizon:
        arr = np.concatenate([arr, np.full(horizon - arr.size, arr[-1])])
    if np.any((arr < 0) | (arr > 1)):
        raise ValueError("per-frame probabilities must lie in [0, 1]")
    return arr[:horizon]


def confirmation_pmf(p: ArrayLike, k: int = 2, n: int = 3, rho: float = 0.0, horizon: int = 90) -> np.ndarray:
    """Exact ``P(J = j)``, ``j = 0..horizon-1``: the first frame at which at least ``k`` of the
    last ``n`` per-frame detections are positive (the tracker's k-of-n confirmation).

    ``p``      marginal per-frame recall, a scalar or a per-frame sequence (frame 0 is the first
               capture after the pedestrian becomes visible; the last value is held)
    ``rho``    lag-1 correlation of the detection indicators, a Markov chain with
               ``P(1|1) = p + rho (1 - p)`` and ``P(1|0) = p (1 - rho)`` (stationary marginal
               ``p`` when ``p`` is constant; ``rho = 0`` gives independent frames)

    ``1 - pmf.sum()`` is the probability of no confirmation within the horizon.  The state is the
    last ``n - 1`` outcomes, so the program has at most ``2^(n-1)`` states per frame."""
    if not (1 <= k <= n):
        raise ValueError("need 1 <= k <= n")
    if not (0.0 <= rho < 1.0):
        raise ValueError("rho must lie in [0, 1)")
    ps = _per_frame(p, horizon)
    mask = (1 << (n - 1)) - 1
    cur: Dict[Tuple[int, int], float] = {(0, -1): 1.0}
    pmf = np.zeros(horizon)
    for t in range(horizon):
        nxt: Dict[Tuple[int, int], float] = defaultdict(float)
        pt = ps[t]
        for (h, prev), q in cur.items():
            if prev < 0 or rho == 0.0:
                p1 = pt
            elif prev == 1:
                p1 = pt + rho * (1.0 - pt)
            else:
                p1 = pt * (1.0 - rho)
            base = bin(h).count("1")
            for d, pd in ((1, p1), (0, 1.0 - p1)):
                if pd <= 0.0:
                    continue
                if base + d >= k:
                    pmf[t] += q * pd
                else:
                    nxt[(((h << 1) | d) & mask, d)] += q * pd
        cur = nxt
        if not cur:
            break
    return pmf


def simulate_confirmation(p: ArrayLike, k: int = 2, n: int = 3, rho: float = 0.0, horizon: int = 90,
                          trials: int = 20000, seed: int = 0) -> np.ndarray:
    """Monte Carlo estimate of :func:`confirmation_pmf` (validation)."""
    rng = np.random.default_rng(seed)
    ps = _per_frame(p, horizon)
    counts = np.zeros(horizon)
    for _ in range(trials):
        window: List[int] = []
        prev = -1
        for t in range(horizon):
            pt = ps[t]
            p1 = pt if prev < 0 or rho == 0 else (pt + rho * (1 - pt) if prev == 1 else pt * (1 - rho))
            d = int(rng.random() < p1)
            window = (window + [d])[-n:]
            prev = d
            if sum(window) >= k:
                counts[t] += 1
                break
    return counts / trials


def pmf_summary(pmf: np.ndarray, frame_period: float) -> Dict[str, float]:
    """Mean and quantiles of the confirmation delay (in frames and seconds); ``p_confirmed`` is the
    mass within the horizon (mean and quantiles are conditional on it)."""
    mass = float(pmf.sum())
    if mass <= 0:
        return {"p_confirmed": 0.0, "mean_frames": math.inf, "p50_frames": math.inf, "p90_frames": math.inf,
                "mean_s": math.inf}
    j = np.arange(pmf.size)
    cond = pmf / mass
    cdf = np.cumsum(cond)
    mean = float((j * cond).sum())
    q = lambda x: float(j[np.searchsorted(cdf, x - 1e-12)])  # noqa: E731
    return {"p_confirmed": mass, "mean_frames": mean, "p50_frames": q(0.5), "p90_frames": q(0.9),
            "mean_s": mean * frame_period}


def recall_from_miss_rate(mr_percent: float) -> float:
    """``p = 1 - MR/100``.  An *illustrative* bridge from a log-average miss rate to a per-frame
    recall: it assumes the operating point sits at the log-average and that frames are
    independent draws from the evaluation population.  Video frames are correlated and an
    emerging pedestrian is not a CrowdHuman crop; the hardware-in-the-loop runs measure the real
    per-frame recall."""
    return max(0.0, min(1.0, 1.0 - mr_percent / 100.0))


# =========================================================================== 5. outcome

@dataclass(frozen=True)
class Pipeline:
    """The detector-independent timing of the decision, on the clock of emergence.

    The decision needs the detector's k-of-n confirmation (frame ``J``) *and* the fixed
    tracker's verdict that the confirmed pedestrian is heading into the path (a velocity
    estimate and a corridor test).  How the two combine brackets the closed loop:

    ``parallel``  ``delta = max(t_visible + phi + J T, relevance) + L + U`` -- the verdict needs
                  time only (``relevance`` after emergence); a lower bound on the delay of a
                  detector that misses frames
    ``serial``    ``delta = t_visible + phi + J T + relevance + L + U`` -- the verdict needs the
                  same lag after confirmation as with a perfect detector (``relevance``); an
                  upper bound, since sparse detections still carry velocity information

    ``t_visible`` first instant the pedestrian is detectable at all; ``phi`` camera phase
    ``U[0, T)``; ``L`` capture-to-usable-result latency; ``U`` control-tick wait ``U[0, tick)``.
    """

    frame_period: float = 1.0 / 30.0
    latency: float = 0.0
    tick: float = 0.02
    t_visible: float = 0.0
    relevance: float = 0.0
    mode: str = "parallel"

    def __post_init__(self) -> None:
        if self.mode not in ("parallel", "serial"):
            raise ValueError("mode must be parallel or serial")

    def delay_cdf(self, x: ArrayLike, pmf: np.ndarray, quad: int = 48) -> np.ndarray:
        """``P(delta <= x)``; mass not confirmed within the horizon never decides."""
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        T = self.frame_period
        u = (np.arange(quad) + 0.5) / quad * self.tick if self.tick > 0 else np.zeros(1)
        j = np.arange(pmf.size)
        s = x[:, None] - self.latency - u[None, :]                         # (x, u)
        if self.mode == "parallel":
            ok = (s >= self.relevance).astype(np.float64)
        else:
            s = s - self.relevance
            ok = np.ones_like(s)
        frac = np.clip((s[:, :, None] - self.t_visible - j[None, None, :] * T) / T, 0.0, 1.0)  # (x, u, j)
        return (ok * (frac @ pmf)).mean(axis=1)

    def contact_probability(self, delta_star: float, pmf: np.ndarray) -> float:
        """``P(delta > delta*)``."""
        if math.isinf(delta_star):
            return 0.0 if delta_star > 0 else 1.0
        return float(np.clip(1.0 - self.delay_cdf(delta_star, pmf)[0], 0.0, 1.0))

    def mean_delay(self, pmf: np.ndarray, upper: float = 10.0, n: int = 4000) -> float:
        """``E[delta | confirmed]`` by integrating the survival function."""
        mass = float(pmf.sum())
        xs = np.linspace(0.0, upper, n)
        sf = np.clip(1.0 - self.delay_cdf(xs, pmf) / max(mass, 1e-300), 0.0, 1.0)
        trap = getattr(np, "trapezoid", None) or np.trapz
        return float(trap(sf, xs))

    def floor(self) -> float:
        """Earliest mean decision a perfect detector reaches (k = 2), without latency and tick."""
        conf = self.t_visible + self.frame_period / 2.0 + self.frame_period
        return max(conf, self.relevance) if self.mode == "parallel" else conf + self.relevance

    @classmethod
    def calibrate(cls, delta_perfect: Sequence[float], frame_period: float = 1.0 / 30.0, latency: float = 0.0,
                  tick: float = 0.02, t_visible: float = 0.0, mode: str = "parallel", k: int = 2) -> "Pipeline":
        """``relevance`` from decision delays observed with a perfect detector (``J = k - 1``).

        ``t_visible`` comes from the scene (``sim.kinematic.detectable_onset``): a perfect
        detector alone cannot tell a late visibility from the tracker's verdict.  A mean delay
        within 0.5 ms of the confirmation floor ``t_visible + T/2 + (k - 1) T`` leaves
        ``relevance = 0``."""
        m = float(np.mean(delta_perfect)) - latency - tick / 2.0
        conf = t_visible + frame_period / 2.0 + (k - 1) * frame_period
        if m <= conf + 5e-4:
            return cls(frame_period, latency, tick, m - frame_period / 2.0 - (k - 1) * frame_period, 0.0, mode)
        return cls(frame_period, latency, tick, t_visible, m if mode == "parallel" else m - conf, mode)

    def other(self) -> "Pipeline":
        """The same calibration read with the other combination (bracket partner)."""
        conf = self.t_visible + self.frame_period / 2.0 + self.frame_period
        if self.mode == "parallel":
            return Pipeline(self.frame_period, self.latency, self.tick, self.t_visible,
                            max(0.0, self.relevance - conf), "serial")
        return Pipeline(self.frame_period, self.latency, self.tick, self.t_visible, self.relevance + conf, "parallel")


def contact_probability(delta_star: float, pmf: np.ndarray, pipeline: Pipeline) -> float:
    """``P(delta > delta*)`` for a confirmation distribution and a pipeline."""
    return pipeline.contact_probability(delta_star, pmf)


# =========================================================================== 6. regimes

@dataclass
class RegimePoint:
    v_kmh: float
    ttc: float
    stopping_distance_m: float
    delta_star_s: float
    budget_frames: float               # frames between the pipeline's floor and delta*
    p_contact: Dict[str, float] = field(default_factory=dict)
    regime: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def classify(p_contact_perfect: float, p_contact_worst: float, eps: float = 0.01) -> str:
    """``infeasible``: even a perfect detector makes contact more often than not;
    ``slack``: even the weakest detector considered stops (contact at most ``eps``);
    ``critical``: in between -- the only regime where detectors can differ in outcome."""
    if p_contact_perfect >= 0.5:
        return "infeasible"
    if p_contact_worst <= eps:
        return "slack"
    return "critical"


def crossing_family(v_kmh: float, ttc: float, ped_speed: float = 1.4, occluder: str = "van") -> Crossing:
    """:class:`Crossing` of the ``occluded_crossing`` family's first pedestrian at a cell."""
    from .scenarios.families import occluded_crossing
    spec = occluded_crossing({"ego_speed_kmh": v_kmh, "ttc_s": ttc, "ped_speed_mps": ped_speed, "occluder": occluder,
                              "jitter": False}, seed=0)
    return Crossing.from_spec(spec)


def regime_point(crossing: Crossing, braking: BrakingModel, recalls: Dict[str, float], pipeline: Pipeline,
                 k: int = 2, n: int = 3, rho: float = 0.0, horizon: int = 150) -> RegimePoint:
    """Contact probability of one crossing for several constant per-frame recalls (``recalls``
    maps a label to ``p``), a perfect detector, and the regime it puts the crossing in."""
    ds = critical_delay(crossing, braking)
    pc = {name: pipeline.contact_probability(ds, confirmation_pmf(p, k, n, rho, horizon)) for name, p in recalls.items()}
    perfect = pipeline.contact_probability(ds, confirmation_pmf(1.0, k, n, 0.0, horizon))
    worst = max(pc.values()) if pc else perfect
    pc["perfect"] = perfect
    budget = (ds - pipeline.floor() - pipeline.latency) / pipeline.frame_period if math.isfinite(ds) else ds
    return RegimePoint(crossing.v * 3.6, crossing.ttc, braking.stopping_distance(crossing.v), ds, budget, pc,
                       classify(perfect, worst))


# =========================================================================== 7. multi-camera

def camera_responses(n_cameras: int, service: float, period: float = 1.0 / 30.0, uplink: float = 0.0,
                     phase: str = "aligned", priority: Optional[Sequence[int]] = None) -> np.ndarray:
    """Capture-to-completion time of each camera's frame in one period (device and link idle at
    the start; deterministic service).

    ``phase``     ``aligned`` (all capture at 0) or ``staggered`` (camera i at ``i period / N``)
    ``uplink``    per-frame serialisation on a shared link (FIFO by capture time)
    ``priority``  device service order among frames that have arrived (default: arrival order)

    Closed forms it reproduces: aligned FIFO ``r_i = (i + 1) A``; staggered with
    ``A, U <= T/N``: ``r_i = U + A``; aligned with ``U >= A``: ``r_i = (i + 1) U + A``."""
    if phase not in ("aligned", "staggered"):
        raise ValueError("phase must be aligned or staggered")
    cap = np.zeros(n_cameras) if phase == "aligned" else np.arange(n_cameras) * period / n_cameras
    arrive = np.zeros(n_cameras)
    link_free = 0.0
    for i in np.argsort(cap, kind="stable"):
        start = max(cap[i], link_free)
        arrive[i] = start + uplink
        link_free = arrive[i]
    rank = {c: r for r, c in enumerate(priority)} if priority is not None else {}
    done = np.zeros(n_cameras)
    pending = set(range(n_cameras))
    t = 0.0
    while pending:
        ready = [i for i in pending if arrive[i] <= t + 1e-15]
        if not ready:
            t = min(arrive[i] for i in pending)
            continue
        i = min(ready, key=lambda c: (rank.get(c, n_cameras + c), arrive[c], c))
        t = t + service
        done[i] = t
        pending.discard(i)
    return done - cap


def utilization(n_cameras: int, per_frame: float, period: float = 1.0 / 30.0) -> float:
    """``rho = N x / T`` for a device (x = service) or a link (x = serialisation time)."""
    return n_cameras * per_frame / period


# =========================================================================== 8. energy

def energy_per_frame_mj(rate_hz: float, p_idle_w: float, e_dyn_mj: float) -> float:
    """``E(R) = 1000 P_idle / R + E_dyn`` (mJ per frame at R frames/s)."""
    return 1000.0 * p_idle_w / rate_hz + e_dyn_mj


def idle_share(rate_hz: float, p_idle_w: float, e_dyn_mj: float) -> float:
    e = energy_per_frame_mj(rate_hz, p_idle_w, e_dyn_mj)
    return (1000.0 * p_idle_w / rate_hz) / e


def energy_margin_mj(rate_hz: float, e_dyn_test: float, e_dyn_ref: float, d_idle_w: float = 0.0,
                     rel_margin: float = 0.05) -> float:
    """The manuscript's non-inferiority quantity (Table 6, test 7)::

        M(R) = (E_dyn,test - E_dyn,ref) - m E_dyn,ref + 1000 dP_idle / R

    ``M < 0`` means the test design is within ``m`` (5 %) of the reference."""
    return (e_dyn_test - e_dyn_ref) - rel_margin * e_dyn_ref + 1000.0 * d_idle_w / rate_hz


def break_even_idle_w(rate_hz: float, margin_mj: float) -> float:
    """Idle-power difference (W) that cancels a margin ``M`` at ``R`` frames/s: ``-M R / 1000``.

    The manuscript's ``M = -0.379 mJ`` vanishes at 11.4 mW (30 fr/s) and 102 mW (270 fr/s); the
    rounded published ``E_dyn`` values (21.09, 20.45 mJ) give ``M = -0.383 mJ``."""
    return -margin_mj * rate_hz / 1000.0


# =========================================================================== 9. scale

def value_of_latency(v: float, d_latency: float, tick: float = 0.02) -> Dict[str, float]:
    """What a latency change ``d_latency`` (s) does to the decision: the expected brake onset
    moves by exactly ``d_latency`` (margin ``v d_latency``), but it does so as a whole control
    tick with probability ``d_latency / tick`` (uniform tick phase) and not at all otherwise."""
    return {"margin_m": v * d_latency, "p_tick_shift": min(1.0, abs(d_latency) / tick) if tick > 0 else 1.0,
            "tick_shift_m": v * tick}


def value_of_frame(v: float, frame_period: float = 1.0 / 30.0) -> float:
    """Margin gained by confirming one frame earlier: ``v T`` metres."""
    return v * frame_period
