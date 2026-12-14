"""Constant-velocity Kalman tracks of ground points (world frame) with k-of-n confirmation
(latched until deletion after ``max_misses`` consecutive misses)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

CHI2_2DOF_99 = 9.21                   # Mahalanobis gate for 2-D innovations (99 %)


@dataclass
class Track:
    tid: int
    x: np.ndarray                 # state [px, py, vx, vy]
    P: np.ndarray                 # covariance (4x4)
    t_ns: int                     # capture stamp of the last update/prediction
    class_id: int
    score: float
    hits: Deque[bool] = field(default_factory=lambda: deque(maxlen=8))
    misses: int = 0
    updates: int = 0
    last_det: Optional[int] = None     # index of the detection used at the last update
    latched: bool = False              # confirmed once: stays confirmed until the track is deleted
    censored: bool = False             # the last update was a range-censored one (feet hidden)
    out_of_view_since: Optional[int] = None   # predicted outside the camera's view since (stamp)
    height: Optional[float] = None     # head height above its surface, fused from clean boxes
    height_var: float = 0.0
    height_n: int = 0

    def fuse_height(self, h: float, var: float, floor_var: float = 0.02 ** 2) -> bool:
        """Inverse-variance fusion of one more head-height measurement; once three are in, one
        further than three sigma from the estimate is rejected (a box cut by an occluder that the
        frame did not reveal).  Returns whether it was used."""
        if self.height is None:
            self.height, self.height_var, self.height_n = float(h), max(float(var), floor_var), 1
            return True
        if self.height_n >= 3 and abs(float(h) - self.height) > 3.0 * (self.height_var + float(var)) ** 0.5:
            return False
        w0, w1 = 1.0 / self.height_var, 1.0 / max(float(var), 1e-12)
        self.height = (self.height * w0 + float(h) * w1) / (w0 + w1)
        self.height_var = max(1.0 / (w0 + w1), floor_var)
        self.height_n += 1
        return True

    @property
    def position(self) -> np.ndarray:
        return self.x[:2]

    @property
    def velocity(self) -> np.ndarray:
        return self.x[2:]

    @property
    def coasting(self) -> bool:
        """Predicted outside the camera's view: kept on its motion, not counted as missed."""
        return self.out_of_view_since is not None

    def confirmed(self, k: int, n: int) -> bool:
        """k-of-n initiation, then latched: a confirmed track stays confirmed until the tracker
        deletes it (``max_misses`` consecutive misses).  A sliding window instead would drop a
        pedestrian the vehicle is already braking for at every second miss of a detector with
        modest per-frame recall, and release the brake."""
        if not self.latched and sum(list(self.hits)[-n:]) >= k:
            self.latched = True
        return self.latched


class GroundTracker:
    """Greedy nearest-neighbour association within a gate, CV Kalman filter per track.

    Observations are ground points in metres.  Given as bare points they share one isotropic
    measurement noise (``meas_sigma_m``) and a Euclidean gate (``gate_m``).  Given as
    ``splicev_hil.control.ranging.GroundObservation`` they carry their own covariance (monocular
    range error grows with the square of the range, bearing error linearly), association uses
    the Mahalanobis distance of the innovation (gate ``gate_chi2``, at most ``gate_m`` or
    ``gate_range_frac`` of the range in metres), each track fuses the head height its uncensored
    boxes imply, and a range-censored observation (box bottom hidden by the bonnet or by a nearer
    object) is ranged by the head at that height (the population height, loosely, until the track
    has measured its own).

    A track receives one hit/miss entry per *processed frame* (an OK result), so k-of-n
    confirmation counts frames the detector actually saw; dropped or failed frames do not count
    as misses.  With a ``visible`` predicate, a track predicted outside the camera's view is not
    missed either: it coasts on its motion for up to ``max_coast_s`` (a pedestrian who walks out of
    the image beside the bumper is still in front of the vehicle).
    """

    def __init__(self, gate_m: float = 2.0, meas_sigma_m: float = 0.5, accel_sigma: float = 2.0,
                 max_misses: int = 4, history: int = 8, gate_chi2: float = CHI2_2DOF_99,
                 gate_range_frac: float = 0.25, max_coast_s: float = 2.0):
        self.gate_m = float(gate_m)
        self.R = np.eye(2) * meas_sigma_m ** 2
        self.q = float(accel_sigma) ** 2
        self.max_misses = int(max_misses)
        self.history = int(history)
        self.gate_chi2 = float(gate_chi2)
        self.gate_range_frac = float(gate_range_frac)
        self.max_coast_ns = int(float(max_coast_s) * 1e9)
        self.tracks: Dict[int, Track] = {}
        self._next = 1

    def _predict(self, tr: Track, t_ns: int) -> None:
        dt = max(0.0, (t_ns - tr.t_ns) * 1e-9)
        if dt == 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]])
        tr.x = F @ tr.x
        tr.P = F @ tr.P @ F.T + G @ G.T * self.q
        tr.t_ns = t_ns

    def _measurement(self, tr: Track, i: int, points, observations) -> Tuple[np.ndarray, np.ndarray]:
        if observations is not None and observations[i] is not None:
            return observations[i].pseudo(tr.position, tr.height, tr.height_var)
        return np.asarray(points[i][:2], dtype=np.float64), self.R

    def _match(self, tr: Track, i: int, points, observations) -> Optional[float]:
        """Association cost of track and observation (None outside the gate)."""
        z, R = self._measurement(tr, i, points, observations)
        y = z - tr.position
        d = float(np.linalg.norm(y))
        if observations is None or observations[i] is None:
            return d if d <= self.gate_m else None
        S = tr.P[:2, :2] + R
        m2 = float(y @ np.linalg.solve(S, y))
        rng = observations[i].range_m if not observations[i].censored else observations[i].r_max
        if m2 <= self.gate_chi2 and d <= max(self.gate_m, self.gate_range_frac * rng):
            return m2
        return None

    def update(self, t_ns: int, points: Sequence[Optional[Sequence[float]]], class_ids: Sequence[int],
               scores: Sequence[float], observations: Optional[Sequence] = None,
               visible: Optional[Callable[[Track], bool]] = None) -> Dict[int, int]:
        """Process one frame's observations; returns {detection index: track id}.  ``points[i]``
        None means detection i is not an observation (filtered); ``observations`` (same length,
        optional) carries each observation's covariance and censoring."""
        for tr in self.tracks.values():
            self._predict(tr, t_ns)
        valid = [i for i, p in enumerate(points) if p is not None]
        pairs: List[Tuple[float, int, int]] = []
        for tid, tr in self.tracks.items():
            for i in valid:
                if class_ids[i] != tr.class_id:
                    continue
                cost = self._match(tr, i, points, observations)
                if cost is not None:
                    pairs.append((cost, tid, i))
        pairs.sort()
        used_t, used_d, assign = set(), set(), {}
        for _cost, tid, i in pairs:
            if tid in used_t or i in used_d:
                continue
            used_t.add(tid)
            used_d.add(i)
            assign[i] = tid
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        for i, tid in assign.items():
            tr = self.tracks[tid]
            z, R = self._measurement(tr, i, points, observations)
            S = H @ tr.P @ H.T + R
            K = tr.P @ H.T @ np.linalg.inv(S)
            tr.x = tr.x + K @ (z - H @ tr.x)
            tr.P = (np.eye(4) - K @ H) @ tr.P
            tr.P = 0.5 * (tr.P + tr.P.T)
            tr.hits.append(True)
            tr.misses = 0
            tr.updates += 1
            tr.score = float(scores[i])
            tr.last_det = i
            o = observations[i] if observations is not None else None
            tr.censored = bool(o is not None and o.censored)
            if o is not None and o.height is not None:
                tr.fuse_height(o.height, o.height_var)
            tr.out_of_view_since = None
        for tid, tr in list(self.tracks.items()):
            if tid in used_t:
                continue
            tr.last_det = None
            if visible is not None and not visible(tr):
                if tr.out_of_view_since is None:
                    tr.out_of_view_since = t_ns
                if t_ns - tr.out_of_view_since > self.max_coast_ns:
                    del self.tracks[tid]
                continue
            tr.out_of_view_since = None
            tr.hits.append(False)
            tr.misses += 1
            if tr.misses > self.max_misses:
                del self.tracks[tid]
        for i in valid:
            if i in used_d:
                continue
            o = observations[i] if observations is not None else None
            if o is not None:
                z, R0 = o.initial()
            else:
                z, R0 = np.asarray(points[i][:2], dtype=np.float64), self.R
            P0 = np.zeros((4, 4))
            P0[:2, :2] = R0
            P0[2, 2] = P0[3, 3] = 4.0
            tr = Track(self._next, np.array([z[0], z[1], 0.0, 0.0]), P0, t_ns, int(class_ids[i]), float(scores[i]),
                       deque([True], maxlen=self.history), 0, 1, i, censored=bool(o is not None and o.censored))
            if o is not None and o.height is not None:
                tr.fuse_height(o.height, o.height_var)
            self.tracks[self._next] = tr
            assign[i] = self._next
            self._next += 1
        return assign

    def reset(self) -> None:
        self.tracks.clear()
