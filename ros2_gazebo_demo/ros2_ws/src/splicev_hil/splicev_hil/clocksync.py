"""Offset estimation between the workstation clock and the board clock (NTP four timestamps).

A PING carries t1 (host send); the board stamps t2 (receive) and t3 (send) in its PONG; the
host stamps t4 (receive).  For one exchange::

    offset = ((t2 - t1) + (t3 - t4)) / 2      board_time ~= host_time + offset
    delay  = (t4 - t1) - (t3 - t2)            round trip excluding the board's turnaround

The offset error of one exchange is bounded by delay / 2 (any asymmetry of the two paths).
The estimator keeps a window of exchanges and uses the one with the smallest delay (the
classic minimum filter), reporting that half-delay as the uncertainty.  It also fits a drift
rate across the window so long runs can convert board timestamps without re-probing.

Board timestamps are only converted for *reporting* the uplink/downlink split; durations
measured on one clock (device service time, host callback-to-result) never need this.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional

import numpy as np


@dataclass(frozen=True)
class ClockSample:
    t1: int  # host send (ns)
    t2: int  # board receive (ns)
    t3: int  # board send (ns)
    t4: int  # host receive (ns)

    def __post_init__(self) -> None:
        if self.t4 < self.t1:
            raise ValueError("host receive precedes host send")
        if self.t3 < self.t2:
            raise ValueError("board send precedes board receive")

    @property
    def offset_ns(self) -> float:
        return ((self.t2 - self.t1) + (self.t3 - self.t4)) / 2.0

    @property
    def delay_ns(self) -> int:
        return (self.t4 - self.t1) - (self.t3 - self.t2)


@dataclass(frozen=True)
class ClockEstimate:
    offset_ns: float          # board - host at the reference host time
    uncertainty_ns: float     # half of the best round-trip delay
    drift_ppm: float          # board clock rate relative to host, parts per million
    t_ref_host_ns: int        # host time at which offset_ns applies
    samples: int

    def board_to_host(self, t_board_ns: int) -> float:
        """Map a board timestamp onto the host clock."""
        # board = host + offset(host); offset(host) = offset + drift * (host - t_ref)
        k = self.drift_ppm * 1e-6
        return (t_board_ns - self.offset_ns + k * self.t_ref_host_ns) / (1.0 + k)

    def host_to_board(self, t_host_ns: int) -> float:
        return t_host_ns + self.offset_ns + self.drift_ppm * 1e-6 * (t_host_ns - self.t_ref_host_ns)

    def to_dict(self) -> Dict[str, float]:
        return {"offset_ns": self.offset_ns, "uncertainty_ns": self.uncertainty_ns, "drift_ppm": self.drift_ppm,
                "t_ref_host_ns": self.t_ref_host_ns, "samples": self.samples}


class ClockSyncEstimator:
    """Minimum-delay offset estimator with a least-squares drift fit over good samples."""

    def __init__(self, window: int = 64, good_fraction: float = 0.25):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.samples: Deque[ClockSample] = deque(maxlen=window)
        self.good_fraction = good_fraction

    def add(self, sample: ClockSample) -> None:
        self.samples.append(sample)

    def estimate(self) -> Optional[ClockEstimate]:
        if not self.samples:
            return None
        s = sorted(self.samples, key=lambda x: x.delay_ns)
        best = s[0]
        k = max(1, int(round(len(s) * self.good_fraction)))
        good = s[:k]
        drift_ppm = 0.0
        if len(good) >= 3:
            t = np.array([g.t1 + (g.t4 - g.t1) / 2.0 for g in good], dtype=np.float64)
            o = np.array([g.offset_ns for g in good], dtype=np.float64)
            if np.ptp(t) > 1e8:  # at least 0.1 s of spread before a slope means anything
                slope = np.polyfit(t - t.mean(), o, 1)[0]
                drift_ppm = float(slope * 1e6)
        t_ref = int(best.t1 + (best.t4 - best.t1) // 2)
        return ClockEstimate(best.offset_ns, best.delay_ns / 2.0, drift_ppm, t_ref, len(self.samples))
