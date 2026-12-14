"""Bounded admission: one replaceable pending slot per camera, explicit service order.

An overloaded perception path must not build a backlog of ever older frames.  Each camera
(key) therefore owns one pending slot: a newer frame *replaces* the pending one, and the
replaced frame is returned to the caller so that its drop is reported (``Status.DROPPED_BUSY``)
instead of disappearing.  Frames already in service are never preempted.

The service order across cameras is a declared policy:

``fifo``        earliest arrival first.  With phase-aligned cameras this reproduces the
                manuscript's queue: nine aligned 30-Hz cameras complete 22.5 ms into the
                33.3 ms period (Sec. 4, "Native cost"); the k-th camera waits (k-1) * A.
``round_robin`` cameras in cyclic order after the last served one (fairness under load).
``priority``    a per-camera rank (lower first), ties by arrival.  A vehicle can rank the
                forward camera first so its response latency stays near the execution
                latency A even in aligned bursts (an extension studied in Phase 6).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Generic, Hashable, List, Optional, Tuple, TypeVar

T = TypeVar("T")

POLICIES = ("fifo", "round_robin", "priority")


@dataclass
class SlotStats:
    offered: int = 0
    replaced: int = 0
    taken: int = 0
    expired: int = 0

    def to_dict(self) -> Dict[str, int]:
        return {"offered": self.offered, "replaced": self.replaced, "taken": self.taken, "expired": self.expired}


@dataclass
class _Pending(Generic[T]):
    item: T
    t_arrival_ns: int
    seq: int


@dataclass
class Taken(Generic[T]):
    key: Hashable
    item: T
    t_arrival_ns: int
    t_taken_ns: int

    @property
    def wait_ns(self) -> int:
        return self.t_taken_ns - self.t_arrival_ns


class AdmissionQueue(Generic[T]):
    """Latest-only slots keyed by camera, served by one or more worker threads."""

    def __init__(self, policy: str = "fifo", priorities: Optional[Dict[Hashable, int]] = None,
                 clock=time.monotonic_ns):
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        self.policy = policy
        self.priorities = dict(priorities or {})
        self._clock = clock
        self._pending: Dict[Hashable, _Pending[T]] = {}
        self._order: List[Hashable] = []          # cyclic order of keys for round_robin
        self._last_served: Optional[Hashable] = None
        self._cv = threading.Condition()
        self._closed = False
        self._seq = 0
        self.stats: Dict[Hashable, SlotStats] = {}

    # ------------------------------------------------------------------ producer side
    def offer(self, key: Hashable, item: T, t_arrival_ns: Optional[int] = None) -> Optional[T]:
        """Place ``item`` in ``key``'s slot; returns the replaced pending item, if any."""
        t = self._clock() if t_arrival_ns is None else int(t_arrival_ns)
        with self._cv:
            if self._closed:
                raise RuntimeError("admission queue is closed")
            st = self.stats.setdefault(key, SlotStats())
            st.offered += 1
            if key not in self._order:
                self._order.append(key)
            old = self._pending.get(key)
            self._seq += 1
            self._pending[key] = _Pending(item, t, self._seq)
            if old is not None:
                st.replaced += 1
            self._cv.notify()
            return old.item if old is not None else None

    # ------------------------------------------------------------------ consumer side
    def _select(self) -> Optional[Hashable]:
        if not self._pending:
            return None
        if self.policy == "fifo":
            return min(self._pending, key=lambda k: (self._pending[k].t_arrival_ns, self._pending[k].seq))
        if self.policy == "priority":
            return min(self._pending, key=lambda k: (self.priorities.get(k, 1 << 30), self._pending[k].t_arrival_ns,
                                                     self._pending[k].seq))
        # round robin: first key with a pending item after the last served key
        n = len(self._order)
        start = (self._order.index(self._last_served) + 1) % n if self._last_served in self._order else 0
        for i in range(n):
            k = self._order[(start + i) % n]
            if k in self._pending:
                return k
        return None  # pragma: no cover - unreachable when _pending is non-empty

    def take(self, timeout_s: Optional[float] = None) -> Optional[Taken[T]]:
        """Block until a slot is pending (or the queue closes / the timeout passes)."""
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._cv:
            while not self._pending and not self._closed:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._cv.wait(remaining)
            if not self._pending:
                return None
            key = self._select()
            p = self._pending.pop(key)
            self._last_served = key
            self.stats[key].taken += 1
            return Taken(key, p.item, p.t_arrival_ns, self._clock())

    def expire(self, max_age_ns: int, now_ns: Optional[int] = None) -> List[Tuple[Hashable, T]]:
        """Remove pending items older than ``max_age_ns``; returns them for reporting."""
        now = self._clock() if now_ns is None else now_ns
        out = []
        with self._cv:
            for k in [k for k, p in self._pending.items() if now - p.t_arrival_ns > max_age_ns]:
                out.append((k, self._pending.pop(k).item))
                self.stats[k].expired += 1
        return out

    def discard(self, key: Hashable) -> Optional[T]:
        """Remove and return ``key``'s pending item (e.g. its connection closed)."""
        with self._cv:
            p = self._pending.pop(key, None)
            return None if p is None else p.item

    def pending(self) -> int:
        with self._cv:
            return len(self._pending)

    def close(self) -> List[Tuple[Hashable, T]]:
        """Close the queue, wake every consumer and return the items still pending."""
        with self._cv:
            self._closed = True
            left = [(k, p.item) for k, p in self._pending.items()]
            self._pending.clear()
            self._cv.notify_all()
            return left

    @property
    def closed(self) -> bool:
        return self._closed

    def stats_dict(self) -> Dict[str, Dict[str, int]]:
        with self._cv:
            return {str(k): v.to_dict() for k, v in self.stats.items()}
