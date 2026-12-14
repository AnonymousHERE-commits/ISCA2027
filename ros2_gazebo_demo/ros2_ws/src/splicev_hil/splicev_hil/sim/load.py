"""Multi-camera load: a two-stage queueing model of ingress and device service.

The manuscript targets "edge sites where one to nine 30-frame/s cameras share one SoC"
(Sec. 1) and reports that "nine phase-aligned cameras complete frames 22.5 ms into the
33.3 ms period" (Sec. 4), i.e. sequential service at A ~ 2.5 ms per frame.  This model
reproduces that schedule and adds what a vehicle bench adds in front of the device: an
ingress link that carries every frame serially (for the HIL, 1 GbE at 9.83 ms per 640x640
RGB frame).  It separates *accelerator saturation* from *ingress saturation* and shows how
camera phase (aligned vs staggered triggers) and admission order (FIFO vs a forward-first
priority) shape each camera's response latency.

Each camera has one latest-only slot at each stage; a newer frame replaces a waiting one
(counted as a drop).  Times are in milliseconds.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class LoadResult:
    n_cameras: int
    response_ms: Dict[int, np.ndarray]     # per camera: completion - capture of served frames
    served: Dict[int, int]
    dropped_ingress: Dict[int, int]
    dropped_device: Dict[int, int]
    device_utilisation: float
    link_utilisation: float
    last_completion_in_period_ms: float    # aligned phases: when the last camera finishes

    def summary(self) -> Dict[str, object]:
        rows = {}
        for c in range(self.n_cameras):
            r = self.response_ms[c]
            rows[c] = {"served": self.served[c], "dropped_ingress": self.dropped_ingress[c],
                       "dropped_device": self.dropped_device[c],
                       "p50_ms": float(np.percentile(r, 50)) if r.size else None,
                       "p99_ms": float(np.percentile(r, 99)) if r.size else None,
                       "max_ms": float(r.max()) if r.size else None}
        return {"cameras": self.n_cameras, "device_utilisation": self.device_utilisation,
                "link_utilisation": self.link_utilisation,
                "last_completion_in_period_ms": self.last_completion_in_period_ms, "per_camera": rows}


def simulate_camera_load(n_cameras: int, period_ms: float = 1000.0 / 30.0, service_ms: float = 2.499,
                         phase: str = "aligned", policy: str = "fifo", priorities: Optional[Sequence[int]] = None,
                         periods: int = 300, uplink_ms: float = 0.0, service_jitter_ms: float = 0.0,
                         seed: int = 0) -> LoadResult:
    if phase not in ("aligned", "staggered"):
        raise ValueError("phase must be aligned or staggered")
    if policy not in ("fifo", "priority"):
        raise ValueError("policy must be fifo or priority")
    rng = np.random.default_rng(seed)
    prio = list(priorities) if priorities is not None else list(range(n_cameras))
    offsets = [0.0 if phase == "aligned" else c * period_ms / n_cameras for c in range(n_cameras)]
    events: List[tuple] = []   # (time, order, kind, camera, capture_time)
    order = 0
    for k in range(periods):
        for c in range(n_cameras):
            heapq.heappush(events, (k * period_ms + offsets[c], order, "capture", c, k * period_ms + offsets[c]))
            order += 1

    link_busy_until, link_busy_total = 0.0, 0.0
    link_slot: Dict[int, float] = {}          # camera -> capture time waiting for the link
    dev_busy_until, dev_busy_total = 0.0, 0.0
    dev_slot: Dict[int, tuple] = {}           # camera -> (capture time, arrival at device)
    response = {c: [] for c in range(n_cameras)}
    served = {c: 0 for c in range(n_cameras)}
    drop_in = {c: 0 for c in range(n_cameras)}
    drop_dev = {c: 0 for c in range(n_cameras)}
    last_in_period = []
    link_active = False
    dev_active = False

    def push(t, kind, cam, cap):
        nonlocal order
        order += 1
        heapq.heappush(events, (t, order, kind, cam, cap))

    def start_link(t):
        nonlocal link_busy_until, link_busy_total, link_active
        if link_active or not link_slot:
            return
        cam = min(link_slot, key=lambda c: (link_slot[c], prio[c]) if policy == "fifo" else (prio[c], link_slot[c]))
        cap = link_slot.pop(cam)
        link_active = True
        link_busy_until = t + uplink_ms
        link_busy_total += uplink_ms
        push(link_busy_until, "arrive", cam, cap)

    def start_dev(t):
        nonlocal dev_busy_until, dev_busy_total, dev_active
        if dev_active or not dev_slot:
            return
        if policy == "fifo":
            cam = min(dev_slot, key=lambda c: (dev_slot[c][1], prio[c]))
        else:
            cam = min(dev_slot, key=lambda c: (prio[c], dev_slot[c][1]))
        cap, _arr = dev_slot.pop(cam)
        s = max(0.0, service_ms + (rng.normal(0, service_jitter_ms) if service_jitter_ms > 0 else 0.0))
        dev_active = True
        dev_busy_until = t + s
        dev_busy_total += s
        push(dev_busy_until, "done", cam, cap)

    t = 0.0
    while events:
        t, _o, kind, cam, cap = heapq.heappop(events)
        if kind == "capture":
            if uplink_ms > 0:
                if cam in link_slot:
                    drop_in[cam] += 1
                link_slot[cam] = cap
                start_link(t)
            else:
                if cam in dev_slot:
                    drop_dev[cam] += 1
                dev_slot[cam] = (cap, t)
                start_dev(t)
        elif kind == "arrive":
            link_active = False
            if cam in dev_slot:
                drop_dev[cam] += 1
            dev_slot[cam] = (cap, t)
            start_dev(t)
            start_link(t)
        elif kind == "done":
            dev_active = False
            response[cam].append(t - cap)
            served[cam] += 1
            last_in_period.append(t - (cap - offsets[cam]))
            start_dev(t)
    horizon = periods * period_ms
    aligned_last = float(np.max(last_in_period)) if (phase == "aligned" and last_in_period) else float("nan")
    return LoadResult(n_cameras, {c: np.asarray(v) for c, v in response.items()}, served, drop_in, drop_dev,
                      dev_busy_total / horizon, link_busy_total / horizon if uplink_ms > 0 else 0.0, aligned_last)
