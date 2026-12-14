"""Latency, coverage and observation-age statistics of a run.

Each interval is computed on a single clock domain:

=====================  ======================================================  ========
interval               fields                                                  clock
=====================  ======================================================  ========
host_callback_result   t_result - t_callback (camera callback -> result)       host
host_infer             t_infer_done - t_infer_start (workstation inference)    host
device_service         t_dev_done - t_dev_start (paper boundary on the board)  board
board_response         t_send - t_recv_done (board: received -> answered)      board
board_queue            t_queue_done - t_recv_done                              board
board_preprocess       t_pre_done - t_queue_done                               board
sim_resolution         t_resolved_sim - stamp_sim (capture -> usable result)   sim
stage:<name>           the detector's own stage split (counters ``*_ms``)      host
usable                 lockstep: release - stamp_sim, the latency the controller   sim
                       saw (``control.latency.release_ns`` of the run's mode)
=====================  ======================================================  ========

Cross-clock splits (uplink, downlink) need the clock-offset estimate stored with the backend
identity; they are reported with that estimate's uncertainty, or omitted.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..results import Status
from .trace import Run

INTERVALS = {
    "host_callback_result": ("t_callback_ns", "t_result_ns"),
    "host_infer": ("t_infer_start_ns", "t_infer_done_ns"),
    "device_service": ("t_dev_start_ns", "t_dev_done_ns"),
    "board_response": ("t_recv_done_ns", "t_send_ns"),
    "board_queue": ("t_recv_done_ns", "t_queue_done_ns"),
    "board_preprocess": ("t_queue_done_ns", "t_pre_done_ns"),
}


def stats(x: List[float]) -> Optional[Dict[str, float]]:
    if not x:
        return None
    a = np.asarray(x, dtype=np.float64)
    return {"n": int(a.size), "mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "min": float(a.min()),
            "max": float(a.max())}


def _clock(run: Run) -> Optional[Dict[str, Any]]:
    return (run.manifest.get("comparator", {}) or {}).get("identity", {}).get("clock") if isinstance(
        run.manifest.get("comparator"), dict) else None


def interval_values(run: Run) -> Dict[str, List[float]]:
    """Every interval of every completed frame (ms), for pooling runs: the raw values behind
    :func:`timing_summary`'s percentiles."""
    return _scan(run)[1]


def _scan(run: Run):
    counts: Dict[str, int] = {}
    vals: Dict[str, List[float]] = {k: [] for k in INTERVALS}
    vals["sim_resolution"] = []
    vals["uplink_est"] = []
    vals["downlink_est"] = []
    clock = _clock(run)
    offset = clock.get("offset_ns") if clock else None
    from .events import usable_time_fn
    lockstep = (run.manifest.get("latency_mode") or "none") in ("measured", "deployment", "declared")
    usable = usable_time_fn(run.manifest) if lockstep else None
    if lockstep:
        vals["usable"] = []
    for rec in run.frames:
        res = rec["_result"]
        counts[res.status.name] = counts.get(res.status.name, 0) + 1
        if res.status is not Status.OK:
            continue
        if usable is not None:
            vals["usable"].append((usable(res, rec.get("t_resolved_sim_ns")) - res.stamp_sim_ns) * 1e-6)
        t = res.times
        for name, (a, b) in INTERVALS.items():
            if t.get(a) and t.get(b):
                vals[name].append((t[b] - t[a]) * 1e-6)
        if rec.get("t_resolved_sim_ns") is not None:
            vals["sim_resolution"].append((rec["t_resolved_sim_ns"] - res.stamp_sim_ns) * 1e-6)
        # a detector's own stage split, e.g. Ultralytics' preprocess / inference / postprocess
        for ck, cv in (res.counters or {}).items():
            if ck.endswith("_ms") and isinstance(cv, dict):
                for sk, sv in cv.items():
                    if isinstance(sv, (int, float)):
                        vals.setdefault(f"stage:{sk}", []).append(float(sv))
        if offset is not None and t.get("t_send_start_ns") and t.get("t_recv_done_ns"):
            vals["uplink_est"].append((t["t_recv_done_ns"] - offset - t["t_send_start_ns"]) * 1e-6)
        if offset is not None and t.get("t_send_ns") and t.get("t_result_ns"):
            vals["downlink_est"].append((t["t_result_ns"] - (t["t_send_ns"] - offset)) * 1e-6)
    return counts, vals


def timing_summary(run: Run) -> Dict[str, Any]:
    counts, vals = _scan(run)
    clock = _clock(run)
    offered = sum(counts.values())
    ages = [c["obs_age_s"] * 1e3 for c in run.control if c.get("obs_age_s") is not None]
    out = {"offered": offered, "status": counts,
           "coverage": counts.get("OK", 0) / offered if offered else None,
           "drop_rate": (counts.get("DROPPED_BUSY", 0) + counts.get("DROPPED_STALE", 0)) / offered if offered else None,
           "fault_rate": sum(v for k, v in counts.items() if k in ("TIMEOUT", "DISCONNECTED", "BACKEND_ERROR",
                                                                     "NOT_READY", "REJECTED_FORMAT")) / offered
           if offered else None,
           "intervals_ms": {k: stats(v) for k, v in vals.items() if v},
           "observation_age_ms": stats(ages),
           "clock_offset": clock}
    return out
