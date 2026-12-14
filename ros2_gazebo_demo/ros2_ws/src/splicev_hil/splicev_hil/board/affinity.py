"""CPU placement of the board service threads on the VE2302's two Cortex-A72 cores.

Recommended placement (configs/boards/*.yaml): network receive/send and preprocessing on
core 0, the device worker (XRT submission and completion waits) on core 1, so a 1.2 MB
receive never delays a completion.  Linux accepts a thread id in ``sched_setaffinity``;
``SCHED_FIFO`` needs CAP_SYS_NICE and is optional.  Every placement actually applied is
recorded in the service identity, and a failure is recorded rather than hidden.
"""
from __future__ import annotations

import os
import threading
from typing import Dict, Iterable, Optional


def pin_current_thread(cpus: Optional[Iterable[int]]) -> Dict[str, object]:
    if cpus is None:
        return {"applied": False, "reason": "not requested"}
    cpus = sorted({int(c) for c in cpus})
    if not hasattr(os, "sched_setaffinity"):
        return {"applied": False, "reason": "sched_setaffinity unavailable", "requested": cpus}
    tid = threading.get_native_id()
    try:
        os.sched_setaffinity(tid, cpus)
        return {"applied": True, "tid": tid, "cpus": sorted(os.sched_getaffinity(tid))}
    except OSError as exc:
        return {"applied": False, "reason": str(exc), "requested": cpus}


def set_fifo(priority: Optional[int]) -> Dict[str, object]:
    if priority is None:
        return {"applied": False, "reason": "not requested"}
    if not hasattr(os, "sched_setscheduler"):
        return {"applied": False, "reason": "sched_setscheduler unavailable"}
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(int(priority)))
        return {"applied": True, "policy": "SCHED_FIFO", "priority": int(priority)}
    except (OSError, AttributeError) as exc:
        return {"applied": False, "reason": str(exc)}


def cpu_inventory() -> Dict[str, object]:
    info: Dict[str, object] = {"cpu_count": os.cpu_count()}
    try:
        info["affinity"] = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    try:
        info["loadavg"] = os.getloadavg()
    except OSError:
        pass
    return info
