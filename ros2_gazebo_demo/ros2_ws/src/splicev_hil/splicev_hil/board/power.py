"""Rail power sampling (Linux hwmon) and energy per completed frame.

Energy in the manuscript is E(R) = 1000 P_idle / R + E_dyn mJ per frame at R frames/s, with
per-bitstream idle power (Sec. 4, Table 5: idle 2.0 / 1.6 / 3.4 W for array / PL / rest).
Its board run M5 reports per-rail power "in five interleaved runs per condition, 60 s after
30 s of warm-up".  The HIL reuses that protocol: the workstation opens a window
(``power_start``), keeps the offered load constant, closes it (``power_stop``) and divides
the integrated energy by the frames *completed* inside the window.  Dropped or rejected
frames stay in the record so energy per useful frame is never flattered.

Which hwmon channel measures which rail, and whether the scope is the SoC rails or the whole
board, differs between the Tria VE2302 SOM named in the manuscript and the Trenz TE0950 used
by the implementation.  The mapping is therefore declared in a JSON rail map
(``configs/boards/*_rails.json``), produced from the board inventory; nothing here assumes
rail names.

Rail map format::

    {"scope": "soc-rails" | "board" | "undeclared",
     "rails": {"VCCINT": {"power": "/sys/class/hwmon/hwmon3/power1_input", "power_scale": 1e-6},
               "VCC_AIE": {"current": ".../curr1_input", "current_scale": 1e-3,
                           "voltage": ".../in1_input", "voltage_scale": 1e-3}}}

``power`` is read in microwatts by default (hwmon convention); a current/voltage pair is
multiplied (mA x mV by default).
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

HWMON = Path("/sys/class/hwmon")


def list_hwmon(root: Path = HWMON) -> List[Dict[str, Any]]:
    """Inventory of hwmon devices and their input channels (for building a rail map)."""
    out = []
    if not root.exists():
        return out
    for d in sorted(root.glob("hwmon*")):
        name = (d / "name").read_text().strip() if (d / "name").exists() else "?"
        inputs = sorted(p.name for p in d.iterdir() if p.name.endswith("_input"))
        labels = {}
        for c in inputs:
            lab = d / c.replace("_input", "_label")
            if lab.exists():
                labels[c] = lab.read_text().strip()
        out.append({"path": str(d), "name": name, "inputs": inputs, "labels": labels})
    return out


@dataclass
class Rail:
    name: str
    read: Callable[[], float]  # watts


def _reader(path: str, scale: float) -> Callable[[], float]:
    p = Path(path)

    def f() -> float:
        return float(p.read_text().strip()) * scale
    return f


def load_rails(rail_map: Dict[str, Any]) -> Tuple[str, List[Rail]]:
    rails = []
    for name, spec in rail_map.get("rails", {}).items():
        if "power" in spec:
            rails.append(Rail(name, _reader(spec["power"], float(spec.get("power_scale", 1e-6)))))
        elif "current" in spec and "voltage" in spec:
            ri = _reader(spec["current"], float(spec.get("current_scale", 1e-3)))
            rv = _reader(spec["voltage"], float(spec.get("voltage_scale", 1e-3)))
            rails.append(Rail(name, (lambda a=ri, b=rv: a() * b())))
        else:
            raise ValueError(f"rail {name}: needs 'power' or 'current'+'voltage'")
    if not rails:
        raise ValueError("rail map declares no rails")
    return str(rail_map.get("scope", "undeclared")), rails


class PowerSampler:
    """Background sampler with frame-counted windows.

    ``start_window()`` / ``stop_window(frames_completed)`` bracket a measurement; the
    sampler integrates every rail with the trapezoidal rule over the samples inside the
    window and reports energy per completed frame."""

    def __init__(self, rail_map: Dict[str, Any], rate_hz: float = 1000.0, clock=time.monotonic_ns):
        self.scope, self.rails = load_rails(rail_map)
        self.period_s = 1.0 / float(rate_hz)
        self._clock = clock
        self._samples: List[Tuple[int, List[float]]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._window_start: Optional[int] = None

    @classmethod
    def from_file(cls, path: str, rate_hz: float = 1000.0) -> "PowerSampler":
        return cls(json.loads(Path(path).read_text()), rate_hz)

    def sample_once(self) -> Tuple[int, List[float]]:
        t = self._clock()
        vals = [r.read() for r in self.rails]
        with self._lock:
            self._samples.append((t, vals))
        return t, vals

    def _loop(self) -> None:
        nxt = time.monotonic()
        while not self._stop.is_set():
            self.sample_once()
            nxt += self.period_s
            time.sleep(max(0.0, nxt - time.monotonic()))

    def start(self) -> None:
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="power-sampler", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def start_window(self) -> int:
        with self._lock:
            self._samples = [s for s in self._samples[-1:]]
        self._window_start = self._clock()
        return self._window_start

    def stop_window(self, frames_completed: int, frames_offered: Optional[int] = None) -> Dict[str, Any]:
        if self._window_start is None:
            raise RuntimeError("stop_window() without start_window()")
        t_end = self._clock()
        t_start = self._window_start
        self._window_start = None
        with self._lock:
            samples = [s for s in self._samples if t_start <= s[0] <= t_end]
        return integrate(samples, [r.name for r in self.rails], t_start, t_end, frames_completed, frames_offered,
                         self.scope)


def integrate(samples: List[Tuple[int, List[float]]], names: List[str], t_start: int, t_end: int,
              frames_completed: int, frames_offered: Optional[int] = None, scope: str = "undeclared") -> Dict[str, Any]:
    """Trapezoidal energy per rail over the samples, plus energy per completed frame."""
    energy = {n: 0.0 for n in names}
    for (ta, va), (tb, vb) in zip(samples, samples[1:]):
        dt = (tb - ta) * 1e-9
        for i, n in enumerate(names):
            energy[n] += 0.5 * (va[i] + vb[i]) * dt
    covered = (samples[-1][0] - samples[0][0]) * 1e-9 if len(samples) > 1 else 0.0
    duration = (t_end - t_start) * 1e-9
    total = sum(energy.values())
    mean_w = total / covered if covered > 0 else 0.0
    rate = (len(samples) - 1) / covered if covered > 0 else 0.0
    return {"scope": scope, "duration_s": duration, "covered_s": covered, "samples": len(samples),
            "achieved_rate_hz": rate, "energy_J": energy, "energy_total_J": total, "mean_power_W": mean_w,
            "frames_completed": int(frames_completed), "frames_offered": frames_offered,
            "mJ_per_completed_frame": (1e3 * total / frames_completed) if frames_completed else None,
            "coverage_ok": covered >= 0.95 * duration and rate > 0}
