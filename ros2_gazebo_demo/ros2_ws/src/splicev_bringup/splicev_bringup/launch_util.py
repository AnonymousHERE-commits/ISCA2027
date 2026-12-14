"""Helpers of the launch files that need no ROS (unit-tested).

Configuration files live in the repository (``configs/``), not in an installed package, so
that the same files drive the ROS launch, the ROS-free CLI and the board service.  The
repository root is ``$SPLICEV_HIL_ROOT`` if set, otherwise found by walking up from the
(real path of the) launch file, which works with ``colcon build --symlink-install``.
"""
from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

LATENCY_MODES = ("none", "measured", "deployment", "declared")


def repo_root(start: Optional[str] = None) -> Optional[Path]:
    env = os.environ.get("SPLICEV_HIL_ROOT")
    if env and (Path(env) / "configs").is_dir():
        return Path(env).resolve()
    here = Path(os.path.realpath(start or __file__))
    for parent in here.parents:
        if (parent / "configs" / "backends").is_dir() and (parent / "ros2_ws").is_dir():
            return parent
    return None


def resolve_config(path: str, root: Optional[Path] = None) -> str:
    """Absolute path of a config; relative paths are taken from the repository root."""
    p = Path(os.path.expanduser(path))
    if p.is_absolute():
        return str(p)
    root = root or repo_root()
    if root is None:
        raise FileNotFoundError(f"cannot resolve {path!r}: set SPLICEV_HIL_ROOT to the repository root")
    return str((root / p).resolve())


def load_yaml(path: str) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - yaml ships with ROS
        raise RuntimeError("PyYAML is required") from exc
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def scenario_cameras(scenario_dir: str) -> List[Dict[str, Any]]:
    doc = json.loads((Path(scenario_dir) / "scenario.json").read_text())
    return doc["cameras"]


def resolve_latency_mode(mode: str, latency_mode: str) -> str:
    """``auto``: no injection in realtime runs, deployment-equivalent latency in lockstep."""
    if mode not in ("realtime", "lockstep"):
        raise ValueError("mode must be realtime or lockstep")
    if latency_mode == "auto":
        return "none" if mode == "realtime" else "deployment"
    if latency_mode not in LATENCY_MODES:
        raise ValueError(f"latency_mode must be auto or one of {LATENCY_MODES}")
    if mode == "lockstep" and latency_mode == "none":
        raise ValueError("lockstep runs need an injected latency (measured, deployment or declared)")
    if mode == "realtime" and latency_mode in ("measured", "deployment", "declared"):
        raise ValueError("realtime runs use the latency as it happens (latency_mode none or auto)")
    return latency_mode


def backend_timeout_s(backend_config: str) -> float:
    """The per-frame result timeout a backend config declares (remote boards: seconds), else 0."""
    try:
        return float((load_yaml(backend_config) or {}).get("result_timeout_s", 0.0))
    except (OSError, ValueError, TypeError):
        return 0.0


def resolve_pacing(mode: str, value: str) -> bool:
    """``auto``: lockstep runs are paced by the detector (splicev_hil.pacing), realtime runs are
    paced by the wall clock already."""
    return mode == "lockstep" if str(value).lower() == "auto" else truthy(value)


def result_horizon_ms(mode: str, latency_mode: str, declared_ms: float, fixed_ms: float, preprocess_ms: float,
                      pipelined: bool = True) -> float:
    """The least time between a frame's capture and the release of its result to the controller,
    known before the result exists: the world may run that far past a capture while the
    detector works (lockstep only).  ``declared``: the declared latency; ``deployment``: its fixed
    part (fixed + preprocess, the engine time adds to it); ``none`` and ``measured``: 0 (the
    release depends on the result), and so is a run with ``pipelined`` off."""
    if mode != "lockstep" or not pipelined:
        return 0.0
    if latency_mode == "declared":
        return max(0.0, float(declared_ms))
    if latency_mode == "deployment":
        return max(0.0, float(fixed_ms) + float(preprocess_ms))
    return 0.0


def lockstep_gui_config(src: str, out_dir: str) -> str:
    """A copy of the Gazebo GUI config without Play/Pause and Step: in lockstep the episode driver
    alone advances the world, and a Play click would run it past the driver."""
    text = Path(src).read_text()
    text = text.replace("<play_pause>true</play_pause>", "<play_pause>false</play_pause>")
    text = text.replace("<step>true</step>", "<step>false</step>")
    out = Path(out_dir) / f"splicev_gui_lockstep_{os.getpid()}.config"
    out.write_text(text)
    return str(out)


def lockstep_frame_wait_s(frame_wait_s: float, backend_config: str) -> float:
    """The lockstep driver's wall-clock wait per frame: as given, or 5 s past a remote board's
    per-frame limit when that is longer (a board backend file declares ``result_timeout_s``)."""
    board = backend_timeout_s(backend_config)
    return max(float(frame_wait_s), board + 5.0) if board > 0 else float(frame_wait_s)


def perception_params(cfg: Dict[str, Any], scenario_dir: str, backend_config: str, comparator: str) -> Dict[str, Any]:
    """Typed parameters of the perception node (ROS 2 rejects an int for a double parameter).

    The pipeline's result timeout is the larger of the perception config's and the backend's,
    so a slow board (YOLO26 on the A72 cores) is waited for instead of timed out."""
    cams = scenario_cameras(scenario_dir)
    prio = cfg.get("priorities") or {}
    return {
        "backend_config": backend_config,
        "scenario_dir": scenario_dir,
        "comparator": comparator,
        "cameras": [str(c["name"]) for c in cams],
        "camera_ids": [int(c["camera_id"]) for c in cams],
        "max_in_flight": int(cfg.get("max_in_flight", 1)),
        "policy": str(cfg.get("policy", "fifo")),
        "priorities": ",".join(f"{int(k)}:{int(v)}" for k, v in sorted(prio.items())) or "0:0",
        "result_timeout_s": max(float(cfg.get("result_timeout_s", 0.5)), backend_timeout_s(backend_config)),
        "max_queue_ms": float(cfg.get("max_queue_ms", 0.0)),
        "max_result_age_s": float(cfg.get("max_result_age_s", 0.25)),
        "overlay_camera": str(cams[0]["name"]),
        "publish_overlay": bool(cfg.get("overlay", True)),
        "overlay_min_score": float(cfg.get("overlay_min_score", 0.25)),
        "use_sim_time": True,
    }


def comparator_name(backend_config: str, given: str = "") -> str:
    return given or Path(backend_config).stem


def gz_args(world: str, gui: bool, headless_rendering: bool = False, verbosity: int = 3,
            gui_config: Optional[str] = None) -> str:
    """Arguments of ``gz sim``.  The world always loads paused: the episode driver starts it
    (realtime) or steps it (lockstep) once perception and controller are up."""
    args = [f"-v {int(verbosity)}"]
    if gui:
        if gui_config:
            args.append(f"--gui-config {shlex.quote(gui_config)}")
    else:
        args.append("-s")
        if headless_rendering:
            args.append("--headless-rendering")
    args.append(shlex.quote(world))
    return " ".join(args)


def has_triggered(scenario_dir: str) -> bool:
    return any(bool(c.get("triggered")) for c in scenario_cameras(scenario_dir))


def truthy(s: str) -> bool:
    return str(s).strip().lower() in ("1", "true", "yes", "on")


NVIDIA_EGL_VENDOR = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"


def _nvidia_smi_ok() -> bool:
    try:
        return subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def egl_vendor(choice: str = "auto", environ: Optional[Dict[str, str]] = None,
               vendor_file: str = NVIDIA_EGL_VENDOR, probe: Optional[Callable[[], bool]] = None) -> Optional[str]:
    """The EGL vendor file Gazebo should use alone, or ``None`` to leave EGL as it is.

    ``auto``: NVIDIA's vendor file when the NVIDIA driver runs (``nvidia-smi`` answers) and
    ``__EGL_VENDOR_LIBRARY_FILENAMES`` is not set already.  glvnd otherwise also loads Mesa's
    EGL, which probes the NVIDIA GPU (``libEGL warning: ... driver (null)``, ``failed to create
    dri2 screen``), and headless rendering could land on another GPU.  ``system``: never.
    Anything else is taken as the path of a vendor file.
    """
    if choice == "system":
        return None
    if choice != "auto":
        return choice
    env = os.environ if environ is None else environ
    if env.get("__EGL_VENDOR_LIBRARY_FILENAMES") or not os.path.isfile(vendor_file):
        return None
    return vendor_file if (probe or _nvidia_smi_ok)() else None


def run_processes(partition: Optional[str] = None, world_sdf: Optional[str] = None, name: Optional[str] = None,
                  proc: str = "/proc") -> List[int]:
    """PIDs of the processes of one Gazebo run (Linux ``/proc``), this process excluded.

    A process belongs to the run if ``GZ_PARTITION=<partition>`` is in its initial environment
    -- everything a launch with that partition starts, including the server and GUI that
    ``gz sim`` forks and renames ``gz sim server`` / ``gz sim gui`` -- or if its command line runs
    ``gz sim`` on ``world_sdf``.  ``name`` keeps the processes whose command line starts with it.
    Other users' processes cannot be read, so they are never listed.
    """
    key = f"GZ_PARTITION={partition}".encode() if partition else None
    world = world_sdf.encode() if world_sdf else None
    me = os.getpid()
    pids = []
    for d in Path(proc).glob("[0-9]*"):
        if int(d.name) == me:
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").strip()
            hit = world is not None and world in cmd and b" sim" in cmd
            if not hit and key is not None and cmd:
                hit = key in (d / "environ").read_bytes().split(b"\0")
        except OSError:          # gone, or not ours
            continue
        if hit and b"_ros2_daemon" not in cmd and (name is None or cmd.startswith(name.encode())):
            pids.append(int(d.name))
    return sorted(pids)


def stop_processes(find: Callable[[], List[int]], grace_s: float = 5.0,
                   signals: Sequence[int] = (signal.SIGINT, signal.SIGTERM, signal.SIGKILL)) -> int:
    """Signal what ``find()`` returns, escalating through ``signals`` while anything remains
    (up to ``grace_s`` per stage); returns how many processes are still running."""
    for sig in signals:
        pids = find()
        if not pids:
            return 0
        for pid in pids:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        t0 = time.monotonic()
        while time.monotonic() - t0 < grace_s and find():
            time.sleep(0.1)
    return len(find())
