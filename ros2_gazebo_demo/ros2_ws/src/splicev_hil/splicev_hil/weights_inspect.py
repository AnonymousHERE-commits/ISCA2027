"""What a weights file is, and how this repository runs it (``splicev_hil weights inspect``).

    PYTHONPATH=ros2_ws/src/splicev_hil ~/venvs/splicev/bin/python -m splicev_hil weights inspect weights/splice/<file>.pt

Formats
  splice_det   a checkpoint of the SPLICE detector package (detector/splice_det of the artifact):
               a dict with the neck configuration ``cfg``, the base YOLO26 weights ``weights`` and
               the state dict ``model`` (``ema``).  Runs on this computer with the ``splice-torch``
               backend (PyTorch; the GPU when there is one).
  ultralytics  an Ultralytics checkpoint: the pickled detection model in ``model`` / ``ema``.  Runs
               with the ``ultralytics`` backend, and on the board after
               ``scripts/versal.py export --weights <file>``.
  torchscript  a TorchScript archive
  module       a pickled torch module of another kind
  state_dict   tensors only (perhaps under ``state_dict``, ``model_state_dict``, ...): running it
               needs the code that defines the model

For a format it can run, the command loads the model through the backend a run would use, runs it
on the shipped Gazebo frames (versal/samples/gazebo_front), writes the backend file
(configs/backends/local/, not tracked by git) and prints the run command.
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

STATE_KEYS = ("state_dict", "model_state_dict", "model_state", "state", "net", "params", "weights_dict")
CONTROLLER_CLASSES = (0, 1)        # configs/controller.yaml hazard.classes
CONTROLLER_MIN_SCORE = 0.35        # configs/controller.yaml hazard.min_score
SPLICE_BOARD_NOTE = ("not with this file alone: the SPLICE neck runs its linkage and exchange through the integer "
                     "reference on the CPU inside the forward pass (numpy), so the model cannot become one ONNX graph "
                     "for the board's ONNX Runtime. On the board it runs as SPLICE-V (versal/README.md, stage C).")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-") or "model"


def _tensor_like(v: Any) -> bool:
    return hasattr(v, "shape") and hasattr(v, "dtype") and callable(getattr(v, "numel", None))


def _state_dict(v: Any) -> bool:
    return isinstance(v, dict) and len(v) > 0 and all(isinstance(k, str) for k in v) and \
        sum(_tensor_like(x) for x in v.values()) >= max(1, len(v) // 2)


def summarize_state(sd: Dict[str, Any], top: int = 6) -> Dict[str, Any]:
    tensors = {k: v for k, v in sd.items() if _tensor_like(v)}
    groups: Dict[str, int] = {}
    for k in tensors:
        parts = k.split(".")
        g = ".".join(parts[:2]) if len(parts) > 2 else parts[0]
        groups[g] = groups.get(g, 0) + 1
    params = 0
    for v in tensors.values():
        try:
            params += int(v.numel())
        except Exception:  # noqa: BLE001 - an odd entry does not stop the summary
            pass
    biggest = sorted(groups.items(), key=lambda kv: -kv[1])[:top]
    return {"tensors": len(tensors), "parameters": params, "groups": biggest}


def custom_modules(module: Any) -> List[str]:
    """Classes of a model's submodules that come neither from torch nor from Ultralytics."""
    seen = set()
    for m in getattr(module, "modules", lambda: [])():
        mod = type(m).__module__
        if not (mod.startswith("torch") or mod.startswith("ultralytics") or mod == "builtins"):
            seen.add(f"{mod}.{type(m).__name__}")
    return sorted(seen)


def load_checkpoint(path: str) -> Tuple[Any, Optional[str]]:
    """(object, None), or (None, why it could not be read)."""
    import torch  # type: ignore
    try:
        return torch.load(path, map_location="cpu", weights_only=False), None
    except Exception as exc:  # noqa: BLE001 - every failure is reported
        first = f"{type(exc).__name__}: {exc}"
    try:
        return torch.jit.load(path, map_location="cpu"), None
    except Exception:  # noqa: BLE001
        return None, first


def classify(ck: Any) -> Dict[str, Any]:
    """The format of a loaded checkpoint and what it says about itself."""
    try:
        import torch  # type: ignore
        module_t = torch.nn.Module
        script_t = getattr(torch.jit, "ScriptModule", ())
    except ImportError:                             # tests without torch
        module_t, script_t = (), ()
    if script_t and isinstance(ck, script_t):
        return {"format": "torchscript", "detail": type(ck).__name__}
    if module_t and isinstance(ck, module_t):
        if type(ck).__module__.startswith("ultralytics"):
            return {"format": "ultralytics", "detail": f"a pickled {type(ck).__name__}", "module": ck,
                    "custom": custom_modules(ck)}
        return {"format": "module", "detail": f"{type(ck).__module__}.{type(ck).__name__}", "custom": custom_modules(ck)}
    if not isinstance(ck, dict):
        return {"format": "unknown", "detail": type(ck).__name__}
    keys = list(ck)
    m = ck.get("model")
    if _state_dict(m) and ("cfg" in ck or "weights" in ck):
        cfg = ck.get("cfg") or {}
        return {"format": "splice_det", "keys": keys, "state": summarize_state(ck.get("ema") or m),
                "arm": cfg.get("arm", "native") if cfg else "native", "descriptor": cfg.get("descriptor") if cfg else None,
                "nc": ck.get("nc"), "weights": ck.get("weights"), "epoch": ck.get("epoch"), "final": ck.get("final"),
                "calibrated": bool((ck.get("calibration") or {}).get("gate_tau"))}
    mod = m if (module_t and isinstance(m, module_t)) else (ck.get("ema") if module_t and isinstance(ck.get("ema"), module_t) else None)
    if mod is not None:
        fmt = "ultralytics" if (type(mod).__module__.startswith("ultralytics") or "train_args" in ck) else "module"
        names = getattr(mod, "names", None)
        ta = ck.get("train_args") or {}
        yaml_cfg = getattr(mod, "yaml", None)
        arch = Path(str(yaml_cfg.get("yaml_file"))).stem if isinstance(yaml_cfg, dict) and yaml_cfg.get("yaml_file") else None
        try:
            params = int(sum(p.numel() for p in mod.parameters()))
        except Exception:  # noqa: BLE001
            params = None
        return {"format": fmt, "keys": keys, "detail": f"{type(mod).__module__}.{type(mod).__name__}", "module": mod,
                "custom": custom_modules(mod), "names": dict(names) if isinstance(names, dict) else names,
                "epoch": ck.get("epoch"), "imgsz": ta.get("imgsz"), "architecture": arch, "parameters": params,
                "trained": {k: ta.get(k) for k in ("model", "data", "epochs", "imgsz") if ta.get(k) is not None},
                "date": ck.get("date"), "ultralytics_version": ck.get("version")}
    if _state_dict(ck):
        return {"format": "state_dict", "keys": [], "state": summarize_state(ck)}
    for k in ("model",) + STATE_KEYS:
        if _state_dict(ck.get(k)):
            return {"format": "state_dict", "under": k, "keys": keys, "state": summarize_state(ck[k])}
    return {"format": "unknown", "keys": keys,
            "detail": ", ".join(f"{k}: {type(ck[k]).__name__}" for k in keys[:12])}


def base_weights_for(ck_weights: Optional[str], root: Path) -> str:
    """The YOLO26 checkpoint that gives a SPLICE model its architecture on this computer: the
    path recorded in the checkpoint when it exists here, else the file of the same name under
    weights/yolo26/, else the bare name (Ultralytics fetches published weights)."""
    w = str(ck_weights or "yolo26s.pt")
    p = Path(os.path.expanduser(w))
    if p.is_file():
        return str(p)
    local = root / "weights" / "yolo26" / p.name
    if local.is_file():
        return f"weights/yolo26/{p.name}"
    return p.name


def environment() -> Dict[str, Any]:
    env: Dict[str, Any] = {"python": sys.version.split()[0]}
    try:
        import numpy as np
        env["numpy"] = np.__version__
    except ImportError:
        env["numpy"] = None
    try:
        import torch  # type: ignore
        env["torch"] = torch.__version__
        env["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        env.setdefault("torch", None)
        env["cuda"] = None
    try:
        import ultralytics  # type: ignore
        env["ultralytics"] = ultralytics.__version__
    except Exception:  # noqa: BLE001
        env["ultralytics"] = None
    return env


def sample_frames(root: Path, n: int) -> List[Tuple[str, Any]]:
    folder = root / "versal" / "samples" / "gazebo_front"
    files = sorted(folder.glob("*.jpg"))
    if n and len(files) > n:                        # spread over the worlds and times
        step = len(files) / n
        files = [files[int(i * step)] for i in range(n)]
    out = []
    for f in files:
        img = None
        try:
            import cv2  # type: ignore
            im = cv2.imread(str(f), cv2.IMREAD_COLOR)
            img = None if im is None else im[..., ::-1].copy()
        except ImportError:
            try:
                import numpy as np
                from PIL import Image  # type: ignore
                img = np.asarray(Image.open(f).convert("RGB"))
            except ImportError:
                img = None
        if img is not None:
            out.append((f.name, img))
    return out


def trial(backend: Any, frames: List[Tuple[str, Any]]) -> Dict[str, Any]:
    """Run a backend on frames as the perception node does: detections the controller would
    consider (its classes, its score), time per frame after the first."""
    from .results import FrameRequest, Status
    counts, times, errors = [], [], []
    for i, (name, img) in enumerate(frames):
        t0 = time.monotonic()
        res = backend.infer(FrameRequest(i, 0, i * 100_000_000, img))
        dt = time.monotonic() - t0
        if res.status != Status.OK:
            errors.append(f"{name}: {res.status.name} {res.error}")
            continue
        counts.append(sum(1 for d in res.detections if d.class_id in CONTROLLER_CLASSES and d.score >= CONTROLLER_MIN_SCORE))
        times.append(dt)
    warm = times[1:] if len(times) > 1 else times
    return {"counts": counts, "ms": round(1e3 * sum(warm) / len(warm), 1) if warm else None, "errors": errors}


def write_yaml(path: Path, cfg: Dict[str, Any], header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {header}"]
    for k, v in cfg.items():
        if isinstance(v, bool):
            s = "true" if v else "false"
        elif v is None:
            s = "null"
        elif isinstance(v, (int, float)):
            s = repr(v)
        else:
            s = str(v)
        lines.append(f"{k}: {s}")
    path.write_text("\n".join(lines) + "\n")


def splice_repo_default(root: Path) -> Optional[str]:
    """``$SPLICEV_REPO`` for the backend file, else nothing: the backend then finds the
    implementation itself (``implementation.find``)."""
    env = os.environ.get("SPLICEV_REPO")
    if env and (Path(os.path.expanduser(env)) / "detector" / "splice_det").is_dir():
        return env
    return None


def inspect(path: str, root: Path, splicev_repo: Optional[str] = None, frames: int = 4, write: bool = True,
            device: Optional[str] = None) -> Dict[str, Any]:
    """Everything ``weights inspect`` prints, as a dict (``ok``: the file runs here)."""
    from . import weights as W
    full = Path(W.resolve(path, root))
    rep: Dict[str, Any] = {"file": path, "ok": False, "env": environment()}
    try:
        rep["verify"] = W.verify(full, root=root)
    except (FileNotFoundError, RuntimeError) as exc:
        rep["error"] = str(exc)
        return rep
    digest = rep["verify"].get("weights_sha256")
    rep["same_as"] = [e["file"] for e in W.load_manifest(root).get("files", [])
                      if e.get("sha256") == digest and (root / e["file"]).resolve() != full.resolve()]
    if rep["env"].get("torch") is None:
        rep["error"] = "torch is not importable here: run this with the project venv (~/venvs/splicev/bin/python)"
        return rep
    ck, why = load_checkpoint(str(full))
    if ck is None:
        rep["format"] = "unreadable"
        rep["error"] = why
        m = re.search(r"No module named '([^']+)'|Can't get attribute '([^']+)' on <module '([^']+)'", why or "")
        if m:
            rep["hint"] = ("the file stores the model as pickled Python classes "
                           f"({m.group(1) or m.group(3) + '.' + m.group(2)}); reading it needs the code that defines them: "
                           "put the training script's folder on PYTHONPATH (a class defined in a script run as "
                           "__main__ cannot be found from another program; save a state dict with the model's settings "
                           "instead)")
        return rep
    info = classify(ck)
    rep.update({k: v for k, v in info.items() if k != "module"})
    dev = device or ("cuda:0" if rep["env"].get("cuda") else "cpu")
    name = slug(full.stem)
    rel = os.path.relpath(full, root) if str(full).startswith(str(root)) else str(full)
    shots = sample_frames(root, frames)
    if info["format"] == "splice_det":
        repo = splicev_repo or splice_repo_default(root)
        base = base_weights_for(info.get("weights"), root)
        cfg = {"type": "splice-torch", "checkpoint": rel, "base_weights": base,
               "device": dev, "conf": 0.05, "gate": True, "imgsz": 640}
        if repo:                                # else the backend finds the artifact's implementation
            cfg = {"type": "splice-torch", "splicev_repo": repo, **{k: v for k, v in cfg.items() if k != "type"}}
        rep["base_weights"] = base
        rep["board"] = SPLICE_BOARD_NOTE
        backend_file = root / "configs" / "backends" / "local" / f"splice-{name}.yaml"
    elif info["format"] == "ultralytics":
        cfg = {"type": "ultralytics", "weights": rel, "device": dev, "conf": 0.05, "imgsz": 640}
        rep["board"] = (f"python3 scripts/versal.py export --weights {rel} --imgsz 320 --band 64:416, then deploy the "
                        "release it names (as for YOLO26)")
        backend_file = root / "configs" / "backends" / "local" / f"ultralytics-{name}.yaml"
    else:
        rep["hint"] = {"state_dict": "the file holds tensors only; running it needs the code that defines the model "
                                     "(the Python file it was trained with) and the settings it was built with",
                       "torchscript": "a TorchScript archive: tell me its input and output layout to add a backend",
                       "module": "a pickled model that is not an Ultralytics one: running it needs its forward's output "
                                 "layout"}.get(info["format"], "a layout this repository does not know yet")
        return rep
    from .backends import make_backend
    try:
        backend = make_backend(dict(cfg))
    except Exception as exc:  # noqa: BLE001 - reported with the format's hint
        rep["error"] = f"{type(exc).__name__}: {exc}"
        if info["format"] == "splice_det":
            from .implementation import locate
            rep["hint"] = (f"the checkpoint does not load with the SPLICE code in {locate(repo, root)}; if it was trained "
                           "with another SPLICE-V checkout, pass it: --splicev-repo <that checkout>")
        return rep
    rep["identity"] = {k: v for k, v in backend.identity().items() if k in ("backend", "model_version", "device", "gate")}
    rep["trial"] = trial(backend, shots) if shots else {"counts": [], "ms": None, "errors": ["no sample frames"]}
    if rep["trial"]["errors"] and not rep["trial"]["counts"]:
        rep["error"] = "; ".join(rep["trial"]["errors"][:3])
        return rep
    if write:
        write_yaml(backend_file, cfg, f"written by `splicev_hil weights inspect {rel}`")
        rep["backend_file"] = os.path.relpath(backend_file, root)
    names = rep.get("names") or {}
    rep["classes"] = {c: (names.get(c) if isinstance(names, dict) else None) for c in CONTROLLER_CLASSES}
    rep["ok"] = True
    return rep


def render(rep: Dict[str, Any]) -> str:
    """The report as printed."""
    out: List[str] = []
    v = rep.get("verify") or {}
    if v:
        mb = v.get("weights_bytes", 0) / 1e6
        listed = f"in the manifest as {v['weights_name']}" if v.get("weights_in_manifest") else "not in the manifest"
        out.append(f"file      {rep['file']}  ({mb:.1f} MB, sha256 {str(v.get('weights_sha256'))[:12]}..., {listed})")
    fmt = rep.get("format")
    if fmt == "splice_det":
        ep = f", epoch {rep['epoch']}" if rep.get("epoch") is not None else ""
        out.append(f"format    SPLICE detector checkpoint (splice_det): readout arm {rep.get('arm')}, descriptor "
                   f"{rep.get('descriptor')}, {rep.get('nc') or 80} classes{ep}"
                   f"{', calibrated' if rep.get('calibrated') else ''}{', final' if rep.get('final') else ''}")
        out.append(f"          base architecture {rep.get('weights')} -> {rep.get('base_weights')}")
    elif fmt:
        out.append(f"format    {fmt}" + (f" ({rep['detail']})" if rep.get("detail") else "")
                   + (f", under '{rep['under']}'" if rep.get("under") else ""))
    if rep.get("keys"):
        out.append(f"keys      {', '.join(map(str, rep['keys'][:14]))}")
    st = rep.get("state")
    if st:
        groups = ", ".join(f"{g} {n}" for g, n in st["groups"])
        out.append(f"tensors   {st['tensors']} ({st['parameters'] / 1e6:.2f} M parameters); groups: {groups}")
    if rep.get("same_as"):
        out.append(f"          the same bytes as {', '.join(rep['same_as'])}")
    if fmt == "ultralytics":
        arch = rep.get("architecture") or "?"
        n = f"{rep['parameters'] / 1e6:.2f} M parameters" if rep.get("parameters") else "parameters unknown"
        out.append(f"network   {arch}, {n}; layers beyond torch/Ultralytics: "
                   f"{', '.join(rep['custom'][:8]) if rep.get('custom') else 'none'}")
        tr_ = rep.get("trained") or {}
        if tr_ or rep.get("date"):
            bits = [f"{k} {v}" for k, v in tr_.items()] + ([f"saved {rep['date']}"] if rep.get("date") else [])
            out.append(f"training  {', '.join(map(str, bits))}")
    elif rep.get("custom"):
        out.append(f"modules   not from torch/Ultralytics: {', '.join(rep['custom'][:8])}")
    e = rep.get("env") or {}
    gpu = f"CUDA {e['cuda']}" if e.get("cuda") else "no CUDA (CPU)"
    out.append(f"python    {e.get('python')}: torch {e.get('torch')} ({gpu}), numpy {e.get('numpy')}, "
               f"ultralytics {e.get('ultralytics')}")
    tr = rep.get("trial")
    if tr and tr.get("counts"):
        ident = rep.get("identity") or {}
        out.append(f"loaded    {ident.get('backend')} on {ident.get('device')}: {len(tr['counts'])} Gazebo sample frames, "
                   f"pedestrians/cyclists at score >= {CONTROLLER_MIN_SCORE}: {', '.join(map(str, tr['counts']))}; "
                   f"{tr['ms']} ms per frame")
        cls = rep.get("classes") or {}
        if any(cls.values()):
            out.append(f"          the controller uses classes 0 ({cls.get(0)}) and 1 ({cls.get(1)})")
    if rep.get("error"):
        out.append(f"problem   {rep['error']}")
    if rep.get("hint"):
        out.append(f"next      {rep['hint']}")
    if rep.get("backend_file"):
        out.append(f"backend   {rep['backend_file']}")
        out.append("run       export PYTHONPATH=$HOME/venvs/splicev/lib/python3.12/site-packages:$PYTHONPATH")
        out.append(f"          scripts/showcase.sh {rep['backend_file']} crowd_crossing -- mode:=lockstep "
                   "latency_mode:=declared declared_latency_ms:=100 keep_open:=true")
    if rep.get("board"):
        out.append(f"board     {rep['board']}")
    return "\n".join(out)
