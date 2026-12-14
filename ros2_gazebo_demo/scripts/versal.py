#!/usr/bin/env python3
"""YOLO26 on the Versal board: export, package, deploy and check, from the workstation.

    python3 scripts/versal.py probe   petalinux@<board-ip>             what the board has (OS, Python, glibc, XRT, NPU)
    python3 scripts/versal.py export  --model s --imgsz 640           ONNX release + parity on Gazebo frames (venv)
    python3 scripts/versal.py export  --model n --imgsz 320 --band 64:416   the same on the road band only (320x192)
    python3 scripts/versal.py runtime                                 self-contained aarch64 Python + numpy + onnxruntime
    python3 scripts/versal.py deploy  petalinux@<board-ip> --release releases/yolo26s-640 --start
    python3 scripts/versal.py check   petalinux@<board-ip>             the release's parity frames on the board
    python3 scripts/versal.py detect  <board-ip>                       sample frames -> board -> overlay sheet
    python3 scripts/versal.py status|logs|stop|start petalinux@<board-ip>

The AIE-ML path (Vitis AI 6.x NPU, versal/vitis_ai/README.md) adds two steps around the snapshot,
which is made in the Vitis AI docker by versal/vitis_ai/make_snapshot.py:

    python3 scripts/versal.py calib   releases/yolo26s-640 --frames <folder> ...   calibration frames (board letterbox)
    python3 scripts/versal.py npu-add releases/yolo26s-640 <snapshot dir>          register the snapshot in the release
    python3 scripts/versal.py deploy  petalinux@<board-ip> --release releases/yolo26s-640 --engine vart --check --start

Nothing here changes the workstation's system: the export runs in the ultralytics venv, the
runtime is built in releases/, and the board receives files over SSH (one password prompt per
command; the connection is shared).  On the board everything lives in ~/splicev-hil (no root,
no package manager, no system service).  Gazebo then uses the board through
configs/backends/local/board-<release>.yaml, which deploy writes:

    scripts/showcase.sh configs/backends/local/board-yolo26s-640.yaml crowd_crossing -- mode:=lockstep
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "ros2_ws" / "src" / "splicev_hil"
sys.path.insert(0, str(PKG))

RELEASES = ROOT / "releases"
SAMPLES = ROOT / "versal" / "samples" / "gazebo_front"
LOCAL_BACKENDS = ROOT / "configs" / "backends" / "local"
DEFAULT_PORT = 9902
REMOTE_DIR = "splicev-hil"                  # relative to the board user's home
PBS_API = "https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest"
RUNTIME_PACKAGES = ("numpy", "onnxruntime", "pyyaml")
LOW_CONF = 0.05                              # the workstation's Dpub backends and the board's default threshold
VENV_PY = Path(os.environ.get("SPLICEV_VENV", Path.home() / "venvs" / "splicev")) / "bin" / "python"


def die(msg: str, code: int = 1) -> None:
    print(f"versal: {msg}", file=sys.stderr)
    raise SystemExit(code)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def shown(path: Path) -> str:
    """A path as the user should type it: relative to the repository when it is inside it."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------- ssh

def service_control_path(target: str, port: int) -> Path:
    """The local socket of the SSH connection that the board service lives in."""
    return Path(tempfile.gettempdir()) / f"splicev-svc-{os.getuid()}-{re.sub(r'[^A-Za-z0-9_.-]', '_', target)}-{port}"


class Board:
    """One SSH target, with a shared connection so the password is asked once.

    On boards whose login manager ends every process of an SSH session when the session closes
    (systemd's KillUserProcesses, per-connection SSH units), a service started over SSH lives only
    as long as that connection. ``persistent=True`` opens the connection in the background with no
    time limit (``ControlPersist=yes``); ``start`` and ``deploy --start`` run the service through
    it, other commands reuse it while it is open, and ``stop`` closes it."""

    def __init__(self, target: str, port: int = 22, persistent: bool = False):
        if "@" not in target:
            die(f"give the board as user@address (for example petalinux@{target})")
        self.target = target
        self.host = target.split("@", 1)[1]
        self.port = port
        self.svc_ctl = service_control_path(target, port)
        if persistent:
            ctl, mux = self.svc_ctl, ["-o", "ControlMaster=auto", "-o", "ControlPersist=yes"]
        elif self.service_connection_open():
            ctl, mux = self.svc_ctl, ["-o", "ControlMaster=no"]
        else:
            ctl = Path(tempfile.gettempdir()) / f"splicev-ssh-{os.getuid()}-%C"
            mux = ["-o", "ControlMaster=auto", "-o", "ControlPersist=180"]
        self.opts = [*mux, "-o", f"ControlPath={ctl}", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
                     "-o", "ServerAliveCountMax=8", "-p", str(port)]

    def _mux(self, op: str) -> bool:
        r = subprocess.run(["ssh", "-o", f"ControlPath={self.svc_ctl}", "-O", op, "-p", str(self.port), self.target],
                           capture_output=True)
        return r.returncode == 0

    def service_connection_open(self) -> bool:
        return self._mux("check")

    def close_service_connection(self) -> bool:
        return self._mux("exit")

    def ssh(self, command: str, check: bool = True, capture: bool = True, stdin: Optional[bytes] = None,
            timeout: Optional[float] = None) -> subprocess.CompletedProcess:
        cmd = ["ssh", *self.opts, self.target, command]
        r = subprocess.run(cmd, input=stdin, capture_output=capture, timeout=timeout)
        if check and r.returncode != 0:
            err = (r.stderr or b"").decode(errors="replace").strip() if capture else ""
            die(f"on {self.target}: `{command[:120]}` failed ({r.returncode}) {err[-800:]}")
        return r

    def text(self, command: str, check: bool = True) -> str:
        return self.ssh(command, check=check).stdout.decode(errors="replace")

    def put_tar(self, members: Sequence[Tuple[Path, str]], dest: str, gzip: bool = True,
                exclude: Sequence[str] = ()) -> int:
        """Stream (local path, name in archive) pairs into ``dest`` on the board; returns bytes sent.
        ``exclude``: path components left out (with everything under them)."""
        mode = "w|gz" if gzip else "w|"
        proc = subprocess.Popen(["ssh", *self.opts, self.target,
                                 f"mkdir -p {shlex.quote(dest)} && tar -x{'z' if gzip else ''}f - -C {shlex.quote(dest)}"],
                                stdin=subprocess.PIPE)
        counter = _Counter(proc.stdin)
        with tarfile.open(fileobj=counter, mode=mode, format=tarfile.GNU_FORMAT) as tf:
            for path, arc in members:
                tf.add(str(path), arcname=arc, filter=lambda ti: _tar_filter(ti, exclude))
        proc.stdin.close()
        if proc.wait() != 0:
            die(f"copying to {self.target}:{dest} failed")
        return counter.n


class _Counter(io.RawIOBase):
    def __init__(self, fh):
        self.fh, self.n = fh, 0

    def writable(self) -> bool:
        return True

    def write(self, b) -> int:
        self.fh.write(b)
        self.n += len(b)
        return len(b)


def _tar_filter(ti: tarfile.TarInfo, exclude: Sequence[str] = ()) -> Optional[tarfile.TarInfo]:
    if "__pycache__" in ti.name or ti.name.endswith((".pyc", ".pyo")):
        return None
    if exclude and any(part in exclude for part in ti.name.split("/")):
        return None
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    return ti


PROBE_SH = r"""
echo "== identity"; uname -a; cat /etc/os-release 2>/dev/null | grep -E '^(NAME|VERSION|PRETTY_NAME)='
echo "== cpu"; grep -m1 -E 'model name|CPU part' /proc/cpuinfo; nproc 2>/dev/null || grep -c ^processor /proc/cpuinfo
echo "== memory"; grep -E 'MemTotal|MemAvailable' /proc/meminfo
echo "== disk (home)"; df -h ~ 2>/dev/null | tail -1; df -T ~ 2>/dev/null | tail -1 | awk '{print "filesystem", $2}'
echo "== glibc"; (getconf GNU_LIBC_VERSION 2>/dev/null || ldd --version 2>&1 | head -1)
echo "== python"; for p in python3 python; do command -v $p >/dev/null 2>&1 && $p -c 'import sys; print(sys.executable, sys.version.split()[0])'; done
python3 -c 'import numpy; print("numpy", numpy.__version__)' 2>/dev/null || echo "numpy: absent"
python3 -c 'import onnxruntime; print("onnxruntime", onnxruntime.__version__, onnxruntime.get_available_providers())' 2>/dev/null || echo "onnxruntime (system): absent"
echo "== tools"; for t in bash tar gzip ssh sshd dropbear systemctl sudo xbutil xrt-smi xclbinutil vart_ml_runner.py; do command -v $t >/dev/null 2>&1 && echo "$t: $(command -v $t)"; done
echo "== xilinx runtime"; ls -d /opt/xilinx/xrt /usr/lib/libxrt_core* /usr/lib/libxrt_coreutil* 2>/dev/null; ls /dev/dri/renderD* /dev/aie* /dev/xclmgmt* 2>/dev/null; ls /sys/class/aie 2>/dev/null | head -3
echo "== vitis ai"; ls /etc/vai.sh /etc/vai 2>/dev/null; python3 -c 'import VART; print("VART", VART.__file__)' 2>/dev/null || echo "VART: absent"
echo "== fpga"; cat /sys/class/fpga_manager/fpga0/name /sys/class/fpga_manager/fpga0/state 2>/dev/null
echo "== network"; (ip -4 -o addr show 2>/dev/null || ifconfig 2>/dev/null) | grep -v ' lo ' | head -6
echo "== splicev-hil"; ls -d ~/splicev-hil 2>/dev/null && (cat ~/splicev-hil/run/*.pid 2>/dev/null | while read p; do kill -0 $p 2>/dev/null && echo "service running (pid $p)"; done; ls ~/splicev-hil/releases 2>/dev/null)
"""


def cmd_probe(a: argparse.Namespace) -> int:
    b = Board(a.target, a.ssh_port)
    out = b.ssh("sh -s", check=False, stdin=PROBE_SH.encode()).stdout.decode(errors="replace")
    print(out)
    RELEASES.mkdir(exist_ok=True)
    (RELEASES / "board").mkdir(exist_ok=True)
    f = RELEASES / "board" / f"{b.host}.probe.txt"
    f.write_text(f"# {a.target} at {now_utc()}\n{out}")
    hints = []
    if "aarch64" not in out:
        hints.append("the board did not report aarch64: check the target")
    if "VART" in out and "VART: absent" not in out:
        hints.append("the Vitis AI NPU stack is present: --engine vart is possible once a snapshot exists")
    else:
        hints.append("no Vitis AI NPU stack on this image: YOLO26 runs on the Cortex-A72 cores (--engine ort)")
    if "tmpfs" in out.split("== disk (home)")[-1].split("==")[0] or "rootfs" in out.split("== disk (home)")[-1].split("==")[0]:
        hints.append("the home directory is in RAM: a deploy does not survive a reboot")
    print("\n".join(f"-> {h}" for h in hints))
    print(f"(saved in {shown(f)})")
    return 0


# --------------------------------------------------------------------------- export (workstation, ultralytics venv)

def _need(module: str, hint: str) -> Any:
    try:
        return __import__(module)
    except ImportError:
        die(f"{module} is not importable here; {hint}")


def _reexec_in_venv() -> None:
    """The export needs ultralytics; run it with the project venv when this python lacks it."""
    try:
        import ultralytics  # noqa: F401
        return
    except ImportError:
        pass
    if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
        print(f"(using {VENV_PY} for the export)")
        os.execv(str(VENV_PY), [str(VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]])
    die("ultralytics is not importable; run with the project venv (~/venvs/splicev/bin/python) "
        "or set SPLICEV_VENV")


def load_frames(folder: Path, limit: int = 0) -> List[Tuple[str, Any]]:
    import numpy as np
    files = sorted([*folder.glob("*.jpg"), *folder.glob("*.png"), *folder.glob("*.npy")])
    if limit:
        files = files[:limit]
    out = []
    for f in files:
        if f.suffix == ".npy":
            img = np.load(f)
        else:
            try:
                import cv2  # type: ignore
                img = cv2.imread(str(f), cv2.IMREAD_COLOR)[..., ::-1]
            except ImportError:
                from PIL import Image  # type: ignore
                img = np.asarray(Image.open(f).convert("RGB"))
        out.append((f.name, np.ascontiguousarray(img, dtype=np.uint8)))
    if not out:
        die(f"no frames in {folder}")
    return out


def _onnx_output(path: Path) -> Tuple[str, List[int]]:
    import onnxruntime as ort  # type: ignore
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    shape = [d if isinstance(d, int) else -1 for d in s.get_outputs()[0].shape]
    if len(shape) == 3 and shape[-1] == 6:
        return "end2end", shape
    if len(shape) == 3 and shape[1] >= 5:
        return "raw", shape
    return "unknown", shape


def band_input(band: str, frame_w: int, frame_h: int, width: int) -> Tuple[Tuple[int, int, int, int], int, int]:
    """Region of interest (x0, y0, x1, y1) for a band of rows "Y0:Y1" across the whole frame, and the
    model input (width, height): the band scaled to ``width``, its height rounded up to the
    detector's stride of 32 (the letterbox pads the rest)."""
    try:
        y0, y1 = (int(v) for v in band.split(":"))
    except ValueError:
        die(f"--band takes rows Y0:Y1 of the {frame_w}x{frame_h} frame, e.g. 64:416 (got {band!r})")
    if not 0 <= y0 < y1 <= frame_h:
        die(f"--band {band}: rows must satisfy 0 <= Y0 < Y1 <= {frame_h}")
    if width % 32:
        die(f"--imgsz {width}: the model width must be a multiple of 32")
    h = int(-(-((y1 - y0) * width / frame_w) // 32) * 32)
    return (0, y0, frame_w, y1), width, h


def _export_one(pt: Path, imgsz: Any, opset: int, end2end: bool, out: Path) -> Dict[str, Any]:
    from ultralytics import YOLO  # type: ignore
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / pt.name
        shutil.copy2(pt, src)                       # keep weights/ free of export products
        model = YOLO(str(src))
        args = dict(format="onnx", imgsz=imgsz, opset=opset, simplify=True, dynamic=False, batch=1, device="cpu")
        attempts = [dict(nms=False)] if end2end else [dict(end2end=False), dict(nms=None), {}]
        last_exc: Optional[Exception] = None
        for extra in attempts:
            try:
                f = Path(model.export(**args, **extra))
            except (TypeError, ValueError, SyntaxError, KeyError) as exc:   # an argument this version lacks
                last_exc = exc
                continue
            fmt, shape = _onnx_output(f)
            if fmt == ("end2end" if end2end else "raw"):
                shutil.move(str(f), out)
                return {"output": fmt, "output_shape": shape, "export_args": {**args, **extra}}
            last_exc = RuntimeError(f"export with {extra} gave a {fmt} output {shape}")
        raise SystemExit(f"versal: could not export the {'end2end' if end2end else 'raw'} head: {last_exc}")


def _own_checkpoint(pt: Path) -> str:
    """The release's model name for a checkpoint given with --weights; stops unless it is an
    Ultralytics checkpoint (the only kind the export turns into ONNX)."""
    from splicev_hil.weights_inspect import SPLICE_BOARD_NOTE, classify, load_checkpoint, slug
    if not pt.is_file():
        die(f"no file {shown(pt)}")
    ck, why = load_checkpoint(str(pt))
    if ck is None:
        die(f"{shown(pt)} cannot be read: {why}\n  python3 -m splicev_hil weights inspect {shown(pt)} says more")
    fmt = classify(ck)["format"]
    if fmt == "splice_det":
        die(f"{shown(pt)} is a SPLICE detector checkpoint (splice_det). On the board: {SPLICE_BOARD_NOTE}\n"
            f"  on this computer:  PYTHONPATH=ros2_ws/src/splicev_hil {VENV_PY} -m splicev_hil weights inspect {shown(pt)}")
    if fmt != "ultralytics":
        die(f"{shown(pt)} is not an Ultralytics checkpoint ({fmt}); the export needs one.\n"
            f"  python3 -m splicev_hil weights inspect {shown(pt)} says what it holds")
    return slug(pt.stem)


def cmd_export(a: argparse.Namespace) -> int:
    _reexec_in_venv()
    np = _need("numpy", "install numpy")
    ort = _need("onnxruntime", f"install it into the venv: {VENV_PY.parent}/pip install onnxruntime")
    import ultralytics  # type: ignore
    from splicev_hil import weights as W
    from splicev_hil.board import yolo26 as Y
    from splicev_hil.board.preprocess import InputSpec, boxes_to_source, prepare

    if getattr(a, "weights", None):                  # a checkpoint of your own: the release is named after it
        pt = Path(W.resolve(a.weights, ROOT))
        model = _own_checkpoint(pt)
    else:
        model = f"yolo26{a.model}"
        pt = ROOT / "weights" / "yolo26" / f"{model}.pt"
    try:
        rep = W.verify(pt, root=ROOT)
    except (FileNotFoundError, RuntimeError) as exc:
        die(str(exc))
    frames = load_frames(Path(a.frames), a.max_frames)
    fh0, fw0 = frames[0][1].shape[:2]
    roi: Optional[Tuple[int, int, int, int]] = None
    in_w = in_h = int(a.imgsz)
    if a.band:
        roi, in_w, in_h = band_input(a.band, fw0, fh0, int(a.imgsz))
    imgsz: Any = int(a.imgsz) if roi is None else [in_h, in_w]      # Ultralytics: int or [height, width]
    name = a.name or (f"{model}-{a.imgsz}" if roi is None else f"{model}-{in_w}x{in_h}")
    out = Path(a.out or RELEASES) / name
    if out.exists() and not a.force:
        die(f"{shown(out)} exists; pass --force to replace it")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    models: Dict[str, Any] = {}
    variants = ["end2end"] + (["raw"] if a.raw else [])
    for v in variants:
        f = out / f"{name}-{v}.onnx"
        info = _export_one(pt, imgsz, a.opset, v == "end2end", f)
        models[v] = {"file": f.name, "sha256": sha256_file(f), "bytes": f.stat().st_size, "opset": a.opset, **info}
        print(f"exported {v}: {f.name} {info['output_shape']}")

    # parity: the board's own preprocessing on Gazebo frames, workstation ONNX Runtime, Ultralytics
    from ultralytics import YOLO  # type: ignore
    spec = InputSpec(width=in_w, height=in_h, resize="letterbox", roi=roi)
    inputs, boxes_maps = [], []
    for _, img in frames:
        x, lb = prepare(img, "rgb8", spec)
        inputs.append(x)
        boxes_maps.append(lb)
    inputs_a = np.stack(inputs)
    arrays: Dict[str, Any] = {"inputs": inputs_a, "names": np.array([n for n, _ in frames])}
    sessions = {v: ort.InferenceSession(str(out / models[v]["file"]), providers=["CPUExecutionProvider"]) for v in variants}
    for v, s in sessions.items():
        iname = s.get_inputs()[0].name
        arrays[f"expected_{v}"] = np.concatenate([s.run(None, {iname: Y.to_nchw_float(x)})[0] for x in inputs], 0)
    ultra = YOLO(str(pt))

    low = min(a.conf, LOW_CONF)          # the board's default threshold (deploy --conf), as the Dpub backends

    def ultra_rows(img: Any, **kw: Any) -> Any:
        """Ultralytics' predict on what the detector sees (the region of interest), in frame pixels."""
        x0, y0 = (roi[0], roi[1]) if roi else (0, 0)
        crop = img[roi[1]:roi[3], roi[0]:roi[2]] if roi else img
        r = ultra.predict(np.ascontiguousarray(crop[..., ::-1]), imgsz=imgsz, conf=low, device="cpu",
                          verbose=False, **kw)[0]
        if not len(r.boxes):
            return np.zeros((0, 6), np.float32)
        rows = np.concatenate([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None],
                               r.boxes.cls.cpu().numpy()[:, None]], 1).astype(np.float32)
        rows[:, [0, 2]] += x0
        rows[:, [1, 3]] += y0
        return rows

    # Ultralytics' predict in two modes: its default, and the NMS-free one-to-one head (``nms=False``,
    # ``end2end=True`` in some releases).  The head that reproduces the default is the release's default.
    modes: Dict[str, Dict[str, Any]] = {"default": {}}
    for kw in ({"nms": False}, {"end2end": True}):
        try:
            ultra_rows(frames[0][1], **kw)
        except (TypeError, ValueError, SyntaxError, KeyError):
            continue
        modes["one_to_one"] = kw
        break
    heads = {}
    for v in variants:
        heads[v] = []
        for i in range(len(frames)):
            rows = Y.decode(v, [arrays[f"expected_{v}"][i:i + 1]], low)
            if len(rows):
                rows[:, :4] = boxes_to_source(rows[:, :4], boxes_maps[i])
            heads[v].append(rows)
    compare: Dict[str, Any] = {}
    per_frame = []
    thresholds = sorted({a.conf, low}, reverse=True)
    for mode, kw in modes.items():
        refs = [ultra_rows(img, **kw) for _, img in frames]
        for v in variants:
            for thr in thresholds:
                tot = {"ultralytics": 0, "onnx": 0, "matched": 0, "unmatched": 0, "max_score_diff": 0.0,
                       "max_box_diff_px": 0.0}
                for i, ref in enumerate(refs):
                    ref_t = ref[ref[:, 4] >= thr]
                    mine_t = heads[v][i][heads[v][i][:, 4] >= thr]
                    m, miss, se, be = Y.compare_frame(mine_t, ref_t, thr, 0.9)
                    tot["ultralytics"] += int((ref_t[:, 4] >= thr + 0.03).sum())
                    tot["onnx"] += int((mine_t[:, 4] >= thr + 0.03).sum())
                    tot["matched"] += m
                    tot["unmatched"] += miss
                    tot["max_score_diff"] = max(tot["max_score_diff"], se)
                    tot["max_box_diff_px"] = max(tot["max_box_diff_px"], be)
                    per_frame.append({"frame": frames[i][0], "ultralytics": mode, "head": v, "conf": thr,
                                      "ultralytics_n": int(len(ref_t)), "onnx_n": int(len(mine_t)), "matched": m,
                                      "unmatched": miss, "persons_ultralytics": int((ref_t[:, 5] == 0).sum())})
                compare[f"{mode}/{v}@{thr:g}"] = {"predict_args": kw, "head": v, "conf": thr, **tot}
    best = min(variants, key=lambda v: (compare[f"default/{v}@{a.conf:g}"]["unmatched"], v != "end2end"))
    parity = out / "parity.npz"
    np.savez_compressed(parity, **arrays)
    names = ultra.names
    inp = {"width": in_w, "height": in_h, "channel_order": "RGB", "layout": "NCHW", "dtype": "float32",
           "scale": 1.0 / 255.0, "resize": "letterbox", "pad_value": 114}
    if roi:
        inp["roi"] = list(roi)
    meta = {
        "schema": Y.RELEASE_SCHEMA, "name": name, "model": model, "imgsz": a.imgsz if roi is None else [in_w, in_h],
        "class_names": [names[i] for i in sorted(names)],
        "input": inp,
        "models": models, "default_model": best,
        "parity": {"file": parity.name, "sha256": sha256_file(parity), "frames": len(frames),
                   "source": shown(Path(a.frames)), "conf": a.conf},
        "ultralytics_predict": {"version": ultralytics.__version__, "thresholds": thresholds, "iou_min": 0.9,
                                "margin": 0.03, "default_matches": best, "comparisons": compare},
        "source": {"weights": shown(pt), "weights_sha256": rep.get("weights_sha256"),
                   "ultralytics": ultralytics.__version__, "onnxruntime": ort.__version__,
                   "torch": __import__("torch").__version__, "python": platform.python_version(),
                   "host": platform.node(), "exported_utc": now_utc()},
    }
    (out / "release.json").write_text(json.dumps(meta, indent=2))
    (out / "export_report.json").write_text(json.dumps({"comparisons": compare, "frames": per_frame}, indent=2))
    if roi:
        full_h = round(fh0 * in_w / fw0)
        print(f"region of interest: rows {roi[1]}-{roi[3]} of the {fw0}x{fh0} frame -> model input {in_w}x{in_h}, "
              f"{in_w * in_h / (in_w * full_h) * 100:.0f} % of the pixels of a full-frame {in_w}x{full_h} input")
    print(f"release {shown(out)}: {len(frames)} parity frames; Ultralytics {ultralytics.__version__} predict vs the "
          f"exported heads (same class, IoU >= 0.9; detections 0.03 above the threshold must find a partner):")
    for key, c in compare.items():
        mode = key.split("/")[0]
        label = "default" if mode == "default" else \
            "one-to-one (" + ", ".join(f"{k}={x}" for k, x in c["predict_args"].items()) + ")"
        print(f"  conf {c['conf']:<5g} predict {label:26s} vs ONNX {c['head']:8s}: {c['matched']:4d} matched, "
              f"{c['unmatched']:3d} unmatched (Ultralytics {c['ultralytics']}, ONNX {c['onnx']})")
    print(f"release default head: {best} (it reproduces this Ultralytics' default predict at conf {a.conf:g}, as the "
          f"workstation backends run it)")
    if "raw" not in variants and compare[f"default/end2end@{a.conf:g}"]["unmatched"] and \
            compare.get(f"one_to_one/end2end@{a.conf:g}", {}).get("unmatched", 1) == 0:
        print("note: this Ultralytics' default predict is the one-to-many head with NMS; export with --raw so the board "
              "can run the same head")
    return 0


# --------------------------------------------------------------------------- runtime (workstation -> board files)

def _pip() -> List[str]:
    for py in (VENV_PY, Path(sys.executable)):
        if py.exists() and subprocess.run([str(py), "-m", "pip", "--version"], capture_output=True).returncode == 0:
            return [str(py), "-m", "pip"]
    die("no pip found (the project venv has one: python3 -m venv --system-site-packages ~/venvs/splicev)")
    return []


def _pbs_asset(pyver: str) -> Tuple[str, str, Optional[str]]:
    """URL and name of the python-build-standalone aarch64 'install_only' build, and SHA256SUMS URL."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "splicev-hil"}
    if os.environ.get("GITHUB_TOKEN"):          # CI: the anonymous API limit is shared by the runners
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    req = urllib.request.Request(PBS_API, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        rel = json.load(r)
    assets = {x["name"]: x["browser_download_url"] for x in rel.get("assets", [])}
    want = [n for n in assets if n.startswith(f"cpython-{pyver}.") and "aarch64-unknown-linux-gnu" in n
            and n.endswith("install_only_stripped.tar.gz")]
    want = want or [n for n in assets if n.startswith(f"cpython-{pyver}.") and "aarch64-unknown-linux-gnu" in n
                    and n.endswith("install_only.tar.gz")]
    if not want:
        die(f"no aarch64 install_only build of Python {pyver} in {rel.get('tag_name')}")
    n = sorted(want)[-1]
    sums = assets.get("SHA256SUMS")
    return assets[n], n, sums


def platform_tags(glibc: str) -> List[str]:
    """pip platform tags for aarch64 wheels that run on a board with this glibc (or newer).
    pip does not widen ``manylinux_2_28`` to older glibc levels by itself, so every level is listed."""
    try:
        major, minor = (int(x) for x in glibc.split("."))
    except ValueError:
        die(f"--glibc {glibc!r}: give it as 2.NN (the probe prints the board's)")
    if major != 2 or minor < 17:
        die("--glibc must be 2.17 or newer")
    return [f"manylinux_2_{m}_aarch64" for m in range(minor, 16, -1)] + ["manylinux2014_aarch64"]


# parts of the interpreter and the wheels that inference never imports (the board's storage may be RAM)
PRUNE_STDLIB = ("test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "pydoc_data")
PRUNE_PYTHON = ("lib/tcl*", "lib/tk*", "lib/itcl*", "lib/thread2*", "lib/libtcl*", "lib/libtk*", "include", "share",
                "lib/python3.*/config-3.*")
PRUNE_SITE = ("onnxruntime/transformers", "onnxruntime/quantization", "onnxruntime/tools")


def _tree_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())


def prune_runtime(out: Path) -> Dict[str, Any]:
    """Remove what inference does not import: Tk, the test suites, headers, bytecode caches."""
    before = _tree_bytes(out)
    removed: List[str] = []

    def rm(q: Path) -> None:
        if q.is_symlink() or q.is_file():
            q.unlink()
        elif q.is_dir():
            shutil.rmtree(q)
        else:
            return
        removed.append(q.relative_to(out).as_posix())

    py = out / "python"
    if py.is_dir():
        for lib in py.glob("lib/python3.*"):
            for name in PRUNE_STDLIB:
                rm(lib / name)
        for pat in PRUNE_PYTHON:
            for q in sorted(py.glob(pat)):
                rm(q)
    site = out / "site"
    if site.is_dir():
        for rel in PRUNE_SITE:
            rm(site / rel)
        for q in sorted(site.rglob("*")):
            if q.is_dir() and q.name in ("tests", "test") and q.exists():
                rm(q)
    for q in sorted(out.rglob("__pycache__"), reverse=True):
        if q.exists():
            rm(q)
    return {"removed": removed, "bytes_before": before, "bytes_after": _tree_bytes(out)}


def cmd_runtime(a: argparse.Namespace) -> int:
    pyver = a.python
    out = Path(a.out or RELEASES / f"board-runtime-cp{pyver.replace('.', '')}-aarch64")
    if out.exists() and not a.force:
        print(f"{out} exists (pass --force to rebuild)")
        return 0
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    info: Dict[str, Any] = {"schema": "splicev.board_runtime.v1", "python": pyver, "built_utc": now_utc(),
                            "platform": "manylinux aarch64"}
    if not a.system_python:
        url, name, sums_url = _pbs_asset(pyver)
        tgz = out / name
        print(f"downloading {name}")
        urllib.request.urlretrieve(url, tgz)
        digest = sha256_file(tgz)
        if sums_url:
            with urllib.request.urlopen(sums_url, timeout=30) as r:
                sums = r.read().decode()
            listed = [line.split()[0] for line in sums.splitlines() if line.strip().endswith(name)]
            if listed and listed[0] != digest:
                die(f"{name}: SHA-256 does not match the release's SHA256SUMS")
            info["python_sha256_checked"] = bool(listed)
        with tarfile.open(tgz) as tf:
            tf.extractall(out, filter="tar") if hasattr(tarfile, "data_filter") else tf.extractall(out)
        tgz.unlink()
        info.update(python_build=name, python_sha256=digest, interpreter="python/bin/python3")
    else:
        info["interpreter"] = "system python3"
    site = out / "site"
    plat: List[str] = []
    for tag in platform_tags(a.glibc):
        plat += ["--platform", tag]
    info["glibc_min"] = a.glibc
    cmd = [*_pip(), "install", "--target", str(site), "--only-binary=:all:", "--implementation", "cp",
           "--python-version", pyver, "--abi", f"cp{pyver.replace('.', '')}", *plat, "--no-compile", *a.packages]
    print("+", " ".join(cmd))
    if subprocess.run(cmd).returncode != 0:
        die("pip could not fetch the aarch64 wheels (needs internet on the workstation)")
    dists = sorted(p.name for p in site.glob("*.dist-info"))
    info["packages"] = dists
    if not a.keep_all:
        pr = prune_runtime(out)
        info["pruned"] = {"paths": len(pr["removed"]), "bytes_before": pr["bytes_before"],
                          "bytes_after": pr["bytes_after"]}
        print(f"pruned {len(pr['removed'])} paths that inference does not import: "
              f"{pr['bytes_before'] / 1e6:.0f} MB -> {pr['bytes_after'] / 1e6:.0f} MB")
    (out / "runtime.json").write_text(json.dumps(info, indent=2))
    size = _tree_bytes(out)                       # links counted once
    print(f"board runtime in {shown(out)} ({size / 1e6:.0f} MB): " + ", ".join(dists))
    return 0


# --------------------------------------------------------------------------- deploy / service

START_SH = """#!/bin/sh
# YOLO26 board service (engine {engine}); written by scripts/versal.py deploy on {stamp}
D="{dest}"
{pre}export PYTHONPATH="{pythonpath}"
export PYTHONUNBUFFERED=1
exec {python} -m splicev_hil serve --runner yolo26 --release "$D/releases/{release}" --engine {engine} --conf {conf} \\
    --port {port} --board-profile "$D/configs/boards/{profile}" --log "$D/logs/yolo26.jsonl" --warmup {warmup} {extra} "$@"
"""

CHECK_SH = """#!/bin/sh
D="{dest}"
{pre}export PYTHONPATH="{pythonpath}"
exec {python} -m splicev_hil yolo26-check --release "$D/releases/{release}" --engine {engine} --conf {conf} "$@"
"""

# the NPU engines run in the board image's python3, where Vitis AI installs VART; its environment first
VAI_ENV = "[ -f /etc/vai.sh ] && . /etc/vai.sh\n"
RUN_SH = '"$(command -v bash || command -v sh)"'   # /etc/vai.sh may need bash; the scripts are POSIX


def _remote_home(b: Board) -> str:
    return b.text("cd && pwd").strip()


def _service_cmd(dest: str, what: str) -> str:
    pid = f"{dest}/run/yolo26.pid"
    mark = f'echo "=== {what} by scripts/versal.py $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> {dest}/logs/yolo26.out 2>/dev/null'
    if what == "stop":
        return (f"if [ -f {pid} ] && kill -0 $(cat {pid}) 2>/dev/null; then {mark}; kill $(cat {pid}); sleep 1; "
                f"kill -0 $(cat {pid}) 2>/dev/null && kill -9 $(cat {pid}); echo stopped; else echo 'not running'; fi; rm -f {pid}")
    if what == "start":
        return (f"mkdir -p {dest}/run {dest}/logs && cd {dest} && "
                f"if [ -f {pid} ] && kill -0 $(cat {pid}) 2>/dev/null; then echo already running pid $(cat {pid}); else "
                f"{mark}; (nohup {RUN_SH} bin/splicev-yolo26 < /dev/null >> logs/yolo26.out 2>&1 & echo $! > {pid}); "
                f"sleep 1; if kill -0 $(cat {pid}) 2>/dev/null; then echo started pid $(cat {pid}); "
                f"else echo 'did not start:'; tail -20 logs/yolo26.out; fi; fi")
    if what == "status":
        return (f"if [ -f {pid} ] && kill -0 $(cat {pid}) 2>/dev/null; then echo running pid $(cat {pid}); "
                f"else echo 'not running'; fi; tail -3 {dest}/logs/yolo26.out 2>/dev/null")
    if what == "logs":
        return f"tail -60 {dest}/logs/yolo26.out 2>/dev/null || echo 'no log yet'"
    raise ValueError(what)


def _wait_service(host: str, port: int, timeout_s: float) -> Optional[Dict[str, Any]]:
    from splicev_hil.backends.remote import RemoteBackend
    t_end = time.monotonic() + timeout_s
    last = ""
    while time.monotonic() < t_end:
        try:
            be = RemoteBackend(host, port, connect_timeout_s=3.0, reconnect=False, clock_probe_hz=0)
        except OSError as exc:
            last = str(exc)
            time.sleep(2.0)
            continue
        try:
            return be.server_identity
        finally:
            be.close()
    print(f"(no answer from {host}:{port} within {timeout_s:.0f} s: {last})")
    return None


def write_backend_config(host: str, port: int, release: str, engine: str, timeout_s: float, note: str = "",
                         ssh_target: str = "") -> Path:
    LOCAL_BACKENDS.mkdir(parents=True, exist_ok=True)
    f = LOCAL_BACKENDS / f"board-{release}{'' if engine == 'ort' else '-' + engine}.yaml"
    where = "the board's Cortex-A72 cores (ONNX Runtime, FP32)" if engine == "ort" else \
        f"the board's AIE-ML (Vitis AI NPU, engine {engine})"
    f.write_text(f"""# YOLO26 release {release} on {where}; written by scripts/versal.py deploy on {now_utc()}.
# The perception node sends every camera frame to the board and publishes the board's detections{'; ' + note if note else ''}.
type: remote
host: {host}
port: {port}
release: {release}     # the release this file is for: a run refuses a board that serves another
result_timeout_s: {timeout_s:g}     # per frame; the A72 path needs seconds, lockstep waits for it
frame_crc: false
max_queue_ms: 0
""" + (f"ssh_target: {ssh_target}     # where scripts/versal.py starts and stops the service\n" if ssh_target else ""))
    return f


def _profile_json(name: str) -> Tuple[str, str]:
    """configs/boards/<name> as JSON (file name, text): the board then needs no PyYAML."""
    src = ROOT / "configs" / "boards" / name
    if not src.exists():
        die(f"no board profile {shown(src)}")
    if src.suffix == ".json":
        return src.name, src.read_text()
    try:
        import yaml  # type: ignore
    except ImportError:
        die("reading the board profile needs PyYAML on the workstation (the ROS install and the venv have it)")
    return f"{src.stem}.json", json.dumps(yaml.safe_load(src.read_text()), indent=2) + "\n"


def cmd_deploy(a: argparse.Namespace) -> int:
    b = Board(a.target, a.ssh_port, persistent=a.start)
    rel = Path(a.release).resolve()
    if not (rel / "release.json").exists():
        die(f"{a.release} is not a release (make one with: scripts/versal.py export)")
    meta = json.loads((rel / "release.json").read_text())
    npu = a.engine != "ort"
    if a.engine == "vart" and not (meta.get("npu") or {}).get("snapshot"):
        die(f"release {rel.name} has no NPU snapshot: make one (versal/vitis_ai/README.md), then "
            f"scripts/versal.py npu-add {shown(rel)} <snapshot dir>")
    runtime: Optional[Path] = None
    if npu:
        if a.runtime:
            print("  (--runtime not used: the NPU engines run in the board image's python3, where VART lives)")
    elif a.runtime:
        runtime = Path(a.runtime).resolve()
    else:
        cands = sorted(RELEASES.glob("board-runtime-*-aarch64"))
        if not cands and not a.system_python:
            die("no board runtime yet: run scripts/versal.py runtime (or pass --system-python if the board's "
                "python3 already has numpy and onnxruntime)")
        runtime = cands[-1] if cands and not a.system_python else None
    profile_name, profile_text = _profile_json(a.profile)
    home = _remote_home(b)
    dest = f"{home}/{a.dest}"
    print(f"deploying to {b.target}:{dest} (engine {a.engine})")
    b.ssh(_service_cmd(dest, "stop"), check=False)
    members: List[Tuple[Path, str]] = [(PKG / "splicev_hil", "splicev_hil"), (ROOT / "configs" / "boards", "configs/boards")]
    sent = b.put_tar(members, dest, gzip=not a.no_gzip)
    b.ssh(f"cat > {dest}/configs/boards/{profile_name}", stdin=profile_text.encode())
    print(f"  code and board profile ({profile_name}): {sent / 1e6:.1f} MB")
    sent = b.put_tar([(rel, f"releases/{rel.name}")], dest, gzip=not a.no_gzip, exclude=("vitis_ai",))
    print(f"  release {rel.name}: {sent / 1e6:.1f} MB")
    python, pythonpath = "python3", "$D"
    if runtime is not None:
        local = json.loads((runtime / "runtime.json").read_text())
        remote = b.text(f"cat {dest}/runtime/runtime.json 2>/dev/null", check=False)
        same = False
        try:
            same = json.loads(remote) == local
        except ValueError:
            pass
        if same and not a.force_runtime:
            print("  runtime: already on the board")
        else:
            b.ssh(f"rm -rf {dest}/runtime", check=False)
            sent = b.put_tar([(runtime, "runtime")], dest, gzip=not a.no_gzip)
            print(f"  runtime {runtime.name}: {sent / 1e6:.1f} MB")
        pythonpath = "$D:$D/runtime/site"
        if local.get("interpreter") != "system python3":
            python = '"$D/runtime/python/bin/python3"'
    extra = " ".join(shlex.quote(x) for x in (a.serve_args or []))
    stamp = now_utc()
    pre = VAI_ENV if npu else ""
    start = START_SH.format(stamp=stamp, dest=dest, python=python, pythonpath=pythonpath, pre=pre, release=rel.name,
                            engine=a.engine, conf=a.conf, port=a.port, profile=profile_name, warmup=a.warmup, extra=extra)
    check = CHECK_SH.format(dest=dest, python=python, pythonpath=pythonpath, pre=pre, release=rel.name, engine=a.engine,
                            conf=a.conf)
    b.ssh(f"mkdir -p {dest}/bin {dest}/logs {dest}/run && cat > {dest}/bin/splicev-yolo26 && chmod +x {dest}/bin/splicev-yolo26",
          stdin=start.encode())
    b.ssh(f"cat > {dest}/bin/splicev-yolo26-check && chmod +x {dest}/bin/splicev-yolo26-check", stdin=check.encode())
    cfg = write_backend_config(b.host, a.port, rel.name, a.engine, a.result_timeout_s,
                               f"head {meta.get('default_model', 'end2end')}, score threshold {a.conf:g} on the board",
                               b.target)
    print(f"  backend config for Gazebo: {shown(cfg)}")
    if a.check:
        print("checking the release on the board (agreement with the workstation, engine time):")
        r = b.ssh(f"{RUN_SH} {dest}/bin/splicev-yolo26-check --repeats 1", check=False, capture=False)
        if r.returncode != 0:
            print("  (the check did not pass; the service is still installed: see the report above)")
    if a.start:
        print(b.text(_service_cmd(dest, "start"), check=False).strip())
        ident = _wait_service(b.host, a.port, a.wait_s)
        if ident:
            print("  " + _serving_line(ident, a.port))
            print(f"  ({SERVICE_CONNECTION_NOTE})")
            print(f"next:\n  python3 scripts/versal.py detect {b.host} --port {a.port}\n"
                  f"  scripts/showcase.sh {shown(cfg)} crowd_crossing -- mode:=lockstep")
        else:
            print(b.text(_service_cmd(dest, "logs"), check=False))
            return 1
    return 0


def _serving_line(ident: Dict[str, Any], port: int) -> str:
    r = ident.get("runner", {})
    return (f"serving {r.get('release', {}).get('release')} on {ident.get('host')}:{port} "
            f"({ident.get('kind')}/{ident.get('model_version')}, {r.get('where')})")


SERVICE_CONNECTION_NOTE = ("the service runs in a background SSH connection from this computer (it ends with the "
                           "connection on boards that stop a session's processes at logout); "
                           "scripts/versal.py stop ends both")


def cmd_service(a: argparse.Namespace) -> int:
    b = Board(a.target, a.ssh_port, persistent=a.cmd == "start")
    dest = f"{_remote_home(b)}/{a.dest}"
    print(b.text(_service_cmd(dest, a.cmd), check=False).rstrip())
    if a.cmd == "start":
        ident = _wait_service(b.host, a.port, a.wait_s)
        if not ident:
            print(b.text(_service_cmd(dest, "logs"), check=False).rstrip())
            return 1
        print(_serving_line(ident, a.port))
        print(f"({SERVICE_CONNECTION_NOTE})")
    elif a.cmd == "stop":
        if b.close_service_connection():
            print("closed the service's SSH connection")
    elif a.cmd == "status":
        print("service SSH connection: " + ("open" if b.service_connection_open() else "not open"))
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    b = Board(a.target, a.ssh_port)
    dest = f"{_remote_home(b)}/{a.dest}"
    args = " ".join(shlex.quote(x) for x in ["--repeats", str(a.repeats), *(a.check_args or [])])
    r = b.ssh(f"{RUN_SH} {dest}/bin/splicev-yolo26-check {args}", check=False, capture=False)
    return r.returncode


# --------------------------------------------------------------------------- NPU (Vitis AI 6.x): calibration and snapshot

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".npy")


def _image_files(folders: Sequence[str], recursive: bool) -> List[Path]:
    files: List[Path] = []
    for folder in folders:
        d = Path(folder)
        if d.is_file():
            files.append(d)
            continue
        if not d.is_dir():
            die(f"no folder {folder}")
        it = d.rglob("*") if recursive else d.glob("*")
        files += sorted(f for f in it if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES)
    return files


def _read_rgb(f: Path) -> Any:
    import numpy as np
    if f.suffix == ".npy":
        img = np.load(f)
    else:
        try:
            import cv2  # type: ignore
            bgr = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if bgr is None:
                die(f"cannot read {f}")
            img = bgr[..., ::-1]
        except ImportError:
            from PIL import Image  # type: ignore
            img = np.asarray(Image.open(f).convert("RGB"))
    if img.ndim != 3 or img.shape[2] != 3:
        die(f"{f}: expected an RGB image, got shape {img.shape}")
    return np.ascontiguousarray(img, dtype=np.uint8)


def cmd_calib(a: argparse.Namespace) -> int:
    """Calibration frames for the NPU snapshot, prepared by the board's own letterbox."""
    import numpy as np
    from splicev_hil.board import yolo26 as Y
    from splicev_hil.board.preprocess import prepare
    rel = Path(a.release).resolve()
    release = Y.Yolo26Release.load(str(rel), verify=False)
    spec = release.input_spec()
    files = _image_files(a.frames, a.recursive)
    if not files:
        die("no images (jpg, png, npy) in " + ", ".join(a.frames))
    if a.max_frames and len(files) > a.max_frames:          # evenly over the list, first and last included
        idx = np.unique(np.linspace(0, len(files) - 1, a.max_frames).round().astype(int))
        files = [files[i] for i in idx]
    xs = np.empty((len(files), spec.height, spec.width, 3), np.uint8)
    for i, f in enumerate(files):
        xs[i], _ = prepare(_read_rgb(f), "rgb8", spec)
    out_dir = rel / "vitis_ai"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / "calib.npz"
    np.savez_compressed(out, inputs=xs, names=np.array([shown(f) for f in files]))
    meta = json.loads((rel / "release.json").read_text())
    meta["calibration"] = {"file": "vitis_ai/calib.npz", "sha256": sha256_file(out), "frames": len(files),
                           "sources": [shown(Path(x)) for x in a.frames], "made_utc": now_utc(),
                           "preprocess": "board letterbox (splicev_hil.board.preprocess.prepare)"}
    (rel / "release.json").write_text(json.dumps(meta, indent=2))
    print(f"{len(files)} calibration frames ({spec.width}x{spec.height}, board letterbox) in {shown(out)} "
          f"({out.stat().st_size / 1e6:.1f} MB); it stays on the workstation (deploy leaves vitis_ai/ out)")
    print("next: copy the release folder and versal/vitis_ai/make_snapshot.py to the Vitis AI docker machine "
          "(versal/vitis_ai/README.md)")
    return 0


def cmd_npu_add(a: argparse.Namespace) -> int:
    """Put a snapshot made by versal/vitis_ai/make_snapshot.py into a release and record its hash."""
    from splicev_hil.board import yolo26 as Y
    rel = Path(a.release).resolve()
    meta = json.loads((rel / "release.json").read_text())
    snap = Path(a.snapshot).resolve()
    if not snap.is_dir() or not any(snap.iterdir()):
        die(f"{a.snapshot} is not a snapshot directory")
    side = snap.with_name(snap.name + ".splicev.json")
    made = json.loads(side.read_text()) if side.exists() else {}
    if made and made.get("release") not in (None, rel.name):
        die(f"the snapshot was made from release {made.get('release')}, not {rel.name}")
    if made.get("onnx_sha256"):
        variant = made.get("variant", "raw")
        want = (meta.get("models") or {}).get(variant, {}).get("sha256")
        if want and want != made["onnx_sha256"]:
            die(f"the snapshot was made from a different {variant} model than this release's (SHA-256 differs)")
    output = a.output or made.get("variant") or "raw"
    if output not in Y.OUTPUT_FORMATS:
        die(f"--output must be one of {Y.OUTPUT_FORMATS}")
    name = a.name or snap.name
    target = rel / "npu" / name
    if target.exists():
        if not a.force:
            die(f"{shown(target)} exists; pass --force to replace it")
        shutil.rmtree(target)
    target.parent.mkdir(exist_ok=True)
    shutil.copytree(snap, target, symlinks=True)
    files = [f for f in target.rglob("*") if f.is_file()]
    meta["npu"] = {"snapshot": f"npu/{name}", "sha256_tree": Y.tree_sha256(target), "files": len(files),
                   "bytes": sum(f.stat().st_size for f in files), "output": output,
                   "network_name": a.network_name or made.get("network_name"),
                   "npu_ip": a.npu_ip or made.get("npu_ip"), "precision": a.precision or made.get("precision"),
                   "made_with": made or None, "added_utc": now_utc()}
    emu = snap.with_name(snap.name + ".emulated.npz")
    if emu.exists() and meta.get("parity"):
        import numpy as np
        par = np.load(rel / meta["parity"]["file"])
        got = np.load(emu)
        key = f"expected_{output}"
        if key in par.files and f"emulated_{output}" in got.files:
            cmp = Y.compare_outputs(output, par[key], got[f"emulated_{output}"], conf=meta["parity"].get("conf", 0.25))
            meta["npu"]["emulated_vs_fp32"] = cmp
            if cmp["identical_to_fp32"]:
                print("note: the outputs after calibration are identical to the FP32 outputs, so the Vitis AI stack "
                      "did not switch to the quantized model during that run; the board check is the first comparison")
            else:
                print(f"quantized model in the Vitis AI emulation vs FP32 on {cmp['frames']} parity frames: "
                      f"{cmp['matched']} of {cmp['reference_detections']} FP32 detections matched (same class, "
                      f"IoU >= {cmp['iou_min']}), {cmp['unmatched']} unmatched on either side, "
                      f"largest score difference {cmp['max_score_diff']:.3f}")
    (rel / "release.json").write_text(json.dumps(meta, indent=2))
    print(f"snapshot {name} in {shown(target)} ({len(files)} files, {meta['npu']['bytes'] / 1e6:.1f} MB), "
          f"output {output}, NPU IP {meta['npu']['npu_ip'] or 'not recorded'}")
    print(f"next: python3 scripts/versal.py deploy <user>@<board-ip> --release {shown(rel)} --engine vart --check --start")
    return 0


# --------------------------------------------------------------------------- detect: frames -> board -> overlay sheet

def cmd_detect(a: argparse.Namespace) -> int:
    import numpy as np
    from splicev_hil.backends.remote import RemoteBackend
    from splicev_hil.results import FrameRequest
    from splicev_hil.vision import COLOR_DET, draw_boxes
    frames = load_frames(Path(a.frames), a.max_frames)
    be = RemoteBackend(a.host, a.port, result_timeout_s=a.timeout_s, reconnect=False, clock_probe_hz=0)
    ident = be.server_identity
    print(f"board: {ident.get('host')} {ident.get('machine')}, {ident.get('kind')}/{ident.get('model_version')}, "
          f"{(ident.get('runner') or {}).get('where')}")
    release = ((ident.get("runner") or {}).get("release") or {})
    names = release.get("release")
    classes = release.get("class_names") or []
    shots, rows = [], []
    try:
        for i, (fname, img) in enumerate(frames):
            t0 = time.monotonic()
            res = be.infer(FrameRequest(i + 1, 0, int(i * 1e8), img, "rgb8", time.monotonic_ns()), a.timeout_s)
            wall = time.monotonic() - t0
            t = res.times
            dev = (t.get("t_dev_done_ns", 0) - t.get("t_dev_start_ns", 0)) * 1e-6 if t.get("t_dev_done_ns") else None
            persons = sum(1 for d in res.detections if d.class_id == 0)
            rows.append({"frame": fname, "status": res.status.name, "detections": len(res.detections), "persons": persons,
                         "board_engine_ms": dev, "round_trip_ms": wall * 1e3})
            print(f"  {fname:34s} {res.status.name:8s} {len(res.detections):3d} detections ({persons} persons)  "
                  f"engine {dev if dev is None else round(dev, 1)} ms, round trip {wall * 1e3:.0f} ms")
            labels = [f"{classes[d.class_id] if d.class_id < len(classes) else d.class_id} {d.score:.2f}"
                      for d in res.detections]
            shots.append(draw_boxes(img.copy(), [(d.x0, d.y0, d.x1, d.y1) for d in res.detections], COLOR_DET, 2,
                                    labels))
    finally:
        be.close()
    out = Path(a.out or RELEASES / "board" / f"{a.host}_detections.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    _sheet(shots, [r["frame"] for r in rows], out, f"YOLO26 on the board ({names}): {a.host}")
    (out.with_suffix(".json")).write_text(json.dumps({"identity": ident, "frames": rows}, indent=2, default=str))
    print(f"overlay sheet: {out}")
    return 0 if all(r["status"] == "OK" for r in rows) else 1


def _sheet(images: List[Any], titles: List[str], out: Path, title: str, cols: int = 4) -> None:
    import numpy as np
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        np.save(out.with_suffix(".npy"), np.stack(images))
        return
    n = len(images)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.3 * rows + 0.4), squeeze=False)
    for k in range(rows * cols):
        ax = axes[k // cols][k % cols]
        ax.axis("off")
        if k < n:
            ax.imshow(images[k])
            ax.set_title(titles[k], fontsize=7.5)
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- cli

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="versal.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def board_args(s: argparse.ArgumentParser, port: bool = True) -> None:
        s.add_argument("target", help="user@board-address (PetaLinux: petalinux@<ip>)")
        s.add_argument("--ssh-port", type=int, default=22)
        s.add_argument("--dest", default=REMOTE_DIR, help="folder in the board user's home")
        if port:
            s.add_argument("--port", type=int, default=DEFAULT_PORT, help="board service port")

    s = sub.add_parser("probe", help="what the board has: OS, CPU, memory, Python, glibc, XRT, Vitis AI NPU")
    board_args(s, port=False)
    s.set_defaults(fn=cmd_probe)

    s = sub.add_parser("export", help="ONNX release of a YOLO26 model with parity data (runs in the ultralytics venv)")
    s.add_argument("--model", choices=["n", "s", "m", "l", "x"], default="s")
    s.add_argument("--weights", help="an Ultralytics checkpoint of your own (e.g. weights/<family>/<file>.pt) instead "
                                     "of --model; the release is named after the file")
    s.add_argument("--imgsz", type=int, default=640, help="model input (the Gazebo camera is 640x640); with --band "
                   "the model width")
    s.add_argument("--band", help="rows Y0:Y1 of the frame the detector sees, e.g. 64:416: the bonnet (below row "
                   "415.8) and the sky are cut off, the band is scaled to --imgsz wide")
    s.add_argument("--opset", type=int, default=17)
    s.add_argument("--raw", action="store_true", help="also export the one-to-many head (the NPU snapshot's input)")
    s.add_argument("--frames", default=str(SAMPLES), help="parity frames (jpg/png/npy)")
    s.add_argument("--max-frames", type=int, default=0)
    s.add_argument("--conf", type=float, default=0.25)
    s.add_argument("--name")
    s.add_argument("--out", help="parent folder (default releases/)")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("runtime", help="self-contained aarch64 Python with numpy, onnxruntime and pyyaml for the board")
    s.add_argument("--python", default="3.12", help="CPython minor version")
    s.add_argument("--system-python", action="store_true", help="only the wheels, for the board's own python3 of --python")
    s.add_argument("--glibc", default="2.28", help="the board's glibc (the probe prints it); wheels must not need newer")
    s.add_argument("--packages", nargs="*", default=list(RUNTIME_PACKAGES))
    s.add_argument("--keep-all", action="store_true", help="keep Tk, test suites, headers (no pruning)")
    s.add_argument("--out")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_runtime)

    s = sub.add_parser("deploy", help="copy code, runtime and a release to the board; optionally check and start")
    board_args(s)
    s.add_argument("--release", required=True)
    s.add_argument("--runtime", help="board runtime folder (default: the newest releases/board-runtime-*)")
    s.add_argument("--system-python", action="store_true")
    s.add_argument("--force-runtime", action="store_true")
    s.add_argument("--engine", choices=["ort", "vart", "ort-vitisai"], default="ort",
                   help="ort: Cortex-A72 (ONNX Runtime); vart: AIE-ML NPU snapshot (Vitis AI 6.x); "
                        "ort-vitisai: ONNX Runtime's Vitis AI provider where the image has it")
    s.add_argument("--profile", default="te0950.yaml", help="configs/boards/<profile> (sent to the board as JSON)")
    s.add_argument("--warmup", type=int, default=1)
    s.add_argument("--conf", type=float, default=LOW_CONF,
                   help="score threshold on the board (default 0.05, as the workstation's Dpub backends)")
    s.add_argument("--result-timeout-s", type=float, default=60.0)
    s.add_argument("--no-gzip", action="store_true")
    s.add_argument("--check", action="store_true", help="run the parity check on the board after copying")
    s.add_argument("--start", action="store_true", help="start the service and wait for it")
    s.add_argument("--wait-s", type=float, default=180.0)
    s.add_argument("serve_args", nargs="*", help="extra serve arguments after --, e.g. -- --conf 0.3")
    s.set_defaults(fn=cmd_deploy)

    for name, hlp in (("start", "start the board service"), ("stop", "stop it"), ("status", "is it running"),
                      ("logs", "its last log lines")):
        s = sub.add_parser(name, help=hlp)
        board_args(s)
        s.add_argument("--wait-s", type=float, default=180.0)
        s.set_defaults(fn=cmd_service)

    s = sub.add_parser("check", help="the release's parity frames on the board: agreement and engine time")
    board_args(s, port=False)
    s.add_argument("--repeats", type=int, default=3)
    s.add_argument("check_args", nargs="*")
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("calib", help="NPU calibration frames for a release, prepared by the board's letterbox")
    s.add_argument("release")
    s.add_argument("--frames", nargs="+", default=[str(SAMPLES)], help="folders (or files) of jpg/png/npy frames")
    s.add_argument("--recursive", action="store_true", help="search the folders recursively")
    s.add_argument("--max-frames", type=int, default=200, help="at most this many, spread over the list (0: all)")
    s.set_defaults(fn=cmd_calib)

    s = sub.add_parser("npu-add", help="register a Vitis AI NPU snapshot (versal/vitis_ai/make_snapshot.py) in a release")
    s.add_argument("release")
    s.add_argument("snapshot", help="the snapshot directory (its .splicev.json, when present, fills the fields)")
    s.add_argument("--output", choices=["raw", "end2end"], help="the head the snapshot was made from (default: recorded)")
    s.add_argument("--npu-ip", help="e.g. VE2302_NPU_IP_O00_A032_M1 (default: recorded)")
    s.add_argument("--precision", choices=["INT8", "BF16", "MIXED"], help="default: recorded")
    s.add_argument("--network-name")
    s.add_argument("--name", help="folder name under the release's npu/ (default: the snapshot's)")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_npu_add)

    s = sub.add_parser("detect", help="send sample frames to the running board service and draw what it returns")
    s.add_argument("host", help="board address")
    s.add_argument("--port", type=int, default=DEFAULT_PORT)
    s.add_argument("--frames", default=str(SAMPLES))
    s.add_argument("--max-frames", type=int, default=8)
    s.add_argument("--timeout-s", type=float, default=120.0)
    s.add_argument("--out")
    s.set_defaults(fn=cmd_detect)

    a = ap.parse_args(argv)
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
