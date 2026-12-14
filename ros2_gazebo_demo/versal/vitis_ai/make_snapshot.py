#!/usr/bin/env python3
"""YOLO26 release -> Vitis AI 6.x NPU snapshot for the VE2302 (run inside the Vitis AI docker).

    # in the Vitis AI 6.1 repository, inside its docker (./docker/run.bash)
    source npu_ip/settings.sh VE2302_NPU_IP_O00_A032_M1         # or VE2302_NPU_IP_O00_A016_M1 (half size)
    python3 make_snapshot.py --release yolo26s-640 --npu-ip VE2302_NPU_IP_O00_A032_M1

The release folder comes from the workstation (scripts/versal.py export --raw, then
scripts/versal.py calib).  This script runs the release's ONNX model with ONNX Runtime on the
calibration frames that ``calib`` prepared with the board's own letterbox
(``<release>/vitis_ai/calib.npz``), with ``VAISW_SNAPSHOT_DIRECTORY`` and
``VAISW_QUANTIZATION_NBIMAGES`` set: the Vitis AI software stack that settings.sh enables
quantizes the model on those frames, compiles it for the NPU IP and writes the snapshot.
Subgraphs the NPU cannot run stay on the CPU inside the snapshot.

After the calibration frames the child runs the release's parity frames once more.  The Vitis AI
documentation says the model returns FP32 outputs until quantization has run and emulates the NPU
afterwards, so these outputs (``<snapshot>.emulated.npz``) are the quantized model's answers on
the frames the workstation already answered in FP32; ``scripts/versal.py npu-add`` decodes both
and reports how many detections agree.  Identical outputs mean the stack did not switch to the
quantized model during the run, and npu-add says so.

The inference runs in a child process.  The parent then checks that the snapshot was written and
records how it was made next to it (``<snapshot>.splicev.json``: release, model SHA-256,
calibration frames, precision, NPU IP, the VAISW settings), which
``scripts/versal.py npu-add`` reads on the workstation.

Needs only numpy and onnxruntime (both in the Vitis AI docker image).  The repository's CI runs
the plumbing with a stand-in for the Vitis AI stack; the NPU IP itself needs AMD's licence, so
the snapshot's agreement with the FP32 model is measured on the board (``scripts/versal.py
check`` with ``--engine vart``) and reported there.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

SCHEMA = "splicev.npu_snapshot.v1"
RELEASE_SCHEMA = "splicev.yolo26_release.v1"
PRECISIONS = ("INT8", "BF16", "MIXED")


def die(msg: str) -> None:
    print(f"make_snapshot: {msg}", file=sys.stderr)
    raise SystemExit(1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree_sha256(root: Path) -> str:
    """The same digest as splicev_hil.board.yolo26.tree_sha256 (relative path + file SHA-256, sorted)."""
    h = hashlib.sha256()
    for f in sorted((q for q in root.rglob("*") if q.is_file()), key=lambda q: q.relative_to(root).as_posix()):
        h.update(f.relative_to(root).as_posix().encode() + b"\0" + sha256_file(f).encode() + b"\n")
    return h.hexdigest()


def load_release(path: Path) -> Dict[str, Any]:
    f = path / "release.json"
    if not f.exists():
        die(f"{path} is not a YOLO26 release (no release.json); copy the folder made by scripts/versal.py export")
    meta = json.loads(f.read_text())
    if meta.get("schema") != RELEASE_SCHEMA:
        die(f"{f}: schema {meta.get('schema')!r}, expected {RELEASE_SCHEMA!r}")
    return meta


def calibration(rel: Path, meta: Dict[str, Any]) -> Path:
    cal = meta.get("calibration")
    if cal:
        f = rel / cal["file"]
        if not f.exists():
            die(f"{f} is missing (run scripts/versal.py calib {rel.name} on the workstation and copy the folder again)")
        if cal.get("sha256") and sha256_file(f) != cal["sha256"]:
            die(f"{f} does not match the SHA-256 recorded by scripts/versal.py calib")
        return f
    par = meta.get("parity") or {}
    if not par:
        die("the release has neither calibration frames nor parity frames: run scripts/versal.py calib")
    print(f"note: no calibration set in this release; using its {par.get('frames', '?')} parity frames. "
          "For a real calibration run scripts/versal.py calib with more frames on the workstation.")
    return rel / par["file"]


def child(a: argparse.Namespace) -> int:
    """Inside the Vitis AI environment: plain ONNX Runtime inference over the calibration frames."""
    import numpy as np
    import onnxruntime as ort  # type: ignore
    rel = Path(a.release).resolve()
    meta = load_release(rel)
    model = rel / meta["models"][a.variant]["file"]
    frames = np.load(calibration(rel, meta))["inputs"]
    n = a.images or frames.shape[0]
    scale = float(meta["input"].get("scale", 1.0 / 255.0))
    try:
        sess = ort.InferenceSession(str(model))
    except ValueError:      # builds with several providers want them named
        sess = ort.InferenceSession(str(model), providers=ort.get_available_providers())
    name = sess.get_inputs()[0].name
    def nchw(img):
        return np.ascontiguousarray(np.transpose(img, (2, 0, 1)), dtype=np.float32)[None] * scale

    t0 = time.monotonic()
    for i in range(n):
        sess.run(None, {name: nchw(frames[i % frames.shape[0]])})
        if (i + 1) % 10 == 0 or i + 1 == n:
            print(f"  calibration {i + 1}/{n} ({time.monotonic() - t0:.0f} s)", flush=True)
    par = meta.get("parity") or {}
    if par and a.emulated_out:
        inputs = np.load(rel / par["file"])["inputs"]
        outs = [sess.run(None, {name: nchw(inputs[j])})[0] for j in range(inputs.shape[0])]
        np.savez_compressed(a.emulated_out, **{f"emulated_{a.variant}": np.concatenate(outs, 0)})
        print(f"  {inputs.shape[0]} parity frames after calibration -> {Path(a.emulated_out).name}", flush=True)
    else:                   # a few frames past the calibration count in any case
        for i in range(min(n, 4)):
            sess.run(None, {name: nchw(frames[i % frames.shape[0]])})
    return 0


def parent(a: argparse.Namespace) -> int:
    rel = Path(a.release).resolve()
    meta = load_release(rel)
    models = meta.get("models") or {}
    variant = a.variant or ("raw" if "raw" in models else meta.get("default_model", "end2end"))
    if variant not in models:
        die(f"the release has no {variant!r} model (has {sorted(models)}); export it with "
            f"scripts/versal.py export --raw")
    if variant != "raw":
        print("note: the end2end head ends in top-k selection, which an NPU compiler is unlikely to map; "
              "the raw head (scripts/versal.py export --raw) is the usual NPU input")
    model = rel / models[variant]["file"]
    want = models[variant].get("sha256")
    if want and sha256_file(model) != want:
        die(f"{model} does not match its recorded SHA-256")
    import numpy as np
    cal = calibration(rel, meta)
    available = int(np.load(cal)["inputs"].shape[0])
    n = min(a.images, available) if a.images else available
    out = Path(a.out or os.environ.get("VAISW_SNAPSHOT_DIRECTORY") or f"snapshot.{meta.get('name', rel.name)}.{variant}")
    out = out.resolve()
    if out.exists():
        if not a.force:
            die(f"{out} exists; pass --force to replace it")
        shutil.rmtree(out)
    if not any(k.startswith(("VAISW", "NPU", "VITIS_AI", "XLNX_VART")) for k in os.environ):
        print("warning: no Vitis AI variables in the environment; without `source npu_ip/settings.sh <NPU IP>` "
              "ONNX Runtime runs on the CPU and writes no snapshot", file=sys.stderr)
    env = dict(os.environ)
    env["VAISW_SNAPSHOT_DIRECTORY"] = str(out)
    env["VAISW_QUANTIZATION_NBIMAGES"] = str(n)      # the child runs exactly this many frames
    if a.precision != "INT8":
        env["VAISW_FE_PRECISION"] = a.precision
    npu_ip = a.npu_ip or os.environ.get("NPU_IP")
    print(f"snapshot of {rel.name} ({variant} head) for {npu_ip or 'the NPU IP of settings.sh'}: "
          f"{n} calibration frames, precision {a.precision}, into {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    emulated = out.with_name(out.name + ".emulated.npz")
    if emulated.exists():
        emulated.unlink()
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", "--release", str(rel), "--variant", variant,
           "--images", str(n), "--emulated-out", str(emulated)]
    t0 = time.monotonic()
    rc = subprocess.run(cmd, env=env).returncode
    wall = time.monotonic() - t0
    files = [f for f in out.rglob("*") if f.is_file()] if out.is_dir() else []
    if rc != 0 or not files:
        print(f"no snapshot in {out} (inference exit code {rc}). Check that settings.sh was sourced in this shell "
              "with the VE2302 NPU IP and that the NPU IP licence is installed; the messages above come from "
              "Vitis AI.", file=sys.stderr)
        return 1
    import onnxruntime as ort  # type: ignore
    record = {
        "schema": SCHEMA, "release": meta.get("name", rel.name), "variant": variant,
        "onnx_file": model.name, "onnx_sha256": sha256_file(model),
        "calibration": {"file": str(cal.relative_to(rel)), "sha256": sha256_file(cal), "frames": n},
        "precision": a.precision, "npu_ip": npu_ip, "network_name": None,
        "vaisw": {k: v for k, v in sorted(env.items()) if k.startswith("VAISW")},
        "emulated": {"file": emulated.name, "frames": int(np.load(emulated)[f"emulated_{variant}"].shape[0])}
        if emulated.exists() else None,
        "snapshot": out.name, "files": len(files), "bytes": sum(f.stat().st_size for f in files),
        "sha256_tree": tree_sha256(out), "seconds": round(wall, 1),
        "python": platform.python_version(), "onnxruntime": ort.__version__, "host": platform.node(),
        "made_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    side = out.with_name(out.name + ".splicev.json")
    side.write_text(json.dumps(record, indent=2))
    print(f"snapshot: {out} ({len(files)} files, {record['bytes'] / 1e6:.1f} MB) in {wall:.0f} s; record: {side.name}")
    print(f"next, on the workstation (copy {out.name}, {side.name}"
          f"{' and ' + emulated.name if emulated.exists() else ''} back first):\n"
          f"  python3 scripts/versal.py npu-add releases/{rel.name} <copied>/{out.name}\n"
          f"  python3 scripts/versal.py deploy <user>@<board-ip> --release releases/{rel.name} --engine vart --check --start")
    return 0


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True, help="the release folder (from scripts/versal.py export)")
    ap.add_argument("--variant", choices=["raw", "end2end"], help="default: raw when the release has it")
    ap.add_argument("--images", type=int, default=0, help="calibration frames to use (0: all of calib.npz)")
    ap.add_argument("--precision", choices=PRECISIONS, default="INT8",
                    help="INT8 (default) or VAISW_FE_PRECISION=BF16|MIXED")
    ap.add_argument("--npu-ip", help="recorded with the snapshot, e.g. VE2302_NPU_IP_O00_A032_M1")
    ap.add_argument("--out", help="snapshot directory (default ./snapshot.<release>.<variant>)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--emulated-out", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    return child(a) if a.child else parent(a)


if __name__ == "__main__":
    sys.exit(main())
