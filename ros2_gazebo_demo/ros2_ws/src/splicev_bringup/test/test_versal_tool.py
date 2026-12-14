"""scripts/versal.py against a stand-in board: a fake ``ssh`` that runs the remote commands in a
local folder.  Copying (tar over the SSH pipe), the start/stop scripts, the parity check on the
"board", the backend config for Gazebo and the detect sheet are all exercised for real; only the
network and the aarch64 machine are replaced (CI runs the same flow on an ARM64 runner with the
real YOLO26 export: .github/workflows/versal.yml)."""
import hashlib
import json
import os
import socket
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "splicev_hil"))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "splicev_hil" / "test"))

FAKE_SSH = """#!/bin/sh
# stand-in for ssh: skip the options and the target, run the command in $FAKE_BOARD_HOME
while [ $# -gt 0 ]; do
  case "$1" in -O) exit 255 ;; -o|-p) shift 2 ;; -*) shift ;; *) break ;; esac
done
shift
export HOME="$FAKE_BOARD_HOME"
cd "$HOME" && exec sh -c "$*"
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def board(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    ssh = bindir / "ssh"
    ssh.write_text(FAKE_SSH)
    ssh.chmod(ssh.stat().st_mode | stat.S_IEXEC)
    home = tmp_path / "board-home"
    home.mkdir()
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_BOARD_HOME", str(home))
    import versal
    monkeypatch.setattr(versal, "LOCAL_BACKENDS", tmp_path / "local-backends")
    monkeypatch.setattr(versal, "RELEASES", tmp_path / "releases")
    yield versal, home
    pid = home / "splicev-hil" / "run" / "yolo26.pid"              # never leave a service behind
    if pid.exists():
        try:
            os.kill(int(pid.read_text().strip()), 9)
        except (OSError, ValueError):
            pass


def tiny_release(root: Path, imgsz: int = 64) -> Path:
    from onnx_tiny import make_end2end_onnx
    from splicev_hil.board import yolo26 as Y
    import onnxruntime as ort
    rel = root / f"yolo26t-{imgsz}"
    rel.mkdir(parents=True)
    base = np.zeros((300, 6), np.float32)
    base[0] = [4.0, 12.0, 20.0, 50.0, 0.91, 0.0]
    base[3] = [0.0, 0.0, 8.0, 8.0, 0.0, 5.0]
    onnx = make_end2end_onnx(rel / "m-end2end.onnx", imgsz, base)
    frames = [np.full((imgsz, imgsz, 3), v, np.uint8) for v in (0, 128, 255)]
    s = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    exp = np.concatenate([s.run(None, {"images": Y.to_nchw_float(f)})[0] for f in frames], 0)
    np.savez_compressed(rel / "parity.npz", inputs=np.stack(frames), expected_end2end=exp)
    h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    meta = {"schema": Y.RELEASE_SCHEMA, "name": rel.name, "model": "tiny", "imgsz": imgsz,
            "class_names": [f"c{i}" for i in range(80)],
            "input": {"width": imgsz, "height": imgsz, "channel_order": "RGB", "layout": "NCHW", "dtype": "float32",
                      "scale": 1 / 255, "resize": "letterbox", "pad_value": 114},
            "models": {"end2end": {"file": onnx.name, "sha256": h(onnx), "output": "end2end"}},
            "default_model": "end2end", "parity": {"file": "parity.npz", "sha256": h(rel / "parity.npz")},
            "source": {"weights_sha256": None}}
    (rel / "release.json").write_text(json.dumps(meta))
    return rel


def test_deploy_check_start_detect_stop(board, tmp_path, capfd):
    versal, home = board
    rel = tiny_release(tmp_path / "rel")
    port = free_port()
    target = "petalinux@127.0.0.1"
    assert versal.main(["deploy", target, "--release", str(rel), "--system-python", "--port", str(port),
                        "--conf", "0.25", "--check", "--start", "--wait-s", "60"]) == 0
    out = capfd.readouterr().out
    dest = home / "splicev-hil"
    start = (dest / "bin" / "splicev-yolo26").read_text()
    assert "--engine ort --conf 0.25" in start and "--conf 0.25" in (dest / "bin" / "splicev-yolo26-check").read_text()
    assert (dest / "splicev_hil" / "board" / "yolo26.py").exists()
    assert (dest / "releases" / rel.name / "release.json").exists()
    assert '"ok": true' in out and "serving" in out
    cfg = versal.LOCAL_BACKENDS / f"board-{rel.name}.yaml"
    text = cfg.read_text()
    assert "type: remote" in text and f"port: {port}" in text and "host: 127.0.0.1" in text

    frames = tmp_path / "frames"
    frames.mkdir()
    for i, v in enumerate((0, 255)):
        np.save(frames / f"f{i}.npy", np.full((96, 128, 3), v, np.uint8))
    sheet = tmp_path / "sheet.jpg"
    assert versal.main(["detect", "127.0.0.1", "--port", str(port), "--frames", str(frames), "--out", str(sheet)]) == 0
    rep = json.loads(sheet.with_suffix(".json").read_text())
    assert [f["status"] for f in rep["frames"]] == ["OK", "OK"]
    assert [f["detections"] for f in rep["frames"]] == [1, 2]       # the white frame adds the red-mean row
    assert rep["identity"]["kind"] == "SOFTWARE" and rep["identity"]["model_version"] == "Dpub"

    assert versal.main(["status", target, "--port", str(port)]) == 0
    assert "running pid" in capfd.readouterr().out
    assert versal.main(["check", target, "--repeats", "1"]) == 0
    capfd.readouterr()
    assert versal.main(["stop", target, "--port", str(port)]) == 0
    assert "stopped" in capfd.readouterr().out
    assert versal.main(["status", target, "--port", str(port)]) == 0
    assert "not running" in capfd.readouterr().out


def test_redeploy_keeps_a_runtime_that_is_already_there(board, tmp_path, capfd):
    versal, home = board
    rel = tiny_release(tmp_path / "rel")
    rt = tmp_path / "board-runtime-cp312-aarch64"
    (rt / "site").mkdir(parents=True)
    (rt / "runtime.json").write_text(json.dumps({"schema": "splicev.board_runtime.v1", "interpreter": "system python3",
                                                 "packages": []}))
    args = ["deploy", "petalinux@127.0.0.1", "--release", str(rel), "--runtime", str(rt)]
    assert versal.main(args) == 0
    assert "runtime board-runtime-cp312-aarch64" in capfd.readouterr().out
    assert versal.main(args) == 0
    assert "runtime: already on the board" in capfd.readouterr().out
    start = (home / "splicev-hil" / "bin" / "splicev-yolo26").read_text()
    assert "--runner yolo26" in start and "exec python3 -m splicev_hil serve" in start


def test_probe_reports_and_saves(board, capfd):
    versal, home = board
    assert versal.main(["probe", "petalinux@127.0.0.1"]) == 0
    out = capfd.readouterr().out
    assert "== identity" in out and "== python" in out and "->" in out
    assert (versal.RELEASES / "board" / "127.0.0.1.probe.txt").exists()


def test_copies_leave_out_bytecode_and_owners():
    import tarfile
    import versal
    ti = tarfile.TarInfo("splicev_hil/__pycache__/cli.cpython-312.pyc")
    assert versal._tar_filter(ti) is None
    ti = tarfile.TarInfo("splicev_hil/cli.py")
    ti.uid, ti.uname = 1000, "user"
    kept = versal._tar_filter(ti)
    assert kept is not None and kept.uid == 0 and kept.uname == ""


def test_board_target_needs_a_user():
    import versal
    with pytest.raises(SystemExit):
        versal.Board("10.0.0.2")


# --------------------------------------------------------------------------- the AIE-ML (NPU) path

# Stand-in for the Vitis AI software stack: when VAISW_SNAPSHOT_DIRECTORY is set it counts the
# ONNX Runtime inferences of the process and writes a "snapshot" at exit, as the real stack does
# after quantizing on VAISW_QUANTIZATION_NBIMAGES frames.
FAKE_VAISW = '''
import atexit, json, os
_snap = os.environ.get("VAISW_SNAPSHOT_DIRECTORY")
if _snap:
    import onnxruntime as _ort
    _seen = {"runs": 0, "shapes": [], "dtypes": []}
    _real = _ort.InferenceSession.run
    def _run(self, output_names, input_feed, run_options=None):
        _seen["runs"] += 1
        for v in input_feed.values():
            _seen["shapes"].append(list(v.shape)); _seen["dtypes"].append(str(v.dtype))
        return _real(self, output_names, input_feed, run_options)
    _ort.InferenceSession.run = _run
    @atexit.register
    def _write():
        os.makedirs(os.path.join(_snap, "graph"), exist_ok=True)
        with open(os.path.join(_snap, "graph", "fake_snapshot.json"), "w") as f:
            json.dump({**_seen, "nbimages": os.environ.get("VAISW_QUANTIZATION_NBIMAGES"),
                       "precision": os.environ.get("VAISW_FE_PRECISION")}, f)
'''

# Stand-in for the VART ML Python API of Vitis AI 6.x: an NHWC int8 input with coefficient 64 and
# int32 outputs with coefficient 1024; the class-5 row scores the red mean it was given.
FAKE_VART = '''
from pathlib import Path
import numpy as np

class Runner:
    def __init__(self, snapshot_dir, network_name=None, output_names=None, npu_only=False):
        if not Path(snapshot_dir, "graph", "fake_snapshot.json").exists():
            raise RuntimeError("not a snapshot")
        self.seen = []
    def get_input_shape_formats(self):
        return ["NHWC"]
    def get_input_types(self):
        return [np.int8]
    def get_input_coeffs(self):
        return [64.0]
    def get_output_coeffs(self):
        return [1024.0]
    def execute(self, inputs):
        x = inputs[0]
        assert x.dtype == np.int8 and x.ndim == 4 and x.shape[3] == 3, (x.dtype, x.shape)
        self.seen.append(x.copy())
        out = np.zeros((1, 300, 6), np.float32)
        out[0, 0] = [4.0, 12.0, 20.0, 50.0, 0.91, 0.0]
        out[0, 3] = [0.0, 0.0, 8.0, 8.0, float(x[..., 0].astype(np.float32).mean()) / 64.0, 5.0]
        return [np.rint(out * 1024.0).astype(np.int32)]
'''

MAKE_SNAPSHOT = ROOT / "versal" / "vitis_ai" / "make_snapshot.py"


def npu_release(tmp_path: Path, versal) -> Path:
    """A tiny release with calibration frames and a snapshot made through make_snapshot.py."""
    import subprocess
    rel = tiny_release(tmp_path / "rel")
    frames = tmp_path / "calib-frames"
    frames.mkdir()
    for i, v in enumerate((0, 60, 120, 180, 255)):
        np.save(frames / f"f{i}.npy", np.full((96, 128, 3), v, np.uint8))
    assert versal.main(["calib", str(rel), "--frames", str(frames), "--max-frames", "4"]) == 0
    fake = tmp_path / "fake-vaisw"
    fake.mkdir()
    (fake / "sitecustomize.py").write_text(FAKE_VAISW)
    env = {**os.environ, "PYTHONPATH": str(fake), "VAISW_TEST": "1"}
    snap = tmp_path / "docker" / "snapshot.tiny"
    r = subprocess.run([sys.executable, str(MAKE_SNAPSHOT), "--release", str(rel), "--out", str(snap),
                        "--npu-ip", "VE2302_NPU_IP_O00_A032_M1", "--precision", "BF16"],
                       env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    return rel, snap


def test_calib_snapshot_and_registration(board, tmp_path, capfd):
    from splicev_hil.board import yolo26 as Y
    versal, _ = board
    rel, snap = npu_release(tmp_path, versal)
    cal = np.load(rel / "vitis_ai" / "calib.npz")
    assert cal["inputs"].shape == (4, 64, 64, 3)
    assert np.all(cal["inputs"][:, :8] == 114) and np.all(cal["inputs"][3, 8:56] == 255)   # board letterbox
    meta = json.loads((rel / "release.json").read_text())
    assert meta["calibration"]["frames"] == 4

    seen = json.loads((snap / "graph" / "fake_snapshot.json").read_text())
    # four calibration frames, then the release's three parity frames (the quantized model's answers)
    assert seen["runs"] == 4 + 3 and seen["nbimages"] == "4" and seen["precision"] == "BF16"
    assert seen["shapes"] == [[1, 3, 64, 64]] * 7 and set(seen["dtypes"]) == {"float32"}
    side = json.loads(snap.with_name(snap.name + ".splicev.json").read_text())
    assert side["release"] == rel.name and side["variant"] == "end2end" and side["precision"] == "BF16"
    assert side["onnx_sha256"] == meta["models"]["end2end"]["sha256"]
    assert side["sha256_tree"] == Y.tree_sha256(snap)

    assert versal.main(["npu-add", str(rel), str(snap)]) == 0
    meta = json.loads((rel / "release.json").read_text())
    npu = meta["npu"]
    assert npu["snapshot"] == "npu/snapshot.tiny" and npu["output"] == "end2end"
    assert npu["npu_ip"] == "VE2302_NPU_IP_O00_A032_M1" and npu["precision"] == "BF16"
    assert npu["sha256_tree"] == side["sha256_tree"] == Y.tree_sha256(rel / "npu" / "snapshot.tiny")
    # the stand-in does not quantize: its outputs after calibration are the FP32 ones, and npu-add says so
    assert side["emulated"]["frames"] == 3 and npu["emulated_vs_fp32"]["identical_to_fp32"] is True
    assert npu["emulated_vs_fp32"]["unmatched"] == 0
    assert "did not switch to the quantized model" in capfd.readouterr().out
    with pytest.raises(SystemExit):                                          # re-adding needs --force
        versal.main(["npu-add", str(rel), str(snap)])
    assert versal.main(["npu-add", str(rel), str(snap), "--force"]) == 0


def test_emulated_outputs_are_compared_with_fp32():
    from splicev_hil.board import yolo26 as Y
    exp = np.zeros((2, 300, 6), np.float32)
    exp[:, 0] = [10, 10, 50, 90, 0.9, 0]
    exp[:, 1] = [60, 10, 90, 40, 0.5, 2]
    got = exp.copy()
    got[0, 0, :4] += 2.0                     # quantization moves a box a little: still the same person
    got[1, 1, 4] = 0.2                       # and drops a car below the threshold
    rep = Y.compare_outputs("end2end", exp, got, conf=0.25)
    assert rep["reference_detections"] == 4 and rep["matched"] == 3 and rep["unmatched"] == 1
    assert rep["identical_to_fp32"] is False and abs(rep["max_box_diff_px"] - 2.0) < 1e-6


def test_snapshot_needs_the_vitis_ai_stack(tmp_path):
    import subprocess
    pytest.importorskip("onnxruntime")
    rel = tiny_release(tmp_path / "rel")
    r = subprocess.run([sys.executable, str(MAKE_SNAPSHOT), "--release", str(rel), "--out", str(tmp_path / "s")],
                       capture_output=True, text=True, timeout=300, env={**os.environ, "PYTHONPATH": ""})
    assert r.returncode == 1 and "no snapshot" in r.stderr and "settings.sh" in r.stderr


def test_vart_engine_converts_and_dequantizes(board, tmp_path, monkeypatch):
    from splicev_hil.board import yolo26 as Y
    from splicev_hil.board.frame_api import NotReadyError
    from splicev_hil.results import BackendKind
    versal, _ = board
    rel, snap = npu_release(tmp_path, versal)
    assert versal.main(["npu-add", str(rel), str(snap)]) == 0
    mod = tmp_path / "fake-vart"
    mod.mkdir()
    (mod / "VART.py").write_text(FAKE_VART)
    monkeypatch.syspath_prepend(str(mod))
    monkeypatch.delitem(sys.modules, "VART", raising=False)
    runner = Y.Yolo26Runner(str(rel), Y.Yolo26Options(engine="vart"))
    # the snapshot was made with --precision BF16, and the label says so
    assert runner.kind is BackendKind.HARDWARE and runner.model_version == "npu-bf16" and runner.fmt == "end2end"
    out = runner.run(np.full((64, 64, 3), 255, np.uint8), 1)
    x = runner.engine.r.seen[-1]
    assert x.shape == (1, 64, 64, 3) and x.dtype == np.int8 and np.all(x == 64)      # rint(1.0 * 64)
    got = {d.class_id: d for d in out.detections}
    assert set(got) == {0, 5} and abs(got[0].score - 0.91) < 1e-3 and abs(got[5].score - 1.0) < 1e-3
    assert np.allclose([got[0].x0, got[0].y0, got[0].x1, got[0].y1], [4, 12, 20, 50], atol=1e-3)
    rep = Y.self_check(str(rel), Y.Yolo26Options(engine="vart"), repeats=1)
    assert rep["ok"] is None and rep["strict"] is False and rep["matched"] >= 3        # reported, not judged
    f = next((rel / "npu" / "snapshot.tiny").rglob("*.json"))
    f.write_text(f.read_text() + " ")
    with pytest.raises(NotReadyError, match="does not match"):
        Y.Yolo26Runner(str(rel), Y.Yolo26Options(engine="vart"))


def test_deploy_vart_engine_on_the_board(board, tmp_path, capfd):
    versal, home = board
    rel, snap = npu_release(tmp_path, versal)
    assert versal.main(["npu-add", str(rel), str(snap)]) == 0
    dest = home / "splicev-hil"
    dest.mkdir()
    (dest / "VART.py").write_text(FAKE_VART)            # the board image's VART, on the service's PYTHONPATH
    port = free_port()
    target = "petalinux@127.0.0.1"
    capfd.readouterr()
    assert versal.main(["deploy", target, "--release", str(rel), "--engine", "vart", "--port", str(port),
                        "--check", "--start", "--wait-s", "60"]) == 0
    out = capfd.readouterr().out
    start = (dest / "bin" / "splicev-yolo26").read_text()
    assert ". /etc/vai.sh" in start and "exec python3 -m splicev_hil serve" in start and "--engine vart" in start
    assert 'PYTHONPATH="$D"' in start and "te0950.json" in start
    assert json.loads((dest / "configs" / "boards" / "te0950.json").read_text())["board"]["model"] == "TE0950-03"
    assert (dest / "releases" / rel.name / "npu" / "snapshot.tiny").is_dir()
    assert not (dest / "releases" / rel.name / "vitis_ai").exists()          # calibration stays home
    assert not (dest / "runtime").exists()
    assert '"strict": false' in out and "HARDWARE/npu-bf16" in out
    cfg = (versal.LOCAL_BACKENDS / f"board-{rel.name}-vart.yaml").read_text()
    assert "AIE-ML" in cfg and f"port: {port}" in cfg
    frames = tmp_path / "frames"
    frames.mkdir()
    np.save(frames / "white.npy", np.full((64, 64, 3), 255, np.uint8))
    sheet = tmp_path / "sheet.jpg"
    assert versal.main(["detect", "127.0.0.1", "--port", str(port), "--frames", str(frames), "--out", str(sheet)]) == 0
    rep = json.loads(sheet.with_suffix(".json").read_text())
    assert rep["identity"]["kind"] == "HARDWARE" and rep["identity"]["model_version"] == "npu-bf16"
    assert rep["frames"][0]["detections"] == 2
    assert versal.main(["stop", target, "--port", str(port)]) == 0


def test_vart_deploy_needs_a_snapshot(board, tmp_path):
    versal, _ = board
    rel = tiny_release(tmp_path / "rel")
    with pytest.raises(SystemExit):
        versal.main(["deploy", "petalinux@127.0.0.1", "--release", str(rel), "--engine", "vart"])


def test_runtime_platform_tags_cover_older_glibc():
    import versal
    tags = versal.platform_tags("2.28")
    assert tags[0] == "manylinux_2_28_aarch64" and "manylinux_2_27_aarch64" in tags
    assert tags[-2:] == ["manylinux_2_17_aarch64", "manylinux2014_aarch64"] and len(tags) == 13
    with pytest.raises(SystemExit):
        versal.platform_tags("2.16")


def test_runtime_pruning_keeps_what_inference_imports(tmp_path):
    import versal
    rt = tmp_path / "rt"
    lib = rt / "python" / "lib" / "python3.12"
    for d in ("test/support", "tkinter", "idlelib", "json", "encodings", "config-3.12-aarch64-linux-gnu"):
        (lib / d).mkdir(parents=True)
        (lib / d / "x.py").write_text("x = 1\n")
    (rt / "python" / "lib" / "tcl8.6").mkdir(parents=True)
    (rt / "python" / "lib" / "libtcl8.6.so").write_bytes(b"\0" * 64)
    (rt / "python" / "lib" / "libpython3.12.so.1.0").write_bytes(b"\0" * 64)
    (rt / "python" / "include").mkdir()
    for d in ("numpy/_core/tests", "numpy/linalg", "onnxruntime/capi", "onnxruntime/transformers",
              "onnxruntime/quantization", "yaml"):
        (rt / "site" / d).mkdir(parents=True)
        (rt / "site" / d / "m.py").write_text("y = 2\n")
    (rt / "site" / "numpy" / "linalg" / "__pycache__").mkdir()
    rep = versal.prune_runtime(rt)
    kept = {q.relative_to(rt).as_posix() for q in rt.rglob("*.py")} | \
        {q.relative_to(rt).as_posix() for q in rt.rglob("*.so*")}
    assert kept == {"python/lib/python3.12/json/x.py", "python/lib/python3.12/encodings/x.py",
                    "site/numpy/linalg/m.py", "site/onnxruntime/capi/m.py", "site/yaml/m.py",
                    "python/lib/libpython3.12.so.1.0"}
    assert rep["bytes_after"] < rep["bytes_before"] and "python/include" in rep["removed"]


# --------------------------------------------------------------------------- the service between versal.py calls


def test_service_runs_in_a_background_connection_and_stops_cleanly(board, tmp_path, capfd):
    versal, home = board
    rel = tiny_release(tmp_path / "rel")
    port = free_port()
    target = "petalinux@127.0.0.1"
    assert versal.main(["deploy", target, "--release", str(rel), "--system-python", "--port", str(port)]) == 0
    cfg = versal.LOCAL_BACKENDS / f"board-{rel.name}.yaml"
    assert "ssh_target: petalinux@127.0.0.1" in cfg.read_text()
    capfd.readouterr()
    assert versal.main(["start", target, "--port", str(port), "--wait-s", "60"]) == 0
    out = capfd.readouterr().out
    assert "started pid" in out and f"serving {rel.name} on" in out and "background SSH connection" in out
    assert versal.main(["start", target, "--port", str(port), "--wait-s", "60"]) == 0     # once is enough
    assert "already running pid" in capfd.readouterr().out
    from splicev_hil.cli import main as hil
    assert hil(["backend-check", str(cfg)]) == 0                                       # what run_sim.sh asks
    assert versal.main(["stop", target, "--port", str(port)]) == 0
    assert "stopped" in capfd.readouterr().out
    log = (home / "splicev-hil" / "logs" / "yolo26.out").read_text()
    assert log.count("=== start by scripts/versal.py") == 1 and "=== stop by scripts/versal.py" in log
    assert "SIGTERM received" in log and "board service stopped" in log               # why it ended, in its log
    assert hil(["backend-check", str(cfg), "--timeout", "0.5"]) == 3


def test_start_keeps_its_connection_open(monkeypatch):
    import versal
    monkeypatch.setattr(versal.Board, "service_connection_open", lambda self: False)
    b = versal.Board("petalinux@192.168.50.2", persistent=True)
    assert "ControlPersist=yes" in b.opts and f"ControlPath={b.svc_ctl}" in b.opts
    assert "petalinux_192.168.50.2-22" in str(b.svc_ctl)
    other = versal.Board("petalinux@192.168.50.2")
    assert "ControlPersist=180" in other.opts and f"ControlPath={b.svc_ctl}" not in other.opts
    monkeypatch.setattr(versal.Board, "service_connection_open", lambda self: True)
    reuse = versal.Board("petalinux@192.168.50.2")            # while the service's connection is open
    assert "ControlMaster=no" in reuse.opts and f"ControlPath={b.svc_ctl}" in reuse.opts


def test_run_sim_refuses_when_the_board_does_not_answer(tmp_path):
    import subprocess
    cfg = tmp_path / "board.yaml"
    cfg.write_text(f"type: remote\nhost: 127.0.0.1\nport: {free_port()}\nssh_target: petalinux@127.0.0.1\n")
    r = subprocess.run(["bash", str(ROOT / "scripts" / "run_sim.sh"), str(ROOT / "ros2_ws" / "src" / "splicev_gazebo" /
                                                                        "worlds" / "examples" / "smoke"), str(cfg)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "no board service at 127.0.0.1" in r.stderr and "nothing started" in r.stderr
    assert "versal.py start petalinux@127.0.0.1" in r.stderr
