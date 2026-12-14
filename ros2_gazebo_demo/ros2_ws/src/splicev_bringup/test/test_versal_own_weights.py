"""``scripts/versal.py export --weights``: a checkpoint of your own becomes a board release named
after the file when it is an Ultralytics checkpoint; a SPLICE detector checkpoint is refused with
the reason (its neck leaves the graph for the integer reference) and the command that runs it on
this computer.  torch and Ultralytics are stand-ins (test_versal_band_export.py)."""
import json
import sys
import types
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "splicev_hil"))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "splicev_bringup" / "test"))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "splicev_hil" / "test"))


class _Module:
    pass


class _Tensor:
    shape, dtype = (3,), "float32"

    def numel(self):
        return 3


def _torch_loading(obj):
    torch = types.ModuleType("torch")
    torch.__version__ = "stand-in"
    torch.nn = types.SimpleNamespace(Module=_Module)
    torch.load = lambda p, map_location=None, weights_only=None: obj
    torch.jit = types.SimpleNamespace(ScriptModule=type("S", (_Module,), {}),
                                      load=lambda p, map_location=None: (_ for _ in ()).throw(RuntimeError("no")))
    return torch


def _args(tmp_path, weights):
    frames = tmp_path / "frames"
    frames.mkdir(exist_ok=True)
    for k in range(3):
        img = np.zeros((640, 640, 3), np.uint8)
        img[..., 1:] = 40 * (k + 1)
        np.save(frames / f"f{k}.npy", img)
    return Namespace(model="s", weights=weights, imgsz=320, band="64:416", opset=17, raw=False, frames=str(frames),
                     max_frames=0, conf=0.25, name=None, out=str(tmp_path / "releases"), force=False)


def test_splice_checkpoint_is_refused_with_the_reason(tmp_path, monkeypatch, capsys):
    from test_versal_band_export import _fake_modules
    ul, _ = _fake_modules(tmp_path)
    ck = {"model": {"neck.w": _Tensor()}, "cfg": {"arm": "e"}, "weights": "yolo26s.pt"}
    monkeypatch.setitem(sys.modules, "ultralytics", ul)
    monkeypatch.setitem(sys.modules, "torch", _torch_loading(ck))
    import versal
    f = tmp_path / "Graph-Wavelet.pt"
    f.write_bytes(b"x" * 100)
    with pytest.raises(SystemExit):
        versal.cmd_export(_args(tmp_path, str(f)))
    err = capsys.readouterr().err
    assert "SPLICE detector checkpoint" in err and "weights inspect" in err
    assert not (tmp_path / "releases").exists()


def test_own_ultralytics_checkpoint_becomes_a_release(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    from test_versal_band_export import _fake_modules
    ul, _ = _fake_modules(tmp_path)
    monkeypatch.setitem(sys.modules, "ultralytics", ul)
    monkeypatch.setitem(sys.modules, "torch", _torch_loading({"model": _Module(), "train_args": {"imgsz": 640}}))
    import versal
    from splicev_hil import weights as W
    monkeypatch.setattr(W, "verify", lambda p, root=None: {"weights_sha256": "stand-in"})
    f = tmp_path / "Graph-Wavelet.pt"
    f.write_bytes(b"x" * 100)
    assert versal.cmd_export(_args(tmp_path, str(f))) == 0
    rel = tmp_path / "releases" / "graph-wavelet-320x192"
    meta = json.loads((rel / "release.json").read_text())
    assert meta["model"] == "graph-wavelet" and meta["input"]["roi"] == [0, 64, 640, 416]
    assert meta["source"]["weights"] == str(f)
