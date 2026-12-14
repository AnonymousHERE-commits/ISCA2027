"""``splicev_hil weights inspect``: the checkpoint's format, the backend that runs it, a trial on
Gazebo frames, the backend file and the run command.  torch is a stand-in; the backend is
replaced where the real one needs torch and Ultralytics."""
import sys
import types

import numpy as np
import pytest

from splicev_hil import weights_inspect as I
from splicev_hil.results import BackendKind, Detection, FrameResult, Status


class T:                                    # a tensor as far as the inspector looks
    def __init__(self, n):
        self.shape, self.dtype, self._n = (n,), "float32", n

    def numel(self):
        return self._n


class FakeModule:
    pass


class FakeScript(FakeModule):
    pass


def _torch(monkeypatch, loaded=None, error=None):
    torch = types.ModuleType("torch")
    torch.__version__ = "stand-in"
    torch.nn = types.SimpleNamespace(Module=FakeModule)

    def load(path, map_location=None, weights_only=None):
        if error:
            raise error
        return loaded

    def jit_load(path, map_location=None):
        raise RuntimeError("not a TorchScript archive")
    torch.load = load
    torch.jit = types.SimpleNamespace(ScriptModule=FakeScript, load=jit_load)
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, get_device_name=lambda i: "")
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


def _splice_ck():
    sd = {f"yolo.model.{i}.conv.weight": T(100) for i in range(10)}
    sd.update({f"neck.band.{i}": T(10) for i in range(4)})
    return {"model": sd, "ema": sd, "cfg": {"arm": "e", "descriptor": "bands"}, "nc": 1,
            "weights": "/cluster/pretrained/yolo26s.pt", "epoch": 119, "final": True,
            "calibration": {"gate_tau": [0.4]}}


def _repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "configs" / "backends").mkdir(parents=True)
    (root / "ros2_ws").mkdir()
    (root / "weights" / "splice").mkdir(parents=True)
    (root / "weights" / "yolo26").mkdir(parents=True)
    (root / "weights" / "yolo26" / "yolo26s.pt").write_bytes(b"y" * 2000)
    f = root / "weights" / "splice" / "Graph-Wavelet.pt"
    f.write_bytes(b"g" * 5000)
    monkeypatch.setenv("SPLICEV_HIL_ROOT", str(root))
    monkeypatch.delenv("SPLICEV_REPO", raising=False)
    return root


def test_formats(monkeypatch):
    _torch(monkeypatch)
    c = I.classify(_splice_ck())
    assert c["format"] == "splice_det" and c["arm"] == "e" and c["nc"] == 1 and c["calibrated"]
    assert c["state"]["tensors"] == 14 and c["state"]["parameters"] == 1040
    assert I.classify({"a.weight": T(3), "a.bias": T(1)})["format"] == "state_dict"
    w = I.classify({"state_dict": {"a.weight": T(3)}, "epoch": 4})
    assert w["format"] == "state_dict" and w["under"] == "state_dict"
    assert I.classify({"model": {"x.w": T(2)}, "args": {}})["format"] == "state_dict"   # no cfg/weights: not splice_det
    m = FakeModule()
    u = I.classify({"model": m, "train_args": {"imgsz": 640}})
    assert u["format"] == "ultralytics" and u["imgsz"] == 640
    assert I.classify(FakeScript())["format"] == "torchscript"
    assert I.classify({"x": 1, "y": "z"})["format"] == "unknown"
    assert I.slug("Graph-Wavelet") == "graph-wavelet"


def test_base_weights_on_this_computer(tmp_path):
    (tmp_path / "weights" / "yolo26").mkdir(parents=True)
    (tmp_path / "weights" / "yolo26" / "yolo26s.pt").write_bytes(b"1")
    assert I.base_weights_for("/cluster/x/yolo26s.pt", tmp_path) == "weights/yolo26/yolo26s.pt"
    assert I.base_weights_for("/cluster/x/yolo26m.pt", tmp_path) == "yolo26m.pt"      # Ultralytics fetches it
    here = tmp_path / "base.pt"
    here.write_bytes(b"1")
    assert I.base_weights_for(str(here), tmp_path) == str(here)
    assert I.base_weights_for(None, tmp_path) == "weights/yolo26/yolo26s.pt"


class _Backend:
    def __init__(self, cfg):
        self.cfg = cfg

    def identity(self):
        return {"backend": self.cfg["type"], "device": self.cfg["device"], "model_version": "DFP32"}

    def infer(self, req, timeout_s=None):
        dets = [Detection(10, 10, 50, 120, 0.8, 0), Detection(60, 10, 90, 120, 0.2, 0), Detection(1, 1, 5, 5, 0.9, 7)]
        return FrameResult(req.frame_id, req.camera_id, Status.OK, BackendKind.SOFTWARE, "DFP32", req.stamp_sim_ns,
                           dets, {}, 0, {}, "")


def test_splice_checkpoint_gets_a_backend_file_and_a_run_command(tmp_path, monkeypatch):
    root = _repo(tmp_path, monkeypatch)
    _torch(monkeypatch, loaded=_splice_ck())
    import splicev_hil.backends as B
    made = []
    monkeypatch.setattr(B, "make_backend", lambda cfg: made.append(cfg) or _Backend(cfg))
    monkeypatch.setattr(I, "sample_frames", lambda r, n: [(f"f{i}", np.zeros((640, 640, 3), np.uint8)) for i in range(3)])
    rep = I.inspect("weights/splice/Graph-Wavelet.pt", root)
    assert rep["ok"], rep
    cfg = made[0]
    assert cfg["type"] == "splice-torch" and cfg["checkpoint"] == "weights/splice/Graph-Wavelet.pt"
    assert "splicev_repo" not in cfg and cfg["base_weights"] == "weights/yolo26/yolo26s.pt"   # the backend finds it
    assert cfg["device"] == "cpu"
    assert rep["trial"]["counts"] == [1, 1, 1]          # class 0 at 0.8 only (0.2 below the controller's 0.35)
    f = root / rep["backend_file"]
    assert rep["backend_file"] == "configs/backends/local/splice-graph-wavelet.yaml"
    text = f.read_text()
    assert "type: splice-torch" in text and "checkpoint: weights/splice/Graph-Wavelet.pt" in text
    import yaml
    assert yaml.safe_load(text)["gate"] is True
    out = I.render(rep)
    assert "scripts/showcase.sh configs/backends/local/splice-graph-wavelet.yaml crowd_crossing" in out
    assert "readout arm e" in out and "SPLICE-V" in out


def test_unreadable_pickle_names_the_missing_code(tmp_path, monkeypatch):
    root = _repo(tmp_path, monkeypatch)
    _torch(monkeypatch, error=AttributeError("Can't get attribute 'WaveletNeck' on <module '__main__'>"))
    rep = I.inspect("weights/splice/Graph-Wavelet.pt", root)
    assert not rep["ok"] and rep["format"] == "unreadable"
    assert "__main__.WaveletNeck" in rep["hint"]
    assert "problem" in I.render(rep)


def test_tensors_only_need_the_model_code(tmp_path, monkeypatch):
    root = _repo(tmp_path, monkeypatch)
    _torch(monkeypatch, loaded={"state_dict": {"backbone.0.w": T(9), "wavelet.k": T(4)}, "epoch": 3})
    rep = I.inspect("weights/splice/Graph-Wavelet.pt", root)
    assert not rep["ok"] and rep["format"] == "state_dict"
    assert "code that defines the model" in rep["hint"]
    assert not (root / "configs" / "backends" / "local").exists()


def test_failed_load_suggests_another_checkout(tmp_path, monkeypatch):
    root = _repo(tmp_path, monkeypatch)
    _torch(monkeypatch, loaded=_splice_ck())
    import splicev_hil.backends as B

    def boom(cfg):
        raise RuntimeError("checkpoint does not fit the model: missing ['neck.tx.0.weight']")
    monkeypatch.setattr(B, "make_backend", boom)
    rep = I.inspect("weights/splice/Graph-Wavelet.pt", root)
    assert not rep["ok"] and "--splicev-repo" in rep["hint"]
    assert not (root / "configs" / "backends" / "local").exists()


def test_without_torch_says_which_python(tmp_path, monkeypatch):
    root = _repo(tmp_path, monkeypatch)
    monkeypatch.setattr(I, "environment", lambda: {"python": "3.12", "torch": None, "cuda": None, "numpy": "1.26.4"})
    rep = I.inspect("weights/splice/Graph-Wavelet.pt", root)
    assert not rep["ok"] and "venv" in rep["error"]


class FakeUltra(FakeModule):
    yaml = {"yaml_file": "yolo26n.yaml"}
    names = {0: "person", 1: "bicycle"}

    def parameters(self):
        return [T(2_000_000), T(408_932)]

    def modules(self):
        return [self]


FakeUltra.__module__ = "ultralytics.nn.tasks"


def test_ultralytics_checkpoint_identity_and_network(tmp_path, monkeypatch):
    """A file Ultralytics reads as a stock YOLO26n: the report says which network it is, that no
    layer comes from anywhere else, how it was trained, and when its bytes equal a listed file."""
    import hashlib
    import json
    root = _repo(tmp_path, monkeypatch)
    f = root / "weights" / "splice" / "Graph-Wavelet.pt"
    (root / "weights" / "yolo26" / "yolo26n.pt").write_bytes(f.read_bytes())
    (root / "weights" / "manifest.json").write_text(json.dumps({"files": [
        {"name": "yolo26n", "file": "weights/yolo26/yolo26n.pt", "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
         "bytes": f.stat().st_size}]}))
    _torch(monkeypatch, loaded={"model": FakeUltra(), "train_args": {"model": "yolo26n.yaml", "data": "coco.yaml",
                                                                     "epochs": 1}, "date": "2025-09-30", "version": "8.3"})
    import splicev_hil.backends as B
    made = []
    monkeypatch.setattr(B, "make_backend", lambda cfg: made.append(cfg) or _Backend(cfg))
    monkeypatch.setattr(I, "sample_frames", lambda r, n: [("f0", np.zeros((640, 640, 3), np.uint8))])
    rep = I.inspect("weights/splice/Graph-Wavelet.pt", root)
    assert rep["ok"] and rep["format"] == "ultralytics"
    assert "model_version" not in made[0]                 # results accept the listed model versions only
    assert rep["same_as"] == ["weights/yolo26/yolo26n.pt"]
    out = I.render(rep)
    assert "the same bytes as weights/yolo26/yolo26n.pt" in out
    assert "network   yolo26n, 2.41 M parameters; layers beyond torch/Ultralytics: none" in out
    assert "data coco.yaml" in out and "saved 2025-09-30" in out
    assert rep["backend_file"] == "configs/backends/local/ultralytics-graph-wavelet.yaml"
    assert "versal.py export --weights weights/splice/Graph-Wavelet.pt" in out
