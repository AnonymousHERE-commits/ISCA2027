"""``scripts/versal.py export --band``: the detector sees a band of rows (no bonnet, no sky).
Ultralytics and torch are replaced by stand-ins that honour the same coordinate conventions, so
the band's crop, letterbox and the mapping back to frame pixels are checked end to end: the
exported model's boxes, decoded and mapped by the board's own code, must land where
Ultralytics' predict on the crop puts them (the real export runs in .github/workflows/versal.yml)."""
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
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "splicev_hil" / "test"))

BOX_MODEL = np.array([100.0, 50.0, 140.0, 150.0])     # a person in model-input pixels


def _fake_modules(tmp_path):
    from onnx_tiny import make_end2end_onnx

    class _Arr:
        def __init__(self, a):
            self.a = np.asarray(a, np.float32)

        def cpu(self):
            return self

        def numpy(self):
            return self.a

    class _Boxes:
        def __init__(self, rows):
            self.rows = np.asarray(rows, np.float32).reshape(-1, 6)
            self.xyxy, self.conf, self.cls = _Arr(self.rows[:, :4]), _Arr(self.rows[:, 4]), _Arr(self.rows[:, 5])

        def __len__(self):
            return len(self.rows)

    class YOLO:
        names = {0: "person", 1: "bicycle"}

        def __init__(self, path):
            self.path = path

        def export(self, format, imgsz, opset, simplify, dynamic, batch, device, **kw):
            base = np.zeros((300, 6), np.float32)          # the end2end head (the test exports no raw head)
            base[0, :4], base[0, 4], base[0, 5] = BOX_MODEL, 0.9, 0
            f = tmp_path / f"m{len(list(tmp_path.glob('m*.onnx')))}.onnx"
            make_end2end_onnx(f, imgsz, base)
            return str(f)

        def predict(self, img_bgr, imgsz, conf, device, verbose, **kw):
            if kw:
                raise TypeError("no one-to-one mode in this stand-in")
            h, w = img_bgr.shape[:2]
            mh, mw = (imgsz, imgsz) if isinstance(imgsz, int) else imgsz
            r = min(mw / w, mh / h)
            px, py = (mw - round(w * r)) // 2, (mh - round(h * r)) // 2
            box = (BOX_MODEL - [px, py, px, py]) / r
            return [types.SimpleNamespace(boxes=_Boxes([[*box, 0.9, 0]]))]

    ul = types.ModuleType("ultralytics")
    ul.YOLO, ul.__version__ = YOLO, "stand-in"
    torch = types.ModuleType("torch")
    torch.__version__ = "stand-in"
    return ul, torch


def test_band_export_maps_boxes_back_to_frame_pixels(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    ul, torch = _fake_modules(tmp_path)
    monkeypatch.setitem(sys.modules, "ultralytics", ul)
    monkeypatch.setitem(sys.modules, "torch", torch)
    import versal
    from splicev_hil import weights as W
    monkeypatch.setattr(W, "verify", lambda p, root=None: {"weights_sha256": "stand-in"})
    frames = tmp_path / "frames"
    frames.mkdir()
    for k in range(3):                                   # no red: the tiny model's row 3 stays at score 0
        img = np.zeros((640, 640, 3), np.uint8)
        img[..., 1:] = 40 * (k + 1)
        np.save(frames / f"f{k}.npy", img)
    stand_in = tmp_path / "yolo26n.pt"                   # the export reads it through the stand-in YOLO only
    stand_in.write_bytes(b"stand-in")
    monkeypatch.setattr(versal, "_own_checkpoint", lambda pt: "yolo26n")
    a = Namespace(model="n", weights=str(stand_in), imgsz=320, band="64:416", opset=17, raw=False,
                  frames=str(frames), max_frames=0, conf=0.25, name=None, out=str(tmp_path / "releases"), force=False)
    assert versal.cmd_export(a) == 0
    rel = tmp_path / "releases" / "yolo26n-320x192"
    meta = json.loads((rel / "release.json").read_text())
    assert meta["input"]["width"] == 320 and meta["input"]["height"] == 192
    assert meta["input"]["roi"] == [0, 64, 640, 416]
    c = meta["ultralytics_predict"]["comparisons"]["default/end2end@0.25"]
    assert c["matched"] == 3 and c["unmatched"] == 0 and c["max_box_diff_px"] < 1e-3
    # the board's runner on that release: the same box, in frame pixels
    from splicev_hil.board.preprocess import boxes_to_source, prepare
    from splicev_hil.board.yolo26 import Yolo26Release, Yolo26Runner
    r = Yolo26Runner(str(rel))
    spec = Yolo26Release.load(str(rel)).input_spec()
    assert spec.roi == (0, 64, 640, 416)
    x, lb = prepare(np.load(frames / "f0.npy"), "rgb8", spec)
    out = r.run(x, 1)
    d = out.detections[0]
    np.testing.assert_allclose(boxes_to_source(np.array([[d.x0, d.y0, d.x1, d.y1]]), lb)[0],
                               [200.0, 148.0, 280.0, 348.0], atol=1e-3)
