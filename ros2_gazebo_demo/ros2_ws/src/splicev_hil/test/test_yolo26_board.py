"""YOLO26 on the board: decoding, releases, the runner behind the board service, the self-check.

ONNX Runtime itself is exercised in CI on an ARM64 runner with the real model
(.github/workflows/versal.yml); here the engine is replaced by a deterministic stand-in so the
protocol, the letterbox mapping and the bookkeeping are checked everywhere."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from splicev_hil.board import yolo26 as Y
from splicev_hil.board.frame_api import NotReadyError
from splicev_hil.board.preprocess import _resize_bilinear, prepare
from splicev_hil.results import BackendKind, FrameRequest, Status

FIXED = np.array([[40.0, 60.0, 120.0, 260.0, 0.91, 0.0],      # person
                  [150.0, 80.0, 300.0, 200.0, 0.62, 2.0],     # car
                  [10.0, 10.0, 20.0, 20.0, 0.10, 0.0]],       # below threshold
                 dtype=np.float32)


class FakeEngine:
    """Stands in for ONNX Runtime: a fixed end2end output plus a pixel-dependent score, so a
    wrong channel order or scale shows up as a different detection."""

    def __init__(self, onnx_path, threads=0, providers=("CPUExecutionProvider",), provider_options=None):
        self.path = Path(onnx_path)
        self.providers = list(providers)
        self.calls = 0

    def run(self, x):
        assert x.dtype == np.float32 and x.ndim == 4 and x.shape[1] == 3
        self.calls += 1
        out = np.zeros((1, 300, 6), np.float32)
        out[0, :3] = FIXED
        out[0, 3] = [0, 0, 8, 8, float(x[0, 0].mean()), 5.0]    # red mean as a score, class 5
        return [out]

    def identity(self):
        return {"engine": "fake", "providers": self.providers}


def make_release(root: Path, imgsz: int = 320, parity: bool = True, frames=None) -> Path:
    rel = root / f"yolo26s-{imgsz}"
    rel.mkdir(parents=True)
    onnx = rel / f"yolo26s-{imgsz}-end2end.onnx"
    onnx.write_bytes(b"not really onnx")
    meta = {"schema": Y.RELEASE_SCHEMA, "name": rel.name, "model": "yolo26s", "imgsz": imgsz,
            "class_names": [f"c{i}" for i in range(80)],
            "input": {"width": imgsz, "height": imgsz, "channel_order": "RGB", "layout": "NCHW", "dtype": "float32",
                      "scale": 1 / 255, "resize": "letterbox", "pad_value": 114},
            "models": {"end2end": {"file": onnx.name, "sha256": hashlib.sha256(onnx.read_bytes()).hexdigest(),
                                   "output": "end2end", "output_shape": [1, 300, 6]}},
            "default_model": "end2end", "source": {"weights_sha256": "0" * 64, "ultralytics": "test"}}
    if parity:
        frames = frames if frames is not None else [np.full((imgsz, imgsz, 3), v, np.uint8) for v in (30, 200)]
        eng = FakeEngine(onnx)
        exp = np.concatenate([eng.run(Y.to_nchw_float(f))[0] for f in frames], 0)
        p = rel / "parity.npz"
        np.savez_compressed(p, inputs=np.stack(frames), expected_end2end=exp)
        meta["parity"] = {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "frames": len(frames)}
    (rel / "release.json").write_text(json.dumps(meta))
    return rel


@pytest.fixture
def fake_ort(monkeypatch):
    monkeypatch.setattr(Y, "OrtEngine", FakeEngine)


def test_decode_end2end_threshold_classes_and_order():
    rows = Y.decode_end2end(FIXED[None], 0.25)
    assert rows.shape == (2, 6) and rows[0, 4] > rows[1, 4]
    assert Y.decode_end2end(FIXED[None], 0.25, classes=[2]).shape == (1, 6)
    assert Y.decode_end2end(np.zeros((1, 300, 6), np.float32), 0.25).shape == (0, 6)


def test_decode_raw_is_classwise_nms_on_centre_size_boxes():
    nc, A = 80, 6
    out = np.zeros((1, 4 + nc, A), np.float32)
    boxes = [(100, 100, 40, 80), (102, 101, 40, 80), (300, 300, 50, 50), (101, 100, 40, 80), (500, 500, 10, 10),
             (100, 100, 40, 80)]
    scores = [(0, 0.9), (0, 0.8), (2, 0.7), (2, 0.85), (0, 0.1), (5, 0.6)]
    for a, ((cx, cy, w, h), (c, s)) in enumerate(zip(boxes, scores)):
        out[0, :4, a] = (cx, cy, w, h)
        out[0, 4 + c, a] = s
    rows = Y.decode_raw(out, 0.25, iou=0.7)
    # anchor 1 is suppressed by anchor 0 (same class); anchor 3 (class 2) and 5 (class 5) overlap anchor 0 but
    # belong to other classes; anchor 4 is below the threshold
    assert sorted(rows[:, 5].astype(int).tolist()) == [0, 2, 2, 5]
    top = rows[rows[:, 5] == 0][0]
    assert np.allclose(top[:4], [80, 60, 120, 140]) and np.isclose(top[4], 0.9)


def test_release_hashes_are_enforced(tmp_path):
    rel = make_release(tmp_path)
    r = Y.Yolo26Release.load(str(rel))
    assert r.imgsz == (320, 320) and r.input_spec().resize == "letterbox" and len(r.class_names) == 80
    (rel / "yolo26s-320-end2end.onnx").write_bytes(b"changed")
    with pytest.raises(NotReadyError, match="SHA-256"):
        Y.Yolo26Release.load(str(rel))
    with pytest.raises(NotReadyError, match="no release.json"):
        Y.Yolo26Release.load(str(tmp_path))


def test_runner_labels_and_detections(tmp_path, fake_ort):
    runner = Y.Yolo26Runner(str(make_release(tmp_path)))
    assert runner.kind is BackendKind.SOFTWARE and runner.model_version == "Dpub"
    out = runner.run(np.full((320, 320, 3), 255, np.uint8), 7)
    got = sorted((d.class_id, round(d.score, 2)) for d in out.detections)
    assert got == [(0, 0.91), (2, 0.62), (5, 1.0)]            # red mean of a white frame = 1.0
    assert out.t_dev_done_ns >= out.t_dev_start_ns > 0 and out.counters["kept"] == 3
    ident = runner.identity()
    assert ident["release"]["release"] == "yolo26s-320" and "processing system" in ident["where"]


def test_npu_engines_are_hardware_and_need_their_runtime(tmp_path, fake_ort):
    r = Y.Yolo26Runner(str(make_release(tmp_path)), Y.Yolo26Options(engine="ort-vitisai"))
    assert r.kind is BackendKind.HARDWARE and r.model_version == "npu-int8"
    assert r.engine.providers[0] == "VitisAIExecutionProvider"
    with pytest.raises(NotReadyError, match="NPU snapshot|VART"):
        Y.Yolo26Runner(str(make_release(tmp_path / "b")), Y.Yolo26Options(engine="vart"))


def test_board_service_maps_boxes_back_to_the_camera(tmp_path, fake_ort):
    from splicev_hil.backends.remote import RemoteBackend
    from splicev_hil.board.server import BoardServer
    runner = Y.Yolo26Runner(str(make_release(tmp_path, imgsz=320)))
    srv = BoardServer(runner, "127.0.0.1", 0)
    host, port = srv.start()
    be = RemoteBackend(host, port, result_timeout_s=10.0, clock_probe_hz=0)
    try:
        assert be.kind is BackendKind.SOFTWARE and be.model_version == "Dpub"
        assert be.server_identity["runner"]["release"]["release"] == "yolo26s-320"
        img = np.zeros((480, 640, 3), np.uint8)                # 640x480 camera -> 320x320 letterbox
        res = be.infer(FrameRequest(1, 0, 123, img, "rgb8", 0), 10.0)
        assert res.status is Status.OK
        person = next(d for d in res.detections if d.class_id == 0)
        # letterbox: ratio 0.5, pad_y = (320 - 240) / 2 = 40 -> camera = (model - pad) / 0.5
        assert np.allclose([person.x0, person.y0, person.x1, person.y1], [80, 40, 240, 440], atol=1e-3)
        assert res.times["t_dev_done_ns"] >= res.times["t_dev_start_ns"] > 0
    finally:
        be.close()
        srv.stop()


def test_self_check_passes_on_agreement_and_reports_disagreement(tmp_path, fake_ort):
    rel = make_release(tmp_path)
    rep = Y.self_check(str(rel), repeats=1)
    assert rep["ok"] is True and rep["unmatched"] == 0 and rep["matched"] >= 2 and rep["engine_ms"]["n"] == 2
    data = dict(np.load(rel / "parity.npz"))
    data["expected_end2end"][:, 0, :4] += 30.0               # the workstation saw the person elsewhere
    np.savez_compressed(rel / "parity.npz", **data)
    meta = json.loads((rel / "release.json").read_text())
    meta["parity"]["sha256"] = hashlib.sha256((rel / "parity.npz").read_bytes()).hexdigest()
    (rel / "release.json").write_text(json.dumps(meta))
    rep = Y.self_check(str(rel), repeats=0)
    assert rep["ok"] is False and rep["unmatched"] > 0


def test_prepare_letterboxes_with_the_numpy_bilinear_when_needed():
    img = np.random.default_rng(1).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    spec = Y.Yolo26Release.__new__(Y.Yolo26Release)
    spec.meta = {"input": {"width": 320, "height": 320, "resize": "letterbox"}}
    x, lb = prepare(img, "rgb8", spec.input_spec())
    assert x.shape == (320, 320, 3) and lb.ratio == 0.5 and lb.pad_y == 40.0
    assert np.all(x[:40] == 114) and np.all(x[280:] == 114)
    # an exact 2x downscale is the 2x2 mean, OpenCV's INTER_LINEAR convention
    half = _resize_bilinear(img, 240, 320).astype(int)
    mean = img.reshape(240, 2, 320, 2, 3).astype(float).mean(axis=(1, 3))
    assert np.abs(half - mean).max() <= 0.5 + 1e-9


def test_cli_refuses_without_a_release_or_runtime(tmp_path, capsys):
    from splicev_hil.cli import main
    assert main(["serve", "--runner", "yolo26", "--port", "0"]) == 2
    assert "needs --release" in capsys.readouterr().err
    rel = make_release(tmp_path)
    assert main(["yolo26-check", "--release", str(rel)]) == 2   # the stand-in file is not a model
    err = capsys.readouterr().err
    assert "not ready" in err and ("could not load" in err or "onnxruntime is not importable" in err)


def test_real_onnx_runtime_engine_end_to_end(tmp_path):
    """The board runner with the actual ONNX Runtime on a tiny end2end model (no torch needed)."""
    pytest.importorskip("onnxruntime")
    from onnx_tiny import make_end2end_onnx
    from splicev_hil.backends.remote import RemoteBackend
    from splicev_hil.board.server import BoardServer
    imgsz = 64
    base = np.zeros((300, 6), np.float32)
    base[0] = [4.0, 12.0, 20.0, 50.0, 0.91, 0.0]
    base[1] = [30.0, 10.0, 60.0, 40.0, 0.62, 2.0]
    base[3] = [0.0, 0.0, 8.0, 8.0, 0.0, 5.0]
    rel = make_release(tmp_path, imgsz=imgsz, parity=False)
    onnx = rel / f"yolo26s-{imgsz}-end2end.onnx"
    make_end2end_onnx(onnx, imgsz, base)
    meta = json.loads((rel / "release.json").read_text())
    meta["models"]["end2end"]["sha256"] = hashlib.sha256(onnx.read_bytes()).hexdigest()
    frames = [np.zeros((imgsz, imgsz, 3), np.uint8), np.full((imgsz, imgsz, 3), 255, np.uint8)]
    import onnxruntime as ort
    s = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    exp = np.concatenate([s.run(None, {"images": Y.to_nchw_float(f)})[0] for f in frames], 0)
    np.savez_compressed(rel / "parity.npz", inputs=np.stack(frames), expected_end2end=exp)
    meta["parity"] = {"file": "parity.npz", "sha256": hashlib.sha256((rel / "parity.npz").read_bytes()).hexdigest()}
    (rel / "release.json").write_text(json.dumps(meta))

    runner = Y.Yolo26Runner(str(rel), Y.Yolo26Options(threads=1))
    assert runner.engine.identity()["engine"] == "onnxruntime"
    out = runner.run(np.full((imgsz, imgsz, 3), 255, np.uint8), 1)
    assert sorted(d.class_id for d in out.detections) == [0, 2, 5]           # white frame: red mean 1.0
    out = runner.run(np.zeros((imgsz, imgsz, 3), np.uint8), 2)
    assert sorted(d.class_id for d in out.detections) == [0, 2]
    rep = Y.self_check(str(rel), Y.Yolo26Options(threads=1), repeats=2)
    assert rep["ok"] is True and rep["engine_ms"]["n"] == 4

    srv = BoardServer(runner, "127.0.0.1", 0, warmup=1)
    host, port = srv.start()
    be = RemoteBackend(host, port, result_timeout_s=10.0, clock_probe_hz=0)
    try:
        img = np.full((96, 128, 3), 255, np.uint8)                          # letterboxed to 64x64
        res = be.infer(FrameRequest(1, 0, 0, img, "rgb8", 0), 10.0)
        assert res.status is Status.OK and len(res.detections) == 3
        person = next(d for d in res.detections if d.class_id == 0)
        r, pad_y = 0.5, (64 - 48) / 2                                        # 128x96 -> 64x48 + 8 px bands
        assert np.allclose([person.x0, person.y0, person.x1, person.y1],
                           [4 / r, (12 - pad_y) / r, 20 / r, (50 - pad_y) / r], atol=1e-3)
    finally:
        be.close()
        srv.stop()
