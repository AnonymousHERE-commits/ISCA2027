"""YOLO26 on the VE2302 board: the published detector on the processing system or the AIE-ML.

Engines
-------
``ort``          ONNX Runtime on the two Cortex-A72 cores (``CPUExecutionProvider``).  Stage A of
                 ``versal/README.md``: the board computes every detection, on its CPU.  Result kind
                 ``SOFTWARE``, model version ``Dpub`` (the published weights).  Needs only numpy and
                 onnxruntime on the board; ``scripts/versal.py runtime`` ships both with a
                 self-contained Python, so the board image needs no Python of its own.
``vart``         The model compiled by Vitis AI 6.x into an NPU snapshot for the VE2302 NPU IP
                 (AIE-ML + PL; ``versal/vitis_ai``).  CPU subgraphs of the snapshot run on the A72
                 inside VART.  Kind ``HARDWARE``, model version ``npu-int8`` (``npu-bf16``,
                 ``npu-mixed`` for snapshots made with that precision).  Written against the
                 Vitis AI 6.1 Python API (``import VART``); ``yolo26-check`` validates it on the first
                 board image that carries the NPU.
``ort-vitisai``  ONNX Runtime with the Vitis AI execution provider, where a board image provides it.
                 Kind ``HARDWARE``, model version ``npu-int8``.

Releases
--------
A release is a directory made on the workstation by ``scripts/versal.py export``: the ONNX
model(s), ``release.json`` (source weights and their SHA-256, export settings, input contract,
class names, output format) and ``parity.npz`` (prepared inputs and the workstation's ONNX
Runtime outputs on Gazebo frames).  Every file is checked against its recorded SHA-256 before the
runner starts, and every result carries the release identity.

Output formats
--------------
``end2end``  (1, 300, 6) rows [x0, y0, x1, y1, score, class] in input pixels: YOLO26's one-to-one
             head, NMS-free; decoding is a score threshold.
``raw``      (1, 4 + nc, A): one-to-many head, centre-size boxes and class probabilities; decoding
             is a score threshold and class-wise NMS (IoU 0.7, at most 300), as Ultralytics does.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..results import BackendKind, Detection
from .frame_api import FrameRunner, NotReadyError, RunnerOutput
from .preprocess import InputSpec

RELEASE_SCHEMA = "splicev.yolo26_release.v1"
ENGINES = ("ort", "vart", "ort-vitisai")
OUTPUT_FORMATS = ("end2end", "raw")
NPU_MODEL_VERSIONS = {"INT8": "npu-int8", "BF16": "npu-bf16", "MIXED": "npu-mixed"}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def tree_sha256(root: Path) -> str:
    """One SHA-256 over a directory (an NPU snapshot): every file's relative path and SHA-256, sorted."""
    root = Path(root)
    h = hashlib.sha256()
    for f in sorted((q for q in root.rglob("*") if q.is_file()), key=lambda q: q.relative_to(root).as_posix()):
        h.update(f.relative_to(root).as_posix().encode() + b"\0" + sha256_file(f).encode() + b"\n")
    return h.hexdigest()


def cpu_model() -> str:
    """The CPU as Linux names it (``CPU part`` 0xd08 is a Cortex-A72)."""
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return platform.processor() or platform.machine()
    for key in ("model name", "Model", "Hardware"):
        for line in text.splitlines():
            if line.startswith(key):
                return line.split(":", 1)[1].strip()
    parts = {line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith("CPU part")}
    names = {"0xd08": "Cortex-A72", "0xd03": "Cortex-A53", "0xd0c": "Neoverse-N1", "0xd49": "Neoverse-N2",
             "0xd40": "Neoverse-V1", "0xd4f": "Neoverse-V2"}
    return ", ".join(sorted(names.get(p, f"ARM part {p}") for p in parts)) or platform.machine()


# --------------------------------------------------------------------------- release

@dataclass
class Yolo26Release:
    path: Path
    meta: Dict[str, Any]

    @classmethod
    def load(cls, path: str, verify: bool = True) -> "Yolo26Release":
        p = Path(path).expanduser().resolve()
        f = p / "release.json"
        if not f.exists():
            raise NotReadyError(f"{p} is not a YOLO26 release (no release.json); make one with scripts/versal.py export")
        meta = json.loads(f.read_text())
        if meta.get("schema") != RELEASE_SCHEMA:
            raise NotReadyError(f"{f}: schema {meta.get('schema')!r}, expected {RELEASE_SCHEMA!r}")
        rel = cls(p, meta)
        if verify:
            rel.verify()
        return rel

    @property
    def name(self) -> str:
        return str(self.meta.get("name", self.path.name))

    @property
    def class_names(self) -> List[str]:
        return list(self.meta.get("class_names") or [])

    @property
    def imgsz(self) -> Tuple[int, int]:
        inp = self.meta["input"]
        return int(inp["width"]), int(inp["height"])

    def model(self, variant: str) -> Dict[str, Any]:
        models = self.meta.get("models") or {}
        if variant not in models:
            raise NotReadyError(f"release {self.name} has no {variant!r} model (has {sorted(models)})")
        return models[variant]

    def file(self, rel_path: str) -> Path:
        q = (self.path / rel_path).resolve()
        if self.path not in q.parents and q != self.path:
            raise NotReadyError(f"{rel_path} points outside the release")
        return q

    def verify(self) -> None:
        """Every listed file must exist and match its SHA-256."""
        entries = list((self.meta.get("models") or {}).values())
        if self.meta.get("parity"):
            entries.append(self.meta["parity"])
        for e in entries:
            q = self.file(e["file"])
            if not q.exists():
                raise NotReadyError(f"release {self.name}: missing {e['file']}")
            want = e.get("sha256")
            if want and sha256_file(q) != want:
                raise NotReadyError(f"release {self.name}: {e['file']} does not match its recorded SHA-256")

    def input_spec(self) -> InputSpec:
        inp = self.meta["input"]
        roi = inp.get("roi")
        return InputSpec(width=int(inp["width"]), height=int(inp["height"]), channel_order=inp.get("channel_order", "RGB"),
                         layout="HWC", dtype="uint8", resize=inp.get("resize", "letterbox"),
                         pad_value=int(inp.get("pad_value", 114)), roi=tuple(roi) if roi else None)

    def identity(self) -> Dict[str, Any]:
        src = self.meta.get("source") or {}
        return {"release": self.name, "path": str(self.path), "model": self.meta.get("model"),
                "imgsz": list(self.imgsz), "roi": (self.meta["input"].get("roi") or None),
                "weights_sha256": src.get("weights_sha256"),
                "ultralytics": src.get("ultralytics"),
                "models": {k: {"file": v.get("file"), "sha256": v.get("sha256"), "output": v.get("output")}
                           for k, v in (self.meta.get("models") or {}).items()},
                "class_names": self.class_names, "npu": self.meta.get("npu")}


# --------------------------------------------------------------------------- decoding

def to_nchw_float(img_hwc: np.ndarray, scale: float = 1.0 / 255.0) -> np.ndarray:
    """uint8 HxWx3 (model input, already in the release's channel order) -> float32 1x3xHxW."""
    x = np.ascontiguousarray(np.transpose(img_hwc, (2, 0, 1)), dtype=np.float32)
    x *= np.float32(scale)
    return x[None]


def decode_end2end(out: np.ndarray, conf: float, classes: Optional[Sequence[int]] = None) -> np.ndarray:
    a = np.asarray(out, dtype=np.float32).reshape(-1, 6)
    keep = a[:, 4] >= conf
    if classes is not None:
        keep &= np.isin(a[:, 5].astype(np.int64), np.asarray(list(classes), dtype=np.int64))
    a = a[keep]
    return a[np.argsort(-a[:, 4], kind="stable")]


def _iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x0 = np.maximum(box[0], boxes[:, 0])
    y0 = np.maximum(box[1], boxes[:, 1])
    x1 = np.minimum(box[2], boxes[:, 2])
    y1 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter
    return inter / np.maximum(area, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float, max_det: int) -> np.ndarray:
    order = np.argsort(-scores, kind="stable")
    keep: List[int] = []
    while order.size and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        order = rest[_iou_one(boxes[i], boxes[rest]) <= iou]
    return np.asarray(keep, dtype=np.int64)


def decode_raw(out: np.ndarray, conf: float, iou: float = 0.7, max_det: int = 300,
               classes: Optional[Sequence[int]] = None) -> np.ndarray:
    """(1, 4+nc, A) one-to-many output -> (N, 6) rows after class-wise NMS."""
    a = np.asarray(out, dtype=np.float32)
    a = a.reshape(a.shape[-2], a.shape[-1]).T                    # (A, 4+nc)
    cls_scores = a[:, 4:]
    cls = cls_scores.argmax(1)
    score = cls_scores[np.arange(a.shape[0]), cls]
    keep = score >= conf
    if classes is not None:
        keep &= np.isin(cls, np.asarray(list(classes), dtype=np.int64))
    a, cls, score = a[keep], cls[keep], score[keep]
    if a.shape[0] == 0:
        return np.zeros((0, 6), np.float32)
    cx, cy, w, h = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    offset = cls[:, None].astype(np.float32) * 7680.0              # class-wise NMS in one pass
    k = nms(boxes + offset, score, iou, max_det)
    return np.concatenate([boxes[k], score[k, None], cls[k, None].astype(np.float32)], 1)


def decode(fmt: str, outputs: Sequence[np.ndarray], conf: float, iou: float = 0.7, max_det: int = 300,
           classes: Optional[Sequence[int]] = None) -> np.ndarray:
    if fmt == "end2end":
        return decode_end2end(outputs[0], conf, classes)[:max_det]
    if fmt == "raw":
        return decode_raw(outputs[0], conf, iou, max_det, classes)
    raise ValueError(f"unknown output format {fmt!r}")


# --------------------------------------------------------------------------- engines

class OrtEngine:
    """ONNX Runtime session (CPU, or the Vitis AI execution provider when the board has it)."""

    def __init__(self, onnx_path: Path, threads: int = 0, providers: Sequence[str] = ("CPUExecutionProvider",),
                 provider_options: Optional[List[Dict[str, Any]]] = None):
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as exc:
            raise NotReadyError("onnxruntime is not importable on this machine; deploy the board runtime "
                                "(scripts/versal.py runtime + deploy) or pip install onnxruntime") from exc
        self.ort = ort
        avail = ort.get_available_providers()
        missing = [p for p in providers if p not in avail]
        if missing:
            raise NotReadyError(f"ONNX Runtime providers {missing} are not available here (available: {avail})")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        if threads > 0:
            so.intra_op_num_threads = int(threads)
        kwargs: Dict[str, Any] = {"providers": list(providers)}
        if provider_options is not None:
            kwargs["provider_options"] = provider_options
        try:
            self.sess = ort.InferenceSession(str(onnx_path), so, **kwargs)
        except Exception as exc:  # noqa: BLE001 - ONNX Runtime raises its own exception types
            raise NotReadyError(f"ONNX Runtime could not load {onnx_path}: {exc}") from exc
        self.input = self.sess.get_inputs()[0]
        self.output_names = [o.name for o in self.sess.get_outputs()]
        self.threads = int(threads)

    def run(self, x: np.ndarray) -> List[np.ndarray]:
        return self.sess.run(self.output_names, {self.input.name: x})

    def identity(self) -> Dict[str, Any]:
        return {"engine": "onnxruntime", "version": self.ort.__version__, "providers": self.sess.get_providers(),
                "intra_op_threads": self.threads or "default", "input": [self.input.name, list(self.input.shape)],
                "outputs": self.output_names}


class VartEngine:
    """A Vitis AI 6.x NPU snapshot through the VART ML Python API (``import VART``).

    The snapshot fixes its own input layout and type; this class converts the float32 NCHW tensor
    accordingly (NHWC transpose, quantisation with the snapshot's input coefficient) and returns
    float outputs (dequantised with the output coefficients when the snapshot gives integers)."""

    def __init__(self, snapshot_dir: Path, network_name: Optional[str] = None, npu_only: bool = False):
        try:
            import VART  # type: ignore
        except ImportError as exc:
            raise NotReadyError("the VART ML Python API is not importable: this board image has no Vitis AI NPU "
                                "stack (source /etc/vai.sh on an NPU image, see versal/vitis_ai/README.md)") from exc
        if not Path(snapshot_dir).is_dir():
            raise NotReadyError(f"no NPU snapshot at {snapshot_dir}")
        cls = getattr(VART, "Runner", None) or getattr(VART, "VART", None)
        if cls is None:
            raise NotReadyError(f"VART module at {getattr(VART, '__file__', '?')} has neither Runner nor VART")
        kwargs: Dict[str, Any] = {"snapshot_dir": str(snapshot_dir)}
        if network_name:
            kwargs["network_name"] = network_name
        if npu_only:
            kwargs["npu_only"] = True
        self.r = cls(**kwargs)
        self.module = getattr(VART, "__file__", "VART")

        def call(name: str, default: Any) -> Any:
            fn = getattr(self.r, name, None)
            try:
                return fn() if callable(fn) else default
            except Exception:  # noqa: BLE001 - an optional query of an external runtime
                return default

        self.in_formats = call("get_input_shape_formats", None)
        self.in_types = call("get_input_types", None)
        self.in_shapes = call("get_input_shapes", None)
        self.in_coeffs = call("get_input_coeffs", None)
        self.out_coeffs = call("get_output_coeffs", None)

    def _prepare(self, x: np.ndarray) -> np.ndarray:
        fmt = str((self.in_formats or ["NCHW"])[0]).upper()
        if "NHWC" in fmt:
            x = np.ascontiguousarray(np.transpose(x, (0, 2, 3, 1)))
        dt = np.dtype((self.in_types or [np.float32])[0])
        if np.issubdtype(dt, np.integer):
            coeff = float((self.in_coeffs or [1.0])[0])
            info = np.iinfo(dt)
            x = np.clip(np.rint(x * coeff), info.min, info.max).astype(dt)
        return x

    def run(self, x: np.ndarray) -> List[np.ndarray]:
        outs = self.r.execute([self._prepare(x)])
        res = []
        for i, o in enumerate(outs):
            o = np.asarray(o)
            if np.issubdtype(o.dtype, np.integer) and self.out_coeffs:
                o = o.astype(np.float32) / float(self.out_coeffs[i])
            res.append(o.astype(np.float32, copy=False))
        return res

    def identity(self) -> Dict[str, Any]:
        return {"engine": "vart", "module": self.module, "input_formats": self.in_formats,
                "input_types": [str(t) for t in (self.in_types or [])], "input_shapes": self.in_shapes,
                "npu_ip": os.environ.get("NPU_IP")}


# --------------------------------------------------------------------------- runner

@dataclass
class Yolo26Options:
    engine: str = "ort"
    variant: str = ""               # end2end | raw ("" = the release's default)
    threads: int = 0                # ONNX Runtime intra-op threads (0 = one per core)
    conf: float = 0.25
    iou: float = 0.7                # raw output only
    max_det: int = 300
    classes: Optional[List[int]] = None
    snapshot: Optional[str] = None  # vart: snapshot directory (default: the release's npu entry)
    network_name: Optional[str] = None
    verify: bool = True
    extra: Dict[str, Any] = field(default_factory=dict)


class Yolo26Runner(FrameRunner):
    """YOLO26 behind the board service (see the module docstring for the engines)."""

    def __init__(self, release_dir: str, options: Optional[Yolo26Options] = None):
        o = options or Yolo26Options()
        if o.engine not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}")
        self.opts = o
        self.release = Yolo26Release.load(release_dir, verify=o.verify)
        self.input_spec = self.release.input_spec()
        self.scale = float(self.release.meta["input"].get("scale", 1.0 / 255.0))
        if o.engine == "vart":
            npu = self.release.meta.get("npu") or {}
            snap = o.snapshot or (str(self.release.file(npu["snapshot"])) if npu.get("snapshot") else None)
            if not snap:
                raise NotReadyError(f"release {self.release.name} has no NPU snapshot; pass --snapshot or add one "
                                    "(versal/vitis_ai/README.md)")
            if o.verify and not o.snapshot and npu.get("sha256_tree"):
                if not Path(snap).is_dir():
                    raise NotReadyError(f"release {self.release.name}: missing {npu['snapshot']}")
                if tree_sha256(Path(snap)) != npu["sha256_tree"]:
                    raise NotReadyError(f"release {self.release.name}: {npu['snapshot']} does not match its "
                                        "recorded SHA-256")
            self.fmt = npu.get("output", "raw")
            self.engine = VartEngine(Path(snap), o.network_name or npu.get("network_name"))
            precision = str(npu.get("precision") or "INT8").upper()
            self.kind = BackendKind.HARDWARE
            self.model_version = NPU_MODEL_VERSIONS.get(precision, "npu-int8")
        else:
            variant = o.variant or self.release.meta.get("default_model", "end2end")
            m = self.release.model(variant)
            self.fmt = m.get("output", variant)
            if self.fmt not in OUTPUT_FORMATS:
                raise NotReadyError(f"unknown output format {self.fmt!r} in release {self.release.name}")
            providers = ("CPUExecutionProvider",) if o.engine == "ort" else ("VitisAIExecutionProvider",
                                                                               "CPUExecutionProvider")
            popts = None
            if o.engine == "ort-vitisai":
                popts = [dict(o.extra.get("vitisai_options") or {}), {}]
            self.engine = OrtEngine(self.release.file(m["file"]), o.threads, providers, popts)
            if o.engine == "ort":
                self.kind, self.model_version = BackendKind.SOFTWARE, "Dpub"
            else:
                self.kind, self.model_version = BackendKind.HARDWARE, "npu-int8"
        self._cpu = cpu_model()

    def identity(self) -> Dict[str, Any]:
        return {"runner": "yolo26", "kind": self.kind.name, "model_version": self.model_version,
                "engine": self.engine.identity(), "output_format": self.fmt, "release": self.release.identity(),
                "conf": self.opts.conf, "iou": self.opts.iou, "max_det": self.opts.max_det,
                "classes": self.opts.classes, "input_spec": self.input_spec.to_dict(), "machine": platform.machine(),
                "cpu": self._cpu, "where": ("VE2302 AIE-ML (NPU IP)" if self.kind is BackendKind.HARDWARE
                                            else f"processing system ({self._cpu})")}

    def infer(self, model_input: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any], int, int]:
        """One frame: (N, 6) rows in model-input pixels, counters, device start/done (monotonic ns)."""
        t0 = time.monotonic_ns()
        x = to_nchw_float(model_input, self.scale)
        t1 = time.monotonic_ns()
        outs = self.engine.run(x)
        t2 = time.monotonic_ns()
        rows = decode(self.fmt, outs, self.opts.conf, self.opts.iou, self.opts.max_det, self.opts.classes)
        t3 = time.monotonic_ns()
        counters = {"tensor_ms": (t1 - t0) * 1e-6, "engine_ms": (t2 - t1) * 1e-6, "decode_ms": (t3 - t2) * 1e-6,
                    "kept": int(rows.shape[0])}
        return rows, counters, t1, t2

    def run(self, model_input: np.ndarray, frame_id: int) -> RunnerOutput:
        rows, counters, t_start, t_done = self.infer(model_input)
        dets = [Detection(float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(np.clip(r[4], 0.0, 1.0)), int(r[5]))
                for r in rows]
        return RunnerOutput(dets, 0, counters, t_start, t_done)


# --------------------------------------------------------------------------- self-check

def match_detections(a: np.ndarray, b: np.ndarray, iou_min: float = 0.9) -> List[Tuple[int, int, float]]:
    """Greedy one-to-one matches (index in a, index in b, IoU) of same-class rows by score order."""
    used = np.zeros(len(b), dtype=bool)
    out = []
    for i in np.argsort(-a[:, 4], kind="stable") if len(a) else []:
        if not len(b):
            break
        ious = _iou_one(a[i, :4], b[:, :4])
        ious[(b[:, 5] != a[i, 5]) | used] = -1.0
        j = int(np.argmax(ious))
        if ious[j] >= iou_min:
            used[j] = True
            out.append((int(i), j, float(ious[j])))
    return out


def compare_frame(rows: np.ndarray, ref: np.ndarray, conf: float, iou_min: float,
                  margin: float = 0.03) -> Tuple[int, int, float, float]:
    """One frame, two sets of decoded rows: (matched, unmatched, max score diff, max box diff px).

    Rows well above the threshold (score >= conf + margin) on either side must find a partner of
    the same class with IoU >= ``iou_min`` among all rows of the other side; the margin keeps a
    detection that sits on the threshold from counting as a disagreement."""
    strong_a = rows[rows[:, 4] >= conf + margin]
    strong_b = ref[ref[:, 4] >= conf + margin]
    m_ab = match_detections(strong_a, ref, iou_min)
    m_ba = match_detections(strong_b, rows, iou_min)
    miss = (len(strong_a) - len(m_ab)) + (len(strong_b) - len(m_ba))
    score_err = max((abs(float(strong_a[ia, 4] - ref[ib, 4])) for ia, ib, _ in m_ab), default=0.0)
    box_err = max((float(np.abs(strong_a[ia, :4] - ref[ib, :4]).max()) for ia, ib, _ in m_ab), default=0.0)
    return len(m_ab), miss, score_err, box_err


def compare_outputs(fmt: str, expected: np.ndarray, got: np.ndarray, conf: float = 0.25, iou: float = 0.7,
                    max_det: int = 300, iou_min: float = 0.5, margin: float = 0.03) -> Dict[str, Any]:
    """Two stacks of model outputs (frame i in row i), decoded and matched frame by frame."""
    if expected.shape != got.shape:
        raise ValueError(f"output shapes differ: {expected.shape} vs {got.shape}")
    matched = unmatched = ref_n = 0
    score_err = box_err = 0.0
    for i in range(expected.shape[0]):
        ref = decode(fmt, [expected[i:i + 1]], conf, iou, max_det)
        rows = decode(fmt, [got[i:i + 1]], conf, iou, max_det)
        m, miss, se, be = compare_frame(rows, ref, conf, iou_min, margin)
        matched, unmatched = matched + m, unmatched + miss
        ref_n += int((ref[:, 4] >= conf + margin).sum())
        score_err, box_err = max(score_err, se), max(box_err, be)
    return {"frames": int(expected.shape[0]), "reference_detections": ref_n, "matched": matched,
            "unmatched": unmatched, "max_score_diff": score_err, "max_box_diff_px": box_err, "iou_min": iou_min,
            "conf": conf, "identical_to_fp32": bool(np.array_equal(expected, got)),
            "max_abs_output_diff": float(np.abs(expected.astype(np.float64) - got).max()) if expected.size else 0.0}


def self_check(release_dir: str, options: Optional[Yolo26Options] = None, repeats: int = 3,
               margin: float = 0.03) -> Dict[str, Any]:
    """Run the release's parity frames on this machine and compare with the workstation.

    Detections well above the threshold (score >= conf + margin) on either side must be matched
    one to one (same class, IoU >= 0.9); scores are compared on matched pairs.  Timing is the
    engine interval per frame over ``repeats`` passes after one warm-up pass."""
    runner = Yolo26Runner(release_dir, options)
    rel = runner.release
    if not rel.meta.get("parity"):
        raise NotReadyError(f"release {rel.name} has no parity data")
    data = np.load(rel.file(rel.meta["parity"]["file"]))
    inputs = data["inputs"]
    key = f"expected_{runner.fmt}"
    expected = data[key] if key in data.files else None
    conf = runner.opts.conf
    # FP32 on another CPU must agree box for box; an INT8 snapshot is compared, not judged
    strict = runner.kind is not BackendKind.HARDWARE
    iou_min = 0.9 if strict else 0.5
    frames, unmatched, matched, score_err, box_err = [], 0, 0, 0.0, 0.0
    times: List[float] = []
    for i in range(inputs.shape[0]):
        rows, counters, _, _ = runner.infer(inputs[i])
        if expected is not None:
            ref = decode(runner.fmt, [expected[i:i + 1]], conf, runner.opts.iou, runner.opts.max_det,
                         runner.opts.classes)
            m, miss, se, be = compare_frame(rows, ref, conf, iou_min, margin)
            unmatched, matched = unmatched + miss, matched + m
            score_err, box_err = max(score_err, se), max(box_err, be)
            frames.append({"frame": i, "board": int(len(rows)), "workstation": int(len(ref)), "unmatched": miss})
        else:
            frames.append({"frame": i, "board": int(len(rows))})
    for _ in range(max(0, repeats)):
        for i in range(inputs.shape[0]):
            _, counters, t0, t1 = runner.infer(inputs[i])
            times.append((t1 - t0) * 1e-6)
    t = np.asarray(times) if times else np.zeros(1)
    ok: Optional[bool] = (expected is not None and unmatched == 0) if strict else None
    return {"ok": ok, "strict": strict, "release": rel.name, "identity": runner.identity(), "frames": frames,
            "matched": matched, "unmatched": unmatched, "max_score_diff": score_err, "max_box_diff_px": box_err,
            "reference": "workstation ONNX Runtime outputs in parity.npz" if expected is not None else None,
            "engine_ms": {"n": int(len(times)), "mean": float(t.mean()), "p50": float(np.percentile(t, 50)),
                          "p95": float(np.percentile(t, 95)), "min": float(t.min()), "max": float(t.max())}}
