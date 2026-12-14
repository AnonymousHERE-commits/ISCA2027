"""Native YOLO26-S through Ultralytics on the workstation GPU (model version Dpub).

This is the published-detector baseline of the manuscript's comparison chain (Dpub, the
"YOLO26-S, T4" row of Table 3 runs it through TensorRT FP16).  Ultralytics treats numpy
images as BGR (OpenCV convention), so RGB frames are reordered before ``predict``.
Requires ``pip install ultralytics`` (extra ``dpub``).  The weights are the repository's
(``weights/yolo26/*.pt``, Git LFS, listed in ``weights/manifest.json``): a path with a directory
part is taken from the repository root, an LFS pointer is refused, and the SHA-256 is checked
against the manifest and recorded in the run manifest.  A bare file name (``yolo26s.pt``) lets
Ultralytics download its asset; that file is checked against the manifest entry of the same name.

``nms`` (optional) pins YOLO26's head: ``false`` is the NMS-free one-to-one head, ``true`` the
one-to-many head with NMS; left out, Ultralytics' own default applies, which depends on the
Ultralytics release.  ``scripts/versal.py export`` records which exported head reproduces the
default, and the board runs that head.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..results import BackendKind, Detection, FrameRequest, FrameResult, Status
from .base import Backend


class UltralyticsBackend(Backend):
    kind = BackendKind.SOFTWARE
    name = "ultralytics"

    def __init__(self, weights: str = "yolo26s.pt", device: Optional[str] = None, conf: float = 0.25,
                 imgsz: int = 640, half: bool = False, classes: Optional[Sequence[int]] = None,
                 model_version: str = "Dpub", max_det: int = 300, sha256: Optional[str] = None,
                 nms: Optional[bool] = None):
        from ..weights import resolve, verify
        path = resolve(weights)
        local = len(Path(path).parts) > 1
        info = verify(path, sha256) if local else None     # missing, LFS pointer or wrong bytes: stop here
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("UltralyticsBackend needs `pip install ultralytics`") from exc
        self.weights = weights
        self.model = YOLO(path)
        if info is None:                                    # Ultralytics resolved or downloaded it
            ckpt = getattr(self.model, "ckpt_path", None) or path
            info = verify(ckpt, sha256) if Path(ckpt).is_file() else {}
        self.weights_info = info
        self.device = device
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.half = bool(half)
        self.classes = list(classes) if classes is not None else None
        self.model_version = model_version
        self.max_det = int(max_det)
        self.nms = None if nms is None else bool(nms)
        self.names = dict(getattr(self.model, "names", {}) or {})

    def identity(self) -> Dict[str, Any]:
        import ultralytics  # type: ignore
        info = {"backend": self.name, "kind": self.kind.name, "model_version": self.model_version,
                "weights": self.weights, **self.weights_info,
                "ultralytics": getattr(ultralytics, "__version__", "?"), "device": self.device,
                "conf": self.conf, "imgsz": self.imgsz, "half": self.half, "classes": self.classes,
                "max_det": self.max_det, "nms": self.nms}
        try:
            import torch  # type: ignore
            info["torch"] = torch.__version__
            info["cuda"] = torch.version.cuda
            if torch.cuda.is_available():
                info["gpu"] = torch.cuda.get_device_name(0)
        except ImportError:
            pass
        return info

    def infer(self, req: FrameRequest, timeout_s: Optional[float] = None) -> FrameResult:
        bgr = req.image if req.pixel_format == "bgr8" else np.ascontiguousarray(req.image[..., ::-1])
        t0 = self.now()
        try:
            head = {} if self.nms is None else {"nms": self.nms}
            if self.half:                       # passed only when asked: recent Ultralytics deprecates `half`
                head["half"] = True
            r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf, device=self.device,
                                   classes=self.classes, max_det=self.max_det, verbose=False, **head)[0]
        except Exception as exc:  # noqa: BLE001 - every frame gets a result
            return self._fail(req, Status.BACKEND_ERROR, f"{type(exc).__name__}: {exc}")
        t1 = self.now()
        boxes = r.boxes
        xyxy = boxes.xyxy.cpu().numpy() if len(boxes) else np.zeros((0, 4))
        scores = boxes.conf.cpu().numpy() if len(boxes) else np.zeros(0)
        cls = boxes.cls.cpu().numpy().astype(int) if len(boxes) else np.zeros(0, dtype=int)
        dets = [Detection(*map(float, b), float(np.clip(s, 0, 1)), int(c)) for b, s, c in zip(xyxy, scores, cls)]
        speed = getattr(r, "speed", {}) or {}
        return FrameResult(req.frame_id, req.camera_id, Status.OK, self.kind, self.model_version, req.stamp_sim_ns,
                           dets, {"t_callback_ns": req.t_callback_ns, "t_infer_start_ns": t0, "t_infer_done_ns": t1},
                           0, {"ultralytics_speed_ms": {k: float(v) for k, v in speed.items()}}, "")
