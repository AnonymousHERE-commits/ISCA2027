"""SPLICE in PyTorch on the workstation GPU (model version DFP32), from the SPLICE-V checkout.

Loads a checkpoint written by the implementation's ``detector/splice_det`` package
(``engine.load_model``) and runs the deployed readout arm with the objectness gate
(p = sigma(l) gamma, Eq. (6)).  The frame's regime variables (fragment count F, linkage rounds,
budget exits, caps, skippable-block shares) are returned as counters, so the vehicle trace
carries the same quantities the manuscript reports for COCO and CrowdHuman (Table 5 regime,
Sec. 4).  Requires torch, ultralytics and an image-trained checkpoint.

Paths may be relative to the repository root (``checkpoint: weights/splice/<file>.pt``) or start
with ``~``; without ``splicev_repo`` the implementation is ``$SPLICEV_REPO``, else the artifact
repository this folder sits in (``implementation.find``).
The checkpoint names the YOLO26 file its architecture comes from, as a path on the machine that
trained it; ``base_weights`` names it on this computer, and without it the file of the same name
under weights/yolo26/ is used.  ``device: auto`` takes the GPU when there is one.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from ..results import BackendKind, Detection, FrameRequest, FrameResult, Status
from .base import Backend


class SpliceTorchBackend(Backend):
    kind = BackendKind.SOFTWARE
    model_version = "DFP32"
    name = "splice-torch"

    def __init__(self, splicev_repo: Optional[str] = None, checkpoint: str = "", device: str = "cuda:0",
                 conf: float = 0.25, gate: bool = True, imgsz: int = 640, theta: float = 0.25, max_det: int = 300,
                 sha256: Optional[str] = None, base_weights: Optional[str] = None):
        from ..weights import repo_root, resolve, verify
        from ..weights_inspect import base_weights_for
        from ..implementation import locate
        repo = locate(splicev_repo)
        if repo is None:
            raise RuntimeError("no SPLICE-V implementation: set splicev_repo or SPLICEV_REPO")
        det = repo / "detector"
        if not (det / "splice_det").exists():
            raise RuntimeError(f"{repo} has no detector/splice_det package")
        path = resolve(checkpoint)              # weights/splice/<file>.pt from the repository root, ~ expanded
        if not Path(path).exists():
            raise RuntimeError(f"checkpoint not found: {checkpoint} (image training is gate G04 of the "
                               "implementation; the synthetic-scene export is not a detector)")
        self.weights_info = verify(path, sha256)   # LFS pointer or bytes other than the manifest's: stop here
        if str(det) not in sys.path:
            sys.path.insert(0, str(det))
        import torch  # type: ignore
        from splice_det import engine  # type: ignore
        self.torch = torch
        self.engine = engine
        if str(device) == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if base_weights is None:                # the checkpoint's own path, else weights/yolo26/<its name>
            recorded = (torch.load(path, map_location="cpu", weights_only=False) or {}).get("weights")
            base_weights = base_weights_for(recorded, repo_root() or Path.cwd())
        base = resolve(base_weights)
        if len(Path(base).parts) > 1:
            verify(base)                        # a pulled file, not an LFS pointer
        self.base_weights = base_weights
        self.model, ck = engine.load_model(path, self.device, link_workers=0, imgsz=imgsz, weights=base)
        self.model.eval()
        self.checkpoint = str(checkpoint)
        self.meta = {k: ck.get(k) for k in ("cfg", "nc", "weights", "epoch", "final") if k in ck}
        self.conf = float(conf)
        self.gate = bool(gate)
        self.imgsz = int(imgsz)
        self.theta = float(theta)
        self.max_det = int(max_det)
        self.repo = str(repo)

    def identity(self) -> Dict[str, Any]:
        return {"backend": self.name, "kind": self.kind.name, "model_version": self.model_version,
                "splicev_repo": self.repo, "checkpoint": self.checkpoint, **self.weights_info,
                "base_weights": self.base_weights,
                "meta": self.meta, "gate": self.gate,
                "conf": self.conf, "imgsz": self.imgsz, "torch": self.torch.__version__, "device": str(self.device)}

    def infer(self, req: FrameRequest, timeout_s: Optional[float] = None) -> FrameResult:
        torch = self.torch
        rgb = req.rgb()
        if rgb.shape[:2] != (self.imgsz, self.imgsz):
            return self._fail(req, Status.REJECTED_FORMAT, f"expected {self.imgsz}x{self.imgsz} frames "
                                                           "(render the camera at the detector size)")
        t0 = self.now()
        try:
            x = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device).permute(2, 0, 1)[None].float() / 255.0
            with torch.no_grad():
                y, nk = self.model(x, gate=self.gate)
            if y.ndim == 3 and y.shape[-1] == 6:          # end-to-end head: (1, max_det, 6)
                pred = y[0][y[0][:, 4] > self.conf]
            else:                                          # (1, 4 + nc, A): NMS
                pred = self.engine._nms()(y, self.conf, 0.7, max_det=self.max_det)[0]
            pred = pred.detach().float().cpu().numpy()
            stats = self.engine.frame_statistics(nk, self.theta)[0] if nk.get("frag") else {}
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001 - every frame gets a result
            return self._fail(req, Status.BACKEND_ERROR, f"{type(exc).__name__}: {exc}")
        t1 = self.now()
        dets = [Detection(*map(float, p[:4]), float(np.clip(p[4], 0, 1)), int(p[5])) for p in pred]
        return FrameResult(req.frame_id, req.camera_id, Status.OK, self.kind, self.model_version, req.stamp_sim_ns,
                           dets, {"t_callback_ns": req.t_callback_ns, "t_infer_start_ns": t0, "t_infer_done_ns": t1},
                           0, {"regime": stats}, "")
