"""Ground-truth-driven synthetic detector (controller upper bound and harness testing).

The oracle reads the frame's truth boxes and emits each object with a probability that falls
with occlusion and distance, adds box noise and optional false positives, and can emulate a
service interval.  Results are labelled ``BackendKind.ORACLE`` / model ``oracle`` and never
enter a detector comparison.  Uses:

* an upper bound for the fixed controller (perfect or near-perfect perception);
* end-to-end checks of the experiment harness (events, metrics, statistics);
* simulation-based power analysis in ``sim.kinematic`` with *illustrative* profiles.

Randomness is a pure function of (seed, camera, capture stamp, instance), so repeated runs
and paired comparators see identical draws.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ..groundtruth import TruthBox
from ..results import BackendKind, Detection, FrameRequest, FrameResult, Status
from .base import Backend

TruthProvider = Callable[[int, int], Optional[List[TruthBox]]]


@dataclass
class OracleProfile:
    """p(detect) = sigmoid(a + b_vis * visible_ratio + c_logh * log(visible_height / 32))."""

    name: str = "perfect"
    a: float = 50.0
    b_vis: float = 0.0
    c_logh: float = 0.0
    min_visible_px: float = 10.0
    min_visible_ratio: float = 0.1
    box_sigma_frac: float = 0.0
    score_mean: float = 0.9
    score_spread: float = 0.05
    fp_per_frame: float = 0.0
    report: str = "visible"            # box extent reported: "visible" or "full"
    service_ms: float = 0.0            # emulated service interval (mean)
    service_jitter_ms: float = 0.0

    def p_detect(self, visible_ratio: float, visible_height: float) -> float:
        if visible_height < self.min_visible_px or visible_ratio < self.min_visible_ratio:
            return 0.0
        z = self.a + self.b_vis * visible_ratio + self.c_logh * math.log(max(visible_height, 1e-3) / 32.0)
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))


# Illustrative profiles for harness tests and power analysis.  They are NOT estimates of
# YOLO26-S or SPLICE-V behaviour on rendered scenes; Phase 3 measures those.
PROFILES: Dict[str, OracleProfile] = {
    "perfect": OracleProfile(),
    "occlusion-sensitive": OracleProfile("occlusion-sensitive", a=-4.5, b_vis=9.0, c_logh=1.2, min_visible_px=6.0,
                                         min_visible_ratio=0.0, box_sigma_frac=0.04, score_mean=0.75,
                                         score_spread=0.12, fp_per_frame=0.02),
    "occlusion-robust": OracleProfile("occlusion-robust", a=-3.2, b_vis=8.0, c_logh=1.2, min_visible_px=6.0,
                                      min_visible_ratio=0.0, box_sigma_frac=0.04, score_mean=0.78, score_spread=0.12,
                                      fp_per_frame=0.02),
}


class OracleBackend(Backend):
    kind = BackendKind.ORACLE
    model_version = "oracle"
    name = "oracle"

    def __init__(self, truth: TruthProvider, profile: OracleProfile | str = "perfect", seed: int = 0,
                 emulate_wallclock: bool = False, image_size=(640, 640)):
        self.truth = truth
        self.profile = PROFILES[profile] if isinstance(profile, str) else profile
        self.seed = int(seed)
        self.emulate_wallclock = bool(emulate_wallclock)
        self.image_size = image_size

    def identity(self) -> Dict[str, Any]:
        return {"backend": self.name, "kind": self.kind.name, "model_version": self.model_version,
                "profile": asdict(self.profile), "seed": self.seed, "emulate_wallclock": self.emulate_wallclock,
                "note": "synthetic detector derived from ground truth; not a detector result"}

    def _rng(self, camera_id: int, stamp: int, salt: int = 0) -> np.random.Generator:
        return np.random.default_rng([self.seed, int(camera_id), stamp & 0xFFFFFFFF, (stamp >> 32) & 0xFFFFFFFF, salt])

    def service_ms(self, camera_id: int, stamp: int) -> float:
        p = self.profile
        if p.service_ms <= 0:
            return 0.0
        if p.service_jitter_ms <= 0:
            return p.service_ms
        r = self._rng(camera_id, stamp, 7)
        return float(max(0.0, r.normal(p.service_ms, p.service_jitter_ms)))

    def detect(self, truth: List[TruthBox], camera_id: int, stamp: int) -> List[Detection]:
        p = self.profile
        w, h = self.image_size
        dets: List[Detection] = []
        for k, t in enumerate(sorted(truth, key=lambda x: x.instance)):
            if t.visible is None or t.ignore:
                continue
            r = self._rng(camera_id, stamp, 1000 + _stable_id(t.instance))
            if r.random() >= p.p_detect(t.visible_ratio, t.visible_height):
                continue
            b = np.array(t.visible if p.report == "visible" else t.full, dtype=np.float64)
            if p.box_sigma_frac > 0:
                bw, bh = b[2] - b[0], b[3] - b[1]
                b += r.normal(0.0, p.box_sigma_frac, 4) * np.array([bw, bh, bw, bh])
            b = np.clip(b, [0, 0, 0, 0], [w, h, w, h])
            if b[2] - b[0] < 1 or b[3] - b[1] < 1:
                continue
            score = float(np.clip(r.normal(p.score_mean, p.score_spread), 0.05, 0.999))
            dets.append(Detection(b[0], b[1], b[2], b[3], score, t.class_id))
        if p.fp_per_frame > 0:
            r = self._rng(camera_id, stamp, 99)
            for _ in range(int(r.poisson(p.fp_per_frame))):
                bw, bh = r.uniform(8, 60), r.uniform(16, 120)
                x0, y0 = r.uniform(0, w - bw), r.uniform(0, h - bh)
                dets.append(Detection(x0, y0, x0 + bw, y0 + bh, float(r.uniform(0.25, 0.6)), 0))
        return dets

    def infer(self, req: FrameRequest, timeout_s: Optional[float] = None) -> FrameResult:
        # Waiting for the frame's truth (rendered after the image) is harness time, not
        # detector time: the inference interval starts once the truth is available.
        truth = self.truth(req.camera_id, req.stamp_sim_ns)
        if truth is None:
            return self._fail(req, Status.NOT_READY, f"no truth for stamp {req.stamp_sim_ns}")
        t0 = self.now()
        dets = self.detect(truth, req.camera_id, req.stamp_sim_ns)
        svc = self.service_ms(req.camera_id, req.stamp_sim_ns)
        if self.emulate_wallclock and svc > 0:
            remaining = t0 + int(svc * 1e6) - self.now()
            if remaining > 0:
                time.sleep(remaining * 1e-9)
        t1 = self.now()
        return FrameResult(req.frame_id, req.camera_id, Status.OK, self.kind, self.model_version, req.stamp_sim_ns,
                           dets, {"t_callback_ns": req.t_callback_ns, "t_infer_start_ns": t0, "t_infer_done_ns": t1},
                           0, {"truth_objects": len(truth), "service_ms_model": svc}, "")


def _stable_id(name: str) -> int:
    """Deterministic small integer for an instance name (Python's str hash is salted)."""
    h = 2166136261
    for ch in name.encode("utf-8"):
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h
