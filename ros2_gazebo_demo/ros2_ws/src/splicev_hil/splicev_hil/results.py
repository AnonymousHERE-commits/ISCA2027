"""Data model shared by the board service, the perception pipeline and the evaluation.

The model keeps three distinctions that the experiment depends on:

1. **Status before content.**  A successful inference with zero detections (``Status.OK``,
   empty list) is evidence that nothing was found.  A drop, timeout, disconnection or
   backend error is *absence of evidence*; the controller must never read it as an empty
   road.
2. **Backend identity.**  Every result names the kind of producer (mock, oracle, software,
   hardware, replay) and the model version of the SPLICE-V comparison chain
   (Dpub, DFP32, Db, M, H; manuscript Sec. 4 and the implementation's roadmap 2.1).  A mock or
   oracle result can never be mistaken for a detector result.
3. **Clock domains.**  Times are integer nanoseconds and every field says which clock it
   belongs to: ``sim`` (Gazebo simulation time), ``host`` (workstation ``time.monotonic_ns``)
   or ``dev`` (board ``time.monotonic_ns``).  Cross-clock differences require
   :mod:`splicev_hil.clocksync`.
"""
from __future__ import annotations

import enum
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


class Status(enum.IntEnum):
    """Outcome of one offered frame.  Values are part of the wire protocol."""

    OK = 0                 # inference completed; detections (possibly none) are valid
    DROPPED_BUSY = 1       # replaced by a newer frame of the same camera before service began
    DROPPED_STALE = 2      # waited longer than its admission budget before service began
    REJECTED_FORMAT = 3    # wrong size, pixel format or payload
    BACKEND_ERROR = 4      # the runner raised or reported a device/protocol error
    TIMEOUT = 5            # client side: no result within the bound
    DISCONNECTED = 6       # client side: transport lost while the frame was in flight
    NOT_READY = 7          # backend not initialised (e.g. hardware runtime not connected)

    @property
    def is_observation(self) -> bool:
        return self is Status.OK

    @property
    def is_drop(self) -> bool:
        return self in (Status.DROPPED_BUSY, Status.DROPPED_STALE)

    @property
    def is_fault(self) -> bool:
        return self in (Status.REJECTED_FORMAT, Status.BACKEND_ERROR, Status.TIMEOUT,
                        Status.DISCONNECTED, Status.NOT_READY)


class BackendKind(enum.IntEnum):
    """Producer class of a result.  Values are part of the wire protocol."""

    MOCK = 0       # plumbing test detector (e.g. colour blobs); never a detection claim
    ORACLE = 1     # ground-truth-derived synthetic detector; controller upper bound only
    SOFTWARE = 2   # a real detector on a CPU/GPU (Dpub, DFP32, Db or M), the board's A72 cores included
    HARDWARE = 3   # the detector executed on the VE2302's AIE-ML/PL (H, native-int8, npu-int8/-bf16/-mixed)
    REPLAY = 4     # results replayed from a recorded trace


# Model versions of the SPLICE-V comparison chain plus labels for non-detectors.
#   Dpub   published detector (native YOLO26-S)
#   DFP32  a SPLICE readout arm in float32
#   Db     DFP32 with the bounded algorithms (budgets, caps, screened QP)
#   M      the integer-manifest model (integer reference)
#   H      M executed on the VE2302 (bit-identical to M at the six boundaries)
MODEL_VERSIONS = ("Dpub", "DFP32", "Db", "M", "H", "native-int8", "npu-int8", "npu-bf16", "npu-mixed", "mock", "oracle",
                  "replay", "unknown")

PIXEL_FORMATS = {"rgb8": 1, "bgr8": 2}
PIXEL_FORMAT_NAMES = {v: k for k, v in PIXEL_FORMATS.items()}

# COCO class ids used by the controller (0-based, Ultralytics convention).
COCO_PERSON = 0
COCO_BICYCLE = 1
COCO_CAR = 2
COCO_MOTORCYCLE = 3
COCO_BUS = 5
COCO_TRUCK = 7


@dataclass
class Detection:
    """One axis-aligned detection in pixel coordinates of the camera image (x right, y down).

    ``score`` is in [0, 1].  Hardware results also carry ``score_q15``, the class score code
    p = floor(sigma(l) * gamma) in Q0.15 of the manuscript's Eq. (6); software results leave it
    ``None``.
    """

    x0: float
    y0: float
    x1: float
    y1: float
    score: float
    class_id: int
    score_q15: Optional[int] = None

    def __post_init__(self) -> None:
        for name in ("x0", "y0", "x1", "y1", "score"):
            v = float(getattr(self, name))
            if not math.isfinite(v):
                raise ValueError(f"detection field {name} is not finite: {v}")
            setattr(self, name, v)
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(f"degenerate box ({self.x0}, {self.y0}, {self.x1}, {self.y1})")
        if not (0.0 <= self.score <= 1.0):
            raise ValueError(f"score {self.score} outside [0, 1]")
        self.class_id = int(self.class_id)
        if self.class_id < 0 or self.class_id > 0xFFFF:
            raise ValueError(f"class id {self.class_id} outside u16")
        if self.score_q15 is not None:
            self.score_q15 = int(self.score_q15)
            if not (0 <= self.score_q15 < (1 << 15)):
                raise ValueError(f"score_q15 {self.score_q15} outside [0, 2^15)")

    @property
    def box(self) -> np.ndarray:
        return np.array([self.x0, self.y0, self.x1, self.y1], dtype=np.float64)

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def bottom_center(self) -> tuple:
        return (0.5 * (self.x0 + self.x1), self.y1)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d["score_q15"] is None:
            d.pop("score_q15")
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Detection":
        return cls(d["x0"], d["y0"], d["x1"], d["y1"], d["score"], d["class_id"], d.get("score_q15"))


@dataclass
class FrameRequest:
    """A camera frame offered to a backend.

    ``stamp_sim_ns`` is the capture time on the simulation clock (the image header stamp);
    ``t_callback_ns`` is the workstation monotonic time at which the frame callback ran.
    """

    frame_id: int
    camera_id: int
    stamp_sim_ns: int
    image: np.ndarray
    pixel_format: str = "rgb8"
    t_callback_ns: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        img = self.image
        if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("FrameRequest.image must be a uint8 HxWx3 array")
        if self.pixel_format not in PIXEL_FORMATS:
            raise ValueError(f"unsupported pixel format {self.pixel_format!r}")
        if not (0 <= int(self.camera_id) <= 0xFFFF):
            raise ValueError("camera_id must fit u16")
        self.frame_id = int(self.frame_id)
        self.camera_id = int(self.camera_id)
        self.stamp_sim_ns = int(self.stamp_sim_ns)
        self.t_callback_ns = int(self.t_callback_ns)

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    def rgb(self) -> np.ndarray:
        """The image in RGB channel order (a view when already RGB)."""
        return self.image if self.pixel_format == "rgb8" else self.image[..., ::-1]


# Names of the timing fields carried by a result.  The prefix names the clock domain.
HOST_TIME_FIELDS = (
    "t_callback_ns",      # host: camera callback entered the pipeline
    "t_dispatch_ns",      # host: the frame left the admission slot (service began)
    "t_send_start_ns",    # host: FRAME message started (remote backends)
    "t_send_done_ns",     # host: last byte handed to the socket (remote backends)
    "t_infer_start_ns",   # host: local inference started (software backends on the workstation)
    "t_infer_done_ns",    # host: local inference finished
    "t_result_ns",        # host: result available to the pipeline
    "t_publish_ns",       # host: detections published (filled by the ROS node)
)
DEV_TIME_FIELDS = (
    "t_recv_start_ns",    # dev: first byte of the frame message read
    "t_recv_done_ns",     # dev: whole frame received and validated
    "t_queue_done_ns",    # dev: frame taken from the admission slot by the worker
    "t_pre_done_ns",      # dev: preprocessing finished (input in DDR, model format)
    "t_dev_start_ns",     # dev: runtime submission (first issue to the device)
    "t_dev_done_ns",      # dev: decoded candidates available in DDR
    "t_post_done_ns",     # dev: candidates converted to detections
    "t_send_ns",          # dev: result message started
)


@dataclass
class FrameResult:
    """Outcome of one offered frame (one per FrameRequest, always)."""

    frame_id: int
    camera_id: int
    status: Status
    backend_kind: BackendKind
    model_version: str = "unknown"
    stamp_sim_ns: int = 0
    detections: List[Detection] = field(default_factory=list)
    times: Dict[str, int] = field(default_factory=dict)
    device_cycles: int = 0
    counters: Dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def __post_init__(self) -> None:
        self.status = Status(int(self.status))
        self.backend_kind = BackendKind(int(self.backend_kind))
        if self.model_version not in MODEL_VERSIONS:
            raise ValueError(f"unknown model version {self.model_version!r}; use one of {MODEL_VERSIONS}")
        if self.status is not Status.OK and self.detections:
            raise ValueError("only an OK result may carry detections")

    # ---------------------------------------------------------------- derived quantities
    @property
    def is_observation(self) -> bool:
        return self.status.is_observation

    def interval_ms(self, start: str, end: str) -> Optional[float]:
        """Difference of two timing fields of the same clock domain, in ms."""
        a, b = self.times.get(start), self.times.get(end)
        if a is None or b is None or a == 0 or b == 0:
            return None
        if (start in HOST_TIME_FIELDS) != (end in HOST_TIME_FIELDS):
            raise ValueError(f"{start} and {end} belong to different clock domains")
        return (b - a) * 1e-6

    def host_latency_ms(self) -> Optional[float]:
        """Callback-to-result interval on the workstation clock.

        This excludes Gazebo rendering and the ROS delivery before the callback; it is not a
        sensor-to-command latency (docs/05_measurement_boundaries.md)."""
        return self.interval_ms("t_callback_ns", "t_result_ns")

    def device_service_ms(self) -> Optional[float]:
        """Device-side execution interval: first issue -> decoded candidates (paper boundary)."""
        return self.interval_ms("t_dev_start_ns", "t_dev_done_ns")

    def board_response_ms(self) -> Optional[float]:
        """Board response latency: frame fully received -> result started (includes queueing,
        preprocessing, execution and postprocessing on the board)."""
        return self.interval_ms("t_recv_done_ns", "t_send_ns")

    # ---------------------------------------------------------------- serialisation
    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "camera_id": self.camera_id,
            "status": self.status.name,
            "backend_kind": self.backend_kind.name,
            "model_version": self.model_version,
            "stamp_sim_ns": self.stamp_sim_ns,
            "detections": [d.to_dict() for d in self.detections],
            "times": dict(self.times),
            "device_cycles": self.device_cycles,
            "counters": self.counters,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FrameResult":
        status = d["status"]
        kind = d["backend_kind"]
        return cls(
            frame_id=int(d["frame_id"]),
            camera_id=int(d["camera_id"]),
            status=Status[status] if isinstance(status, str) else Status(int(status)),
            backend_kind=BackendKind[kind] if isinstance(kind, str) else BackendKind(int(kind)),
            model_version=d.get("model_version", "unknown"),
            stamp_sim_ns=int(d.get("stamp_sim_ns", 0)),
            detections=[Detection.from_dict(x) for x in d.get("detections", [])],
            times={k: int(v) for k, v in d.get("times", {}).items()},
            device_cycles=int(d.get("device_cycles", 0)),
            counters=d.get("counters", {}) or {},
            error=d.get("error", ""),
        )

    @classmethod
    def failure(cls, req: FrameRequest, status: Status, kind: BackendKind, model_version: str,
                error: str = "", times: Optional[Dict[str, int]] = None) -> "FrameResult":
        if status is Status.OK:
            raise ValueError("failure() needs a non-OK status")
        t = {"t_callback_ns": req.t_callback_ns}
        if times:
            t.update(times)
        return cls(req.frame_id, req.camera_id, status, kind, model_version, req.stamp_sim_ns, [], t, 0, {}, error)


def detections_to_array(dets: Sequence[Detection]) -> np.ndarray:
    """(N, 6) float64 [x0, y0, x1, y1, score, class]."""
    if not dets:
        return np.zeros((0, 6), dtype=np.float64)
    return np.array([[d.x0, d.y0, d.x1, d.y1, d.score, d.class_id] for d in dets], dtype=np.float64)


def detections_from_array(arr: np.ndarray, score_q15: Optional[Sequence[int]] = None) -> List[Detection]:
    arr = np.asarray(arr, dtype=np.float64).reshape(-1, 6)
    out = []
    for i, row in enumerate(arr):
        q = None if score_q15 is None else int(score_q15[i])
        out.append(Detection(row[0], row[1], row[2], row[3], float(np.clip(row[4], 0.0, 1.0)), int(row[5]), q))
    return out
