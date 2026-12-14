"""Detector backend interface used by the perception pipeline."""
from __future__ import annotations

import abc
import time
from typing import Any, Dict, Optional

from ..results import BackendKind, FrameRequest, FrameResult, Status


class Backend(abc.ABC):
    """A detector (or a stand-in) behind the perception pipeline.

    ``infer`` must return exactly one ``FrameResult`` for the request and must not raise for
    per-frame failures: those become non-OK statuses.  It may block up to ``timeout_s``.
    """

    kind: BackendKind = BackendKind.MOCK
    model_version: str = "unknown"
    name: str = "backend"

    @abc.abstractmethod
    def identity(self) -> Dict[str, Any]:
        """Everything needed to reproduce the result stream (weights, versions, server...)."""

    @abc.abstractmethod
    def infer(self, req: FrameRequest, timeout_s: Optional[float] = None) -> FrameResult:
        ...

    def close(self) -> None:
        pass

    # helpers ----------------------------------------------------------------
    def _fail(self, req: FrameRequest, status: Status, error: str) -> FrameResult:
        return FrameResult.failure(req, status, self.kind, self.model_version, error)

    @staticmethod
    def now() -> int:
        return time.monotonic_ns()
