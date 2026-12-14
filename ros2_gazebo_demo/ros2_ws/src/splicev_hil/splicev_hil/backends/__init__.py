"""Detector backends and a factory driven by configuration dictionaries.

=============  ================  =============  =====================================================
name           kind              model version  meaning
=============  ================  =============  =====================================================
mock           MOCK              mock           colour blobs; plumbing only
oracle         ORACLE            oracle         ground-truth-derived; controller bound / harness tests
ultralytics    SOFTWARE          Dpub           native YOLO26-S on the workstation GPU
splice-torch   SOFTWARE          DFP32          SPLICE (deployed arm) in PyTorch, from the checkout
remote         server-reported   server-rep.    the board service (HARDWARE/H on the VE2302)
replay         REPLAY            replay         results of an earlier run, matched by capture stamp
=============  ================  =============  =====================================================
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from .base import Backend


def make_backend(cfg: Dict[str, Any], truth_provider: Optional[Callable] = None) -> Backend:
    """Build a backend from ``{"type": ..., ...options}`` (configs/backends/*.yaml)."""
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind == "mock":
        from .mock_color import MockColorBackend
        return MockColorBackend(**cfg)
    if kind == "oracle":
        from .oracle import OracleBackend
        if truth_provider is None:
            raise ValueError("the oracle backend needs a truth provider")
        return OracleBackend(truth_provider, **cfg)
    if kind == "ultralytics":
        from .ultralytics_yolo import UltralyticsBackend
        return UltralyticsBackend(**cfg)
    if kind == "splice-torch":
        from .splice_torch import SpliceTorchBackend
        return SpliceTorchBackend(**cfg)
    if kind == "remote":
        from .remote import RemoteBackend
        cfg.pop("ssh_target", None)     # where scripts/versal.py starts the service; not a client option
        cfg.pop("release", None)        # the release the file is for (checked against the board's HELLO)
        return RemoteBackend(**cfg)
    if kind == "replay":
        from .replay import ReplayBackend
        return ReplayBackend(**cfg)
    raise ValueError(f"unknown backend type {kind!r}")


__all__ = ["Backend", "make_backend"]
