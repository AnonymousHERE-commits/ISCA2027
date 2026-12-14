"""Adapters onto the SPLICE-V implementation (PS runtime in Python/XRT, integer reference).

The implementation is the SPLICE-V artifact repository this demonstration folder sits in
(``implementation.shipped``); ``SPLICEV_REPO`` (or ``--splicev-repo``) points at another
checkout instead.  The HIL imports the implementation so that every hardware result is bound to
that tree's commit and manifest hash.

``SpliceVCheckout``     locate the checkout, extend ``sys.path`` the way its PS package does,
                        report commit and manifest identity
``SliceProbe``          the toy vertical slice of gate G07 on the reference, the emulated device
                        or the board, compared at the six P1 boundaries (ids, mask, sources, dV,
                        logits, candidates); a conformance check before/after HIL sessions
``SpliceVFrameRunner``  the full-frame runner (needs ``splicev_ps.frame`` from gate G10, see
                        ``frame_api``); refuses to start without it
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..results import BackendKind, detections_from_array
from .frame_api import FrameRunner, NotReadyError, RunnerOutput
from .preprocess import InputSpec
from ..implementation import shipped

ENV_REPO = "SPLICEV_REPO"
DEFAULT_REPO = shipped(Path(__file__).resolve().parents[5])   # versal/splicev, or the artifact around this checkout


def _git_commit(path: Path) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10, check=True)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        head = path / ".git" / "HEAD"
        try:
            ref = head.read_text().strip()
            if ref.startswith("ref: "):
                return (path / ".git" / ref[5:]).read_text().strip()
            return ref
        except OSError:
            return None


class SpliceVCheckout:
    """A checkout of the SPLICE-V implementation repository."""

    def __init__(self, path: Optional[str] = None):
        p = path or os.environ.get(ENV_REPO) or (str(DEFAULT_REPO) if DEFAULT_REPO.is_dir() else None)
        if not p:
            raise NotReadyError(f"no SPLICE-V checkout: pass --splicev-repo or set {ENV_REPO}")
        self.path = Path(p).expanduser().resolve()
        for sub in ("ps/splicev_ps", "reference/splicev_ref", "generated/py"):
            if not (self.path / sub).exists():
                raise NotReadyError(f"{self.path} is not a SPLICE-V checkout (missing {sub})")
        self._gen = None

    def activate(self) -> None:
        """Make ``splicev_ps``, ``splicev_ref`` and ``splicev_gen`` importable."""
        for sub in ("ps", "reference", "generated/py"):
            s = str(self.path / sub)
            if s not in sys.path:
                sys.path.insert(0, s)

    @property
    def gen(self):
        if self._gen is None:
            self.activate()
            import splicev_gen  # type: ignore
            self._gen = splicev_gen
        return self._gen

    def identity(self) -> Dict[str, Any]:
        g = self.gen
        return {"path": str(self.path), "commit": _git_commit(self.path),
                "manifest_id": getattr(g, "MANIFEST_ID", None), "manifest_profile": getattr(g, "PROFILE", None),
                "manifest_sha256": getattr(g, "MANIFEST_SHA256", None),
                "deployable": bool(getattr(g, "DEPLOYABLE", False))}


def _digest(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.int64)).tobytes()).hexdigest()[:16]


class SliceProbe:
    """Run the G07 toy vertical slice and compare it with the integer reference.

    Backends: ``reference`` (integer reference only), ``emulated`` (the PS board code on the
    implementation's emulated device), ``board`` (XRT on the VE2302; needs a slice release).
    Only ``board`` produces board evidence; the others check orchestration and arithmetic.
    The slice uses a synthetic scene: it validates arithmetic, protocol and integration,
    not detection quality (implementation docs/STATUS.md)."""

    def __init__(self, checkout: SpliceVCheckout, backend: str = "reference", release_json: Optional[str] = None,
                 xclbin: Optional[str] = None, graph_mode: Optional[str] = None, timeout_ms: int = 5000):
        if backend not in ("reference", "emulated", "board"):
            raise ValueError("backend must be reference, emulated or board")
        self.co = checkout
        self.backend_name = backend
        self.release_json = release_json
        self.xclbin = xclbin
        self.graph_mode = graph_mode
        self.timeout_ms = timeout_ms
        self.co.activate()
        self._dev = None
        self._be = None

    def _backend(self):
        if self._be is not None:
            return self._be
        from splicev_ps.slice_runner import BoardBackend, RefBackend  # type: ignore
        from splicev_ps.workers import load_workers_json  # type: ignore
        rel = {}
        if self.release_json:
            import json
            rel = json.loads(Path(self.release_json).read_text())
        workers = rel.get("aie", {}).get("workers") or load_workers_json(None)
        if self.backend_name == "reference":
            self._be = RefBackend([int(w["mask"]) for w in workers])
        elif self.backend_name == "emulated":
            from splicev_ps.fakexrt import FakeDevice  # type: ignore
            self._dev = FakeDevice([int(w["mask"]) for w in workers])
            self._be = BoardBackend(self._dev, workers, timeout_ms=self.timeout_ms)
        else:
            from splicev_ps.xrtcompat import Device  # type: ignore
            xb = self.xclbin or rel.get("xclbin")
            if not xb:
                raise NotReadyError("board slice probe needs --xclbin or a release.json naming one")
            p = Path(xb)
            if not p.is_absolute() and self.release_json:
                p = Path(self.release_json).parent / p
            self._dev = Device(p)
            name = rel.get("aie", {}).get("graph", "g")
            mode = self.graph_mode or ("autostart" if rel.get("aie", {}).get("autostart") else "auto")
            self._dev.graph.open(name, mode)
            self._dev.graph.run(0)
            self._be = BoardBackend(self._dev, workers, timeout_ms=self.timeout_ms)
        return self._be

    def run(self, seeds: Sequence[int] = (0,), frame_id_base: int = 1) -> Dict[str, Any]:
        from splicev_ps.slice_runner import compare, run_slice  # type: ignore
        from splicev_ref import toy  # type: ignore
        be = self._backend()
        frames = []
        t0 = time.perf_counter()
        for i, seed in enumerate(seeds):
            want = toy.run(toy.make_scene(int(seed)))
            ts = time.perf_counter()
            got = run_slice(toy.make_scene(int(seed)), be, frame_id=frame_id_base + i)
            te = time.perf_counter()
            c = compare(got, want)
            frames.append({"seed": int(seed), "fragments": int(got["F"]), "candidates": int(len(got["candidates"])),
                           "elapsed_s": te - ts, "pass": bool(c["all_zero_mismatch"]),
                           "boundaries": {k: {"mismatches": v["mismatches"], "first_mismatch": v["first_mismatch"],
                                              "sha16": _digest(got["boundaries"][k])}
                                          for k, v in c.items() if isinstance(v, dict)}})
        return {"kind": "slice", "backend": self.backend_name, "pass": all(f["pass"] for f in frames),
                "frames": frames, "elapsed_s": time.perf_counter() - t0, "checkout": self.co.identity(),
                "provenance": "M" if self.backend_name == "board" else "S",
                "note": "toy vertical slice (G07): arithmetic/protocol conformance, not detection quality"}

    def close(self) -> None:
        if self._dev is not None and hasattr(self._dev, "graph") and self.backend_name == "board":
            try:
                self._dev.graph.end()
                self._dev.graph.close()
            except Exception:  # noqa: BLE001 - best-effort teardown
                pass


class SpliceVFrameRunner(FrameRunner):
    """The SPLICE-V detector executed on the VE2302 (model version H)."""

    kind = BackendKind.HARDWARE
    model_version = "H"

    def __init__(self, checkout: SpliceVCheckout, release_json: str, graph_mode: str = "auto",
                 timeout_ms: int = 1000, require_deployable: bool = True, native: bool = False):
        checkout.activate()
        try:
            from splicev_ps import frame as svframe  # type: ignore
        except ImportError as exc:
            raise NotReadyError(
                "the SPLICE-V checkout has no full-frame runtime (splicev_ps.frame, gate G10). "
                "The board service cannot label results HARDWARE until it exists; use --runner mock "
                f"for transport studies. ({exc})") from None
        if not Path(release_json).exists():
            raise NotReadyError(f"release file not found: {release_json}")
        self.checkout = checkout
        self.session = svframe.FrameSession(release_json, graph_mode=graph_mode, timeout_ms=timeout_ms)
        ident = dict(getattr(self.session, "identity", {}) or {})
        if require_deployable and not ident.get("deployable", False):
            self.session.close()
            raise NotReadyError("the loaded release is not deployable (manifest 'deployable': false); "
                                "pass --allow-nondeployable only for bring-up runs")
        self.input_spec = InputSpec.from_dict(dict(self.session.input_spec))
        self.class_names = list(getattr(self.session, "class_names", []) or [])
        self._ident = ident
        # The native YOLO26-S release on the same array is a separate comparator (Table 3).
        self.model_version = "native-int8" if native else "H"

    def identity(self) -> Dict[str, Any]:
        return {"runner": "splicev-frame", "kind": self.kind.name, "model_version": self.model_version,
                "release": self._ident, "checkout": self.checkout.identity(),
                "input_spec": self.input_spec.to_dict(), "class_names": self.class_names}

    def run(self, model_input: np.ndarray, frame_id: int) -> RunnerOutput:
        out = self.session.submit(model_input, int(frame_id))
        cand = np.asarray(out.candidates, dtype=np.float64).reshape(-1, 6)
        q15 = getattr(out, "score_q15", None)
        dets = detections_from_array(cand, None if q15 is None else np.asarray(q15, dtype=np.int64))
        return RunnerOutput(dets, int(getattr(out, "device_cycles", 0) or 0), dict(getattr(out, "counters", {}) or {}),
                            int(out.t_issue_ns), int(out.t_done_ns))

    def probe(self, request: Dict[str, Any]) -> Dict[str, Any]:
        fn = getattr(self.session, "probe", None)
        if fn is None:
            return super().probe(request)
        return fn(request)

    def close(self) -> None:
        self.session.close()
