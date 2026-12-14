import json
import threading
import time

import numpy as np
import pytest

from conftest import red_frame
from splicev_hil.backends import make_backend
from splicev_hil.backends.base import Backend
from splicev_hil.backends.oracle import OracleBackend, OracleProfile
from splicev_hil.backends.replay import ReplayBackend
from splicev_hil.groundtruth import TruthBox
from splicev_hil.pipeline import PerceptionPipeline
from splicev_hil.results import BackendKind, FrameRequest, FrameResult, Status


def _req(fid, cam=0, stamp=None):
    return FrameRequest(fid, cam, stamp if stamp is not None else fid * 33_333_333, red_frame([(10, 10, 50, 90)]), "rgb8")


def test_mock_backend_labels_itself():
    be = make_backend({"type": "mock"})
    r = be.infer(_req(1))
    assert r.status is Status.OK and r.backend_kind is BackendKind.MOCK and r.model_version == "mock"
    assert len(r.detections) == 1


def test_oracle_is_deterministic_and_respects_visibility():
    truth = [TruthBox("p", 0, (100, 100, 140, 220), (100, 100, 140, 220)),
             TruthBox("hidden", 0, (300, 100, 340, 220), None)]
    be = OracleBackend(lambda c, s: truth, "perfect", seed=3)
    a = be.infer(_req(1, stamp=5))
    b = be.infer(_req(2, stamp=5))
    assert [d.box.tolist() for d in a.detections] == [d.box.tolist() for d in b.detections]
    assert len(a.detections) == 1 and a.backend_kind is BackendKind.ORACLE
    nt = OracleBackend(lambda c, s: None, "perfect")
    assert nt.infer(_req(3)).status is Status.NOT_READY


def test_oracle_profile_probability_shape():
    p = OracleProfile("x", a=-4.0, b_vis=8.0, c_logh=1.0, min_visible_px=6.0, min_visible_ratio=0.0)
    assert p.p_detect(0.9, 64) > p.p_detect(0.3, 64) > p.p_detect(0.3, 16)
    assert p.p_detect(1.0, 3.0) == 0.0


def test_replay_backend_matches_by_stamp(tmp_path):
    res = FrameResult(7, 0, Status.OK, BackendKind.HARDWARE, "H", 1000, [], {"t_dev_start_ns": 1, "t_dev_done_ns": 2})
    p = tmp_path / "frames.jsonl"
    p.write_text(json.dumps({"result": res.to_dict()}) + "\n")
    rb = ReplayBackend(str(p))
    out = rb.infer(_req(1, stamp=1000))
    assert out.status is Status.OK and out.backend_kind is BackendKind.REPLAY
    assert out.counters["replayed_from"]["model_version"] == "H"
    assert rb.infer(_req(2, stamp=999)).status is Status.NOT_READY
    assert ReplayBackend(str(p), tolerance_ns=5).infer(_req(3, stamp=1003)).status is Status.OK


class _Slow(Backend):
    kind = BackendKind.MOCK
    model_version = "mock"

    def __init__(self, delay):
        self.delay = delay

    def identity(self):
        return {}

    def infer(self, req, timeout_s=None):
        time.sleep(self.delay)
        return FrameResult(req.frame_id, req.camera_id, Status.OK, self.kind, self.model_version, req.stamp_sim_ns)


def test_pipeline_latest_only_drops_are_reported():
    got, lock = [], threading.Lock()
    pipe = PerceptionPipeline(_Slow(0.1), lambda r, q: (lock.acquire(), got.append(r), lock.release()))
    for i in range(1, 6):
        pipe.submit(_req(i))
        time.sleep(0.005)
    time.sleep(0.5)
    pipe.close()
    st = {r.frame_id: r.status for r in got}
    assert len(st) == 5
    assert st[1] is Status.OK and st[5] is Status.OK
    assert all(st[i] is Status.DROPPED_BUSY for i in (2, 3, 4))


def test_pipeline_stale_budget():
    got = []
    pipe = PerceptionPipeline(_Slow(0.08), lambda r, q: got.append(r), max_queue_ms=20)
    pipe.submit(_req(1, cam=0))
    time.sleep(0.005)
    pipe.submit(_req(2, cam=1))
    time.sleep(0.3)
    pipe.close()
    st = {r.frame_id: r.status for r in got}
    assert st[1] is Status.OK and st[2] is Status.DROPPED_STALE


def test_unknown_backend_type():
    with pytest.raises(ValueError):
        make_backend({"type": "nope"})


def test_backend_configs_declare_known_versions_and_listed_weights():
    """Every shipped backend config names a model version the protocol accepts, and a
    repository weights file is listed in weights/manifest.json (sha256 checked at load)."""
    from pathlib import Path

    import yaml

    from splicev_hil.results import MODEL_VERSIONS
    from splicev_hil.weights import entry_for
    root = Path(__file__).resolve().parents[4]
    files = sorted((root / "configs" / "backends").glob("*.yaml"))
    assert len(files) >= 10
    for f in files:
        cfg = yaml.safe_load(f.read_text()) or {}
        mv = cfg.get("model_version")
        assert mv is None or mv in MODEL_VERSIONS, (f.name, mv)
        w = cfg.get("weights")
        if isinstance(w, str) and w.startswith("weights/"):
            assert entry_for(w, root) is not None, (f.name, w)
