"""End-to-end over TCP: RemoteBackend <-> BoardServer with the mock runner."""
import threading
import time

import numpy as np
import pytest

from conftest import red_frame
from splicev_hil.backends.remote import RemoteBackend
from splicev_hil.board.frame_api import FrameRunner, NotReadyError, RunnerOutput
from splicev_hil.board.preprocess import InputSpec
from splicev_hil.board.runners import MockRunner
from splicev_hil.board.server import BoardServer
from splicev_hil.pipeline import PerceptionPipeline
from splicev_hil.results import BackendKind, FrameRequest, Status


@pytest.fixture
def server():
    srv = BoardServer(MockRunner(), host="127.0.0.1", port=0)
    srv.start()
    yield srv
    srv.stop()


def _req(fid, cam=0, boxes=((100, 200, 140, 300),)):
    return FrameRequest(fid, cam, 1_000_000 * fid, red_frame(boxes), "rgb8")


def test_round_trip_detects_red_box_and_times_are_ordered(server):
    be = RemoteBackend("127.0.0.1", server.port, clock_probe_hz=20)
    try:
        assert be.kind is BackendKind.MOCK and be.model_version == "mock"
        res = be.infer(_req(1), timeout_s=5)
        assert res.status is Status.OK and len(res.detections) == 1
        d = res.detections[0]
        assert (d.x0, d.y0, d.x1, d.y1) == (100, 200, 140, 300)
        t = res.times
        assert t["t_recv_start_ns"] <= t["t_recv_done_ns"] <= t["t_queue_done_ns"] <= t["t_pre_done_ns"]
        assert t["t_pre_done_ns"] <= t["t_dev_start_ns"] <= t["t_dev_done_ns"] <= t["t_post_done_ns"] <= t["t_send_ns"]
        assert t["t_send_start_ns"] <= t["t_send_done_ns"] <= t["t_result_ns"]
        est = be.wait_clock(samples=4, timeout_s=5)
        assert est is not None and abs(est.offset_ns) < 5e6  # same host: offset ~ 0
    finally:
        be.close()


def test_bgr_frames_are_reordered(server):
    be = RemoteBackend("127.0.0.1", server.port, clock_probe_hz=0)
    try:
        rgb = red_frame([(10, 10, 60, 60)])
        res = be.infer(FrameRequest(2, 0, 0, np.ascontiguousarray(rgb[..., ::-1]), "bgr8"), timeout_s=5)
        assert res.status is Status.OK and len(res.detections) == 1
    finally:
        be.close()


def test_empty_scene_is_ok_with_no_detections(server):
    be = RemoteBackend("127.0.0.1", server.port, clock_probe_hz=0)
    try:
        res = be.infer(_req(3, boxes=()), timeout_s=5)
        assert res.status is Status.OK and res.detections == []
    finally:
        be.close()


def test_wrong_size_rejected_not_crashing(server):
    be = RemoteBackend("127.0.0.1", server.port, clock_probe_hz=0)
    try:
        res = be.infer(FrameRequest(4, 0, 0, red_frame([], size=(480, 640)), "rgb8"), timeout_s=5)
        assert res.status is Status.REJECTED_FORMAT and "does not match" in res.error
        res2 = be.infer(_req(5), timeout_s=5)  # the connection survives
        assert res2.status is Status.OK
    finally:
        be.close()


def test_busy_drop_and_stale_drop_reported():
    srv = BoardServer(MockRunner(service_ms=150), host="127.0.0.1", port=0)
    srv.start()
    be = RemoteBackend("127.0.0.1", srv.port, clock_probe_hz=0, result_timeout_s=5)
    try:
        futs = [be.submit(_req(i)) for i in range(1, 5)]   # 1 in service, 2 and 3 replaced, 4 served
        results = [f.result(timeout=5) for f in futs]
        statuses = [r.status for r in results]
        assert statuses[0] is Status.OK and statuses[-1] is Status.OK
        assert statuses[1:3] == [Status.DROPPED_BUSY, Status.DROPPED_BUSY]
    finally:
        be.close()
        srv.stop()
    srv = BoardServer(MockRunner(service_ms=100), host="127.0.0.1", port=0, max_queue_ms=20)
    srv.start()
    be = RemoteBackend("127.0.0.1", srv.port, clock_probe_hz=0, result_timeout_s=5)
    try:
        f1 = be.submit(_req(1, cam=0))
        time.sleep(0.02)
        f2 = be.submit(_req(2, cam=1))   # waits ~80 ms > 20 ms budget
        assert f1.result(5).status is Status.OK
        r2 = f2.result(5)
        assert r2.status is Status.DROPPED_STALE
    finally:
        be.close()
        srv.stop()


def test_timeout_and_late_result_counted():
    srv = BoardServer(MockRunner(service_ms=300), host="127.0.0.1", port=0)
    srv.start()
    be = RemoteBackend("127.0.0.1", srv.port, clock_probe_hz=0)
    try:
        res = be.infer(_req(1), timeout_s=0.05)
        assert res.status is Status.TIMEOUT
        time.sleep(0.5)
        assert be.late_results == 1
    finally:
        be.close()
        srv.stop()


def test_server_down_gives_disconnected_and_reconnects():
    srv = BoardServer(MockRunner(), host="127.0.0.1", port=0)
    srv.start()
    port = srv.port
    be = RemoteBackend("127.0.0.1", port, clock_probe_hz=0)
    try:
        assert be.infer(_req(1), timeout_s=5).status is Status.OK
        srv.stop()
        time.sleep(0.3)
        res = be.infer(_req(2), timeout_s=1)
        assert res.status in (Status.DISCONNECTED, Status.TIMEOUT)
        srv2 = BoardServer(MockRunner(), host="127.0.0.1", port=port)
        srv2.start()
        try:
            deadline = time.time() + 10
            while not be.connected and time.time() < deadline:
                time.sleep(0.05)
            assert be.connected and be.connects >= 2
            assert be.infer(_req(3), timeout_s=5).status is Status.OK
        finally:
            srv2.stop()
    finally:
        be.close()


class _NotReady(FrameRunner):
    def identity(self):
        return {"runner": "not-ready"}

    def run(self, model_input, frame_id):
        raise NotReadyError("runtime missing")


class _Flaky(FrameRunner):
    def __init__(self):
        self.n = 0

    def identity(self):
        return {"runner": "flaky"}

    def run(self, model_input, frame_id):
        self.n += 1
        if self.n % 2:
            raise RuntimeError("device hiccup")
        return RunnerOutput([], 0, {}, 1, 2)


def test_not_ready_and_backend_errors():
    for runner, expect in ((_NotReady(), [Status.NOT_READY, Status.NOT_READY]),
                           (_Flaky(), [Status.BACKEND_ERROR, Status.OK])):
        srv = BoardServer(runner, host="127.0.0.1", port=0)
        srv.start()
        be = RemoteBackend("127.0.0.1", srv.port, clock_probe_hz=0)
        try:
            got = [be.infer(_req(i), timeout_s=5).status for i in (1, 2)]
            assert got == expect
        finally:
            be.close()
            srv.stop()


def test_probes_identity_stats_and_power_without_rails(server):
    be = RemoteBackend("127.0.0.1", server.port, clock_probe_hz=0)
    try:
        be.infer(_req(1), timeout_s=5)
        ident = be.probe({"kind": "identity"})
        assert ident["ok"] and ident["identity"]["kind"] == "MOCK"
        stats = be.probe({"kind": "stats"})
        assert stats["stats"]["completed"] >= 1 and stats["stats"]["by_status"]["OK"] >= 1
        pw = be.probe({"kind": "power_start"})
        assert pw["ok"] is False and "rail map" in pw["error"]
        dev = be.probe({"kind": "slice"})
        assert dev["ok"] is False
    finally:
        be.close()


def test_pipeline_over_remote_counts_every_frame(server):
    be = RemoteBackend("127.0.0.1", server.port, clock_probe_hz=0, result_timeout_s=5)
    got = []
    lock = threading.Lock()

    def on_result(res, req):
        with lock:
            got.append(res)

    pipe = PerceptionPipeline(be, on_result, max_in_flight=1)
    for i in range(1, 31):
        pipe.submit(_req(i, cam=i % 3))
    deadline = time.time() + 10
    while len(got) < 30 and time.time() < deadline:
        time.sleep(0.02)
    pipe.close()
    assert len(got) == 30
    assert {r.frame_id for r in got} == set(range(1, 31))
    ok = [r for r in got if r.status is Status.OK]
    assert ok and all(len(r.detections) == 1 for r in ok)
    assert all(r.status in (Status.OK, Status.DROPPED_BUSY) for r in got)


# --------------------------------------------------------------------------- a board that is not there


def _free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_client_says_it_is_not_connected_and_connects_when_the_service_appears():
    import logging
    port = _free_port()
    records = []
    handler = logging.Handler()
    handler.emit = records.append                  # a handler of its own: ROS test runs reconfigure logging
    lg = logging.getLogger("splicev_hil.remote")
    lg.disabled, old_level = False, lg.level
    lg.addHandler(handler)
    lg.setLevel(logging.WARNING)
    try:
        be = RemoteBackend("127.0.0.1", port, connect_timeout_s=0.5, clock_probe_hz=0)
    finally:
        lg.removeHandler(handler)
        lg.setLevel(old_level)
    try:
        assert not be.connected and "connect failed" in be.last_error
        assert any("no board service at 127.0.0.1" in r.getMessage() for r in records)
        res = be.infer(FrameRequest(1, 0, 0, red_frame([(10, 10, 60, 60)]), "rgb8", 0), 1.0)
        assert res.status is Status.DISCONNECTED and res.error            # every frame says why
        assert not be.wait_connected(0.2)
        srv = BoardServer(MockRunner(), host="127.0.0.1", port=port)
        srv.start()
        try:
            assert be.wait_connected(15.0)
            assert be.kind is BackendKind.MOCK and be.model_version == "mock" and be.server_identity
            assert be.infer(FrameRequest(2, 0, 0, red_frame([(10, 10, 60, 60)]), "rgb8", 0), 5.0).status is Status.OK
        finally:
            srv.stop()
    finally:
        be.close()


def test_backend_check_before_a_run(tmp_path, capsys):
    from splicev_hil.cli import main
    port = _free_port()
    cfg = tmp_path / "board.yaml"
    cfg.write_text(f"type: remote\nhost: 127.0.0.1\nport: {port}\nresult_timeout_s: 60\n"
                   "ssh_target: petalinux@127.0.0.1\n")
    assert main(["backend-check", str(cfg), "--timeout", "0.5"]) == 3
    err = capsys.readouterr().err
    assert f"no board service at 127.0.0.1:{port}" in err
    assert "python3 scripts/versal.py start petalinux@127.0.0.1" in err
    srv = BoardServer(MockRunner(), host="127.0.0.1", port=port)
    srv.start()
    try:
        assert main(["backend-check", str(cfg)]) == 0
        assert f"board service at 127.0.0.1:{port}: MOCK/mock" in capsys.readouterr().out
        from splicev_hil.backends import make_backend          # the login entry is not a client option
        from splicev_hil.cli import load_config
        be = make_backend(load_config(str(cfg)))
        try:
            assert be.connected
        finally:
            be.close()
    finally:
        srv.stop()
    local = tmp_path / "mock.yaml"
    local.write_text("type: mock\n")
    assert main(["backend-check", str(local)]) == 0
    assert "on this computer" in capsys.readouterr().out


def test_backend_check_refuses_a_board_serving_another_release(tmp_path, capsys):
    """A backend file written for one release must not silently run another (the board serves the
    release it was last deployed with)."""
    from splicev_hil.cli import main

    class Served(MockRunner):
        def identity(self):
            return dict(super().identity(), release={"release": "yolo26n-320"})

    port = _free_port()
    cfg = tmp_path / "board-yolo26n-640.yaml"
    cfg.write_text(f"type: remote\nhost: 127.0.0.1\nport: {port}\nrelease: yolo26n-640\n"
                   "ssh_target: petalinux@127.0.0.1\n")
    srv = BoardServer(Served(), host="127.0.0.1", port=port)
    srv.start()
    try:
        assert main(["backend-check", str(cfg)]) == 3
        err = capsys.readouterr().err
        assert "the board serves yolo26n-320, but this backend file is for yolo26n-640" in err
        assert "python3 scripts/versal.py deploy petalinux@127.0.0.1 --release releases/yolo26n-640 --start" in err
        cfg.write_text(cfg.read_text().replace("release: yolo26n-640", "release: yolo26n-320"))
        assert main(["backend-check", str(cfg)]) == 0
        from splicev_hil.backends import make_backend          # the release entry is not a client option
        from splicev_hil.cli import load_config
        be = make_backend(load_config(str(cfg)))
        try:
            assert be.connected
        finally:
            be.close()
    finally:
        srv.stop()
