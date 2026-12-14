import threading

import pytest

from splicev_hil.admission import AdmissionQueue
from splicev_hil.clocksync import ClockSample, ClockSyncEstimator


class FakeClock:
    def __init__(self):
        self.t = 0

    def __call__(self):
        return self.t


def test_latest_only_replacement_returns_old_item():
    q = AdmissionQueue("fifo")
    assert q.offer(0, "a", 1) is None
    assert q.offer(0, "b", 2) == "a"
    assert q.pending() == 1
    got = q.take(0.1)
    assert got.item == "b" and got.key == 0
    assert q.stats[0].replaced == 1 and q.stats[0].taken == 1


def test_fifo_matches_phase_aligned_queue():
    q = AdmissionQueue("fifo")
    for cam in range(9):
        q.offer(cam, cam, t_arrival_ns=1000 + cam)
    order = [q.take(0.1).item for _ in range(9)]
    assert order == list(range(9))


def test_priority_serves_forward_camera_first():
    q = AdmissionQueue("priority", {0: 0, 1: 5, 2: 5})
    q.offer(2, "rear", 1)
    q.offer(1, "side", 2)
    q.offer(0, "front", 3)
    assert [q.take(0.1).item for _ in range(3)] == ["front", "rear", "side"]


def test_round_robin_is_fair():
    q = AdmissionQueue("round_robin")
    for t in range(3):
        for cam in (0, 1, 2):
            q.offer(cam, (cam, t), 10 * t + cam)
    served = [q.take(0.1).item[0] for _ in range(3)]
    assert sorted(served) == [0, 1, 2]


def test_expire_and_discard():
    clk = FakeClock()
    q = AdmissionQueue("fifo", clock=clk)
    q.offer("a", 1, 0)
    q.offer("b", 2, 900)
    out = q.expire(500, now_ns=1000)
    assert out == [("a", 1)] and q.pending() == 1
    assert q.discard("b") == 2 and q.pending() == 0


def test_close_wakes_consumers():
    q = AdmissionQueue("fifo")
    got = []
    t = threading.Thread(target=lambda: got.append(q.take()))
    t.start()
    q.offer(0, "x")
    t.join(1)
    q.offer(1, "y")
    left = q.close()
    assert got[0].item == "x" and left == [(1, "y")]
    assert q.take(0.01) is None
    with pytest.raises(RuntimeError):
        q.offer(2, "z")


def test_clock_offset_symmetric_paths():
    est = ClockSyncEstimator()
    offset = 5_000_000  # board = host + 5 ms
    for i in range(10):
        t1 = i * 100_000_000
        t2 = t1 + 200_000 + offset
        t3 = t2 + 50_000
        t4 = t3 - offset + 200_000
        est.add(ClockSample(t1, t2, t3, t4))
    e = est.estimate()
    assert abs(e.offset_ns - offset) < 1
    assert e.uncertainty_ns == pytest.approx(200_000)
    assert abs(e.board_to_host(t3) - (t3 - offset)) < 1


def test_clock_min_delay_filter_rejects_congested_sample():
    est = ClockSyncEstimator()
    est.add(ClockSample(0, 1_000_000 + 100, 1_000_000 + 200, 300))           # 100 ns each way
    est.add(ClockSample(1000, 1_000_000 + 9000, 1_000_000 + 9100, 10_000))   # 8 us uplink queueing
    e = est.estimate()
    assert abs(e.offset_ns - 1_000_000) < 200


def test_clock_drift_fit():
    est = ClockSyncEstimator(good_fraction=1.0)
    for i in range(20):
        h = i * 50_000_000
        board = h + 1000 + int(h * 20e-6)  # +20 ppm
        est.add(ClockSample(h - 100, board, board + 10, h + 100 + 10))
    e = est.estimate()
    assert e.drift_ppm == pytest.approx(20.0, abs=0.5)


def test_clock_sample_validation():
    with pytest.raises(ValueError):
        ClockSample(10, 0, 5, 9)
