"""Lockstep boundary and readiness rules (ROS-free)."""
import pytest

from splicev_evaluation.lockstep import LockstepBook

MS = 1_000_000


def book(**kw):
    return LockstepBook({0: 30.0}, 20 * MS, 1 * MS, **kw)


def test_captures_are_quantised_to_physics_steps():
    b = book()
    assert b.predicted_captures(0, 0, 101 * MS) == [34 * MS, 67 * MS, 100 * MS]
    assert b.predicted_captures(0, 34 * MS, 67 * MS) == [67 * MS]
    assert b.next_capture(0, 100 * MS) == 134 * MS


def test_boundaries_merge_ticks_and_captures():
    b = book()
    seq, t = [], 0
    while t < 100 * MS:
        t = b.next_boundary(t)
        seq.append(t // MS)
    assert seq == [20, 34, 40, 60, 67, 80, 100]
    assert book(max_chunk_ns=5 * MS).next_boundary(0) == 5 * MS


def test_learned_offset_shifts_predictions():
    b = book()
    b.note_captured(0, 35 * MS)                       # renders one step after the prediction
    assert b.observed(0, 34 * MS) == 35 * MS
    assert b.learn_offset(0, 34 * MS, 35 * MS) == 1 * MS
    assert b.next_capture(0, 35 * MS) == 68 * MS


def test_unresolved_and_give_up():
    b = book()
    b.note_captured(0, 34 * MS)
    b.note_captured(0, 67 * MS)
    assert b.unresolved(50 * MS) == [(0, 34 * MS)]
    b.note_resolved(0, 34 * MS)
    assert b.unresolved(70 * MS) == [(0, 67 * MS)]
    b.give_up(b.unresolved(70 * MS))
    assert b.unresolved(70 * MS) == []
    b.prune(60 * MS)
    assert b.captured[0] == {67 * MS}


def test_control_readiness():
    b = book()
    assert b.control_ready(15 * MS)                   # no tick due yet
    assert not b.control_ready(20 * MS)
    b.note_control(20 * MS)
    assert b.control_ready(34 * MS) and not b.control_ready(40 * MS)


def test_rejects_bad_periods():
    with pytest.raises(ValueError):
        LockstepBook({0: 30.0}, 0)


def test_results_held_before_the_earliest_release():
    from splicev_evaluation.lockstep import LockstepBook
    b = LockstepBook({0: 30.0}, 20_000_000)
    b.note_captured(0, 34_000_000)
    b.note_captured(0, 67_000_000)
    # 100 ms horizon: the world may reach 133 ms with the 34 ms frame pending, not 134 ms
    assert b.held_before(133_000_000, 100_000_000)
    assert not b.held_before(134_000_000, 100_000_000)
    assert b.unacked(34_000_000) == [(0, 34_000_000)]
    b.note_acked(0, 34_000_000)
    assert b.held_before(166_000_000, 100_000_000) and not b.held_before(167_000_000, 100_000_000)
    b.give_up([(0, 67_000_000)])
    assert b.held_before(10_000_000_000, 100_000_000)
    assert b.unresolved(10_000_000_000) == [(0, 34_000_000)]      # acknowledged is not resolved
    b.prune(100_000_000)
    assert not b.acked[0] and not b.captured[0]


def test_step_pacer_spreads_steps_over_the_round_trip():
    from splicev_evaluation.lockstep import StepPacer
    p = StepPacer(max_rtf=1.0, margin=1.0)
    assert p.rate() is None and p.due(0, 20_000_000, 5.0) == 5.0      # nothing measured: no holding
    p.note_round_trip(100_000_000, 0.25)
    p.note_round_trip(200_000_000, 0.25)
    assert p.rate() == pytest.approx(0.4)                             # 0.1 s of world per 0.25 s
    assert p.due(200_000_000, 220_000_000, 10.0) == pytest.approx(10.05)
    assert p.due(220_000_000, 240_000_000, 10.05) == pytest.approx(10.10)
    # behind schedule (a late result): restart from now rather than rush
    assert p.due(240_000_000, 260_000_000, 11.0) == pytest.approx(11.05)
    fast = StepPacer(max_rtf=1.0, margin=1.0)
    for k in range(1, 4):
        fast.note_round_trip(k * 100_000_000, 0.01)
    assert fast.rate() == 1.0                                         # never faster than real time
