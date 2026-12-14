"""A detector that misses frames must not release a brake the vehicle already applies."""
from dataclasses import replace

from splicev_hil.control.hazard import Hazard
from splicev_hil.control.longitudinal import LongitudinalConfig, LongitudinalController, Mode
from splicev_hil.tracking.tracker import GroundTracker


def test_confirmation_latches_until_the_track_is_deleted():
    tr = GroundTracker(max_misses=4)
    t = 0
    for _ in range(2):                                  # 2 of 3: confirmed
        tr.update(t, [(10.0, -3.0)], [0], [0.9])
        t += 33_000_000
    (track,) = tr.tracks.values()
    assert track.confirmed(2, 3)
    for _ in range(3):                                  # misses: the window says no, the latch says yes
        tr.update(t, [], [], [])
        t += 33_000_000
    assert sum(list(track.hits)[-3:]) == 0 and track.confirmed(2, 3)
    for _ in range(2):                                  # the fifth consecutive miss deletes it
        tr.update(t, [], [], [])
        t += 33_000_000
    assert not tr.tracks


def test_brake_is_held_through_a_dropout():
    c = LongitudinalController(replace(LongitudinalConfig(), v_cruise=11.0))
    hz = [Hazard(1, 0, 0.9, 9.0, 0.0, 0.0, True, False, True, 0.0)]
    t, dt, v = 0.0, 0.02, 11.0
    for _ in range(20):                                 # ramp to full braking
        cmd = c.step(t, dt, v, hz, 0.0)
        t += dt
    assert cmd.mode is Mode.BRAKE and cmd.a_cmd == c.cfg.a_max
    for _ in range(10):                                 # 0.2 s without the hazard
        cmd = c.step(t, dt, v, [], 0.0)
        t += dt
        assert cmd.a_cmd == c.cfg.a_max and cmd.reason == "hazard cleared, holding"
    cmd = c.step(t, dt, v, hz, 0.0)                     # it reappears: still braking
    assert cmd.mode is Mode.BRAKE and cmd.a_cmd == c.cfg.a_max
