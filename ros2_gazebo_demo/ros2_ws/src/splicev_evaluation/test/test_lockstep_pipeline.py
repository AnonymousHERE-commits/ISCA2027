"""The lockstep driver against a simulated world, perception node, board and controller (ROS
replaced by stand-ins, the wall clock simulated).

Checked: the classic rule (the world never passes a capture before the frame is resolved); the
pipelined rule (with a result horizon the world runs on while the board works but never reaches
capture + horizon before the controller holds the result); that pipelining and pacing shorten
the wall time; and that pacing turns the stop-and-go into a steady advance."""
import dataclasses
import json
import math
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "splicev_hil"))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "splicev_evaluation"))

SCENARIO = ROOT / "ros2_ws/src/splicev_gazebo/worlds/examples/crowd_crossing"
MS = 1_000_000


class Msg:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def _stamp(ns):
    return Msg(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


class World:
    """Gazebo + bridge + perception node (paced by the detector) + board + controller."""

    def __init__(self, rtt_s, latency_ms, step_wall_s=0.0004, render_wall_s=0.004):
        self.wall = 0.0
        self.sim = 0
        self.rtt = rtt_s
        self.latency = int(latency_ms * MS)
        self.step_wall, self.render_wall = step_wall_s, render_wall_s
        self.subs = {}
        self.events = []                 # (wall, fn)
        self.busy_until, self.in_flight = 0, None
        self.next_capture_k, self.next_tick = 1, 20 * MS
        self.admitted, self.acks, self.steps = [], {}, []     # (stamp), stamp -> wall, (wall, sim)

    # -- ROS plumbing
    def deliver(self, topic, msg):
        for cb in self.subs.get(topic, []):
            cb(msg)

    def spin_once(self, timeout):
        due = [e for e in self.events if e[0] <= self.wall + timeout]
        if due:
            due.sort(key=lambda e: e[0])
            w, fn = due[0]
            self.events.remove(due[0])
            self.wall = max(self.wall, w)
            fn()
        else:
            self.wall += timeout

    # -- the simulated parts
    def _capture(self, t):
        self.deliver("/ego/front/camera_info", Msg(header=Msg(stamp=_stamp(t))))
        if self.in_flight is not None or t < self.busy_until - MS:          # DROPPED_BUSY at once
            self._resolve(t, "DROPPED_BUSY", self.wall)
            return
        self.in_flight = t
        self.admitted.append(t)
        self.events.append((self.wall + self.rtt, lambda t=t: self._finish(t)))

    def _finish(self, t):
        self.in_flight = None
        self.busy_until = t + self.latency
        self._resolve(t, "OK", self.wall)

    def _resolve(self, t, status, wall):
        self.deliver("/splicev/front/timing", Msg(header=Msg(stamp=_stamp(t))))
        self.acks[t] = wall
        self.deliver("/splicev/control_ack", Msg(data=json.dumps({"camera_id": 0, "stamp_ns": t, "status": status})))

    def step(self, n):
        for _ in range(n):
            self.sim += MS
            self.wall += self.step_wall
            cap = math.ceil(self.next_capture_k * 1e9 / 30.0 / MS) * MS
            if self.sim >= cap:
                self.next_capture_k += 1
                self.wall += self.render_wall
                self._capture(self.sim)
            if self.sim >= self.next_tick:
                self.deliver("/splicev/control_state", Msg(header=Msg(stamp=_stamp(self.next_tick))))
                self.next_tick += 20 * MS
            self.deliver("/clock", Msg(clock=_stamp(self.sim)))
        self.steps.append((self.wall, self.sim))


def _install_stubs(monkeypatch, world):
    rclpy = types.ModuleType("rclpy")
    rclpy.ok = lambda: True
    rclpy.init = rclpy.shutdown = rclpy.spin = lambda *a, **k: None
    rclpy.spin_once = lambda node, timeout_sec=0.0: world.spin_once(timeout_sec)

    class Future:
        def __init__(self, res):
            self._res = res

        def done(self):
            return True

        def result(self):
            return self._res

    class Client:
        def wait_for_service(self, timeout_sec=None):
            return True

        def call_async(self, req):
            world.step(int(getattr(req.world_control, "multi_step", 0) or 0))
            return Future(Msg(success=True))

    class Logger:
        def __init__(self):
            self.lines = []

        def info(self, m, **k):
            self.lines.append(m)

        warning = error = info

    class Node:
        def __init__(self, name):
            self._params, self._log = {}, Logger()

        def declare_parameter(self, name, default):
            self._params[name] = Node.OVERRIDES.get(name, default)

        def get_parameter(self, name):
            return Msg(value=self._params[name])

        def get_logger(self):
            return self._log

        def create_client(self, *a, **k):
            return Client()

        def create_publisher(self, *a, **k):
            return Msg(publish=lambda m: None)

        def create_subscription(self, typ, topic, cb, qos):
            world.subs.setdefault(topic, []).append(cb)

        def count_publishers(self, topic):
            return 1

        def destroy_node(self):
            pass

    node_mod = types.ModuleType("rclpy.node")
    node_mod.Node = Node
    qos = types.ModuleType("rclpy.qos")
    qos.QoSProfile = lambda **k: k
    qos.DurabilityPolicy = qos.ReliabilityPolicy = Msg(TRANSIENT_LOCAL=1, RELIABLE=1)
    mods = {"rclpy": rclpy, "rclpy.node": node_mod, "rclpy.qos": qos}

    class ControlWorld:
        class Request:
            def __init__(self):
                self.world_control = Msg(pause=True, multi_step=0)

    for name, attrs in (("rosgraph_msgs.msg", {"Clock": Msg}), ("ros_gz_interfaces.srv", {"ControlWorld": ControlWorld}),
                        ("sensor_msgs.msg", {"CameraInfo": Msg}), ("std_msgs.msg", {"Bool": Msg, "String": Msg}),
                        ("splicev_interfaces.msg", {"ControlState": Msg, "FrameTiming": Msg})):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        mods[name] = m
        pkg = name.split(".")[0]
        mods.setdefault(pkg, types.ModuleType(pkg))
    for name, m in mods.items():
        monkeypatch.setitem(sys.modules, name, m)
    monkeypatch.setattr("time.monotonic", lambda: world.wall)
    return Node


def _run(monkeypatch, horizon_ms, paced, rtt_s=0.28, latency_ms=100.0, duration_s=3.0):
    world = World(rtt_s, latency_ms)
    Node = _install_stubs(monkeypatch, world)
    for mod in [m for m in sys.modules if m.startswith("splicev_evaluation.lockstep")]:
        monkeypatch.delitem(sys.modules, mod)
    import splicev_evaluation.lockstep_driver as D
    from splicev_hil.scenarios import load_spec
    spec = dataclasses.replace(load_spec(str(SCENARIO / "scenario.json")), duration_s=duration_s)
    monkeypatch.setattr(D, "load_spec", lambda p: spec)
    Node.OVERRIDES = {"scenario_dir": str(SCENARIO), "mode": "lockstep", "result_horizon_ms": horizon_ms,
                      "paced": paced, "frame_wait_s": 30.0}
    drv = D.LockstepDriver()
    drv.identity_seen = True
    drv._run_lockstep()
    return world, drv


def _check_rules(world, horizon_ms):
    h = int(horizon_ms * MS)
    for t in world.admitted:
        if t + h > world.sim:                    # released after the episode's end
            continue
        ack = world.acks[t]
        before = [sim for wall, sim in world.steps if wall < ack]     # where the world was until the result was held
        reached = max(before) if before else 0
        assert reached < t + max(h, 1), f"frame {t / 1e6:.0f} ms: the world reached {reached / 1e6:.0f} ms first"


def test_classic_lockstep_waits_at_every_capture(monkeypatch):
    world, drv = _run(monkeypatch, 0.0, False)
    assert world.sim >= 3_000 * MS and len(world.admitted) == 30
    _check_rules(world, 0.0)
    assert drv.stats["late_frames"] == 0


def test_pipelined_lockstep_runs_on_while_the_board_works(monkeypatch):
    classic, _ = _run(monkeypatch, 0.0, False)
    world, drv = _run(monkeypatch, 100.0, False)
    _check_rules(world, 100.0)
    assert len(world.admitted) == 30 and drv.stats["late_frames"] == 0
    # the board's 0.28 s per frame now hides the stepping: about 30 x 0.28 s instead of more
    assert world.wall < classic.wall - 1.0
    assert world.wall == pytest.approx(30 * 0.28, rel=0.12)


def test_paced_lockstep_moves_steadily(monkeypatch):
    world, drv = _run(monkeypatch, 100.0, True)
    _check_rules(world, 100.0)
    assert drv.stats["late_frames"] == 0 and len(world.admitted) == 30
    # after the round trip is learnt (a few frames), no step waits much longer than its share of
    # the round trip: the world advances at about 0.95 x 0.1 s / 0.28 s of simulated time per second
    late = [(w, s) for w, s in world.steps if s > 600 * MS]
    gaps = [b[0] - a[0] for a, b in zip(late, late[1:])]
    assert max(gaps) < 0.12                        # unpaced, the world stands ~0.2 s at every release
    rate = (late[-1][1] - late[0][1]) / 1e9 / (late[-1][0] - late[0][0])
    assert rate == pytest.approx(0.95 * 0.1 / 0.28, rel=0.15)
    assert drv.stats["detector_round_trip_ms"] == pytest.approx(280.0, rel=0.05)


def test_pacing_never_exceeds_real_time(monkeypatch):
    world, drv = _run(monkeypatch, 100.0, True, rtt_s=0.02)      # a detector far faster than real time
    late = [(w, s) for w, s in world.steps if s > 600 * MS]
    rate = (late[-1][1] - late[0][1]) / 1e9 / (late[-1][0] - late[0][0])
    assert rate == pytest.approx(1.0, rel=0.05)
