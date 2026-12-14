"""Lockstep driver: advances a paused Gazebo world boundary by boundary through
/world/<name>/control (ros_gz_interfaces/srv/ControlWorld via the bridge).

Boundaries are camera captures and control ticks (``LockstepBook``).  At each boundary the
driver waits (wall-clock bounded) until
  1. the predicted capture has been observed on /ego/<cam>/camera_info (if it lands one step
     later, the driver steps once more and learns the offset),
  2. every captured frame is resolved (/splicev/<cam>/timing from the perception node),
  3. the controller has ticked for the latest control tick (/splicev/control_state).
A frame not resolved within ``frame_wait_s`` is reported as late and the world advances; the
perception node still resolves it (OK or TIMEOUT), so nothing is lost silently.

With ``result_horizon_ms`` > 0 (every result is released at least that long after its capture:
``declared`` latency, the fixed part of ``deployment``) the world runs on while the detector
works: before each step the driver only requires the controller to hold (/splicev/control_ack)
every result whose earliest release falls before the boundary, and with ``paced`` it spreads the
steps over the detector's measured round trip (``StepPacer``, at most ``max_rtf`` x real time).
The vehicle experiences the same timing; the scene moves steadily instead of in bursts.

With ``mode: realtime`` the driver only starts and ends the episode: the world is loaded
paused, the driver unpauses it once perception and controller are up, and pauses it again at
``duration_s``.  Triggered cameras (Phase 6 timing) are a realtime-mode feature; lockstep runs
refuse them.  At ``duration_s`` the driver publishes /splicev/episode_done and exits.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from ros_gz_interfaces.srv import ControlWorld
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Bool, String

from splicev_hil.scenarios import load_spec
from splicev_interfaces.msg import ControlState, FrameTiming

from .lockstep import LockstepBook, StepPacer


def _ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class LockstepDriver(Node):
    def __init__(self):
        super().__init__("splicev_lockstep")
        p = self.declare_parameter
        p("scenario_dir", "")
        p("mode", "lockstep")
        p("control_rate_hz", 50.0)
        p("max_chunk_ms", 0.0)
        p("capture_wait_s", 2.0)
        p("frame_wait_s", 5.0)
        p("control_wait_s", 2.0)
        p("clock_wait_s", 5.0)
        p("ready_timeout_s", 120.0)
        p("shutdown_at_end", True)
        p("result_horizon_ms", 0.0)
        p("paced", True)
        p("max_rtf", 1.0)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.spec = load_spec(str(Path(g("scenario_dir")) / "scenario.json"))
        self.mode = g("mode")
        if self.mode not in ("lockstep", "realtime"):
            raise RuntimeError("mode must be lockstep or realtime")
        trig = [c.name for c in self.spec.cameras if c.triggered]
        if trig and self.mode == "lockstep":
            raise RuntimeError(f"lockstep runs do not support triggered cameras {trig}; use mode:=realtime")
        self.step_ns = int(round(self.spec.physics_step_s * 1e9))
        self.book = LockstepBook({c.camera_id: c.rate_hz for c in self.spec.cameras},
                                 int(round(1e9 / float(g("control_rate_hz")))), self.step_ns,
                                 int(float(g("max_chunk_ms")) * 1e6))
        self.capture_wait_s = float(g("capture_wait_s"))
        self.frame_wait_s = float(g("frame_wait_s"))
        self.control_wait_s = float(g("control_wait_s"))
        self.clock_wait_s = float(g("clock_wait_s"))
        self.ready_timeout_s = float(g("ready_timeout_s"))
        self.shutdown_at_end = bool(g("shutdown_at_end"))
        self.horizon_ns = max(0, int(float(g("result_horizon_ms")) * 1e6))
        self.pacer = StepPacer(max_rtf=float(g("max_rtf"))) if (self.horizon_ns and bool(g("paced"))) else None
        self.sim_ns = 0
        self.identity_seen = False
        self._capture_wall = {}
        self.stats = {"boundaries": 0, "late_frames": 0, "missed_captures": 0, "extra_steps": 0, "control_waits": 0}

        self.client = self.create_client(ControlWorld, f"/world/{self.spec.world_name}/control")
        self.pub_done = self.create_publisher(Bool, "/splicev/episode_done", 1)
        self.pub_stats = self.create_publisher(String, "/splicev/lockstep_stats", 1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, "/splicev/backend_identity", self._on_identity, latched)
        self.create_subscription(Clock, "/clock", self._on_clock, 50)
        self.create_subscription(ControlState, "/splicev/control_state",
                                 lambda m: self.book.note_control(_ns(m.header.stamp)), 50)
        self.create_subscription(String, "/splicev/control_ack", self._on_ack,
                                 QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE))
        for cam in self.spec.cameras:
            cid = cam.camera_id
            self.create_subscription(CameraInfo, f"{cam.topic}/camera_info",
                                     lambda m, c=cid: self._on_capture(c, _ns(m.header.stamp)), 50)
            self.create_subscription(FrameTiming, f"/splicev/{cam.name}/timing",
                                     lambda m, c=cid: self.book.note_resolved(c, _ns(m.header.stamp)), 100)

    # ---------------------------------------------------------------- plumbing
    def _on_clock(self, msg: Clock) -> None:
        self.sim_ns = _ns(msg.clock)

    def _on_identity(self, _msg: String) -> None:
        self.identity_seen = True

    def _on_capture(self, camera: int, stamp_ns: int) -> None:
        self.book.note_captured(camera, stamp_ns)
        self._capture_wall.setdefault((camera, stamp_ns), time.monotonic())

    def _on_ack(self, msg: String) -> None:
        """The controller holds a result; a frame the detector took gives its round trip."""
        try:
            d = json.loads(msg.data)
            cam, stamp = int(d["camera_id"]), int(d["stamp_ns"])
        except (ValueError, KeyError, TypeError):
            return
        self.book.note_acked(cam, stamp)
        t_cap = self._capture_wall.pop((cam, stamp), None)
        if self.pacer is not None and t_cap is not None and d.get("status") == "OK":
            self.pacer.note_round_trip(stamp, time.monotonic() - t_cap)
        if len(self._capture_wall) > 2000:                      # frames never acknowledged
            for k in sorted(self._capture_wall, key=lambda k: k[1])[:1000]:
                del self._capture_wall[k]

    def _hold_for_results(self, target_ns: int) -> None:
        """Before stepping to ``target_ns``: the controller must hold every result that may be
        released by then (pipelined lockstep)."""
        if self._spin_until(lambda: self.book.held_before(target_ns, self.horizon_ns), self.frame_wait_s):
            return
        late = self.book.unacked(target_ns - self.horizon_ns)
        self.stats["late_frames"] += len(late)
        self.get_logger().warning(f"{len(late)} result(s) not held by the controller after {self.frame_wait_s} s: "
                                  f"{late[:3]}")
        self.book.give_up(late)

    def _pace(self, target_ns: int) -> None:
        if self.pacer is None:
            return
        due = self.pacer.due(self.sim_ns, target_ns, time.monotonic())
        while time.monotonic() < due and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=min(0.005, max(0.0, due - time.monotonic())))

    def _spin_until(self, cond, timeout_s: float) -> bool:
        t_end = time.monotonic() + timeout_s
        while time.monotonic() < t_end:
            if cond():
                return True
            rclpy.spin_once(self, timeout_sec=0.001)
        return bool(cond())

    def _control(self, steps: int = 0, pause: bool = True) -> bool:
        req = ControlWorld.Request()
        req.world_control.pause = pause
        if steps:
            req.world_control.multi_step = int(steps)
        fut = self.client.call_async(req)
        if not self._spin_until(fut.done, 5.0):
            return False
        res = fut.result()
        return bool(res is not None and res.success)

    def _step_to(self, target_ns: int) -> bool:
        steps = max(1, (target_ns - self.sim_ns + self.step_ns - 1) // self.step_ns)
        if not self._control(steps):
            self.get_logger().error("world control request failed")
            return False
        if not self._spin_until(lambda: self.sim_ns >= target_ns, self.clock_wait_s):
            self.get_logger().warning(f"clock at {self.sim_ns} ns did not reach {target_ns} ns")
        return True

    RUNAWAY_NS = 500_000_000      # past the stepped boundary by more than this: not this driver's doing

    def _ran_away(self, expected_ns: int) -> bool:
        """Something other than this driver advanced the world (Play in the Gazebo window)."""
        if self.sim_ns <= expected_ns + self.RUNAWAY_NS:
            return False
        self.stats["ran_past_driver_s"] = round(self.sim_ns / 1e9, 3)
        self.get_logger().error(
            f"the world is at {self.sim_ns / 1e9:.3f} s, past the {expected_ns / 1e9:.3f} s this driver stepped it "
            "to: something else advanced it (Play in the Gazebo window?). This is no longer a lockstep run; stopping.")
        return True

    def _wait_ready(self) -> None:
        self.get_logger().info("waiting for the world-control service, perception and controller")
        if not self.client.wait_for_service(timeout_sec=self.ready_timeout_s):
            raise RuntimeError("world control service not available (is the bridge running?)")

        def ready():
            return (self.identity_seen and self.count_publishers("/splicev/control_state") > 0
                    and self.count_publishers("/clock") > 0)

        if not self._spin_until(ready, self.ready_timeout_s):
            raise RuntimeError("perception node or controller did not come up")
        self._control(0)
        self._spin_until(lambda: False, 1.0)   # let late subscriptions match

    # ---------------------------------------------------------------- episode
    def run(self) -> None:
        self._wait_ready()
        if self.mode == "realtime":
            self._run_realtime()
        else:
            self._run_lockstep()
        self.pub_done.publish(Bool(data=True))
        self.pub_stats.publish(String(data=str(self.stats)))
        self.get_logger().info(f"episode done at {self.sim_ns / 1e9:.3f} s: {self.stats}")
        self._spin_until(lambda: False, 1.0)

    def _run_realtime(self) -> None:
        end_ns = int(round(self.spec.duration_s * 1e9))
        self.get_logger().info(f"realtime episode to {self.spec.duration_s} s")
        if not self._control(0, pause=False):
            self.get_logger().error("could not start the world")
            return
        self._spin_until(lambda: self.sim_ns >= end_ns or not rclpy.ok(), self.spec.duration_s * 50.0 + 60.0)
        self._control(0, pause=True)

    def _run_lockstep(self) -> None:
        end_ns = int(round(self.spec.duration_s * 1e9))
        self.get_logger().info(f"lockstep to {self.spec.duration_s} s: cameras "
                               f"{[c.name for c in self.spec.cameras]}, control period "
                               f"{self.book.control_period_ns / 1e6:.1f} ms")
        if self.horizon_ns:
            self.get_logger().info(
                f"lockstep pipelined: results are released at least {self.horizon_ns / 1e6:.0f} ms after capture, so "
                f"the world runs on while the detector works{' at a steady pace' if self.pacer else ''} (the vehicle's "
                f"timing is unchanged)")
        t_wall0 = time.monotonic()
        while rclpy.ok() and self.sim_ns < end_ns:
            t0 = self.sim_ns
            b = min(self.book.next_boundary(t0), end_ns)
            if self.horizon_ns:
                self._hold_for_results(b)
                self._pace(b)
            if not self._step_to(b):
                break
            if self._ran_away(b):
                break
            self.stats["boundaries"] += 1
            # 1. predicted captures in (t0, now] must be observed (learn a one-step offset)
            for cam, pc in self.book.captures_in(t0, self.sim_ns):
                if self._spin_until(lambda: self.book.observed(cam, pc) is not None, self.capture_wait_s):
                    continue
                found = None
                for _ in range(3):
                    self._step_to(self.sim_ns + self.step_ns)
                    self.stats["extra_steps"] += 1
                    if self._spin_until(lambda: self.book.observed(cam, pc, 4 * self.step_ns) is not None,
                                        self.capture_wait_s / 4):
                        found = self.book.observed(cam, pc, 4 * self.step_ns)
                        break
                if found is None:
                    self.stats["missed_captures"] += 1
                    self.get_logger().warning(f"camera {cam}: no capture near {pc / 1e9:.4f} s")
                else:
                    off = self.book.learn_offset(cam, pc, found)
                    self.get_logger().info(f"camera {cam}: capture offset learned ({off / 1e6:+.1f} ms)")
            # 2. every captured frame resolved (pipelined: only those due before the next step, above)
            if not self.horizon_ns and not self._spin_until(lambda: not self.book.unresolved(self.sim_ns),
                                                            self.frame_wait_s):
                late = self.book.unresolved(self.sim_ns)
                self.stats["late_frames"] += len(late)
                self.get_logger().warning(f"{len(late)} frame(s) unresolved after {self.frame_wait_s} s: {late[:3]}")
                self.book.give_up(late)
            if self._ran_away(b):
                break
            # 3. the controller has ticked
            if not self.book.control_ready(self.sim_ns):
                self.stats["control_waits"] += 1
                if not self._spin_until(lambda: self.book.control_ready(self.sim_ns), self.control_wait_s):
                    self.get_logger().warning(f"controller tick missing at {self.sim_ns / 1e9:.3f} s")
            self.book.prune(self.sim_ns - 2_000_000_000)
        wall = time.monotonic() - t_wall0
        if wall > 0:
            self.stats["wall_s"] = round(wall, 1)
            self.stats["sim_per_wall"] = round(self.sim_ns / 1e9 / wall, 3)
        if self.pacer is not None and self.pacer.rtt_s:
            self.stats["detector_round_trip_ms"] = round(self.pacer.rtt_s * 1e3, 1)


def main(args=None):
    rclpy.init(args=args)
    node = LockstepDriver()
    try:
        node.run()
        if not node.shutdown_at_end:
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
