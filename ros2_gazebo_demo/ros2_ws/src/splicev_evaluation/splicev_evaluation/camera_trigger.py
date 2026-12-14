"""Camera trigger: captures of triggered cameras on a declared phase plan (Phase 6).

Gazebo renders all free-running cameras of equal rate at the same simulation instants
(phase-aligned).  Triggered cameras (SDF ``<triggered>true</triggered>``) capture when a
gz.msgs.Boolean arrives on their trigger topic; this node publishes those pulses on the
simulation clock:

    aligned     every camera at k * period
    staggered   camera i at k * period + i * period / N
    custom      offsets_ms per camera

so that response latency under aligned bursts and under staggered arrivals can be measured
with the same scene.  The pulses are logged (published also on /splicev/trigger_log).
"""
from __future__ import annotations

from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String

from splicev_hil.scenarios import load_spec


class CameraTrigger(Node):
    def __init__(self):
        super().__init__("splicev_camera_trigger")
        p = self.declare_parameter
        p("scenario_dir", "")
        p("phase", "aligned")
        p("offsets_ms", [0.0])
        p("check_period_s", 0.001)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        spec = load_spec(str(Path(g("scenario_dir")) / "scenario.json"))
        self.cams = [c for c in spec.cameras if c.triggered]
        n = max(1, len(self.cams))
        phase = g("phase")
        offs = list(g("offsets_ms"))
        self.plan = []
        for i, c in enumerate(self.cams):
            period = int(round(1e9 / c.rate_hz))
            if phase == "staggered":
                off = i * period // n
            elif phase == "custom":
                off = int(float(offs[i] if i < len(offs) else 0.0) * 1e6)
            else:
                off = 0
            pub = self.create_publisher(Bool, f"{c.topic}/trigger", 10)
            self.plan.append({"cam": c, "period": period, "offset": off, "next": off, "pub": pub})
        self.pub_log = self.create_publisher(String, "/splicev/trigger_log", 50)
        self.create_timer(float(g("check_period_s")), self._tick)
        self.get_logger().info(f"triggering {len(self.cams)} cameras, phase {phase}")

    def _tick(self) -> None:
        now = self.get_clock().now().nanoseconds
        for e in self.plan:
            if now >= e["next"]:
                e["pub"].publish(Bool(data=True))
                self.pub_log.publish(String(data=f"{e['cam'].name} {now}"))
                while e["next"] <= now:
                    e["next"] += e["period"]


def main(args=None):
    rclpy.init(args=args)
    node = CameraTrigger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
