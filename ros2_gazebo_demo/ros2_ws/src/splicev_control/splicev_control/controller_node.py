"""Fixed controller node: perception results + ego state -> ego command.

Inputs
    /splicev/results_json       complete FrameResults (detections, status, timing, capture stamp)
    /ego/odometry_gt            nav_msgs/Odometry, the declared ego-state input (identical for all
                                comparators)
Outputs
    /ego/cmd_vel                geometry_msgs/Twist -> bridge -> splicev::CommandWatchdog -> Ackermann
    /splicev/control_state      splicev_interfaces/ControlState
    /splicev/hazards            splicev_interfaces/HazardArray
    /splicev/hazards_gz         tf2_msgs/TFMessage -> bridge -> splicev::PerceptionMarkers (3-D markers)

Timing modes (``latency_mode``)
    none         realtime runs: a result is used as soon as it arrives
    measured     lockstep runs: a result becomes usable at capture + its measured host latency
    deployment   lockstep runs: capture + board response (+ declared preprocessing / fixed terms),
                 i.e. without the bench's Ethernet hop (docs/05_measurement_boundaries.md)
    declared     lockstep runs: capture + ``declared_latency_ms`` for every comparator
                 (latency-swapped control: outcome differences then come from detection alone)

Motion is opt-in: with ``enable_motion: false`` the node computes and publishes its state but
commands zero speed (and the watchdog holds the vehicle).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Optional

import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import Point, TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

from splicev_hil.cli import load_config
from splicev_hil.control import (DeploymentLatency, LatencyInjector, LateralConfig, LongitudinalConfig,
                                 LongitudinalController, PurePursuit)
from splicev_hil.control.hazard import assessor_for
from splicev_hil.geometry import CameraModel, Intrinsics, Mount, Pose2D
from splicev_hil.results import FrameResult, Status
from splicev_hil.scenarios import load_spec
from splicev_interfaces.msg import ControlState, Hazard, HazardArray

from .state import LATENCY_MODES, OdomHistory, release_ns, yaw_from_quaternion


class ControllerNode(Node):
    def __init__(self):
        super().__init__("splicev_controller")
        p = self.declare_parameter
        p("scenario_dir", "")
        p("controller_config", "")
        p("control_rate_hz", 0.0)            # 0: take control_rate_hz from controller_config (default 50)
        p("latency_mode", "none")
        p("deployment_fixed_ms", 0.0)
        p("deployment_preprocess_ms", 0.0)
        p("declared_latency_ms", 0.0)
        p("enable_motion", False)
        p("camera_id", 0)
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        scen = g("scenario_dir")
        if not scen:
            raise RuntimeError("parameter scenario_dir is required (a generated scenario bundle)")
        self.spec = load_spec(str(Path(scen) / "scenario.json"))
        cfg = load_config(os.path.expanduser(g("controller_config"))) if g("controller_config") else {}
        lon = dict(cfg.get("longitudinal", {}))
        lon["v_cruise"] = self.spec.ego.v0
        cam_id = int(g("camera_id"))
        cam = next(c for c in self.spec.cameras if c.camera_id == cam_id)
        self.camera = CameraModel(Intrinsics.from_hfov(cam.width, cam.height, cam.hfov),
                                  Mount(cam.x, cam.y, cam.z, cam.roll, cam.pitch, cam.yaw), cam.near)
        self.camera_id = cam_id
        self.ctrl = LongitudinalController(LongitudinalConfig(**lon))
        # ego front, bonnet clip row, road surface and resume kinematics from the scenario: the
        # same construction as the kinematic loop's
        self.assessor = assessor_for(self.spec, self.camera, dict(cfg.get("hazard", {})),
                                     resume_accel=self.ctrl.cfg.a_accel)
        radii = sorted(p.radius for p in self.spec.pedestrians)
        self.body_radius = radii[len(radii) // 2] if radii else 0.25
        self.lateral = PurePursuit([(self.spec.road.x_min, self.spec.ego.y), (self.spec.road.x_max + 500.0, self.spec.ego.y)],
                                   LateralConfig(**cfg.get("lateral", {})))
        self.latency_mode = g("latency_mode")
        if self.latency_mode not in LATENCY_MODES:
            raise RuntimeError(f"latency_mode must be one of {LATENCY_MODES}")
        self.deploy = DeploymentLatency(0.0, float(g("deployment_preprocess_ms")), float(g("deployment_fixed_ms")))
        self.declared_ms = float(g("declared_latency_ms"))
        self.injector = LatencyInjector()
        self.enable_motion = bool(g("enable_motion"))
        rate = float(g("control_rate_hz")) or float(cfg.get("control_rate_hz", 50.0))
        self.period = 1.0 / rate

        self.odom = OdomHistory()
        self.last_obs_ns: Optional[int] = None

        self.pub_cmd = self.create_publisher(Twist, "/ego/cmd_vel", 10)
        self.pub_state = self.create_publisher(ControlState, "/splicev/control_state", 10)
        self.pub_hz = self.create_publisher(HazardArray, "/splicev/hazards", 10)
        self.pub_gz = self.create_publisher(TFMessage, "/splicev/hazards_gz", 10)
        self.pub_ack = self.create_publisher(String, "/splicev/control_ack", 100)
        self.create_subscription(Odometry, "/ego/odometry_gt", self._on_odom, 50)
        self.create_subscription(String, "/splicev/results_json", self._on_result, 50)
        self.create_timer(self.period, self._tick)
        self.get_logger().info(f"controller: scenario {self.spec.scenario_id} v0 {self.spec.ego.v0:.2f} m/s, "
                               f"latency_mode {self.latency_mode}, motion {'ON' if self.enable_motion else 'OFF'}")
        clip = self.assessor.cfg.clip_row
        g0 = self.camera.ground_point(self.camera.intr.cx, clip - 0.5, Pose2D(0.0, 0.0, 0.0)) if clip < cam.height else None
        if g0 is not None:
            self.get_logger().info(f"controller: the bonnet hides the road below image row {clip:.1f} (closer than "
                                   f"{g0[0] - self.spec.ego.front_offset:.1f} m to the bumper); a box ending there is "
                                   "ranged from its top edge and the pedestrian's height, not from its bottom")

    # ------------------------------------------------------------------ inputs
    def _on_odom(self, msg: Odometry) -> None:
        t = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        q = msg.pose.pose.orientation
        self.odom.add(t, msg.pose.pose.position.x, msg.pose.pose.position.y,
                      yaw_from_quaternion(q.x, q.y, q.z, q.w),
                      math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y))

    def _on_result(self, msg: String) -> None:
        doc = json.loads(msg.data)
        cam = int(doc.get("camera_id", 0))
        res = FrameResult.from_dict(doc["result"]) if cam == self.camera_id else None
        if res is not None:
            if self.latency_mode == "none":
                self._consume(res)
            else:
                self.injector.push(res, release_ns(res, self.latency_mode, self.deploy, self.declared_ms))
        # the result is held (or not for this controller): a lockstep driver that lets the world
        # run on while the detector works waits for this before the world reaches the release
        r = doc.get("result") or {}
        self.pub_ack.publish(String(data=json.dumps({"camera_id": cam,
                                                     "stamp_ns": int(doc.get("stamp_sim_ns", r.get("stamp_sim_ns", 0))),
                                                     "status": r.get("status", "")})))

    def _consume(self, res: FrameResult) -> None:
        if res.status.is_drop:
            return
        self.ctrl.note_frame(res.status is Status.OK)
        if res.status is not Status.OK:
            return
        ego = self.odom.at(res.stamp_sim_ns)
        if ego is None:
            return
        self.assessor.observe(res, ego[0])
        self.last_obs_ns = res.stamp_sim_ns if self.last_obs_ns is None else max(self.last_obs_ns, res.stamp_sim_ns)

    # ------------------------------------------------------------------ control
    def _tick(self) -> None:
        now = self.get_clock().now().nanoseconds
        if self.latency_mode != "none":
            while True:
                due = self.injector.pop_due(now)
                if due is None:
                    break
                self._consume(due[1])
        ego = self.odom.at(now)
        if ego is None:
            return
        pose, v = ego
        hz = self.assessor.hazards(pose, v, now)
        age = None if self.last_obs_ns is None else (now - self.last_obs_ns) * 1e-9
        cmd = self.ctrl.step(now * 1e-9, self.period, v, hz, age)
        _delta, omega = self.lateral.steer(pose, max(v, 0.1))
        tw = Twist()
        if self.enable_motion:
            tw.linear.x = float(cmd.v_cmd)
            tw.angular.z = float(omega * (cmd.v_cmd / max(v, 0.1)))
        self.pub_cmd.publish(tw)

        st = ControlState()
        st.header.stamp = self.get_clock().now().to_msg()
        st.header.frame_id = "world"
        st.v, st.v_cmd, st.a_cmd = float(v), float(cmd.v_cmd), float(cmd.a_cmd)
        st.mode, st.reason = cmd.mode.value, cmd.reason
        st.hazard_id = -1 if cmd.hazard_id is None else int(cmd.hazard_id)
        st.hazard_gap_m = float("nan") if cmd.hazard_gap_m is None else float(cmd.hazard_gap_m)
        st.obs_age_s = float("nan") if age is None else float(age)
        self.pub_state.publish(st)

        arr = HazardArray()
        arr.header = st.header
        tf = TFMessage()
        c0, s0 = math.cos(pose.yaw), math.sin(pose.yaw)
        cam_x = pose.x + c0 * self.camera.mount.x - s0 * self.camera.mount.y
        cam_y = pose.y + s0 * self.camera.mount.x + c0 * self.camera.mount.y
        for h in hz:
            m = Hazard()
            m.track_id, m.class_id, m.score = int(h.track_id), int(h.class_id), float(h.score)
            m.s_m, m.l_m, m.v_lat = float(h.s_m), float(h.l_m), float(h.v_lat)
            # numpy.bool_ is not a Python bool and the generated setters reject it
            m.in_corridor, m.predicted_entry = bool(h.in_corridor), bool(h.predicted_entry)
            m.confirmed, m.relevant = bool(h.confirmed), bool(h.relevant)
            m.age_s = float(h.age_s)
            m.censored, m.coasting = bool(h.censored), bool(h.coasting)
            # where the controller places the pedestrian now (the last frame's estimate moved on by
            # the track's velocity to this tick): the point s and l are measured to
            m.position = Point(x=float(h.x), y=float(h.y), z=0.0)
            arr.hazards.append(m)
            kind = "confirmed" if h.relevant else ("tracked" if h.confirmed else "candidate")
            ts = TransformStamped()
            ts.header = st.header
            ts.child_frame_id = f"{kind}|{h.track_id}|#{h.track_id} {h.s_m:.1f} m"
            # the box bottom is the near edge of the feet: draw the column around the body, one
            # pedestrian radius further along the camera's line of sight
            ex, ey = h.x - cam_x, h.y - cam_y
            d = math.hypot(ex, ey)
            k = self.body_radius / d if d > 1e-6 else 0.0
            ts.transform.translation.x = m.position.x + k * ex
            ts.transform.translation.y = m.position.y + k * ey
            ts.transform.rotation.w = 1.0
            tf.transforms.append(ts)
        # the ego corridor ahead (for the 3-D view)
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        hw = self.assessor.cfg.corridor_half_width_m
        f0 = self.assessor.cfg.ego_front_m
        for i, (lon, lat) in enumerate(((f0, hw), (f0 + 40.0, hw), (f0 + 40.0, -hw), (f0, -hw))):
            ts = TransformStamped()
            ts.header = st.header
            ts.child_frame_id = f"corridor|{i}"
            ts.transform.translation.x = pose.x + c * lon - s * lat
            ts.transform.translation.y = pose.y + s * lon + c * lat
            ts.transform.rotation.w = 1.0
            tf.transforms.append(ts)
        self.pub_hz.publish(arr)
        self.pub_gz.publish(tf)


def main(args=None):
    rclpy.init(args=args)
    node = ControllerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # rclpy can fail to take a message while SIGINT shuts the context down: that is the
        # end of the episode, not an error
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
