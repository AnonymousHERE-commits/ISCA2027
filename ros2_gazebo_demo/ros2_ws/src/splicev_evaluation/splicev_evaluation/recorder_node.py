"""Recorder: writes one run directory (splicev_hil.recording schema) from the live topics.

Truth (bounding-box cameras, pedestrian poses, ego odometry) is recorded here and nowhere
else in the control path.  The evaluator (``splicev-hil evaluate``) reads the directory.

Streams
    frames.jsonl        /splicev/results_json (one line per resolved frame)
    truth.jsonl         /ego/<cam>/gt_visible + /gt_full paired by capture stamp, plus each
                        instance's range from the ego (from the pedestrian truth poses)
    ego.jsonl           /ego/odometry_gt (decimated to ``ego_rate_hz``)
    pedestrians.jsonl   /splicev/truth/pedestrians (tf2_msgs/TFMessage from PedestrianScript)
    control.jsonl       /splicev/control_state (+ hazards: gap, offset, world position, flags)
    events.jsonl        /ego/watchdog state changes, /splicev/health state changes, episode end
    snapshots/          optional JPEGs of image topics (``snapshot_topics``) at a fixed
                        simulation-time spacing, indexed in snapshots.jsonl (figures only)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, Optional

import rclpy
from rclpy.executors import ExternalShutdownException
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from tf2_msgs.msg import TFMessage
from vision_msgs.msg import Detection2DArray

from splicev_hil.recording import RunRecorder, new_run_id
from splicev_hil.scenarios import load_spec
from splicev_interfaces.msg import ControlState, HazardArray, PerceptionHealth
from splicev_perception.ros_conv import TruthCache, gt_boxes, image_to_array, load_label_map, stamp_to_ns

from .snapshots import SnapshotPolicy, index_entry, parse_topics, snapshot_path, write_jpeg


class RecorderNode(Node):
    def __init__(self):
        super().__init__("splicev_recorder")
        p = self.declare_parameter
        p("run_root", "runs")
        p("run_id", "")
        p("scenario_dir", "")
        p("comparator", "")
        p("mode", "realtime")
        p("latency_mode", "none")
        p("declared_latency_ms", 0.0)       # the latency terms the controller applies (lockstep)
        p("deployment_fixed_ms", 0.0)
        p("deployment_preprocess_ms", 0.0)
        p("ego_rate_hz", 100.0)
        p("notes", "")
        p("snapshot_topics", "")        # comma-separated image topics to keep as JPEG (figures only)
        p("snapshot_every_s", 0.1)
        p("snapshot_from_s", 0.0)
        p("snapshot_to_s", 1.0e9)
        p("snapshot_quality", 90)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        scen = g("scenario_dir")
        if not scen:
            raise RuntimeError("parameter scenario_dir is required")
        self.spec = load_spec(str(Path(scen) / "scenario.json"))
        labels = json.loads(Path(scen, "labels.json").read_text())
        self.truth = TruthCache(load_label_map(labels))
        rid = g("run_id") or new_run_id(f"gz-{g('comparator') or 'run'}")
        self.rec = RunRecorder(str(Path(os.path.expanduser(g("run_root"))) / rid))
        self.rec.write_json("scenario.json", dict(self.spec.to_dict(), scenario_id=self.spec.scenario_id))
        self.meta = {"run_id": rid, "mode": f"gazebo-{g('mode')}", "clock": "host", "latency_mode": g("latency_mode"),
                     "latency": {"declared_latency_ms": float(g("declared_latency_ms")),
                                 "deployment_fixed_ms": float(g("deployment_fixed_ms")),
                                 "deployment_preprocess_ms": float(g("deployment_preprocess_ms"))},
                     "scenario_id": self.spec.scenario_id, "family": self.spec.family,
                     "comparator": {"name": g("comparator") or "unnamed"}, "notes": g("notes"),
                     "cameras": [c.name for c in self.spec.cameras]}
        self.rec.manifest(**self.meta)
        self.ego_period_ns = int(1e9 / float(g("ego_rate_hz")))
        self._last_ego = -1
        self._ped_pos: Dict[str, tuple] = {}
        self._ego_xy: Optional[tuple] = None
        self._odom_prev: Optional[tuple] = None
        self._speed = 0.0
        self._last_watchdog = ""
        self._last_health = -1

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, "/splicev/backend_identity", self._on_identity, latched)
        self.create_subscription(String, "/splicev/results_json", self._on_result, 100)
        self.create_subscription(Odometry, "/ego/odometry_gt", self._on_odom, 100)
        self.create_subscription(TFMessage, "/splicev/truth/pedestrians", self._on_peds, 100)
        self.create_subscription(ControlState, "/splicev/control_state", self._on_control, 100)
        self.create_subscription(HazardArray, "/splicev/hazards", self._on_hazards, 20)
        self.create_subscription(String, "/ego/watchdog", self._on_watchdog, 20)
        self.create_subscription(PerceptionHealth, "/splicev/health", self._on_health, 20)
        self.create_subscription(Bool, "/splicev/episode_done", self._on_done, 1)
        self._hazards = []
        for cam in self.spec.cameras:
            if cam.gt_boxes:
                for kind in ("visible", "full"):
                    self.create_subscription(Detection2DArray, f"/ego/{cam.name}/gt_{kind}",
                                             lambda m, c=cam.camera_id, k=kind: self._on_gt(m, c, k), 50)
        self.snap_policy = SnapshotPolicy(float(g("snapshot_every_s")), float(g("snapshot_from_s")),
                                          float(g("snapshot_to_s")))
        self.snap_quality = int(g("snapshot_quality"))
        image_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        for topic in parse_topics(g("snapshot_topics")):
            self.create_subscription(Image, topic, lambda m, t=topic: self._on_snapshot(m, t), image_qos)
        self.create_timer(0.2, self._flush_truth)
        self.get_logger().info(f"recording {rid} -> {self.rec.dir}")

    def _on_snapshot(self, msg: Image, topic: str) -> None:
        stamp = stamp_to_ns(msg.header.stamp)
        if not self.snap_policy.due(topic, stamp):
            return
        try:
            img, fmt = image_to_array(msg)
        except ValueError as exc:
            self.get_logger().warning(f"snapshot {topic}: {exc}", throttle_duration_sec=5.0)
            return
        rgb = img if fmt == "rgb8" else img[..., ::-1]
        path = write_jpeg(snapshot_path(self.rec.dir, topic, stamp), rgb, self.snap_quality)
        self.rec.write("snapshots", index_entry(self.rec.dir, topic, stamp, path))

    def _on_identity(self, msg: String) -> None:
        try:
            ident = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        self.meta["comparator"] = {"name": self.meta["comparator"]["name"], "identity": ident,
                                   "kind": ident.get("kind"), "model_version": ident.get("model_version")}
        self.rec.manifest(**self.meta)

    def _on_result(self, msg: String) -> None:
        doc = json.loads(msg.data)
        self.rec.write("frames", doc)

    def _on_gt(self, msg: Detection2DArray, camera_id: int, kind: str) -> None:
        self.truth.add(camera_id, stamp_to_ns(msg.header.stamp), kind, gt_boxes(msg))

    def _flush_truth(self) -> None:
        for cam, stamp, boxes in self.truth.pop_ready():
            out = []
            for b in boxes:
                d = b.to_dict()
                pos = self._ped_pos.get(b.instance)
                if pos is not None and self._ego_xy is not None:
                    d["distance_m"] = math.hypot(pos[0] - self._ego_xy[0], pos[1] - self._ego_xy[1])
                out.append(d)
            self.rec.write("truth", {"camera_id": cam, "stamp_sim_ns": stamp, "boxes": out})

    def _on_odom(self, msg: Odometry) -> None:
        t = stamp_to_ns(msg.header.stamp)
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
        # world-frame speed by finite differences of consecutive messages (the controller does
        # the same); the publisher's first twist is differentiated against the origin
        if self._odom_prev is not None and t > self._odom_prev[0]:
            t0, x0, y0 = self._odom_prev
            self._speed = math.hypot(x - x0, y - y0) / ((t - t0) * 1e-9)
        self._odom_prev = (t, x, y)
        self._ego_xy = (x, y)
        if self._last_ego >= 0 and t - self._last_ego < self.ego_period_ns:
            return
        self._last_ego = t
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.rec.write("ego", {"t_ns": t, "x": x, "y": y, "yaw": yaw, "v": self._speed})

    def _on_peds(self, msg: TFMessage) -> None:
        for tr in msg.transforms:
            t = stamp_to_ns(tr.header.stamp)
            x, y = tr.transform.translation.x, tr.transform.translation.y
            self._ped_pos[tr.child_frame_id] = (x, y)
            self.rec.write("pedestrians", {"t_ns": t, "name": tr.child_frame_id, "x": x, "y": y})

    def _on_hazards(self, msg: HazardArray) -> None:
        self._hazards = [{"id": h.track_id, "s": h.s_m, "l": h.l_m, "confirmed": h.confirmed, "relevant": h.relevant,
                          "x": h.position.x, "y": h.position.y, "censored": h.censored, "coasting": h.coasting}
                         for h in msg.hazards]

    def _on_control(self, msg: ControlState) -> None:
        nan = lambda x: None if x != x else x  # noqa: E731
        self.rec.write("control", {"t_ns": stamp_to_ns(msg.header.stamp), "v": msg.v, "v_cmd": msg.v_cmd,
                                   "a_cmd": msg.a_cmd, "mode": msg.mode, "reason": msg.reason,
                                   "hazard_id": None if msg.hazard_id < 0 else msg.hazard_id,
                                   "hazard_gap_m": nan(msg.hazard_gap_m), "obs_age_s": nan(msg.obs_age_s),
                                   "hazards": self._hazards})

    def _on_watchdog(self, msg: String) -> None:
        state = msg.data.split(" ")[0]
        if state != self._last_watchdog:
            self._last_watchdog = state
            self.rec.write("events", {"t_ns": self.get_clock().now().nanoseconds, "kind": "watchdog", "data": msg.data})

    def _on_health(self, msg: PerceptionHealth) -> None:
        if msg.state != self._last_health:
            self._last_health = msg.state
            self.rec.write("events", {"t_ns": stamp_to_ns(msg.header.stamp), "kind": "perception_health",
                                      "state": int(msg.state), "detail": msg.detail})

    def _on_done(self, msg: Bool) -> None:
        if msg.data:
            self.rec.write("events", {"t_ns": self.get_clock().now().nanoseconds, "kind": "episode_done"})
            self._flush_truth()
            self.meta["counts"] = self.rec.counts()
            self.rec.manifest(**self.meta)

    def destroy_node(self):
        self._flush_truth()
        self.meta["counts"] = self.rec.counts()
        self.rec.manifest(**self.meta)
        self.rec.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = RecorderNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # rclpy can fail to take a message while SIGINT shuts the context down: that is the
        # end of the episode, not an error (the manifest is still finalised below)
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
