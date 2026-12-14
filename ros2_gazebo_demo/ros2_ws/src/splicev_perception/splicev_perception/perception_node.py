"""Perception node: Gazebo camera frames -> detector backend -> detections, timing, overlay.

Topics (per camera ``<cam>`` of the scenario)
    sub  /ego/<cam>/image                       sensor_msgs/Image (Ogre2 render, rgb8)
    sub  /ego/<cam>/gt_visible, /gt_full        vision_msgs/Detection2DArray (oracle backend only)
    pub  /splicev/<cam>/detections              vision_msgs/Detection2DArray (header = capture stamp)
    pub  /splicev/<cam>/timing                  splicev_interfaces/FrameTiming (one per resolved frame)
    pub  /splicev/results_json                  std_msgs/String: the complete FrameResult (recorder,
                                                controller), plus t_resolved_sim_ns
    pub  /splicev/overlay                       sensor_msgs/Image: detections drawn on the *source*
                                                frame (bridged to Gazebo's Image Display)
    pub  /splicev/health                        splicev_interfaces/PerceptionHealth (5 Hz)
    pub  /splicev/backend_identity              std_msgs/String (transient local): backend identity

The camera callback only enqueues (latest-only per camera); detector calls happen on the
pipeline's worker threads, so a slow or remote detector never blocks the executor and every
offered frame resolves exactly once (OK, drop, timeout, fault).
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from splicev_hil.backends import make_backend
from splicev_hil.cli import load_config
from splicev_hil.control.latency import DeploymentLatency
from splicev_hil.pacing import DetectorPacer
from splicev_hil.pipeline import PerceptionPipeline
from splicev_hil.results import FrameRequest, FrameResult, Status
from splicev_hil.vision import COLOR_DET, draw_boxes, put_banner
from splicev_interfaces.msg import FrameTiming, PerceptionHealth

from .ros_conv import TruthCache, gt_boxes, image_fields, image_to_array, load_label_map, ns_to_stamp, stamp_to_ns

COCO_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def _nan(x: Optional[float]) -> float:
    return float("nan") if x is None else float(x)


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("splicev_perception")
        p = self.declare_parameter
        p("backend_config", "")
        p("scenario_dir", "")
        p("cameras", ["front"])
        p("camera_ids", [0])
        p("max_in_flight", 1)
        p("policy", "fifo")
        p("priorities", "0:0")
        p("result_timeout_s", 0.5)
        p("max_queue_ms", 0.0)
        p("max_result_age_s", 0.25)
        p("overlay_camera", "front")
        p("publish_overlay", True)
        p("comparator", "")
        p("overlay_min_score", 0.25)    # overlay only: boxes below this score are not drawn
        p("truth_wait_s", 2.0)          # oracle only: wall-clock wait for the frame's truth boxes
        p("truth_tolerance_ms", 5.0)    # oracle only: stamp tolerance between image and truth
        p("backend_wait_s", 15.0)       # remote only: how long to wait for the board service at start
        # lockstep: the detector takes a new frame once its previous result is released (the
        # controller's latency model, simulation time); frames captured meanwhile are DROPPED_BUSY
        p("pace_by_detector", False)
        p("latency_mode", "none")
        p("deployment_fixed_ms", 0.0)
        p("deployment_preprocess_ms", 0.0)
        p("declared_latency_ms", 0.0)
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        self.cameras: List[str] = list(g("cameras"))
        self.camera_ids: List[int] = [int(x) for x in g("camera_ids")]
        if len(self.camera_ids) != len(self.cameras):
            self.camera_ids = list(range(len(self.cameras)))
        self.cam_by_id = dict(zip(self.camera_ids, self.cameras))
        self.max_result_age_ns = int(float(g("max_result_age_s")) * 1e9)
        self.overlay_camera = g("overlay_camera")
        self.publish_overlay = bool(g("publish_overlay"))
        self.comparator = g("comparator") or "unnamed"
        self.overlay_min_score = float(g("overlay_min_score"))
        self._lock = threading.Lock()
        self._closing = False
        self.pacer: Optional[DetectorPacer] = None
        if bool(g("pace_by_detector")) and g("latency_mode") != "none":
            self.pacer = DetectorPacer(g("latency_mode"), DeploymentLatency(0.0, float(g("deployment_preprocess_ms")),
                                                                           float(g("deployment_fixed_ms"))),
                                       float(g("declared_latency_ms")))
        self._frame_ids = {c: 0 for c in self.camera_ids}
        self._recent = deque(maxlen=60)
        self._last_ok_stamp: Optional[int] = None
        self._counts = {"offered": 0, "completed": 0, "dropped": 0, "faults": 0}

        # ground truth for the oracle backend (never used by real detectors)
        self.truth: Optional[TruthCache] = None
        scen = g("scenario_dir")
        cfg_path = g("backend_config")
        if not cfg_path:
            raise RuntimeError("parameter backend_config is required (configs/backends/*.yaml)")
        cfg = load_config(os.path.expanduser(cfg_path))
        for key in ("splicev_repo", "checkpoint", "weights"):
            if isinstance(cfg.get(key), str):
                cfg[key] = os.path.expanduser(cfg[key])
        provider = None
        if cfg.get("type") == "oracle":
            if not scen:
                raise RuntimeError("the oracle backend needs scenario_dir (labels.json)")
            labels = json.loads(Path(scen, "labels.json").read_text())
            self.truth = TruthCache(load_label_map(labels))
            # The bounding-box cameras render after the RGB camera in the same render pass; with
            # software rendering that can take hundreds of milliseconds, so the oracle waits.
            wait_s, tol_ns = float(g("truth_wait_s")), int(float(g("truth_tolerance_ms")) * 1e6)
            provider = lambda cam, stamp: self.truth.get(cam, stamp, wait_s=wait_s, tolerance_ns=tol_ns)  # noqa: E731
        self.backend = make_backend(cfg, provider)
        if hasattr(self.backend, "wait_connected") and not self.backend.connected:
            where = f"{self.backend.host}:{self.backend.port}"
            wait_s = float(g("backend_wait_s"))
            self.get_logger().warning(f"perception: no board service at {where} yet ({self.backend.last_error}); "
                                      f"waiting up to {wait_s:.0f} s")
            if not self.backend.wait_connected(wait_s):
                target = cfg.get("ssh_target") or f"<user>@{self.backend.host}"
                raise RuntimeError(f"no board service at {where} after {wait_s:.0f} s ({self.backend.last_error}); "
                                   f"start it from the workstation: python3 scripts/versal.py start {target}")
        if hasattr(self.backend, "server_identity") and cfg.get("type") == "remote":
            from splicev_hil.backends.remote import release_mismatch
            why = release_mismatch(cfg.get("release"), self.backend.server_identity,
                                   cfg.get("ssh_target") or f"<user>@{self.backend.host}")
            if why:
                self.backend.close()
                raise RuntimeError(why)
        prio = {}
        for item in str(g("priorities")).split(","):
            if ":" in item:
                k, v = item.split(":")
                prio[int(k)] = int(v)
        self.pipeline = PerceptionPipeline(self.backend, self._on_result, int(g("max_in_flight")), g("policy"), prio,
                                           float(g("result_timeout_s")), float(g("max_queue_ms")))

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        image_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.pub_identity = self.create_publisher(String, "/splicev/backend_identity", latched)
        self.pub_results = self.create_publisher(String, "/splicev/results_json", 50)
        self.pub_health = self.create_publisher(PerceptionHealth, "/splicev/health", 10)
        self.pub_overlay = self.create_publisher(Image, "/splicev/overlay", 2)
        self.pub_det: Dict[int, object] = {}
        self.pub_timing: Dict[int, object] = {}
        for cid, cam in self.cam_by_id.items():
            self.pub_det[cid] = self.create_publisher(Detection2DArray, f"/splicev/{cam}/detections", 10)
            self.pub_timing[cid] = self.create_publisher(FrameTiming, f"/splicev/{cam}/timing", 50)
            # reliable: a best-effort reader drops large frames under load, and a frame that never
            # reaches the pipeline cannot be accounted for (or waited for in lockstep runs)
            self.create_subscription(Image, f"/ego/{cam}/image", lambda m, c=cid: self._on_image(m, c), image_qos)
            if self.truth is not None:
                self.create_subscription(Detection2DArray, f"/ego/{cam}/gt_visible",
                                         lambda m, c=cid: self.truth.add(c, stamp_to_ns(m.header.stamp), "visible",
                                                                         gt_boxes(m)), 10)
                self.create_subscription(Detection2DArray, f"/ego/{cam}/gt_full",
                                         lambda m, c=cid: self.truth.add(c, stamp_to_ns(m.header.stamp), "full",
                                                                         gt_boxes(m)), 10)
        self.create_timer(0.2, self._publish_health)
        self.create_timer(5.0, self._publish_identity)
        self._publish_identity()
        where = ""
        ident = getattr(self.backend, "server_identity", None)
        if ident:
            runner = ident.get("runner") or {}
            release = (runner.get("release") or {}).get("release")
            where = (f" at {self.backend.host}:{self.backend.port} on {ident.get('host')}"
                     f"{' (' + runner['where'] + ')' if runner.get('where') else ''}{', ' + release if release else ''}")
        self.get_logger().info(f"perception: backend {type(self.backend).__name__}{where} kind {self.backend.kind.name} "
                               f"model {self.backend.model_version}, cameras {self.cameras}")
        if self.pacer is not None:
            self.get_logger().info(f"perception: paced by the detector (lockstep, latency {self.pacer.latency_mode}): "
                                   "it takes a new frame once its previous result is released; frames captured "
                                   "meanwhile are DROPPED_BUSY, as on a real busy board")

    # ------------------------------------------------------------------ input
    def _on_image(self, msg: Image, camera_id: int) -> None:
        t_cb = time.monotonic_ns()
        try:
            img, fmt = image_to_array(msg)
        except ValueError as exc:
            self.get_logger().error(str(exc), throttle_duration_sec=5.0)
            return
        with self._lock:
            self._frame_ids[camera_id] += 1
            fid = self._frame_ids[camera_id]
            self._counts["offered"] += 1
        req = FrameRequest(fid, camera_id, stamp_to_ns(msg.header.stamp), img, fmt, t_cb,
                           {"frame": msg.header.frame_id})
        if self.pacer is not None:
            send, until = self.pacer.admit(camera_id, fid, req.stamp_sim_ns)
            if not send:
                self._on_result(FrameResult.failure(
                    req, Status.DROPPED_BUSY, self.backend.kind, self.backend.model_version,
                    f"detector busy until {until / 1e9:.3f} s (simulation time)"), req, paced_drop=True)
                return
        self.pipeline.submit(req)

    # ------------------------------------------------------------------ output
    def _on_result(self, res: FrameResult, req: FrameRequest, paced_drop: bool = False) -> None:
        if self._closing:
            return
        if self.pacer is not None and not paced_drop:
            self.pacer.resolved(res)
        try:
            self._handle_result(res, req, paced_drop)
        except Exception:  # noqa: BLE001
            if self._closing or not rclpy.ok():
                return          # a result that arrives while the episode shuts down
            raise

    def _handle_result(self, res: FrameResult, req: FrameRequest, paced_drop: bool) -> None:
        now_sim = self.get_clock().now().nanoseconds
        res.times["t_publish_ns"] = time.monotonic_ns()
        sec, nsec = ns_to_stamp(res.stamp_sim_ns)
        frame = req.meta.get("frame", "")
        with self._lock:
            self._recent.append(res.status)
            if res.status is Status.OK:
                self._counts["completed"] += 1
                self._last_ok_stamp = res.stamp_sim_ns if self._last_ok_stamp is None else max(self._last_ok_stamp,
                                                                                               res.stamp_sim_ns)
            elif res.status.is_drop:
                self._counts["dropped"] += 1
            else:
                self._counts["faults"] += 1

            arr = Detection2DArray()
            arr.header.stamp.sec, arr.header.stamp.nanosec = sec, nsec
            arr.header.frame_id = frame
            for d in res.detections:
                det = Detection2D()
                det.header = arr.header
                det.bbox.center.position.x = 0.5 * (d.x0 + d.x1)
                det.bbox.center.position.y = 0.5 * (d.y0 + d.y1)
                det.bbox.size_x = d.width
                det.bbox.size_y = d.height
                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = COCO_NAMES.get(d.class_id, str(d.class_id))
                hyp.hypothesis.score = d.score
                det.results.append(hyp)
                arr.detections.append(det)
            if res.camera_id in self.pub_det:
                self.pub_det[res.camera_id].publish(arr)

            tm = FrameTiming()
            tm.header = arr.header
            tm.camera_id = res.camera_id
            tm.frame_id = res.frame_id
            tm.status = int(res.status)
            tm.status_name = res.status.name
            tm.backend_kind = res.backend_kind.name
            tm.model_version = res.model_version
            tm.n_detections = len(res.detections)
            tm.host_callback_result_ms = _nan(res.host_latency_ms())
            tm.device_service_ms = _nan(res.device_service_ms())
            tm.board_response_ms = _nan(res.board_response_ms())
            tm.sim_age_ms = (now_sim - res.stamp_sim_ns) * 1e-6
            tm.error = res.error[:200]
            if res.camera_id in self.pub_timing:
                self.pub_timing[res.camera_id].publish(tm)

            doc = {"camera": self.cam_by_id.get(res.camera_id, str(res.camera_id)), "camera_id": res.camera_id,
                   "frame_id": res.frame_id, "stamp_sim_ns": res.stamp_sim_ns, "t_resolved_sim_ns": now_sim,
                   "comparator": self.comparator, "result": res.to_dict()}
            self.pub_results.publish(String(data=json.dumps(doc, separators=(",", ":"))))

        # a frame the busy detector never saw leaves the detector's last picture on screen
        if self.publish_overlay and not paced_drop and self.cam_by_id.get(res.camera_id) == self.overlay_camera:
            self._publish_overlay(res, req, tm.sim_age_ms)

    def _publish_overlay(self, res: FrameResult, req: FrameRequest, age_ms: float) -> None:
        img = np.ascontiguousarray(req.rgb()).copy()
        shown = [d for d in res.detections if d.score >= self.overlay_min_score]
        labels = [f"{COCO_NAMES.get(d.class_id, d.class_id)} {d.score:.2f}" for d in shown]
        draw_boxes(img, [(d.x0, d.y0, d.x1, d.y1) for d in shown], COLOR_DET, 2, labels)
        lat = res.host_latency_ms()
        dev = res.device_service_ms()
        head = f"{self.comparator} | {res.backend_kind.name}/{res.model_version} | {res.status.name}"
        if lat is not None:
            head += f" | host {lat:.1f} ms"
        put_banner(img, head)
        tail = f"age {age_ms:.1f} ms (sim)"
        if dev is not None:
            tail = f"device {dev:.3f} ms | " + tail
        if res.status is not Status.OK and res.error:
            tail = f"{res.error[:90]} | " + tail      # e.g. why the board did not answer
        put_banner(img[16:], tail)
        msg = Image()
        msg.header.stamp.sec, msg.header.stamp.nanosec = ns_to_stamp(res.stamp_sim_ns)
        msg.header.frame_id = req.meta.get("frame", "")
        for k, v in image_fields(img).items():
            setattr(msg, k, v)
        self.pub_overlay.publish(msg)

    def _publish_health(self) -> None:
        now = self.get_clock().now().nanoseconds
        with self._lock:
            recent = list(self._recent)
            age = None if self._last_ok_stamp is None else (now - self._last_ok_stamp) * 1e-9
            counts = dict(self._counts)
        h = PerceptionHealth()
        h.header.stamp = self.get_clock().now().to_msg()
        faults_tail = 0
        for s in reversed(recent):
            if s.is_fault:
                faults_tail += 1
            else:
                break
        ok_share = sum(1 for s in recent if s is Status.OK) / len(recent) if recent else 0.0
        if faults_tail >= 3:
            h.state, detail = PerceptionHealth.FAULT, f"{faults_tail} consecutive faults"
        elif age is None or age * 1e9 > self.max_result_age_ns:
            h.state, detail = PerceptionHealth.STALE, "no recent observation"
        elif ok_share < 0.5:
            h.state, detail = PerceptionHealth.DEGRADED, f"coverage {ok_share:.2f}"
        else:
            h.state, detail = PerceptionHealth.OK, ""
        h.last_observation_age_s = _nan(age)
        h.offered, h.completed, h.dropped, h.faults = (counts["offered"], counts["completed"], counts["dropped"],
                                                       counts["faults"])
        h.coverage_recent = ok_share
        h.backend_kind = self.backend.kind.name
        h.model_version = self.backend.model_version
        h.detail = detail
        self.pub_health.publish(h)

    def _publish_identity(self) -> None:
        try:
            ident = self.backend.identity()
        except Exception as exc:  # noqa: BLE001
            ident = {"error": str(exc)}
        ident["comparator"] = self.comparator
        self.pub_identity.publish(String(data=json.dumps(ident, default=str)))

    def destroy_node(self):
        self._closing = True
        self.pipeline.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionNode()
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
