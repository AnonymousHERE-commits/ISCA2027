"""Gazebo Harmonic world generation (SDF 1.10, Ogre2 rendering).

One function, :func:`world_sdf`, turns a :class:`ScenarioSpec` into a complete world:

* world systems: Physics, UserCommands, SceneBroadcaster, Sensors (``ogre2``), and the
  repository's ``splicev::PerceptionMarkers`` (detections drawn into the 3-D scene);
* scene and lights for the lighting level (Ogre2 directional sun with shadows, or street
  lights at night);
* the road: ground plane, asphalt, lane markings, parking strips, kerbs, sidewalks and
  seeded building facades;
* the ego vehicle: chassis, four wheels, Ackermann steering, an exact ground-truth
  OdometryPublisher, the ``splicev::CommandWatchdog`` command path, and per camera an RGB
  camera plus two colocated bounding-box cameras (visible and full 2-D boxes) with identical
  pose and intrinsics;
* occluders (labelled or not) and pedestrians -- skinned Fuel actors or primitive labelled
  mannequins -- each moved by ``splicev::PedestrianScript`` with the trigger rule of
  :mod:`scenarios.truth`.

Every topic name is derived from the spec, so the ROS bridge configuration can be generated
from the same object (:func:`bridge_entries`).
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence
from xml.sax.saxutils import escape

import numpy as np

from .spec import (BODY_HEIGHT, CameraSpec, EgoSpec, LightingSpec, OccluderSpec, PedestrianSpec, RoadSpec,
                   ScenarioSpec, ground_z)

SDF_VERSION = "1.10"
WALK_DAE = "https://fuel.gazebosim.org/1.0/Mingfei/models/actor/tip/files/meshes/walk.dae"
ANIMATION_X_VEL = 4.58837      # value of the upstream follow_actor example for walk.dae
ACTOR_ROOT_HEIGHT = 1.0        # walk.dae root height used by the upstream actor tutorial

PLUGIN_PEDESTRIAN = ("splicev_pedestrian_script", "splicev::PedestrianScript")
PLUGIN_WATCHDOG = ("splicev_command_watchdog", "splicev::CommandWatchdog")
PLUGIN_MARKERS = ("splicev_perception_markers", "splicev::PerceptionMarkers")

TOPIC_CMD = "/ego/cmd_vel"
TOPIC_CMD_SAFE = "/model/ego/cmd_vel_safe"
TOPIC_WATCHDOG = "/ego/watchdog"
TOPIC_ODOM_GT = "/model/ego/odometry_gt"
TOPIC_PED_TRUTH = "/splicev/truth/pedestrians"
TOPIC_MARKERS_IN = "/splicev/hazards_gz"
TOPIC_OVERLAY_GZ = "/splicev/overlay"
TOPIC_CHASE = "/ego/chase/image"

# Presentation camera (demos and figures only; never perceived, never part of the scenario id):
# behind and above the ego, looking down the lane.  x, z in metres from the model origin.
CHASE_CAMERA = {"x": -10.5, "z": 4.6, "pitch": 0.24, "hfov": 1.15, "width": 960, "height": 540, "rate_hz": 10.0}


def _v(*xs) -> str:
    return " ".join(_f(x) for x in xs)


def _f(x: float) -> str:
    s = f"{float(x):.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _rgba(c, a: float = 1.0) -> str:
    return _v(*c, a)


def _material(color, specular=0.2, emissive=None) -> str:
    em = f"<emissive>{_rgba(emissive)}</emissive>" if emissive else ""
    return (f"<material><ambient>{_rgba(color)}</ambient><diffuse>{_rgba(color)}</diffuse>"
            f"<specular>{_rgba((specular,) * 3)}</specular>{em}</material>")


def _box_visual(name: str, pose, size, color, specular=0.2, emissive=None) -> str:
    return (f'<visual name="{name}"><pose>{_v(*pose)}</pose><geometry><box><size>{_v(*size)}</size></box></geometry>'
            f"{_material(color, specular, emissive)}<cast_shadows>true</cast_shadows></visual>")


def _box_collision(name: str, pose, size) -> str:
    return f'<collision name="{name}"><pose>{_v(*pose)}</pose><geometry><box><size>{_v(*size)}</size></box></geometry></collision>'


def _inertial(mass: float, ixx: float, iyy: float, izz: float, pose=(0, 0, 0, 0, 0, 0)) -> str:
    return (f"<inertial><pose>{_v(*pose)}</pose><mass>{_f(mass)}</mass><inertia><ixx>{_f(ixx)}</ixx><ixy>0</ixy><ixz>0</ixz>"
            f"<iyy>{_f(iyy)}</iyy><iyz>0</iyz><izz>{_f(izz)}</izz></inertia></inertial>")


# --------------------------------------------------------------------------- scene

def _scene(light: LightingSpec) -> str:
    return (f"<scene><ambient>{_rgba(light.ambient)}</ambient><background>{_rgba(light.background)}</background>"
            f"<shadows>{'true' if light.shadows else 'false'}</shadows><grid>false</grid></scene>")


def _lights(light: LightingSpec, road: RoadSpec) -> str:
    d = np.asarray(light.sun_direction, dtype=float)
    d = d / np.linalg.norm(d)
    out = [f'<light type="directional" name="sun"><cast_shadows>{"true" if light.shadows else "false"}</cast_shadows>'
           f"<pose>0 0 60 0 0 0</pose><diffuse>{_rgba(light.sun_diffuse)}</diffuse>"
           f"<specular>{_rgba(light.sun_specular)}</specular><attenuation><range>2000</range><constant>0.9</constant>"
           f"<linear>0.01</linear><quadratic>0.001</quadratic></attenuation><direction>{_v(*d)}</direction></light>"]
    if light.street_lights:
        for i, x in enumerate(np.arange(road.x_min + 10.0, road.x_max, 25.0)):
            for side, y in (("r", -6.4), ("l", 6.4)):
                out.append(f'<light type="spot" name="street_{side}{i}"><cast_shadows>false</cast_shadows>'
                           f"<pose>{_v(x, y * 0.85, 7.0, 0, 0, 0)}</pose><diffuse>1 0.86 0.66 1</diffuse>"
                           f"<specular>0.2 0.2 0.2 1</specular><attenuation><range>30</range><constant>0.4</constant>"
                           f"<linear>0.05</linear><quadratic>0.004</quadratic></attenuation><direction>0 0 -1</direction>"
                           f"<spot><inner_angle>0.6</inner_angle><outer_angle>1.1</outer_angle><falloff>1.0</falloff></spot>"
                           f"</light>")
    return "\n".join(out)


# --------------------------------------------------------------------------- road

def _road(road: RoadSpec, seed: int) -> str:
    L = road.x_max - road.x_min
    cx = (road.x_max + road.x_min) / 2.0
    half = road.lane_width * road.lanes / 2.0
    vis: List[str] = []
    asphalt = (0.22, 0.22, 0.23)
    vis.append(_box_visual("asphalt", (cx, 0, 0.005, 0, 0, 0), (L, 2 * half, 0.01), asphalt, 0.05))
    for side, s in (("r", -1), ("l", 1)):
        py = s * (half + road.parking_width / 2.0)
        vis.append(_box_visual(f"parking_{side}", (cx, py, 0.005, 0, 0, 0), (L, road.parking_width, 0.01),
                               (0.26, 0.26, 0.27), 0.05))
        ky = s * (half + road.parking_width + 0.075)
        vis.append(_box_visual(f"kerb_{side}", (cx, ky, 0.075, 0, 0, 0), (L, 0.15, 0.15), (0.7, 0.7, 0.68)))
        wy = s * (half + road.parking_width + 0.15 + road.sidewalk_width / 2.0)
        vis.append(_box_visual(f"sidewalk_{side}", (cx, wy, 0.06, 0, 0, 0), (L, road.sidewalk_width, 0.12),
                               (0.62, 0.61, 0.58), 0.1))
        ey = s * (half - 0.15)
        vis.append(_box_visual(f"edge_line_{side}", (cx, ey, 0.012, 0, 0, 0), (L, 0.15, 0.004), (0.93, 0.93, 0.9)))
    x = road.x_min + 2.0
    k = 0
    while x + 3.0 < road.x_max:
        vis.append(_box_visual(f"centre_dash_{k}", (x + 1.5, 0, 0.012, 0, 0, 0), (3.0, 0.15, 0.004), (0.93, 0.93, 0.9)))
        x += 9.0
        k += 1
    if road.buildings:
        rng = np.random.default_rng([seed, 7])
        base = half + road.parking_width + 0.15 + road.sidewalk_width
        for side, s in (("r", -1), ("l", 1)):
            x = road.x_min
            k = 0
            while x < road.x_max:
                w = float(rng.uniform(9.0, 22.0))
                h = float(rng.uniform(6.0, 18.0))
                d = float(rng.uniform(8.0, 12.0))
                c = tuple(float(v) for v in rng.uniform([0.45, 0.4, 0.35], [0.85, 0.8, 0.75]))
                vis.append(_box_visual(f"facade_{side}{k}", (x + w / 2.0, s * (base + 1.0 + d / 2.0), h / 2.0, 0, 0, 0),
                                       (w - 0.6, d, h), c, 0.05))
                x += w
                k += 1
    ground = ('<model name="ground"><static>true</static><link name="link">'
              '<collision name="collision"><geometry><plane><normal>0 0 1</normal><size>1000 1000</size></plane></geometry>'
              "<surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision>"
              '<visual name="visual"><geometry><plane><normal>0 0 1</normal><size>1000 1000</size></plane></geometry>'
              f"{_material((0.36, 0.42, 0.3), 0.02)}</visual></link></model>")
    road_model = f'<model name="road"><static>true</static><link name="link">{"".join(vis)}</link></model>'
    return ground + "\n" + road_model


# --------------------------------------------------------------------------- ego

def _intrinsics(cam: CameraSpec) -> str:
    f = cam.fx
    return (f"<lens><intrinsics><fx>{_f(f)}</fx><fy>{_f(f)}</fy><cx>{_f(cam.width / 2)}</cx>"
            f"<cy>{_f(cam.height / 2)}</cy><s>0</s></intrinsics></lens>")


def _camera_block(cam: CameraSpec, sensor_type: str, suffix: str, topic: str, box_type: str = "") -> str:
    """One sensor at the camera mount.  The mount is given in the vehicle frame; the chassis
    link sits at the wheel-centre height, so z is shifted by the wheel radius in ``_ego``."""
    trig = (f"<triggered>true</triggered><trigger_topic>{cam.topic}/trigger</trigger_topic>" if cam.triggered else "")
    box = f"<box_type>{box_type}</box_type>" if box_type else ""
    fmt = "<format>R8G8B8</format>" if sensor_type == "camera" else ""
    info = f"<camera_info_topic>{cam.topic}/camera_info</camera_info_topic>" if sensor_type == "camera" else ""
    return (f'<sensor name="{cam.name}{suffix}" type="{sensor_type}"><pose>{{POSE}}</pose><always_on>true</always_on>'
            f"<update_rate>{_f(cam.rate_hz)}</update_rate><visualize>false</visualize><topic>{topic}</topic>"
            f'<camera name="{cam.name}{suffix}">{box}<horizontal_fov>{_f(cam.hfov)}</horizontal_fov>'
            f"<image><width>{cam.width}</width><height>{cam.height}</height>{fmt}</image>"
            f"<clip><near>{_f(cam.near)}</near><far>{_f(cam.far)}</far></clip>{_intrinsics(cam)}{info}{trig}"
            f"</camera></sensor>")


def camera_topics(cam: CameraSpec) -> Dict[str, str]:
    return {"image": f"{cam.topic}/image", "camera_info": f"{cam.topic}/camera_info",
            "gt_visible": f"{cam.topic}/gt_visible", "gt_full": f"{cam.topic}/gt_full",
            "trigger": f"{cam.topic}/trigger"}


def _chase_sensor(r: float) -> str:
    c = CHASE_CAMERA
    return (f'<sensor name="chase_camera" type="camera"><pose>{_v(c["x"], 0, c["z"] - r, 0, c["pitch"], 0)}</pose>'
            f'<always_on>true</always_on><update_rate>{_f(c["rate_hz"])}</update_rate><visualize>false</visualize>'
            f'<topic>{TOPIC_CHASE}</topic><camera name="chase_camera"><horizontal_fov>{_f(c["hfov"])}</horizontal_fov>'
            f'<image><width>{c["width"]}</width><height>{c["height"]}</height><format>R8G8B8</format></image>'
            "<clip><near>0.3</near><far>400</far></clip></camera></sensor>")


def _ego(ego: EgoSpec, cameras: Sequence[CameraSpec], watchdog: Dict[str, float], chase_camera: bool = False) -> str:
    r = ego.wheel_radius
    hw = ego.track / 2.0
    hb = ego.wheelbase / 2.0
    body_h = BODY_HEIGHT
    cab = (2.4, 1.7, 0.5)
    chassis_mass = ego.mass - 4 * 20.0 - 2 * 2.0
    L, W = ego.length, ego.width
    ixx = chassis_mass / 12.0 * (W ** 2 + body_h ** 2)
    iyy = chassis_mass / 12.0 * (L ** 2 + body_h ** 2)
    izz = chassis_mass / 12.0 * (L ** 2 + W ** 2)
    sensors = []
    for cam in cameras:
        pose = _v(cam.x, cam.y, cam.z - r, cam.roll, cam.pitch, cam.yaw)
        t = camera_topics(cam)
        sensors.append(_camera_block(cam, "camera", "_camera", t["image"]).replace("{POSE}", pose))
        if cam.gt_boxes:
            sensors.append(_camera_block(cam, "boundingbox_camera", "_gt_visible", t["gt_visible"], "2d").replace("{POSE}", pose))
            sensors.append(_camera_block(cam, "boundingbox_camera", "_gt_full", t["gt_full"], "full_2d").replace("{POSE}", pose))
    chassis = (f'<link name="chassis"><pose>0 0 {_f(r)} 0 0 0</pose>{_inertial(chassis_mass, ixx, iyy, izz, (0, 0, 0.45, 0, 0, 0))}'
               + _box_visual("body", (0, 0, 0.45, 0, 0, 0), (L, W, body_h), (0.12, 0.32, 0.62), 0.5)
               + _box_visual("cabin", (-0.2, 0, 0.9 + cab[2] / 2.0, 0, 0, 0), cab, (0.1, 0.12, 0.15), 0.8)
               + _box_collision("body_collision", (0, 0, 0.45, 0, 0, 0), (L, W, body_h))
               + "".join(sensors) + (_chase_sensor(r) if chase_camera else "") + "</link>")
    wheel_i = _inertial(20.0, 0.625, 1.089, 0.625)
    steer_i = _inertial(2.0, 0.01, 0.01, 0.01)

    def wheel(name: str, x: float, y: float) -> str:
        geom = f"<cylinder><radius>{_f(r)}</radius><length>0.22</length></cylinder>"
        return (f'<link name="{name}"><pose>{_v(x, y, r, 0, 0, 0)}</pose>{wheel_i}'
                f'<visual name="visual"><pose>0 0 0 {_f(math.pi / 2)} 0 0</pose><geometry>{geom}</geometry>'
                f"{_material((0.05, 0.05, 0.05), 0.1)}</visual>"
                f'<collision name="collision"><pose>0 0 0 {_f(math.pi / 2)} 0 0</pose><geometry>{geom}</geometry>'
                "<surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision></link>")

    def steer_link(name: str, x: float, y: float) -> str:
        return f'<link name="{name}"><pose>{_v(x, y, r, 0, 0, 0)}</pose>{steer_i}</link>'

    def revolute(name: str, parent: str, child: str, axis: str, limit: str = "") -> str:
        lim = limit or "<limit><lower>-1e16</lower><upper>1e16</upper></limit>"
        return (f'<joint name="{name}" type="revolute"><parent>{parent}</parent><child>{child}</child>'
                f"<axis><xyz>{axis}</xyz>{lim}</axis></joint>")

    # DART velocity control honours position limits only with an effort limit on the joint
    steer_lim = "<limit><lower>-0.6</lower><upper>0.6</upper><effort>1e6</effort></limit>"
    parts = [chassis,
             steer_link("front_left_steering_link", hb, hw), steer_link("front_right_steering_link", hb, -hw),
             wheel("front_left_wheel", hb, hw), wheel("front_right_wheel", hb, -hw),
             wheel("rear_left_wheel", -hb, hw), wheel("rear_right_wheel", -hb, -hw),
             revolute("front_left_steering_joint", "chassis", "front_left_steering_link", "0 0 1", steer_lim),
             revolute("front_right_steering_joint", "chassis", "front_right_steering_link", "0 0 1", steer_lim),
             revolute("front_left_wheel_joint", "front_left_steering_link", "front_left_wheel", "0 1 0"),
             revolute("front_right_wheel_joint", "front_right_steering_link", "front_right_wheel", "0 1 0"),
             revolute("rear_left_wheel_joint", "chassis", "rear_left_wheel", "0 1 0"),
             revolute("rear_right_wheel_joint", "chassis", "rear_right_wheel", "0 1 0")]
    plugins = (
        '<plugin filename="gz-sim-ackermann-steering-system" name="gz::sim::systems::AckermannSteering">'
        "<left_joint>front_left_wheel_joint</left_joint><left_joint>rear_left_wheel_joint</left_joint>"
        "<right_joint>front_right_wheel_joint</right_joint><right_joint>rear_right_wheel_joint</right_joint>"
        "<left_steering_joint>front_left_steering_joint</left_steering_joint>"
        "<right_steering_joint>front_right_steering_joint</right_steering_joint>"
        f"<kingpin_width>{_f(ego.track - 0.2)}</kingpin_width><steering_limit>0.55</steering_limit>"
        f"<wheel_base>{_f(ego.wheelbase)}</wheel_base><wheel_separation>{_f(ego.track)}</wheel_separation>"
        f"<wheel_radius>{_f(r)}</wheel_radius><min_velocity>-2</min_velocity><max_velocity>25</max_velocity>"
        "<min_acceleration>-10</min_acceleration><max_acceleration>4</max_acceleration>"
        f"<topic>{TOPIC_CMD_SAFE}</topic><odom_topic>/model/ego/odometry_wheel</odom_topic>"
        "<odom_publish_frequency>50</odom_publish_frequency></plugin>"
        '<plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">'
        f"<odom_frame>world</odom_frame><robot_base_frame>ego</robot_base_frame><odom_topic>{TOPIC_ODOM_GT}</odom_topic>"
        "<odom_publish_frequency>100</odom_publish_frequency><dimensions>3</dimensions></plugin>"
        f'<plugin filename="{PLUGIN_WATCHDOG[0]}" name="{PLUGIN_WATCHDOG[1]}">'
        f"<input_topic>{TOPIC_CMD}</input_topic><output_topic>{TOPIC_CMD_SAFE}</output_topic>"
        f"<status_topic>{TOPIC_WATCHDOG}</status_topic><timeout>{_f(watchdog['timeout'])}</timeout>"
        f"<max_decel>{_f(watchdog['max_decel'])}</max_decel><max_accel>{_f(watchdog['max_accel'])}</max_accel>"
        f"<timeout_decel>{_f(watchdog['timeout_decel'])}</timeout_decel><max_speed>{_f(watchdog['max_speed'])}</max_speed>"
        "<publish_rate>100</publish_rate></plugin>")
    return (f'<model name="ego"><pose>{_v(ego.x, ego.y, 0.0, 0, 0, ego.yaw)}</pose>' + "".join(parts) + plugins
            + "</model>")


# --------------------------------------------------------------------------- objects

CAR_KINDS = ("van", "suv", "sedan", "truck")
_WHEELS = {  # (x as a share of the length, wheel radius)
    "van": ((0.36, -0.36), 0.33), "suv": ((0.36, -0.36), 0.33), "sedan": ((0.34, -0.33), 0.31),
    "truck": ((0.37, -0.24, -0.38), 0.45),
}


def _occluder(o: OccluderSpec) -> str:
    label = (f'<plugin filename="gz-sim-label-system" name="gz::sim::systems::Label"><label>{o.label}</label></plugin>'
             if o.label else "")
    if o.kind == "pole":     # street-light pole: a cylinder with a lamp arm
        r = min(o.length, o.width) / 2.0
        geo = f"<cylinder><radius>{_f(r)}</radius><length>{_f(o.height)}</length></cylinder>"
        pose = f"<pose>{_v(0, 0, o.height / 2.0, 0, 0, 0)}</pose>"
        body = f'<visual name="pole">{pose}<geometry>{geo}</geometry>{_material(o.color, 0.4)}</visual>'
        arm = _box_visual("arm", (0, 0, o.height - 0.08, 0, 0, 0), (0.12, 1.1, 0.08), o.color, 0.4)
        coll = f'<collision name="pole_collision">{pose}<geometry>{geo}</geometry></collision>'
        return (f'<model name="{escape(o.name)}"><static>true</static><pose>{_v(o.x, o.y, 0, 0, 0, o.yaw)}</pose>'
                f'<link name="link">{body}{arm}{coll}</link>{label}</model>')
    h = o.height - o.clearance
    body = _box_visual("body", (0, 0, o.clearance + h / 2.0, 0, 0, 0), (o.length, o.width, h), o.color, 0.6)
    car = o.kind in CAR_KINDS
    glass = ""
    if car:
        glass = _box_visual("windscreen", (o.length / 2.0 - 0.02, 0, o.clearance + 0.72 * h, 0, 0, 0),
                            (0.06, o.width * 0.9, (0.22 if o.kind == "truck" else 0.3) * h), (0.08, 0.1, 0.12), 0.9)
    wheels = ""
    if car:
        xs, rw = _WHEELS[o.kind]
        k = 0
        for fx in xs:
            for side in (0.5, -0.5):
                wheels += (f'<visual name="wheel{k}"><pose>{_v(fx * o.length, side * (o.width - 0.1), rw, math.pi / 2, 0, 0)}'
                           f"</pose><geometry><cylinder><radius>{_f(rw)}</radius><length>0.2</length></cylinder></geometry>"
                           f"{_material((0.05, 0.05, 0.05), 0.1)}</visual>")
                k += 1
    coll = _box_collision("body_collision", (0, 0, o.clearance + h / 2.0, 0, 0, 0), (o.length, o.width, h))
    return (f'<model name="{escape(o.name)}"><static>true</static><pose>{_v(o.x, o.y, 0, 0, 0, o.yaw)}</pose>'
            f'<link name="link">{body}{glass}{wheels}{coll}</link>{label}</model>')


def _script_plugin(p: PedestrianSpec, ego: EgoSpec, height_offset=None) -> str:
    trig = (f"<trigger_gap>{_f(p.trigger_gap)}</trigger_gap>" if p.trigger_gap is not None else "")
    hz = f"<height_offset>{_f(height_offset)}</height_offset>" if height_offset is not None else ""
    return (f'<plugin filename="{PLUGIN_PEDESTRIAN[0]}" name="{PLUGIN_PEDESTRIAN[1]}">'
            f"<ego_model>ego</ego_model><ego_front_offset>{_f(ego.front_offset)}</ego_front_offset>{trig}"
            f"<start_delay>{_f(p.start_delay)}</start_delay><speed>{_f(p.speed)}</speed>"
            f"<start>{_v(*p.start)}</start><end>{_v(*p.end)}</end>{hz}"
            f"<animation_x_vel>{_f(ANIMATION_X_VEL)}</animation_x_vel><truth_topic>{TOPIC_PED_TRUTH}</truth_topic>"
            "</plugin>")


def _label(lbl: int) -> str:
    return f'<plugin filename="gz-sim-label-system" name="gz::sim::systems::Label"><label>{lbl}</label></plugin>'


def _pedestrian(p: PedestrianSpec, ego: EgoSpec, road: RoadSpec = RoadSpec()) -> str:
    z = ground_z(p, road)    # on a sidewalk the feet stand on the slab, not in it
    if p.asset == "actor":
        # origin at the walk.dae root height; the plugin sets the trajectory pose so that
        # world = origin * trajectory (gz::sim::Actor convention)
        hz = ACTOR_ROOT_HEIGHT + z if z else None
        return (f'<actor name="{escape(p.name)}"><pose>0 0 {_f(ACTOR_ROOT_HEIGHT)} 0 0 0</pose>'
                f"<skin><filename>{WALK_DAE}</filename><scale>1.0</scale></skin>"
                f'<animation name="walking"><filename>{WALK_DAE}</filename><interpolate_x>true</interpolate_x></animation>'
                f"{_label(p.label)}{_script_plugin(p, ego, hz)}</actor>")
    # primitive labelled mannequin: saturated, emissive red, so the mock detector's colour test
    # holds under every lighting level (shade, dusk, night) and no scenery colour passes it
    red, dark = (0.86, 0.08, 0.08), (0.75, 0.06, 0.06)
    s = p.height / 1.75
    vis = (_box_visual("legs", (0, 0, 0.43 * s, 0, 0, 0), (0.24, 0.42, 0.86 * s), dark, 0.2, dark)
           + _box_visual("torso", (0, 0, 1.17 * s, 0, 0, 0), (0.26, 0.5, 0.62 * s), red, 0.2, red)
           + f'<visual name="head"><pose>0 0 {_f(1.6 * s)} 0 0 0</pose><geometry><sphere><radius>{_f(0.12 * s)}</radius>'
           f"</sphere></geometry>{_material(red, 0.2, red)}</visual>")
    return (f'<model name="{escape(p.name)}"><static>true</static><pose>{_v(p.start[0], p.start[1], z, 0, 0, p.heading)}</pose>'
            f'<link name="link">{vis}</link>{_label(p.label)}{_script_plugin(p, ego, z if z else None)}</model>')


# --------------------------------------------------------------------------- world

def world_sdf(spec: ScenarioSpec, watchdog: Dict[str, float] = None, markers: bool = True,
              chase_camera: bool = False) -> str:
    """The world of a scenario.  ``chase_camera`` adds a presentation camera behind the ego
    (``/ego/chase/image``); it is not one of the spec's cameras, so perception never sees it
    and the scenario id does not change."""
    wd = {"timeout": 0.25, "max_decel": 8.0, "max_accel": 2.5, "timeout_decel": 4.0, "max_speed": 20.0}
    wd.update(watchdog or {})
    systems = (
        '<plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>'
        '<plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>'
        '<plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>'
        '<plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>')
    if markers:
        systems += (f'<plugin filename="{PLUGIN_MARKERS[0]}" name="{PLUGIN_MARKERS[1]}">'
                    f"<input_topic>{TOPIC_MARKERS_IN}</input_topic><namespace>splicev</namespace>"
                    "<lifetime>0.4</lifetime></plugin>")
    physics = (f'<physics name="lockstep" type="dart"><max_step_size>{_f(spec.physics_step_s)}</max_step_size>'
               "<real_time_factor>1.0</real_time_factor></physics>")
    body = [
        f'<?xml version="1.0" ?>',
        f"<!-- generated by splicev_hil.scenarios: family={spec.family} id={spec.scenario_id} seed={spec.seed} -->",
        f'<sdf version="{SDF_VERSION}">',
        f'<world name="{spec.world_name}">',
        physics,
        systems,
        "<gravity>0 0 -9.8</gravity>",
        _scene(spec.lighting),
        _lights(spec.lighting, spec.road),
        _road(spec.road, spec.seed),
        _ego(spec.ego, spec.cameras, wd, chase_camera),
    ]
    body += [_occluder(o) for o in spec.occluders]
    body += [_pedestrian(p, spec.ego, spec.road) for p in spec.pedestrians]
    body += ["</world>", "</sdf>", ""]
    return "\n".join(body)


def bridge_entries(spec: ScenarioSpec, chase_camera: bool = False) -> List[Dict[str, str]]:
    """ros_gz_bridge YAML entries for every topic of the scenario."""
    w = spec.world_name
    e = [
        {"ros_topic_name": "/clock", "gz_topic_name": "/clock", "ros_type_name": "rosgraph_msgs/msg/Clock",
         "gz_type_name": "gz.msgs.Clock", "direction": "GZ_TO_ROS"},
        {"ros_topic_name": "/ego/odometry_gt", "gz_topic_name": TOPIC_ODOM_GT, "ros_type_name": "nav_msgs/msg/Odometry",
         "gz_type_name": "gz.msgs.Odometry", "direction": "GZ_TO_ROS"},
        {"ros_topic_name": "/ego/cmd_vel", "gz_topic_name": TOPIC_CMD, "ros_type_name": "geometry_msgs/msg/Twist",
         "gz_type_name": "gz.msgs.Twist", "direction": "ROS_TO_GZ"},
        {"ros_topic_name": "/ego/watchdog", "gz_topic_name": TOPIC_WATCHDOG, "ros_type_name": "std_msgs/msg/String",
         "gz_type_name": "gz.msgs.StringMsg", "direction": "GZ_TO_ROS"},
        {"ros_topic_name": "/splicev/truth/pedestrians", "gz_topic_name": TOPIC_PED_TRUTH,
         "ros_type_name": "tf2_msgs/msg/TFMessage", "gz_type_name": "gz.msgs.Pose_V", "direction": "GZ_TO_ROS"},
        {"ros_topic_name": "/splicev/hazards_gz", "gz_topic_name": TOPIC_MARKERS_IN, "ros_type_name": "tf2_msgs/msg/TFMessage",
         "gz_type_name": "gz.msgs.Pose_V", "direction": "ROS_TO_GZ"},
        {"ros_topic_name": "/splicev/overlay", "gz_topic_name": TOPIC_OVERLAY_GZ, "ros_type_name": "sensor_msgs/msg/Image",
         "gz_type_name": "gz.msgs.Image", "direction": "ROS_TO_GZ"},
        {"ros_topic_name": f"/world/{w}/stats", "gz_topic_name": f"/world/{w}/stats",
         "ros_type_name": "ros_gz_interfaces/msg/WorldStatistics", "gz_type_name": "gz.msgs.WorldStatistics",
         "direction": "GZ_TO_ROS"},
    ]
    for cam in spec.cameras:
        t = camera_topics(cam)
        e.append({"ros_topic_name": t["image"], "gz_topic_name": t["image"], "ros_type_name": "sensor_msgs/msg/Image",
                  "gz_type_name": "gz.msgs.Image", "direction": "GZ_TO_ROS"})
        e.append({"ros_topic_name": t["camera_info"], "gz_topic_name": t["camera_info"],
                  "ros_type_name": "sensor_msgs/msg/CameraInfo", "gz_type_name": "gz.msgs.CameraInfo", "direction": "GZ_TO_ROS"})
        if cam.gt_boxes:
            for k in ("gt_visible", "gt_full"):
                e.append({"ros_topic_name": t[k], "gz_topic_name": t[k], "ros_type_name": "vision_msgs/msg/Detection2DArray",
                          "gz_type_name": "gz.msgs.AnnotatedAxisAligned2DBox_V", "direction": "GZ_TO_ROS"})
        if cam.triggered:
            e.append({"ros_topic_name": t["trigger"], "gz_topic_name": t["trigger"], "ros_type_name": "std_msgs/msg/Bool",
                      "gz_type_name": "gz.msgs.Boolean", "direction": "ROS_TO_GZ"})
    if chase_camera:
        e.append({"ros_topic_name": TOPIC_CHASE, "gz_topic_name": TOPIC_CHASE, "ros_type_name": "sensor_msgs/msg/Image",
                  "gz_type_name": "gz.msgs.Image", "direction": "GZ_TO_ROS"})
    return e


def bridge_services(spec: ScenarioSpec) -> List[Dict[str, str]]:
    w = spec.world_name
    return [{"service_name": f"/world/{w}/control", "ros_type_name": "ros_gz_interfaces/srv/ControlWorld",
             "gz_req_type_name": "gz.msgs.WorldControl", "gz_rep_type_name": "gz.msgs.Boolean"}]


def bridge_yaml(spec: ScenarioSpec, chase_camera: bool = False) -> str:
    """The ros_gz_bridge configuration file for this scenario (topics and the world-control
    service used by the lockstep driver)."""
    lines = ["# generated by splicev_hil.scenarios.sdf.bridge_yaml -- do not edit"]
    for ent in bridge_entries(spec, chase_camera) + bridge_services(spec):
        first = True
        for k, v in ent.items():
            lines.append(f"{'- ' if first else '  '}{k}: \"{v}\"")
            first = False
    return "\n".join(lines) + "\n"
