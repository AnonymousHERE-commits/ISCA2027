"""One episode: world + bridge + perception + fixed controller + recorder + episode driver.

    ros2 launch splicev_bringup experiment.launch.py \\
        scenario_dir:=generated_worlds/<id> backend_config:=configs/backends/board_splicev.yaml \\
        mode:=lockstep enable_motion:=true gui:=false headless_rendering:=true

mode            realtime  world runs freely (sim clock); latency as it happens
                lockstep  the world advances only when every captured frame is resolved and the
                          controller has ticked; latency re-applied on the sim clock.  With a
                          declared (or fixed deployment) latency the world runs on while the
                          detector works, up to the earliest release, at a steady pace
                          (pipelined, paced, max_rtf)
latency_mode    auto (realtime: none, lockstep: deployment) | none | measured | deployment |
                declared (lockstep: the same declared_latency_ms for every comparator)
enable_motion   false: the controller computes and publishes but commands zero speed

The launch ends when the episode driver exits (``duration_s`` of the scenario).
"""
import os

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

from splicev_bringup.launch_util import (comparator_name, has_triggered, load_yaml, lockstep_frame_wait_s,
                                         perception_params, resolve_config, resolve_latency_mode, resolve_pacing,
                                         result_horizon_ms, truthy)


def _setup(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    scen = os.path.abspath(os.path.expanduser(lc("scenario_dir")))
    backend = resolve_config(lc("backend_config"))
    perception_cfg = load_yaml(resolve_config(lc("perception_config")))
    controller_path = resolve_config(lc("controller_config"))
    controller_cfg = load_yaml(controller_path)
    mode = lc("mode")
    latency = resolve_latency_mode(mode, lc("latency_mode"))
    comparator = comparator_name(backend, lc("comparator"))
    sim = {"use_sim_time": True}

    world = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("splicev_bringup"), "launch",
                                                   "world.launch.py")),
        launch_arguments={"scenario_dir": scen, "gui": lc("gui"), "headless_rendering": lc("headless_rendering"),
                          "follow_ego": lc("follow_ego"), "follow_delay_s": lc("follow_delay_s"),
                          "verbosity": lc("verbosity"), "gz_partition": lc("gz_partition"),
                          "egl_vendor": lc("egl_vendor"), "mode": mode}.items())
    pacing = dict(pace_by_detector=resolve_pacing(mode, lc("pace_by_detector")), latency_mode=latency,
                  deployment_fixed_ms=float(lc("deployment_fixed_ms")),
                  deployment_preprocess_ms=float(lc("deployment_preprocess_ms")),
                  declared_latency_ms=float(lc("declared_latency_ms")))
    perception = Node(package="splicev_perception", executable="perception_node", name="splicev_perception",
                      output="screen",
                      parameters=[dict(perception_params(perception_cfg, scen, backend, comparator), **pacing)])
    controller = Node(package="splicev_control", executable="controller_node", name="splicev_controller",
                      output="screen",
                      parameters=[dict(sim, scenario_dir=scen, controller_config=controller_path, latency_mode=latency,
                                       deployment_fixed_ms=float(lc("deployment_fixed_ms")),
                                       deployment_preprocess_ms=float(lc("deployment_preprocess_ms")),
                                       declared_latency_ms=float(lc("declared_latency_ms")),
                                       enable_motion=truthy(lc("enable_motion")), camera_id=0)])
    driver = Node(package="splicev_evaluation", executable="lockstep_driver", name="splicev_episode", output="screen",
                  parameters=[dict(sim, scenario_dir=scen, mode=mode,
                                   control_rate_hz=float(controller_cfg.get("control_rate_hz", 50.0)),
                                   frame_wait_s=lockstep_frame_wait_s(float(lc("frame_wait_s")), backend),
                                   shutdown_at_end=not truthy(lc("keep_open")),
                                   result_horizon_ms=result_horizon_ms(mode, latency, float(lc("declared_latency_ms")),
                                                                       float(lc("deployment_fixed_ms")),
                                                                       float(lc("deployment_preprocess_ms")),
                                                                       truthy(lc("pipelined"))),
                                   paced=truthy(lc("paced")), max_rtf=float(lc("max_rtf")))])
    actions = [world, perception, controller, driver,
               RegisterEventHandler(OnProcessExit(target_action=driver, on_exit=[EmitEvent(event=Shutdown(
                   reason="episode finished"))]))]
    if truthy(lc("record")):
        actions.append(Node(package="splicev_evaluation", executable="recorder_node", name="splicev_recorder",
                            output="screen",
                            parameters=[dict(sim, run_root=os.path.abspath(os.path.expanduser(lc("run_root"))),
                                             run_id=lc("run_id"), scenario_dir=scen, comparator=comparator, mode=mode,
                                             latency_mode=latency, notes=lc("notes"),
                                             declared_latency_ms=float(lc("declared_latency_ms")),
                                             deployment_fixed_ms=float(lc("deployment_fixed_ms")),
                                             deployment_preprocess_ms=float(lc("deployment_preprocess_ms")),
                                             snapshot_topics=lc("snapshot_topics"),
                                             snapshot_every_s=float(lc("snapshot_every_s")),
                                             snapshot_from_s=float(lc("snapshot_from_s")),
                                             snapshot_to_s=float(lc("snapshot_to_s")))]))
    if has_triggered(scen):
        if mode == "lockstep":
            raise RuntimeError("triggered cameras are realtime-only; use mode:=realtime")
        actions.append(Node(package="splicev_evaluation", executable="camera_trigger", name="splicev_camera_trigger",
                            output="screen", parameters=[dict(sim, scenario_dir=scen, phase=lc("phase"))]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("scenario_dir"),
        DeclareLaunchArgument("backend_config", default_value="configs/backends/mock.yaml"),
        DeclareLaunchArgument("perception_config", default_value="configs/perception.yaml"),
        DeclareLaunchArgument("controller_config", default_value="configs/controller.yaml"),
        DeclareLaunchArgument("comparator", default_value="", description="default: backend config file stem"),
        DeclareLaunchArgument("mode", default_value="realtime", choices=["realtime", "lockstep"]),
        DeclareLaunchArgument("keep_open", default_value="false",
                              description="keep Gazebo open (paused) after the episode; close the window to finish"),
        DeclareLaunchArgument("pace_by_detector", default_value="auto",
                              description="auto (lockstep: yes) | true | false: in lockstep the detector takes a "
                                          "new frame once its previous result is released (simulation time)"),
        DeclareLaunchArgument("latency_mode", default_value="auto",
                              choices=["auto", "none", "measured", "deployment", "declared"]),
        DeclareLaunchArgument("declared_latency_ms", default_value="0.0",
                              description="latency_mode declared: the same latency for every comparator"),
        DeclareLaunchArgument("deployment_fixed_ms", default_value="0.0"),
        DeclareLaunchArgument("deployment_preprocess_ms", default_value="0.0"),
        DeclareLaunchArgument("pipelined", default_value="true",
                              description="lockstep with declared/deployment latency: the world runs on while the "
                                          "detector works, up to the earliest release (vehicle timing unchanged)"),
        DeclareLaunchArgument("paced", default_value="true",
                              description="pipelined lockstep: spread the steps over the detector's round trip "
                                          "(steady motion instead of bursts)"),
        DeclareLaunchArgument("max_rtf", default_value="1.0",
                              description="paced lockstep: never faster than this many times real time"),
        DeclareLaunchArgument("enable_motion", default_value="false"),
        DeclareLaunchArgument("frame_wait_s", default_value="5.0"),
        DeclareLaunchArgument("phase", default_value="aligned", choices=["aligned", "staggered"]),
        DeclareLaunchArgument("record", default_value="true"),
        DeclareLaunchArgument("run_root", default_value="runs"),
        DeclareLaunchArgument("run_id", default_value=""),
        DeclareLaunchArgument("gz_partition", default_value="", description="Gazebo transport partition (default: per launch)"),
        DeclareLaunchArgument("egl_vendor", default_value="auto",
                              description="auto: NVIDIA's EGL alone when its driver runs; system; or a vendor JSON"),
        DeclareLaunchArgument("notes", default_value=""),
        DeclareLaunchArgument("snapshot_topics", default_value="",
                              description="comma-separated image topics kept as JPEG in the run (figures only)"),
        DeclareLaunchArgument("snapshot_every_s", default_value="0.1"),
        DeclareLaunchArgument("snapshot_from_s", default_value="0.0"),
        DeclareLaunchArgument("snapshot_to_s", default_value="1e9"),
        DeclareLaunchArgument("follow_delay_s", default_value="8.0"),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("headless_rendering", default_value="false"),
        DeclareLaunchArgument("follow_ego", default_value="true"),
        DeclareLaunchArgument("verbosity", default_value="3"),
        OpaqueFunction(function=_setup),
    ])
