"""Gazebo Harmonic (Ogre2) with a generated scenario bundle and its ros_gz bridge.

    ros2 launch splicev_bringup world.launch.py scenario_dir:=generated_worlds/<id> [gui:=false]

The world loads paused; ``experiment.launch.py`` adds the episode driver that starts it.

Every launch uses its own Gazebo transport partition (``gz_partition``, default
``splicev_<pid>``, printed at start-up), so a server left over from an earlier episode can never
answer this episode's bridge or driver.  Use ``GZ_PARTITION=<name> gz topic -l`` to inspect it;
``scripts/gz_reap.py <name>`` stops whatever of the run outlived the launch.

Gazebo runs as ``gz sim`` itself, not through ``ros_gz_sim``'s ``gz_sim.launch.py``: that file
starts ``/bin/sh -c "ruby $(which gz) sim ..."``, and launch's SIGINT then reaches only the
shell -- after 20 s launch kills the shell and Gazebo's server and GUI live on as orphans.
Signalled directly, ``gz sim`` stops the GUI (which ignores SIGINT: killed after 5 s), then the
server.  The workspace's environment hooks put the splicev plugins and worlds on Gazebo's paths.

``egl_vendor`` (default ``auto``) gives EGL NVIDIA's vendor alone when the NVIDIA driver runs:
no Mesa probing of the NVIDIA GPU, and headless rendering stays on it (``system``: unchanged).
"""
import os
import shlex
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction, SetEnvironmentVariable,
                            Shutdown, TimerAction)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from splicev_bringup.launch_util import egl_vendor, gz_args, lockstep_gui_config, truthy


def _setup(context):
    scen = os.path.abspath(os.path.expanduser(LaunchConfiguration("scenario_dir").perform(context)))
    world = os.path.join(scen, "world.sdf")
    bridge = os.path.join(scen, "bridge.yaml")
    for f in (world, bridge):
        if not os.path.isfile(f):
            raise RuntimeError(f"{f} not found: generate the bundle with `splicev-hil scenarios <experiment.yaml>`")
    gui = truthy(LaunchConfiguration("gui").perform(context))
    gui_config = LaunchConfiguration("gui_config").perform(context) or os.path.join(
        get_package_share_directory("splicev_gazebo"), "config", "gui.config")
    if gui and LaunchConfiguration("mode").perform(context) == "lockstep":
        gui_config = lockstep_gui_config(gui_config, tempfile.gettempdir())   # no Play/Step: the driver steps
    args = gz_args(world, gui, truthy(LaunchConfiguration("headless_rendering").perform(context)),
                   int(LaunchConfiguration("verbosity").perform(context)), gui_config)
    partition = LaunchConfiguration("gz_partition").perform(context) or f"splicev_{os.getpid()}"
    actions = [
        SetEnvironmentVariable("GZ_PARTITION", partition),
        LogInfo(msg=f"Gazebo transport partition: {partition}"),
    ]
    egl = egl_vendor(LaunchConfiguration("egl_vendor").perform(context))
    if egl:
        actions += [SetEnvironmentVariable("__EGL_VENDOR_LIBRARY_FILENAMES", egl),
                    LogInfo(msg=f"EGL vendor: {egl}")]
    actions += [
        # no shell in between, so SIGINT reaches gz sim; the episode ends when Gazebo does
        ExecuteProcess(cmd=["gz", "sim", *shlex.split(args)], name="gazebo", output="screen",
                       sigterm_timeout="20", on_exit=Shutdown(reason="Gazebo exited")),
        Node(package="ros_gz_bridge", executable="parameter_bridge", name="splicev_bridge", output="screen",
             parameters=[{"config_file": bridge, "use_sim_time": True}]),
    ]
    if gui and truthy(LaunchConfiguration("follow_ego").perform(context)):
        # CameraTracking GUI plugin: follow the ego from behind and above
        actions.append(TimerAction(period=float(LaunchConfiguration("follow_delay_s").perform(context)), actions=[
            ExecuteProcess(cmd=["gz", "service", "-s", "/gui/follow", "--reqtype", "gz.msgs.StringMsg",
                                "--reptype", "gz.msgs.Boolean", "--timeout", "3000", "--req", 'data: "ego"'],
                           output="log"),
            ExecuteProcess(cmd=["gz", "service", "-s", "/gui/follow/offset", "--reqtype", "gz.msgs.Vector3d",
                                "--reptype", "gz.msgs.Boolean", "--timeout", "3000", "--req",
                                "x: -14.0, y: 0.0, z: 6.0"], output="log"),
        ]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("scenario_dir", description="generated scenario bundle (world.sdf, bridge.yaml, ...)"),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("gui_config", default_value="", description="default: splicev_gazebo/config/gui.config"),
        DeclareLaunchArgument("mode", default_value="realtime", description="lockstep: the GUI has no Play/Step"),
        DeclareLaunchArgument("headless_rendering", default_value="false", description="server-only EGL rendering"),
        DeclareLaunchArgument("gz_partition", default_value="", description="Gazebo transport partition (default: per launch)"),
        DeclareLaunchArgument("egl_vendor", default_value="auto",
                              description="auto: NVIDIA's EGL alone when its driver runs; system; or a vendor JSON"),
        DeclareLaunchArgument("follow_ego", default_value="true"),
        DeclareLaunchArgument("follow_delay_s", default_value="8.0", description="wait for the GUI before following"),
        DeclareLaunchArgument("verbosity", default_value="3"),
        OpaqueFunction(function=_setup),
    ])
