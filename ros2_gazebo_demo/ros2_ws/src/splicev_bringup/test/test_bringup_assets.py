"""Launch helpers, launch-file syntax, the Gazebo GUI layout and the shipped example worlds
(no ROS installation needed)."""
import ast
import json
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from splicev_bringup.launch_util import (backend_timeout_s, comparator_name, gz_args, has_triggered, load_yaml,
                                         lockstep_frame_wait_s, lockstep_gui_config, perception_params, repo_root,
                                         resolve_config, resolve_latency_mode, resolve_pacing, truthy)

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "ros2_ws" / "src"
EXAMPLES = SRC / "splicev_gazebo" / "worlds" / "examples"


def test_repo_root_and_config_resolution(monkeypatch):
    monkeypatch.delenv("SPLICEV_HIL_ROOT", raising=False)
    assert repo_root() == ROOT
    assert resolve_config("configs/backends/mock.yaml") == str(ROOT / "configs" / "backends" / "mock.yaml")
    assert resolve_config("/abs/x.yaml") == "/abs/x.yaml"
    monkeypatch.setenv("SPLICEV_HIL_ROOT", str(ROOT))
    assert repo_root("/nonexistent/launch.py") == ROOT


def test_latency_mode_resolution():
    assert resolve_latency_mode("realtime", "auto") == "none"
    assert resolve_latency_mode("lockstep", "auto") == "deployment"
    assert resolve_latency_mode("lockstep", "measured") == "measured"
    assert resolve_latency_mode("lockstep", "declared") == "declared"
    with pytest.raises(ValueError):
        resolve_latency_mode("lockstep", "none")
    with pytest.raises(ValueError):
        resolve_latency_mode("realtime", "declared")
    with pytest.raises(ValueError):
        resolve_latency_mode("fast", "auto")


def test_perception_params_are_typed():
    cfg = load_yaml(str(ROOT / "configs" / "perception.yaml"))
    p = perception_params(cfg, str(EXAMPLES / "multicam_9"), "/b.yaml", comparator_name("/x/board_splicev.yaml"))
    assert p["comparator"] == "board_splicev"
    assert p["cameras"][0] == "front" and len(p["cameras"]) == 9 and p["camera_ids"] == list(range(9))
    assert isinstance(p["max_queue_ms"], float) and isinstance(p["result_timeout_s"], float)
    assert isinstance(p["max_in_flight"], int) and p["priorities"] == "0:0" and p["use_sim_time"] is True
    assert has_triggered(str(EXAMPLES / "multicam_9")) and not has_triggered(str(EXAMPLES / "smoke"))


def test_a_slow_board_is_waited_for(tmp_path):
    """YOLO26 on the A72 cores takes seconds: the backend file's per-frame limit reaches the
    perception pipeline (and, in the launch file, the lockstep driver's wait)."""
    board = tmp_path / "board-yolo26s-640.yaml"
    board.write_text("type: remote\nhost: 10.0.0.2\nport: 9902\nresult_timeout_s: 60\n")
    assert backend_timeout_s(str(board)) == 60.0
    assert backend_timeout_s(str(ROOT / "configs" / "backends" / "mock.yaml")) == 0.0
    assert backend_timeout_s(str(tmp_path / "missing.yaml")) == 0.0
    cfg = load_yaml(str(ROOT / "configs" / "perception.yaml"))
    assert perception_params(cfg, str(EXAMPLES / "smoke"), str(board), "b")["result_timeout_s"] == 60.0
    local = perception_params(cfg, str(EXAMPLES / "smoke"), str(ROOT / "configs" / "backends" / "mock.yaml"), "m")
    assert local["result_timeout_s"] == float(cfg.get("result_timeout_s", 0.5))
    assert lockstep_frame_wait_s(5.0, str(board)) == 65.0 and lockstep_frame_wait_s(90.0, str(board)) == 90.0
    assert lockstep_frame_wait_s(2.0, str(ROOT / "configs" / "backends" / "mock.yaml")) == 2.0      # untouched


def test_lockstep_runs_are_paced_by_the_detector_and_have_no_play_button(tmp_path):
    assert resolve_pacing("lockstep", "auto") and not resolve_pacing("realtime", "auto")
    assert not resolve_pacing("lockstep", "false") and resolve_pacing("realtime", "true")
    src = ROOT / "ros2_ws" / "src" / "splicev_gazebo" / "config" / "gui.config"
    assert "<play_pause>true</play_pause>" in src.read_text()
    text = Path(lockstep_gui_config(str(src), str(tmp_path))).read_text()
    assert "<play_pause>false</play_pause>" in text and "<step>false</step>" in text
    assert "<play_pause>true</play_pause>" not in text and "<step>true</step>" not in text
    assert text.count("<plugin ") == src.read_text().count("<plugin ")          # nothing else changes


def test_gz_args():
    assert gz_args("/w.sdf", gui=False, headless_rendering=True) == "-v 3 -s --headless-rendering /w.sdf"
    assert gz_args("/w.sdf", gui=True, gui_config="/g.config", verbosity=4) == "-v 4 --gui-config /g.config /w.sdf"
    assert "-r" not in gz_args("/w.sdf", gui=True).split()           # always loads paused
    assert shlex.split(gz_args("/my worlds/w.sdf", gui=False))[-1] == "/my worlds/w.sdf"
    assert truthy("True") and truthy("1") and not truthy("false")


@pytest.mark.parametrize("path", sorted((SRC / "splicev_bringup" / "launch").glob("*.launch.py")), ids=lambda p: p.name)
def test_launch_files_parse(path):
    tree = ast.parse(path.read_text())
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "generate_launch_description" in names


def test_gui_config_layout():
    text = (SRC / "splicev_gazebo" / "config" / "gui.config").read_text()
    body = text.split("?>", 1)[1]
    root = ET.fromstring(f"<root>{body}</root>")                    # gz-gui configs have several roots
    plugins = {p.get("filename"): p for p in root.findall("plugin")}
    assert plugins["MinimalScene"].findtext("engine") == "ogre2"
    for needed in ("MarkerManager", "CameraTracking", "WorldControl", "ImageDisplay", "GzSceneManager"):
        assert needed in plugins
    topics = {p.findtext("topic") for p in root.findall("plugin") if p.get("filename") == "ImageDisplay"}
    assert topics == {"/splicev/overlay", "/ego/front/image"}
    assert plugins["WorldControl"].findtext("start_paused") == "true"


def test_example_worlds_match_generator():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_example_worlds.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("name", ["smoke", "crossing_nominal", "crossing_critical", "multicam_9", "crowd_crossing",
                                  "crowd_dusk_dense"])
def test_example_bundle_consistency(name):
    d = EXAMPLES / name
    world = ET.parse(d / "world.sdf").getroot()
    assert world.get("version") == "1.10"
    sensors = world.find("world").find("plugin[@name='gz::sim::systems::Sensors']")
    assert sensors.findtext("render_engine") == "ogre2"
    spec = json.loads((d / "scenario.json").read_text())
    bridge = load_yaml(str(d / "bridge.yaml"))
    ros_topics = {e.get("ros_topic_name") for e in bridge}
    for cam in spec["cameras"]:
        assert f"/ego/{cam['name']}/image" in ros_topics
        assert (f"/ego/{cam['name']}/gt_visible" in ros_topics) == cam["gt_boxes"]
    services = [e for e in bridge if "service_name" in e]
    assert services and services[0]["service_name"] == f"/world/{spec['world_name']}/control"
    labels = json.loads((d / "labels.json").read_text())
    assert all(v["class_id"] in (0, 2) for v in labels.values())
