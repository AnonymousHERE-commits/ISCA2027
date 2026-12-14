"""Repository-level pytest configuration: make the ROS-free parts of every Python package
importable without a colcon build (the ROS nodes themselves are exercised in the ROS CI job)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for pkg in ("splicev_hil", "splicev_perception", "splicev_control", "splicev_evaluation", "splicev_bringup"):
    p = ROOT / "ros2_ws" / "src" / pkg
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
