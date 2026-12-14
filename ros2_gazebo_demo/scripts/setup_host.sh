#!/usr/bin/env bash
# Workstation setup: Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic (through ros_gz), the workspace.
#
#   scripts/setup_host.sh            # install system packages, rosdep, build
#   scripts/setup_host.sh --build    # only (re)build the workspace
#
# Needs sudo for apt.  Python extras for the detector backends (ultralytics, torch) are not
# installed here; see docs/10_runbook.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS="$ROOT/ros2_ws"
DISTRO="${ROS_DISTRO:-jazzy}"

install_system() {
  . /etc/os-release
  if [[ "${VERSION_CODENAME}" != "noble" ]]; then
    echo "warning: ROS 2 Jazzy and Gazebo Harmonic target Ubuntu 24.04 (noble); found ${VERSION_CODENAME}" >&2
  fi
  sudo apt-get update
  sudo apt-get install -y software-properties-common curl gnupg lsb-release
  sudo add-apt-repository -y universe
  if [[ ! -f /etc/apt/sources.list.d/ros2.sources && ! -f /etc/apt/sources.list.d/ros2.list ]]; then
    # official ros2-apt-source package (keys and sources), falling back to the keyring method
    ver="$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
           | grep -F '"tag_name"' | awk -F'"' '{print $4}' || true)"
    if [[ -n "${ver}" ]] && curl -fsSL -o /tmp/ros2-apt-source.deb \
        "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ver}/ros2-apt-source_${ver}.${VERSION_CODENAME}_all.deb"; then
      sudo dpkg -i /tmp/ros2-apt-source.deb
    else
      sudo curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
      echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
http://packages.ros.org/ros2/ubuntu ${VERSION_CODENAME} main" | sudo tee /etc/apt/sources.list.d/ros2.list >/dev/null
    fi
  fi
  sudo apt-get update
  # ros-gz brings Gazebo Harmonic with its Ogre2 (ogre-next) render engine; the last line holds
  # the tools scripts/doctor.sh and board/deploy.sh use (GL/EGL info, USB, ping, ssh, rsync)
  sudo apt-get install -y \
    "ros-${DISTRO}-desktop" "ros-${DISTRO}-ros-gz" "ros-${DISTRO}-vision-msgs" \
    python3-colcon-common-extensions python3-rosdep python3-vcstool \
    python3-numpy python3-yaml python3-opencv python3-pytest python3-matplotlib python3-pil \
    libxml2-utils git git-lfs python3-venv \
    mesa-utils mesa-utils-extra usbutils iputils-ping openssh-client rsync
  if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then
    sudo rosdep init
  fi
  rosdep update
}

pull_weights() {
  # the published detector weights listed in weights/manifest.json: downloaded from their
  # source and kept only when the SHA-256 matches (weights/README.md)
  PYTHONPATH="$ROOT/ros2_ws/src/splicev_hil" python3 -m splicev_hil weights fetch || true
}

build_ws() {
  pull_weights
  # ROS setup files read unset variables (AMENT_TRACE_SETUP_FILES ...): no nounset from here on
  set +u
  # shellcheck disable=SC1090
  source "/opt/ros/${DISTRO}/setup.bash"
  cd "$WS"
  rosdep install --from-paths src --ignore-src -r -y --rosdistro "${DISTRO}"
  colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo
  echo
  echo "built. In every shell:"
  echo "  source /opt/ros/${DISTRO}/setup.bash && source ${WS}/install/setup.bash"
  echo "  export SPLICEV_HIL_ROOT=${ROOT}"
}

if [[ "${1:-}" != "--build" ]]; then
  install_system
fi
build_ws
