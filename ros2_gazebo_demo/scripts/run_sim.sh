#!/usr/bin/env bash
# One episode with the Gazebo GUI, for demonstrations and debugging.
#
#   scripts/run_sim.sh [scenario_dir] [backend_config] [extra launch arguments...]
#
# Defaults: the shipped smoke world with the mock detector, realtime, motion enabled, runs
# recorded under runs/interactive (launch arguments given here replace these defaults).
# Example: the critical occluded crossing with the oracle, in lockstep:
#   scripts/run_sim.sh ros2_ws/src/splicev_gazebo/worlds/examples/crossing_critical \
#       configs/backends/oracle_perfect.yaml mode:=lockstep
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCEN="${1:-$ROOT/ros2_ws/src/splicev_gazebo/worlds/examples/smoke}"
BACKEND="${2:-configs/backends/mock.yaml}"
shift $(( $# > 2 ? 2 : $# )) || true
export SPLICEV_HIL_ROOT="$ROOT"
# a board backend must answer before anything starts: without it the run has no detections
if ! PYTHONPATH="$ROOT/ros2_ws/src/splicev_hil${PYTHONPATH:+:$PYTHONPATH}" \
    python3 -m splicev_hil backend-check "$BACKEND"; then
  echo "run_sim: nothing started" >&2
  exit 3
fi
set +u   # ROS setup files read unset variables
if [[ -z "${AMENT_PREFIX_PATH:-}" ]]; then
  # shellcheck disable=SC1091
  source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
fi
if ! ros2 pkg prefix splicev_bringup >/dev/null 2>&1; then
  if [[ -f "$ROOT/ros2_ws/install/setup.bash" ]]; then
    # shellcheck disable=SC1091
    source "$ROOT/ros2_ws/install/setup.bash"
  else
    echo "the workspace is not built yet: scripts/setup_host.sh --build" >&2
    exit 1
  fi
fi
set -u
# the run's Gazebo transport partition: everything the launch starts carries it, so whatever
# outlives the launch (Gazebo slow to stop) is found and stopped afterwards, and nothing else
PART=""
for arg in "$@"; do
  if [[ "$arg" == gz_partition:=* ]]; then PART="${arg#gz_partition:=}"; fi
done
if [[ -z "$PART" ]]; then
  PART="splicev_sim_$$"
  set -- "$@" gz_partition:="$PART"
fi
given() { local k="$1"; shift; local a; for a in "$@"; do [[ "$a" == "$k":=* ]] && return 0; done; return 1; }
DEFAULTS=()
given enable_motion "$@" || DEFAULTS+=(enable_motion:=true)
given run_root "$@" || DEFAULTS+=(run_root:="$ROOT/runs/interactive")
trap 'python3 "$ROOT/scripts/gz_reap.py" "$PART" --grace-s 3 || true' EXIT
echo "Gazebo partition $PART  (inspect: GZ_PARTITION=$PART gz topic -l)"
cd "$ROOT"
GZ_PARTITION="$PART" ros2 launch splicev_bringup experiment.launch.py \
  scenario_dir:="$(realpath "$SCEN")" backend_config:="$BACKEND" "${DEFAULTS[@]}" "$@"
