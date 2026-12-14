#!/usr/bin/env bash
# The crowded scenes in the Gazebo GUI (Ogre2) with a detector in the loop, one world after the other.
#
#   scripts/showcase.sh [backend_config] [--video] [world ...] [-- launch arguments ...]
#
# --video          keep every overlay frame and write <world>/overlay.mp4 at the speed of simulated
#                  time (scripts/run_video.py): a smooth replay of a lockstep run whose live window
#                  moves in bursts because the world waits for a slow detector
# backend_config   default configs/backends/ultralytics_dpub.yaml (YOLO26-S, published weights, GPU)
# world            a shipped example (crowd_crossing, crowd_intertwined, crowd_dusk_dense, crowd_night,
#                  crossing_demo, ...) or a scenario folder; default: the four crowd worlds
# launch arguments passed to every episode, e.g. -- mode:=lockstep
#
# Every world opens in the Gazebo GUI with the detector overlay in the right-hand panel and runs one
# episode (realtime unless mode:=lockstep is given).  Closing the window ends that world early and
# goes on to the next; Ctrl-C stops the showcase (the worlds recorded so far still get the sheet).
# The overlay is kept every 0.5 s of simulation time; at the end the episodes are evaluated and put
# on one contact sheet:
#   runs/showcase/<date-time>/<world>/                the recorded runs
#   runs/showcase/<date-time>/contact_sheet.jpg       the overlays, one row per world
#   runs/showcase/<date-time>/contact_sheet.md        the evaluation of every run
# SPLICEV_DRY_RUN=1 prints the episodes' commands without starting anything.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EX="$ROOT/ros2_ws/src/splicev_gazebo/worlds/examples"
BACKEND="configs/backends/ultralytics_dpub.yaml"
if [[ $# -gt 0 && "$1" == *.yaml ]]; then BACKEND="$1"; shift; fi
WORLDS=()
VIDEO=0
while [[ $# -gt 0 && "$1" != "--" ]]; do
  if [[ "$1" == "--video" ]]; then VIDEO=1; else WORLDS+=("$1"); fi
  shift
done
EVERY=0.5
[[ "$VIDEO" == 1 ]] && EVERY=0.03
[[ $# -gt 0 && "$1" == "--" ]] && shift
[[ ${#WORLDS[@]} -eq 0 ]] && WORLDS=(crowd_crossing crowd_intertwined crowd_dusk_dense crowd_night)
OUT="$ROOT/runs/showcase/$(date +%Y%m%d-%H%M%S)"
DRY="${SPLICEV_DRY_RUN:-0}"
[[ "$DRY" == 1 ]] || mkdir -p "$OUT"
echo "backend $BACKEND; worlds ${WORLDS[*]}; runs in $OUT"
STOP=0
trap 'STOP=1' INT      # the episode's launch gets the same Ctrl-C and shuts down cleanly
for w in "${WORLDS[@]}"; do
  [[ "$STOP" == 1 ]] && { echo "stopped"; break; }
  dir="$w"
  [[ -d "$dir" ]] || dir="$EX/$w"
  if [[ ! -f "$dir/world.sdf" ]]; then echo "no scenario at $w (shipped: $(ls "$EX" | grep -v index.json | tr '\n' ' '))" >&2; continue; fi
  name="$(basename "$dir")"
  echo "=== $name"
  cmd=("$ROOT/scripts/run_sim.sh" "$dir" "$BACKEND" run_root:="$OUT" run_id:="$name"
       snapshot_topics:=/splicev/overlay snapshot_every_s:="$EVERY" "$@")
  if [[ "$DRY" == 1 ]]; then echo "${cmd[*]}"; continue; fi
  "${cmd[@]}"
  status=$?
  if [[ "$status" == 3 ]]; then echo "stopped: the backend does not answer (see above)"; break; fi
  [[ "$status" == 0 ]] || echo "$name: the launch ended with status $status"
done
[[ "$DRY" == 1 ]] && exit 0
python3 "$ROOT/scripts/contact_sheet.py" "$OUT" --out "$OUT/contact_sheet.jpg" \
  && echo "contact sheet: $OUT/contact_sheet.jpg  evaluations: $OUT/contact_sheet.md"
[[ "$VIDEO" == 1 ]] && python3 "$ROOT/scripts/run_video.py" "$OUT"
