#!/usr/bin/env bash
# Record the experiment's topics to an MCAP bag (alongside the recorder's run directory).
#
#   scripts/record_bag.sh <out_dir> [--images]
#
# Without --images the bag holds results, timing, control, hazards, truth and odometry
# (small); with --images it adds the front camera and the detector overlay (large).
set -euo pipefail
OUT="${1:?usage: record_bag.sh <out_dir> [--images]}"
TOPICS=(/clock /splicev/results_json /splicev/health /splicev/backend_identity /splicev/control_state
        /splicev/hazards /splicev/truth/pedestrians /ego/odometry_gt /ego/watchdog /splicev/episode_done
        /splicev/front/timing /splicev/front/detections /ego/front/gt_visible /ego/front/gt_full)
if [[ "${2:-}" == "--images" ]]; then
  TOPICS+=(/ego/front/image /ego/front/camera_info /splicev/overlay)
fi
exec ros2 bag record -s mcap -o "$OUT" "${TOPICS[@]}"
