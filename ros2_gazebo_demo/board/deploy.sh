#!/usr/bin/env bash
# Install the board service on a VE2302 (PetaLinux or Ubuntu on the PS).
#
#   board/deploy.sh root@10.161.0.15 [--profile configs/boards/te0950.yaml] [--start mock]
#
# Copies the ROS-free core (splicev_hil, numpy only) and the configs to /opt/splicev-hil,
# installs the systemd units, and optionally starts the mock service.  The SPLICE-V runtime
# (splicev_ps, pyxrt, release.json, xclbin) is installed separately from the implementation.
set -euo pipefail
HOST="${1:?usage: deploy.sh user@board [--profile file] [--start mock|splicev]}"; shift
PROFILE="configs/boards/te0950.yaml"; START=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --start) START="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST=/opt/splicev-hil
ssh "$HOST" "mkdir -p $DEST && python3 -c 'import numpy; print(\"numpy\", numpy.__version__)'"
rsync -az --delete --exclude '__pycache__' --exclude 'test' \
  "$ROOT/ros2_ws/src/splicev_hil/splicev_hil" "$HOST:$DEST/"
rsync -az "$ROOT/configs" "$HOST:$DEST/"
sed "s#@PROFILE@#$DEST/$PROFILE#g" "$ROOT/board/splicev-hil-mock.service" | ssh "$HOST" "cat > /etc/systemd/system/splicev-hil-mock.service"
sed "s#@PROFILE@#$DEST/$PROFILE#g" "$ROOT/board/splicev-hil-splicev.service" | ssh "$HOST" "cat > /etc/systemd/system/splicev-hil-splicev.service"
ssh "$HOST" "systemctl daemon-reload"
if [[ -n "$START" ]]; then
  ssh "$HOST" "systemctl restart splicev-hil-$START && sleep 1 && systemctl --no-pager status splicev-hil-$START | head -5"
fi
echo "installed in $HOST:$DEST; probe from the workstation:"
echo "  python3 -m splicev_hil probe --host ${HOST#*@} --clock-samples 32 --hwmon"
