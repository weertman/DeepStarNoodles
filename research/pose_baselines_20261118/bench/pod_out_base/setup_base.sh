#!/usr/bin/env bash
# Install the four missing GPU-baseline venvs under /workspace/pb/bench/<key>/venv with each method's setup_env.sh.
# Deviation from the scripts: UV_LINK_MODE=hardlink (uv was copying from its cache; the pod disk has ~7 GB free),
# which only changes how files are placed, not which packages are installed. Stops if free disk < 2.5 GB.
set -uo pipefail
export UV_LINK_MODE=hardlink
B=/workspace/pb/bench; L=$B/setup_logs_base; mkdir -p $L
free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
run() { local k=$1; shift
  if [ "$(free_gb)" -lt 3 ]; then echo "== $k skipped: only $(free_gb) GB free"; return; fi
  echo "== $(date -Is) $k start ($(free_gb) GB free)"; ( "$@" ) > $L/$k.log 2>&1; echo "== $(date -Is) $k rc=$? ($(free_gb) GB free)"; }
for k in ${KEYS:-yolo_pose keypoint_rcnn dlc armseg}; do
  case $k in
    yolo_pose)     run $k env VENV=$B/yolo_pose/venv bash $B/yolo_pose/final/setup_env.sh ;;
    keypoint_rcnn) run $k env VENV=$B/keypoint_rcnn/venv bash $B/keypoint_rcnn/final/setup_env.sh ;;
    dlc)           run $k bash $B/dlc/final/setup_env.sh $B/dlc/venv ;;
    armseg)        run $k bash $B/armseg/final/setup_env.sh $B/armseg/venv ;;
  esac
done
echo "== ALL DONE $(date -Is) ($(free_gb) GB free)"
