#!/bin/bash
# queue_after.sh <tmux-session-to-wait-for> <log> <command...>
# Runs the command in /workspace/pb/methods/yolo_pose once the given tmux session has ended.
cd /workspace/pb/methods/yolo_pose
wait_for=$1; log=$2; shift 2
while tmux has-session -t "$wait_for" 2>/dev/null; do sleep 60; done
"$@" > "$log" 2>&1
