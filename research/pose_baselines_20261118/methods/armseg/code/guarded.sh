#!/usr/bin/env bash
# guarded.sh <log> <cmd...>: run cmd; kill it if the pod cgroup's anon memory exceeds 43 GB (limit 50 GB), so the
# kernel OOM killer never picks a training run.
LOG=$1; shift
"$@" > "$LOG" 2>&1 &
PID=$!
while kill -0 $PID 2>/dev/null; do
  A=$(awk '$1=="anon"{print $2}' /sys/fs/cgroup/memory.stat)
  if [ "$A" -gt 43000000000 ]; then echo "MEMGUARD kill at anon $A" >> "$LOG"; pkill -P $PID; kill $PID; fi
  sleep 2
done
