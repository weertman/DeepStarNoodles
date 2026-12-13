#!/bin/bash
# Copy runs/NAME/last.pt to last_eN.pt after every completed epoch (the trainer overwrites last.pt).
# usage: snapshot_epochs.sh NAME   (exits when the trainer writes summary.json)
D=$CAMPAIGN/ours_hc/stage2/runs/$1; seen=0
while [ ! -f $D/summary.json ] || [ $seen -lt $(( $(wc -l < $D/metrics.csv) - 1 )) ]; do
  if [ -f $D/metrics.csv ]; then n=$(( $(wc -l < $D/metrics.csv) - 1 ))
    if [ $n -gt $seen ]; then sleep 20; cp $D/last.pt $D/last_e$n.pt; seen=$n; echo "epoch $n snapshot"; fi; fi
  sleep 15; done
