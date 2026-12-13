#!/bin/bash
# Round 5: wait for run_r4s4b.sh (px30) to finish, then start run_r5polar.sh (16 cores are shared, never both at once).
M=$CAMPAIGN/methods/classical
while pgrep -f run_r4s4b.sh > /dev/null; do sleep 30; done
cd $M/code && ./run_r5polar.sh > $M/runs/r5_polar.log 2>&1
