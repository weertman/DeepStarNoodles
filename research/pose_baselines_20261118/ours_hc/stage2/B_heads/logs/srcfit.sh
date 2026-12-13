#!/bin/bash
# equal-size (256 train crops) comparison of data sources for refitting the stage-1 parts
cd $CAMPAIGN/ours_hc/stage2/B_heads
PY=$PY
for s in cj blur6 ep020 ep040 ep070; do
  while [ ! -f data/probe/$s.pkl ]; do sleep 20; done; sleep 5
  taskset -c 12-21,25,27 $PY fit_s1.py --data data/probe/$s.pkl --out runs/S1_${s}probe/models.pkl > logs/srcfit_$s.log 2>&1
  taskset -c 12-21,25,27 $PY evalh.py --heads runs/S1_${s}probe --models runs/S1_${s}probe/models.pkl --variants base --tag _${s}probe 2>&1 | grep F1
done
