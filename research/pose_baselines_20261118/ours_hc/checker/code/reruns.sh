#!/bin/bash
# Independent harness reruns (predictor + config -> run_predictor.py -> score.py) of each track's best and its control.
B=$CAMPAIGN
H=$B/ours_hc; C=$H/checker/reruns
PY=$PY
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
run() { # name predictor config
  taskset -c 12-23 $PY $B/harness/run_predictor.py --predictor $2 --config $3 --labels $B/data/val.jsonl --out $C/$1_preds.json > $C/$1_run.log 2>&1
  taskset -c 12-23 $PY $B/harness/score.py --pred $C/$1_preds.json --out $C/$1_score.json > /dev/null
  echo "$1 $(date +%T) $(tail -1 $C/$1_run.log)"
}
D=$H/fused/distill
run d4_by8   $D/best/predictor.py $D/best/config.json
run d4_sum   $D/best/predictor.py $D/best/config_sum.json
run c0_by8   $D/code/predictor.py $D/runs/c0_control/ep080_by8_config.json
run c0_sum   $D/code/predictor.py $D/runs/c0_control/ep080_config.json
for r in d1_maps d2_anchor d3_curves; do run ${r}_by8 $D/code/predictor.py $D/runs/$r/ep080_by8_config.json; done
run A_stage2 $H/fused/stage2/best/predictor.py $H/fused/stage2/best/config.json
BP=$H/basepilot
for r in bp_ctrl_e20 bp_ring2_e20 bp_ctrl_e20_s2 bp_ring2_e20_s2; do run $r $BP/code/predictor.py $BP/runs/$r/ep020_config.json; done
echo DONE
