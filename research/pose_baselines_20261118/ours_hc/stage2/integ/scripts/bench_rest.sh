#!/bin/bash
# sequential batch-16 timing on GPU1 after bench_final: D-only, published-TTA8, stage 1
cd $CAMPAIGN
PY=$PY; O=ours_hc/stage2/final/e2e
while pgrep -f "bench_final_b16" > /dev/null; do sleep 5; done
for n in ens4_noheads published_tta8; do
  CUDA_VISIBLE_DEVICES=1 taskset -c 36-47 $PY harness/run_predictor.py --predictor ours_hc/stage2/final/predictor.py --config ours_hc/stage2/final/config_$n.json --labels data/val.jsonl --bench --batch-sizes 16 --bench-out $O/bench_${n}_b16.json > $O/bench_$n.log 2>&1
done
CUDA_VISIBLE_DEVICES=1 taskset -c 36-47 $PY harness/run_predictor.py --predictor ours_hc/stage1/predictor.py --config ours_hc/stage1/config.json --labels data/val.jsonl --bench --batch-sizes 16 --bench-out $O/bench_stage1_b16.json > $O/bench_stage1.log 2>&1
echo done > $O/bench_rest.done
