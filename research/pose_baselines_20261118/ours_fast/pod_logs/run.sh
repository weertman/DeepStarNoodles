source /workspace/pb/bench/ours_fast/env.sh; cd /workspace/pb
P=/workspace/pb/bench/ours_fast/venv/bin/python
for cfg in bench/ours_fast/ours_fast_pod.json bench/ours_fast/screen/blocking.json bench/ours_fast/ours_fast_pod.json bench/ours_fast/screen/blocking.json; do
  n=$(basename $cfg .json); nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
  $P harness/run_predictor.py --predictor bench/ours_fast/ours_fast_predictor.py --config $cfg --labels data/val.jsonl --bench --batch-sizes 1,8 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); print(\"$n\", {k:v for k,v in d[\"by_batch\"].items()})"
done
