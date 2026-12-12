#!/usr/bin/env bash
# preliminary timing on pose-b: first N val crops (default 160) at batch sizes 1, 8, 32
M=/workspace/pb/methods/sleap; F=$M/final; N=${1:-160}
source $M/venv/bin/activate
export LD_LIBRARY_PATH=$M/syslib/root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
cd /workspace/pb
( while true; do echo "$(date -u +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) | $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';')"; sleep 30; done ) > $F/prelim_timing_gpu.log 2>&1 &
MON=$!
python harness/run_predictor.py --predictor $F/predictor.py --config $F/config.json --labels data/val.jsonl \
  --bench --batch-sizes 1,8,32 --bench-crops $N --bench-out $F/prelim_timing.json
kill $MON
