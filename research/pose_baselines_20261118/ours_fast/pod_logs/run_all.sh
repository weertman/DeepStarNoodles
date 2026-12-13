set -u
D=/workspace/pb/bench/ours_fast; P=$D/venv/bin/python
echo "== $(date -Is) rep1"
bash /workspace/pb/bench/bench_one.sh ours_fast_base 1 $P $D/ours_fast_predictor.py $D/ours_fast_pod.json 0 cuda $D/env.sh
echo "== $(date -Is) test preds"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
source $D/env.sh; cd /workspace/pb
$P harness/run_predictor.py --predictor $D/ours_fast_predictor.py --config $D/ours_fast_pod.json --labels /workspace/pb/test_public/crops.jsonl --out $D/test_preds_base.json > $D/test_run.log 2>&1; echo "test rc $?"
echo "== $(date -Is) rep2"
bash /workspace/pb/bench/bench_one.sh ours_fast_base 2 $P $D/ours_fast_predictor.py $D/ours_fast_pod.json 0 cuda $D/env.sh
echo "== $(date -Is) complexity"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
cd /workspace/pb; $P harness/complexity.py --predictor $D/ours_fast_predictor.py --config $D/ours_fast_pod.json --labels data/val.jsonl --crops 50 --out $D/complexity_ours_fast_base.json --weights /workspace/pb/ours_models/hydra.pt /workspace/pb/ours_models/tracer.pt > $D/complexity.log 2>&1; echo "cx rc $?"
echo "== $(date -Is) all done"
