P=$PY
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8
for s in val train1000; do
taskset -c 48-55 $P dump.py $s wide '{"suppress_duplicates": false, "tip_threshold": 0.1, "invalid_seed_threshold": 1.01}'
taskset -c 48-55 $P dump.py $s base '{}'
done
