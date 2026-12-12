P=$PY
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8
taskset -c 40-47 $P dump.py val wide_sw1 '{"suppress_duplicates": false, "tip_threshold": 0.1, "invalid_seed_threshold": 1.01, "smooth_window": 1}'
taskset -c 40-47 $P dump.py val wide_sw3 '{"suppress_duplicates": false, "tip_threshold": 0.1, "invalid_seed_threshold": 1.01, "smooth_window": 3}'
