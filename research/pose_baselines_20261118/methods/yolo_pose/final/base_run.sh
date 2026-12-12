cd /workspace/pb
F=methods/yolo_pose/final
P=methods/yolo_pose/venv/bin/python
$P harness/run_predictor.py --predictor $F/predictor.py --config $F/config_base.json --labels data/val.jsonl --out $F/val_preds_base.json --batch 8 > $F/val_base_run.log 2>&1
echo val $? >> $F/base_runs.log
python3 harness/score.py --pred $F/val_preds_base.json --split val --out $F/val_metrics_base.json >> $F/val_base_run.log 2>&1
echo score $? >> $F/base_runs.log
$P harness/run_predictor.py --predictor $F/predictor.py --config $F/config_base.json --labels test_public/crops.jsonl --out $F/test_preds_base.json --batch 8 > $F/test_base_run.log 2>&1
echo test $? >> $F/base_runs.log
echo DONE >> $F/base_runs.log
