cd /workspace/pb
PY=methods/yolo_pose/venv/bin/python; F=methods/yolo_pose/final; A=methods/yolo_pose/audit
$PY harness/run_predictor.py --predictor $F/predictor.py --config $F/config_single.json --labels data/val.jsonl --batch 8 --out $A/val_preds_single.json > $A/single.log 2>&1
$PY harness/score.py --pred $A/val_preds_single.json --split val --out $A/val_metrics_single.json >> $A/single.log 2>&1
$PY harness/run_predictor.py --predictor $F/predictor.py --config $F/config.json --labels data/val.jsonl --batch 8 --out $A/val_preds.json > $A/best.log 2>&1
$PY harness/score.py --pred $A/val_preds.json --split val --out $A/val_metrics.json >> $A/best.log 2>&1
echo DONE > $A/done
