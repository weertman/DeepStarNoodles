set -x
export CUDA_VISIBLE_DEVICES=1
cd $CAMPAIGN
$PY harness/run_predictor.py --predictor ours_hc/stage1/predictor.py --config ours_hc/stage1/config.json --labels data/val.jsonl --out ours_hc/readout/val_preds_stage1.json --batch 8
$PY harness/score.py --pred ours_hc/readout/val_preds_stage1.json --out ours_hc/readout/val_score_stage1.json
$PY ours_hc/fused/stage1/code/tols.py ours_hc/readout/val_preds_stage1.json ours_hc/readout/val_score_stage1_tols.json
$PY harness/run_predictor.py --predictor ours_hc/fused/stage1/best/predictor.py --config ours_hc/fused/stage1/best/config_r3_e22.json --labels data/val.jsonl --out ours_hc/readout/val_preds_fused_e22.json --batch 8
$PY harness/score.py --pred ours_hc/readout/val_preds_fused_e22.json --out ours_hc/readout/val_score_fused_e22.json
$PY ours_hc/fused/stage1/code/tols.py ours_hc/readout/val_preds_fused_e22.json ours_hc/readout/val_score_fused_e22_tols.json
echo DONE
