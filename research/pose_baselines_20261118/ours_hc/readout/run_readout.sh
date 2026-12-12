set -x
export CUDA_VISIBLE_DEVICES=1
cd $CAMPAIGN
S1="--predictor ours_hc/stage1/predictor.py --config ours_hc/stage1/config.json --batch 8"
FU="--predictor ours_hc/fused/stage1/best/predictor.py --config ours_hc/fused/stage1/best/config_r3_e22.json --batch 8"
$PY harness/run_predictor.py $FU --labels test_public/crops.jsonl --out ours_hc/readout/test_preds_fused_e22.json
for c in flip_i2 sleepy_t04A; do
  $PY harness/run_predictor.py $FU --labels viz/clips/$c/crops.jsonl --out viz/clips/$c/preds_base/fused.json
  $PY ours_hc/readout/dump_internals.py --crops viz/clips/$c/crops.jsonl --out ours_hc/readout/internals/$c --check viz/clips/$c/preds_base/fused.json
done
$PY ours_hc/readout/dump_internals.py --crops data/val.jsonl --uids $(cat ours_hc/readout/internals_val_uids.txt) --out ours_hc/readout/internals/val --check ours_hc/readout/val_preds_fused_e22.json
$PY harness/run_predictor.py $S1 --labels test_public/crops.jsonl --out ours_hc/readout/test_preds_stage1.json
for c in flip_i2 sleepy_t04A; do
  $PY harness/run_predictor.py $S1 --labels viz/clips/$c/crops.jsonl --out viz/clips/$c/preds_base/stage1.json
done
echo DONE
