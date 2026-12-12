#!/bin/sh
# final runs (all 160 seqs, 6 clips) + official harness evaluation, outputs in results/<name>/
set -e
cd $CAMPAIGN/ours_hc/temporal/cand_tube_hmm
for spec in 'tube_hmm|{"mode":"hmm","beta":0.5,"c_sw":1.0,"G":1,"beta_gap":0.5,"tau":0.29}' \
            'tube_hmm_spec_bh|{"mode":"hmm","beta":0.5,"c_sw":1.0,"G":2,"beta_gap":0.5}' \
            'tube_hmm_spec_recall|{"mode":"hmm","beta":2.0,"c_sw":0.5,"G":2,"beta_gap":0.5}' \
            'tube_hmm_identity|{"mode":"hmm","beta":1.0,"c_sw":0.0,"G":0,"beta_gap":0.5,"tau_floor":0.31}'; do
  name=${spec%%|*}; kw=${spec#*|}
  NPROC=16 $PY sweep.py final --name $name --kw "$kw"
  $PY $CAMPAIGN/ours_hc/temporal/harness/evaluate.py --method $name --preds_pseudo results/$name/preds_pseudo.json --preds_clips results/$name/preds_clips --out results/$name/metrics.json --nproc 16
done
