#!/bin/bash
# Evaluate the M1 students' snapshots as they appear (ep 60 / 70 / 80): evalrun.sh (evalvar sweep -> config -> harness ->
# score -> tols) for each, then the dense-map quality at ep 80 (evaluate.py --quick, val).
D=$CAMPAIGN/ours_hc/fused/distill
PY=$PY
STUDENTS=${STUDENTS:-"c0_control d1_maps d2_anchor d3_curves"}
for ep in 060 070 080; do
  for s in $STUDENTS; do
    until [ -f $D/runs/$s/ep$ep.pt ]; do sleep 60; done
    sleep 30
    echo "$(date) eval $s ep$ep"
    bash $D/code/evalrun.sh $D/runs/$s/ep$ep.pt $D/runs/$s/ep$ep || echo "eval failed $s $ep"
    $PY -c "import json;d=json.load(open('$D/runs/$s/ep${ep}_score.json'));t=json.load(open('$D/runs/$s/ep${ep}_tols.json'));print('$s ep$ep harness F1@8', d['f1'], 'P', d['precision'], 'R', d['recall'], 'F1@4', t['f1_4'])" 2>&1 | cut -c1-600
  done
done
for s in $STUDENTS; do
  echo "$(date) dense $s"
  (cd $D/code && CUDA_VISIBLE_DEVICES=1 taskset -c 24-35 $PY evaluate.py --ckpt $D/runs/$s/ep080.pt --quick --out $D/runs/$s/dense_ep080.json > $D/runs/$s/dense_ep080.log 2>&1) || echo "dense failed $s"
done
echo "$(date) chain done"
