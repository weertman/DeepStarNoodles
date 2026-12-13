#!/usr/bin/env bash
# round 4: snapshot the finished ConvNeXt CI and the crop-384 CI fine-tune, then their GT-anchor ceilings (oracle.py gtcen)
M=/workspace/pb/methods/sleap; cd $M; source code/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
for p in "td_ci_k8_cnxt_r3 r4_cicnx_final" "td_ci_k8_ft384 r4_ci384_final"; do set -- $p
  mkdir -p snap/$2; cp runs/$1/best.ckpt runs/$1/training_config.yaml snap/$2/; done
mkdir -p evals/oracle
for s in r4_cicnx_final r4_ci384_final r2_cift_final; do
  python code/oracle.py gtcen --ci snap/$s --out evals/oracle/$s.json > /dev/null 2> evals/oracle/$s.err
  (cd /workspace/pb && python harness/score.py --pred $M/evals/oracle/$s.json --split val --out $M/evals/oracle/$s.metrics.json > /dev/null)
  python -c "import json;m=json.load(open('evals/oracle/$s.metrics.json'));print('$s',m['precision'],m['recall'],m['f1'],m['group_macro_f1'],m['chamfer_median_px'])"
done
echo DONE
