# armseg (frozen 2026-11-18): arm instance segmentation with YOLO26-seg + mask centrelines

## Method in plain words

Each annotated arm of the central star is turned into one instance mask for training: a band around the arm's
polyline whose half-width is 0.13 x the crop's median arm length (clipped to at most 30 px) at the base and tapers
to half that at the tip. Where bands of neighbouring arms overlap near the disc, each pixel goes to the arm whose
centreline is nearest relative to its local half-width. Neighbouring, unannotated stars stay in the image without
labels, so the model learns to ignore them. Ultralytics YOLO26-seg (COCO-pretrained, standard model family) is
trained on these masks, one class ("arm").

At inference the frozen predictor runs two trained models, each at two input sizes and four flips (none, h, v, hv):
16 passes per crop. All masks with score >= 0.12 from the 16 passes are pooled and clustered greedily by mask IoU
> 0.3 (highest score first). A cluster's score is the sum over passes of that pass's best score in the cluster
divided by 16, so it rewards agreement; clusters scoring >= 0.175 are kept, and the cluster's mask is the pixel
majority of its members' masks. Each kept mask becomes a line: largest connected component, skeletonize, longest
geodesic path through the skeleton (Dijkstra twice), Gaussian smoothing (sigma 2 px), resampling every 2 px.
Lines are oriented base to tip toward the animal centre, and lines whose base lies far from the median base
position (more than 3 x the median distance + 10 px) are dropped.

## Best experiment: X1 (val F1 0.7971 in development, 0.7968 frozen)

| member model | architecture | training (all on train only, `datasets/rel13_t05`) | passes |
|---|---|---|---|
| `weights/e007_final16.pt` | yolo26s-seg | e003: 768 px, 36 epochs, mosaic (last 10 epochs off), bs 10; then e007: 16 epochs fine-tune, 768 px, mosaic 0, AdamW lr 5e-4 -> x0.05 linear, no warmup | 768 px and 640 px, 4 flips each |
| `weights/e010_final14.pt` | yolo26l-seg | e006: 512 px, 30 epochs, mosaic 0, bs 16; then e010: 14 epochs fine-tune, 512 px, mosaic 0, rotation 180 deg, AdamW lr 5e-4 -> x0.05, no warmup | 512 px and 640 px, 4 flips each |

Both models also use flip up-down/left-right 0.5 augmentation. Inference: FP16, retina (full-resolution) masks, box
NMS IoU 0.9, max 300 detections, member floor 0.12, vote cluster IoU 0.3, keep threshold 0.175. All of it is in
`config.json`; `train_code/` holds the label conversion and training wrappers (`convert.py --k 0.13 --taper 0.5
--hw-max 30`, `train.py`, `resume.py`). Full recipe: `../best.json` ("reproduce") and `../LEDGER.md`.

Val metrics of the frozen predictor (`harness/run_predictor.py` + `harness/score.py`, 478 crops, 4801 arms;
`val_metrics.json`):

| precision | recall | F1 | group-macro F1 | F1 3-7 arms | F1 8-12 arms | F1 13+ arms | median Chamfer |
|---|---|---|---|---|---|---|---|
| 0.858 | 0.744 | 0.797 | 0.713 | 0.641 | 0.758 | 0.917 | 2.75 px |

DeepStarNoodles on the same split: P 0.820 / R 0.784 / F1 0.801 / gF1 0.751. armseg is more precise but misses more
arms, mostly in crops with few arms (small or juvenile stars).

The frozen predictor reproduces the development run (best.json F1 0.7971) to 0.7968. The 0.0003 gap comes from
two inference-only changes made for speed: the passes that share a model and input size run as one batched network
call (FP16 results depend slightly on batch composition; up to a few px in individual line points), and the vote
fusion runs on the GPU (same arithmetic, but ties in score order can break differently). With both switched off
(`group_members: false, fuse_cpu: true`) the predictor is bit-identical to the development code on a 24-crop check.

## Base version (for the paper)

The paper reports base performance: one trained model, its own weights, one network pass per crop (no flips, no
second scale, no ensemble). Base = **`weights_base/e012_final12.pt`** (yolo26s-seg; e003 -> e007 -> e012 lineage, the
last stage a 12-epoch rotation fine-tune of e007, degrees 180, mosaic 0, AdamW lr 5e-4 -> x0.05), run at 768 px with
the same post-processing as the frozen version (greedy mask NMS at IoU 0.3, which is what the vote step does with one
member; centreline extraction; far-base filter). The keep threshold 0.175 was chosen on val: among the trained single
models, e012 @768 conf 0.175 (F1 0.7824) narrowly beats e007 @768 conf 0.2 (0.7820) and e010 @512 conf 0.2 (0.7817);
sweep over conf 0.15-0.25 at 640 and 768 px in `../scratch/base_sweep/`, logged in `../results.jsonl`. Precision: FP16
(ultralytics `half`), retina masks.

    cd /workspace/pb && methods/armseg/venv/bin/python harness/run_predictor.py \
      --predictor methods/armseg/final/predictor.py --config methods/armseg/final/config_base.json \
      --labels data/val.jsonl --out preds.json --batch 8

Val (478 crops, 4801 arms; `val_metrics_base.json`, predictions `val_preds_base.json`):

| precision | recall | F1 | group-macro F1 | F1 3-7 arms | F1 8-12 arms | F1 13+ arms | median Chamfer |
|---|---|---|---|---|---|---|---|
| 0.827 | 0.743 | 0.782 | 0.697 | 0.620 | 0.749 | 0.900 | 2.92 px |

Test predictions for the 553 label-free crops (not scored): `test_preds_base.json`. Rough speed on the A40 with
nothing else running: 478 crops in 14.9 s at batch 8 (~32 crops/s, predict only).

## Environment and use

`setup_env.sh` builds `/workspace/pb/methods/armseg/venv` on a RunPod pytorch pod (CUDA 12.8) from
`requirements.lock.txt` (Python 3.11.11, torch 2.8.0+cu128, ultralytics 8.4.215). It was tested on pose-c into a
scratch path: the recreated venv gave predictions identical to the development venv on 24 val crops.

    cd /workspace/pb && methods/armseg/venv/bin/python harness/run_predictor.py \
      --predictor methods/armseg/final/predictor.py --config methods/armseg/final/config.json \
      --labels data/val.jsonl --out preds.json --batch 8

Weight paths in `config.json` are relative to `/workspace/pb` (or to `PB_ROOT`). The pod's system python3 has no
scipy, so score with the venv python (same `harness/score.py`). GPU memory: ~1.6 GB at batch 1; masks of all 16
passes are held on the GPU until fusion, so batch 32 needs a few GB more.

## Campaign totals

- Experiments: 79 rows in `../results.jsonl` (16 training runs e000-e015, the rest scoring, post-processing,
  ensemble and analysis runs), including failures and two runs stopped unfinished at the freeze (e014 own-length
  band cap, epoch 17/30; e015 fine-tune of e013, epoch 3/12; neither was scored).
- GPU time: about 48 GPU-hours of wall time on an A40 shared with another method's trainings (training dominated;
  the GPU was never ours alone, so this overstates dedicated GPU time).

## Known failure modes

- Recall is the weakness (0.744). Arms under 60 px long have recall ~0.46; the label encoding recovers >= 99 % of
  them, so it is the model that misses them. Crops whose median arm is under 50 px reach only ~0.14 recall.
- 3-7-arm crops (F1 0.64): tiny, low-contrast stars in lab IR footage with curled or edge-on arms that the
  annotator inferred; crops where a larger neighbouring star is more salient than the annotated one (the model
  traces the neighbour's arms); six-armed non-Pycnopodia stars and broad-armed stars (doubled lines).
- Near misses (8-16 px Chamfer) are whole arms drawn about 10 px off on ambiguous arms, not end errors, so
  post-processing cannot fix them. Arms crowded together on one side of the star are often missed.
- The ensemble's candidates cover only 84 % of val arms (recall ceiling 0.837); a learned rescoring of the vote
  clusters did not beat the plain vote score.
- Cost: 16 network passes plus CPU skeletonization per crop. Preliminary timing (`prelim_timing.json`, A40 shared with
  three dlc trainings at 100 % GPU utilisation, so a lower bound): 0.90 crops/s at batch 1 (p50 latency 1.1 s),
  1.07 at batch 8, 1.01 at batch 32.
