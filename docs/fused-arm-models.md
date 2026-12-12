# Fused arm networks (H9, D4) and score hysteresis

The video commands can trace arms with three arm models, chosen with
`--arm-model`:

- `hydra-gru` (default): the published Hydra field network and Noodle Tracer,
  the models of the paper.
- `h9`: a fused network that predicts Hydra's 18 dense maps and the arm curves
  in one pass, without a recurrent tracer.
- `d4`: a smaller fused network distilled from H9.

H9 and D4 were built after the paper, in a comparison of our method with
existing pose-estimation methods (archived in
[`research/pose_baselines_20261118/`](../research/pose_baselines_20261118/)).
They are not part of the paper. Every choice (architecture, epoch, keep
threshold, filter settings) was made on the 478 validation crops; the 553 test
crops were scored once, after the choices were frozen.

## Which model

Test crops of the paper (553 crops, 5,685 annotated arms). A traced arm matches
an annotated arm one to one when their symmetric Chamfer distance is at most
8 px (or 4 px) in the 512 px crop. All three rows were scored together with
the same scorer.

| `--arm-model` | Precision | Recall | F1 | F1 at 4 px | Parameters | GFLOPs per crop | Crops/s, batch 1 / 16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `hydra-gru` | 0.821 | **0.797** | 0.809 | 0.599 | 91.1 M | 259 | 11 / 18 |
| `h9` | **0.900** | 0.770 | **0.830** | **0.652** | 98.8 M | 295 | 37 / 81 |
| `d4` | 0.861 | 0.783 | 0.820 | 0.637 | 14.3 M | 52 | 48 / 209 |

Speeds were measured with this repository's code (eager PyTorch, bf16 for the
fused networks, post-processing included, dense maps left on the GPU) on the
478 validation crops on one RTX A6000, best of two interleaved repeats. The
compiled [inference package](https://github.com/weertman/deepstarnoodles-inference)
runs Hydra and the tracer much faster (about 57 crops/s on an RTX A5000); it
does not include the fused networks yet.

- **H9** has the highest precision and F1. Against Hydra + tracer, its F1 is
  higher by 0.021 at 8 px (paired bootstrap over 211 acquisition groups, 95% CI
  0.009 to 0.033) and by 0.054 at 4 px (0.041 to 0.066). The lead comes from
  tighter curves: it shrinks as the tolerance grows and is not significant at
  10 px (0.007, CI -0.003 to 0.017) or beyond (at 16 px, -0.008, CI -0.018 to
  0.001).
- **Hydra + tracer** finds the most arms (recall 0.797 against 0.770 for H9),
  at the cost of more false arms. Use it when a missed arm costs more than a
  false one, and to reproduce the paper.
- **D4** sits between the two in recall and precision. Its F1 gain over
  Hydra + tracer at 8 px (0.011, CI 0.000 to 0.023) is not significant after
  correction for multiple comparisons (Holm p 0.23); at 4 px it is 0.038 (0.023
  to 0.054).

The test scores apply to annotated crops cut from the annotations, so
detector errors are not included; no video was annotated, so accuracy on
video is not measured. Arm identities across frames
come from the same fused tracker for every arm model and are not validated
(see the README's limitations).

## How the fused networks work

- **H9.** The four stages of a DINOv3 ConvNeXt-Base (initialised from
  `hydra.pt`) feed 1 x 1 convolution adapters, the neck of YOLO26s (SPPF,
  C2PSA and the PAN, Ultralytics layers 9 to 22) and a light feature pyramid at
  stride 4. Heads predict Hydra's 18 dense maps and an arm-anchor heat map.
  The 48 strongest anchor peaks and the 16 strongest tip peaks seed 64 curve
  proposals, each a cubic B-spline with 10 control points. Two refinement steps
  read features and dense maps along each curve and move its control points; a
  third block scores each proposal. Crops are resized to 640 px inside the
  network. The YOLO26s layers started from a YOLO26s-pose model (Ultralytics,
  COCO-pose pretrained) fine-tuned on our training crops.
- **D4.** Layers 0 to 22 of that YOLO26s-pose model replace the ConvNeXt stages
  and adapters; the heads are H9's. It was trained on the labels with H9 as an
  additional teacher (dense maps, embedding, anchor heat map, curves and
  scores).
- **Per-frame decision.** A proposal is kept when its score reaches the keep
  threshold chosen on validation (H9 0.31, D4 0.24). Kept curves are then
  suppressed greedily in score order when their symmetric mean distance to a
  stronger curve (32 points per curve) is at most 5 px.
- **Output.** Each kept arm becomes a record in the tracer's format: a
  100-point `polyline` from base to tip in crop pixels, an 8-dimensional
  `identity` (the network's arm embedding averaged along the curve; the tracer
  samples it near the tip), and the network's `score`. The dense maps are
  upsampled to 512 px and activated as Hydra's, so the body centre, the arm
  tracker and the support overlay work unchanged.

## Score hysteresis (`--arm-filter`)

Much of H9's frame-to-frame flicker in the number of arms comes from proposals
whose score sits near the keep threshold: the curve stays put while its score
crosses the threshold back and forth. (During righting, most of the flicker on
one clip, 68%, came instead from arms that got no proposal at all, which no
filter can restore.) `--arm-filter hysteresis` decides over time, in the style
of ByteTrack (Zhang et al., ECCV 2022):

1. Candidates are proposals scoring at least 0.10, after duplicate suppression
   at 5 px.
2. A rigid fit (trimmed ICP) between the previous and the current frame's kept
   curves, in video pixels, moves every live arm track to the current frame.
3. Tracks are matched to candidates by symmetric Chamfer distance, gated at
   16 px: first against candidates at or above the keep threshold, then against
   the rest.
4. A matched track updates its score average `s = 0.7 s + 0.3 score`. Only a
   candidate at or above the keep threshold starts a track. A track unmatched
   for more than 2 processed frames is deleted; frames without a detection count
   as misses.
5. A frame's arms are the tracks matched in that frame whose average is at least
   the keep threshold, after duplicate suppression at 5 px. The filter never
   invents a curve for a frame in which the network proposed none.

`auto`, the default, uses the filter with `h9` and not with `d4`. The settings
are stored in `h9.pt` and were chosen for H9 on video with 0.5 to 1 s between
frames (righting juveniles at 2 frames/s, resting stars at 1 frame/s). With
another network or threshold, the three thresholds follow that network's keep
threshold, and the command warns that the settings were not tuned for it.

Results with H9 on validation material (the temporal study in
`research/pose_baselines_20261118/`, test data never opened):

| Material | Arm-count change per frame, raw H9 | With hysteresis |
| --- | --- | --- |
| Pseudo-video from the validation crops (160 sequences) | 0.530 | 0.275 |
| One clip of a resting star, 1 frame/s | 0.553 | 0.304 |
| One clip of a righting juvenile, 2 frames/s | 0.223 | 0.146 |

On the pseudo-video, where the true arms are known, F1 stays at 0.823 at 8 px
(0.821 raw) and 0.637 at 4 px (0.636). The gains on the pseudo-video and the
resting clips are significant (exact paired test over time blocks, p at most
0.002 on the pseudo-video and three resting clips); on three righting clips
they are trends (p 0.06 to 0.70).

Known costs:

- On resting footage, a real new arm is often shown late: on one resting clip,
  30 of 48 arm onsets appeared at least one frame late, 5 of them more than six
  frames late or never. Being on time and being stable trade off directly,
  because the flicker is near-threshold arms.
- About 1.9% of the output arms are curves H9 itself did not keep. Most are
  real arms it dropped, but during fast righting some stack on one arm or lie
  off the body.
- The filter does not remove the second, near-parallel copy that H9 sometimes
  traces along a long arm.

An offline smoother (RTS on the ICP-aligned tracks) reduced tip jitter further
on resting footage but moved arms by up to 22 px during righting. It is not
part of the package.

## Python API

```python
from deepstarnoodles.fused_arms import ArmHysteresis, FusedArmPredictor

predictor = FusedArmPredictor("MODELS/fused/h9.pt", device="cuda")
frames = predictor.predict(crops_rgb)   # one FusedArmFrame per 512 x 512 crop
arms = frames[0].arms()                 # the network's own keep decision

stabiliser = ArmHysteresis()            # one per star; defaults are h9's
chosen = stabiliser.step_frame(frames[0], crop=(left, top, side), time=frame_index)
arms = frames[0].arms([a.proposal for a in chosen])
```

`FusedArmFrame` keeps every proposal: `curves` (64 x 100 x 2), `scores`,
`keep`, `curve_distance` (the one-sided distances used for duplicate
suppression), `identity`, and, unless `return_maps=False`, the 18 activated
dense maps. `predictor.polylines(crops)` returns the kept curves only.

## Checkpoints

`h9.pt` and `d4.pt` are in the folder `fused/` of the Hugging Face model
repository and in the GitHub release `models-fused-20261212`. Each file holds
the format tag `deepstarnoodles-fused-arms/1`, the architecture, the weights
(fp32, bit-identical to the training checkpoint), the inference settings, the
hysteresis settings (`h9.pt` only) and provenance (source checkpoint and its
SHA-256, epoch, training options, validation and test scores). It loads with
`torch.load(weights_only=True)`.
[`SCRIPTS/export_fused_checkpoint.py`](../SCRIPTS/export_fused_checkpoint.py)
writes this format from a training checkpoint.

The package was checked against the campaign code:

- Network outputs are bit-identical (fp32 and bf16), and on all 478 validation
  crops the kept arms are identical (H9: precision / recall / F1 0.900 / 0.756 /
  0.822; D4: 0.864 / 0.766 / 0.812).
- The hysteresis filter emits the same arms with the same track links as the
  campaign's on all 7,398 frames (166 sequences) of the temporal study.

The thresholds were chosen with bf16 mixed precision, the default on CUDA;
other precisions, or the CPU, can change decisions about near-threshold
proposals.

## Licences

H9's trunk derives from DINOv3 weights, and both networks contain YOLO26s
layers. The weights are therefore distributed under the DINOv3 License (H9)
and with Ultralytics' AGPL-3.0 terms (H9 and D4) in addition to the MIT grant
for our own contribution; see [`NOTICE`](../NOTICE). Building the YOLO26s
layers needs `ultralytics` (pinned in `requirements.txt`) but no YOLO weight
file.
