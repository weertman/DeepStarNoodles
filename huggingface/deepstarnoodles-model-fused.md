# Fused arm networks H9 and D4

Two optional arm models for [DeepStarNoodles](https://github.com/weertman/DeepStarNoodles), built after the methods paper and not part of it. A fused network predicts Hydra's 18 dense maps and the arm curves of a sunflower sea star (*Pycnopodia helianthoides*) crop in one pass, without the recurrent Noodle Tracer. The models of the paper are in the root of this repository and are unchanged.

## Files

| File | Model | Parameters | SHA-256 |
| --- | --- | --- | --- |
| `h9.pt` | H9: DINOv3 ConvNeXt-Base trunk (from `hydra.pt`) with the YOLO26s neck; keep threshold 0.31; stores the score-hysteresis settings | 98.8 M | `f06d6c5ed6fa8363aec4ca473f6a17d7c377c0e782bcfceb9ca6a4067f947d05` |
| `d4.pt` | D4: YOLO26s trunk with H9's heads, distilled from H9; keep threshold 0.24 | 14.3 M | `2057ee86ed7ed436de90f736f4805bf7fff9568373876fc4ca95ed66a2806081` |
| `SHA256SUMS` | Hashes of the two files | | |

The same files are assets of the GitHub release [`models-fused-20261212`](https://github.com/weertman/deepstarnoodles-inference/releases/tag/models-fused-20261212), which needs no login. Each file loads with `torch.load(weights_only=True)` and holds the architecture, the weights (bit-identical to the training checkpoint), the inference settings and provenance.

## Use

From a checkout of the [code repository](https://github.com/weertman/DeepStarNoodles):

```bash
hf download weertman/deepstarnoodles --include "fused/*" --local-dir MODELS
(cd MODELS/fused && sha256sum -c SHA256SUMS)
python SCRIPTS/infer_video.py --video path/to/video.mp4 --output tracks.json --arm-model h9
```

`--arm-model hydra-gru` (the default) keeps the published Hydra and Noodle Tracer.

## Results

Test crops of the paper (553 crops, 5,685 annotated arms). A traced arm matches an annotated arm one to one when their symmetric Chamfer distance is at most 8 px (or 4 px) in the 512 px crop. All rows were scored together with the same scorer; the test crops were scored once, after every choice had been made on the 478 validation crops.

| Arm model | Precision | Recall | F1 | F1 at 4 px |
| --- | --- | --- | --- | --- |
| Hydra + Noodle Tracer (paper) | 0.821 | 0.797 | 0.809 | 0.599 |
| H9 | 0.900 | 0.770 | 0.830 | 0.652 |
| D4 | 0.861 | 0.783 | 0.820 | 0.637 |

H9 has the highest precision and F1; Hydra and the tracer find the most arms. H9's F1 lead over Hydra and the tracer (0.021 at 8 px, 95% CI 0.009 to 0.033, paired bootstrap over acquisition groups) comes from tighter curves and is not significant at tolerances of 10 px or more. Detector errors are not included, and no video was annotated. Details, speeds and the optional score-hysteresis filter for video: [`docs/fused-arm-models.md`](https://github.com/weertman/DeepStarNoodles/blob/main/docs/fused-arm-models.md).

## Licences

H9's trunk derives from Meta's DINOv3 weights, so H9 is distributed under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Both networks contain YOLO26s layers initialised from Ultralytics' YOLO26s-pose weights and are built with the `ultralytics` package, both licensed under AGPL-3.0. Our own contribution is MIT-licensed; it does not relicense these components. If you use H9, cite DINOv3: Siméoni et al., "[DINOv3](https://arxiv.org/abs/2508.10104)," 2025.
