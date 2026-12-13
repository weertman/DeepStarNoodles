# Arm tracing: DeepStarNoodles against existing methods (base versions)

Base version = one trained model, one pass per crop (no test-time augmentation, ensembles or weight averaging).
Same 512-px crops, the paper's scorer (Chamfer <= 8 px, one-to-one), test split scored once (553 crops, 211 groups,
5,685 arms). Paired bootstrap over acquisition groups (2,000 draws), Holm over the six comparisons.
Speed: one idle RTX A5000, common protocol (harness/run_predictor.py --bench), two repeats.

| Method | Test P / R / F1 | Diff. vs ours [95% CI], Holm p | Params (M) | GFLOPs/crop | Crops/s b1 / best | GPU MiB | Train GPU-h (final / campaign) |
|---|---|---|---|---|---|---|---|
| Ours (optimized package; reference code same F1, 7.4 / 14.3 crops/s) | 0.821 / 0.797 / 0.809 | | 91.1 | 259 | 56.4 / 57.3 | 995 | ~32 (Hydra 23.6 + tracer 8.5) |
| Keypoint R-CNN (ResNeXt-101, K 16) | 0.848 / 0.787 / 0.817 | +0.008 [-0.003, +0.019], 0.32 | 122.2 | 929 | 21.9 / 27.7 | 4,213 | 10.7 / 52 |
| YOLO26s-pose (K 12) | 0.848 / 0.774 / 0.809 | +0.000 [-0.010, +0.012], 0.93 | 11.2 | 36 | 51.0 / 75.8 | 2,521 | 5.3 / 30 |
| DeepLabCut 3 DEKR-W32 (K 8) | 0.876 / 0.729 / 0.796 | -0.013 [-0.027, -0.000], 0.15 | 29.4 | 86 | 8.9 / 52.1 | 5,383 | 6.4 / 58 |
| SLEAP top-down, ConvNeXt-T (K 8) | 0.835 / 0.753 / 0.792 | -0.017 [-0.030, -0.003], 0.07 | 175.8 | 1,125 | 5.0 / 7.8 | 11,117 | 10.1 / 27 |
| Arm instance seg., YOLO26s-seg | 0.799 / 0.745 / 0.771 | -0.038 [-0.063, -0.017], <0.001 | 11.4 | 50 | 38.6 / 38.6 | 3,165 | 11.1 / 48 |
| Classical (gradient-boosted pixel cascade, CPU) | 0.656 / 0.440 / 0.526 | -0.282 [-0.326, -0.238], <0.001 | 0 (trees) | n/a | 0.15 / 0.32 (CPU) | - | 0 GPU |

Test F1 by subset (development / StarDome / StarTrack): ours 0.795 / 0.914 / 0.868; Keypoint R-CNN 0.801 / 0.924 / 0.893;
YOLO pose 0.795 / 0.914 / 0.870; DLC 0.783 / 0.865 / 0.871; SLEAP 0.777 / 0.910 / 0.844; armseg 0.754 / 0.887 / 0.852; classical 0.529 / 0.569 / 0.444.
F1 by arm count (3-7 / 8-12 / 13+): ours 0.649 / 0.785 / 0.900; Keypoint R-CNN 0.686 / 0.788 / 0.899; YOLO 0.684 / 0.779 / 0.887.

Baseline tuning: 39-134 experiments each on validation (hill-climbing agents), base versions audited independently (all clean).
Caveats: training GPU-hours were on different and shared GPUs (ours: A6000 + RTX 5090; baselines: shared A5000/A40), so they are indicative.
Files: viz/final_comparison_test.png, viz/stats_test.json, bench/SUMMARY.md, complexity/*.json, methods/<key>/final/, viz/compare_base_*.mp4.
