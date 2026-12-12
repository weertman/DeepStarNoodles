"""Single-pass variant of the frozen SLEAP predictor (final/predictor.py, unchanged).

One standard SLEAP top-down pipeline (the frozen "n4" pipeline: n4 centroid + n4 centered-instance model, the
same weights as the frozen version), each network evaluated ONCE per input: no CI test-time augmentation
(tta_ci = 1), no second (n5) pipeline and no union/merge, single input scale. Top-down SLEAP is by construction a
two-stage cascade (centroid network on the crop, then the centered-instance network on a 256-px crop around each
anchor); that cascade is the tool's standard model, not an ensemble.

Post-processing is the frozen one (node peak threshold, instance score = centroid peak x mean CI node peak,
min_nodes, min_score, near-duplicate removal); the thresholds in config_single.json were chosen on val for this
setting.

config_single.json keys: n4 {model_paths, peak_threshold, min_score, min_nodes, dedup_px, tta_ci (must be 1)},
batch_size, ci_chunk. Other keys are ignored.
"""
import importlib.util
from pathlib import Path

import numpy as np
import torch

_spec = importlib.util.spec_from_file_location("sleap_frozen_predictor", Path(__file__).resolve().parent / "predictor.py")
_frozen = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_frozen)


class Predictor:
    def __init__(self, device, n4, batch_size=32, ci_chunk=24, **_):
        from loguru import logger
        logger.disable("sleap_nn")
        assert int(n4.get("tta_ci", 1)) == 1, "single-pass: tta_ci must be 1"
        self.a = _frozen._TopDown(device, batch_size=batch_size, ci_chunk=ci_chunk, **n4)

    @torch.inference_mode()
    def predict(self, images):
        if not len(images):
            return []
        arr = np.stack([np.asarray(im, np.uint8) for im in images])
        return [[x[1] for x in arms] for arms in self.a.scored(arr, self.a.min_score)]
