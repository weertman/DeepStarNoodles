"""Trace a split once with the published tracer and save each arm's raw (unsmoothed) walker path.

The tracer smooths/resamples inside trace_arms_noodle_batch via decode._smooth_resample, imported into
noodle_tracer's namespace.  We wrap that name so every call records id(output) -> raw input path.  The
arm set (seeding, stopping, duplicate suppression) is exactly the published one; only geometry is
recovered.  Output: arms_<split>.pkl = {uid: [arm dict + "raw" (base->tip walker points)]}.
"""
import sys, time, pickle
from pathlib import Path
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
import numpy as np
import deepstarnoodles.noodle_tracer as nt

_RAW = {}
_orig = nt._smooth_resample


def _capturing(points, window, spacing):
    out = _orig(points, window, spacing)
    _RAW[id(out)] = (np.asarray(points, np.float32).copy(), out)  # keep out alive so id is unique
    return out


def trace_with_raw(cache, tracer, params):
    nt._smooth_resample = _capturing
    try:
        arms = hc.trace(cache, tracer, params)
    finally:
        nt._smooth_resample = _orig
    for u, v in arms.items():
        for a in v:
            a["raw"] = _RAW[id(a["polyline"])][0]
    _RAW.clear()
    return arms


if __name__ == "__main__":
    split = sys.argv[1]
    cache = hc.load_cache(split)
    tracer, params = hc.load_tracer("cuda")
    print(params)
    t = time.time()
    arms = trace_with_raw(cache, tracer, params)
    print("trace s", time.time() - t)
    for v in arms.values():
        for a in v:
            a["identity"] = np.asarray(a["identity"])
    pickle.dump(arms, open(Path(__file__).parent / f"arms_{split}.pkl", "wb"))
    if split == "val":
        print(hc.score({u: [a["polyline"] for a in v] for u, v in arms.items()}, tols=(2, 3, 4, 6, 8)))
