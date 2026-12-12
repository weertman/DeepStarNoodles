"""Experiment runner: apply a post-processing config to captured val arms, score, log to results.jsonl."""
import sys, json, time
sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/shape")
import numpy as np
from common import load_arms, score_all, HERE
import refine as RF

SCR = "$SCRATCH"
_MAPS = {}


def maps(split="val"):
    if split not in _MAPS:
        M = np.load(f"{SCR}/maps_{split}.npy", mmap_mode="r")
        uids = open(f"{SCR}/maps_{split}.uids").read().split("\n")
        _MAPS[split] = {u: k for k, u in enumerate(uids)}, M
    return _MAPS[split]


def apply(arms, fn, split="val"):
    idx, M = maps(split)
    out, t0 = {}, time.perf_counter()
    for u, v in arms.items():
        m = np.asarray(M[idx[u]], np.float32) if v else None
        out[u] = [fn(a, m) for a in v]
    ms = (time.perf_counter() - t0) * 1000 / len(arms)
    return out, ms


def run(name, fn, arms=None, split="val", log=True, extra=None):
    arms = arms if arms is not None else load_arms(split)
    preds, ms = apply(arms, fn, split)
    sc = score_all(preds, split)
    rec = dict(name=name, split=split, ms_per_crop_cpu_incl_map_load=round(ms, 2),
               **{k: float(v) for k, v in sc.items()}, **(extra or {}))
    if log:
        with open(HERE / "results.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
    print(f"{name:60s} F1@2 {sc['f1_2']:.4f} @3 {sc['f1_3']:.4f} @4 {sc['f1_4']:.4f} @5 {sc['f1_5']:.4f} "
          f"@6 {sc['f1_6']:.4f} @8 {sc['f1_8']:.4f} (P {sc['p_8']:.4f} R {sc['r_8']:.4f}) {ms:.1f}ms", flush=True)
    return rec, preds
