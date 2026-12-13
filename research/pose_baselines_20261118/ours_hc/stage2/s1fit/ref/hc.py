"""Stage-1 hill-climb helpers: decode the published tracer from cached Hydra outputs, post-process, score.

    import sys; sys.path.insert(0, ".../ours_hc"); import hc
    cache = hc.load_cache("val")                 # {uid: {"x", "raw"}} on CPU; "train1000" for fitting
    tracer, params = hc.load_tracer("cuda")      # published tracer.pt, invalid-seed threshold 0.6
    arms = hc.trace(cache, tracer, params)       # {uid: [dict(polyline=..., ...), ...]}  (the tracer's raw output dicts)
    preds = {u: [a["polyline"] for a in v] for u, v in arms.items()}
    hc.score(preds)                              # {"f1_8", "p_8", "r_8", "f1_4", ...} with the paper's scorer
"""
import json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np, torch
B = Path("$CAMPAIGN")
sys.path.insert(0, str(B / "core_snapshot"))
from deepstarnoodles.noodle_tracer import load_noodle_tracer_checkpoint, resolve_invalid_seed_threshold, trace_arms_noodle_batch
from deepstarnoodles.dataset import _resample_polyline
from scipy.spatial.distance import cdist
SPLITS = {"val": (B / "data/val.jsonl", B / "ours_hc/cache_val"),
          "train1000": (B / "data/train_sub1000.jsonl", B / "ours_hc/cache_train1000")}   # fit learned parts on train1000 only
def rows(split="val"):
    return [json.loads(l) for l in open(SPLITS[split][0])]
ROWS = rows("val")

def load_cache(split="val"):
    return {r["uid"]: torch.load(SPLITS[split][1] / f"{r['uid']}.pt") for r in rows(split)}

def load_tracer(device="cuda", models="$DSN_REPO/MODELS", **overrides):
    tracer, params, _, _ = load_noodle_tracer_checkpoint(str(Path(models) / "tracer.pt"), device=device)
    params = resolve_invalid_seed_threshold(params)
    return tracer, replace(params, **overrides) if overrides else params

@torch.no_grad()
def trace(cache, tracer, params, batch=16, device="cuda"):
    out, uids = {}, list(cache)
    for i in range(0, len(uids), batch):
        b = uids[i:i + batch]
        raw = torch.stack([cache[u]["raw"] for u in b]).to(device)
        x = torch.stack([cache[u]["x"].float() for u in b]).to(device)
        for u, arms in zip(b, trace_arms_noodle_batch(raw, x, tracer, params)):
            out[u] = arms
    return out

def _match(dec, gt, tols):
    if not dec or not gt: return [(0, len(dec), len(gt))] * len(tols)
    pairs = []
    for i, d in enumerate(dec):
        dd = _resample_polyline(np.asarray(d, float), spacing=2.0)
        for j, g in enumerate(gt):
            D = cdist(dd, g); pairs.append((0.5 * (D.min(1).mean() + D.min(0).mean()), i, j))
    pairs.sort(); res = []
    for tol in tols:
        ud, ug, tp = set(), set(), 0
        for c, i, j in pairs:
            if c > tol: break
            if i in ud or j in ug: continue
            ud.add(i); ug.add(j); tp += 1
        res.append((tp, len(dec) - tp, len(gt) - tp))
    return res

def score(preds, tols=(4, 8), split="val"):
    """The paper's matcher (match_arms) at several tolerances; pooled P/R/F1 per tolerance."""
    tot = np.zeros((len(tols), 3))
    for r in rows(split):
        gt = [np.asarray(g, float) for g in r["arms_gt"]]
        dec = [np.asarray(d, float).reshape(-1, 2) for d in preds[r["uid"]]]
        dec = [d for d in dec if len(d) >= 2]
        tot += np.array(_match(dec, gt, tols))
    out = {}
    for t, (tp, fp, fn) in zip(tols, tot):
        p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        out[f"p_{t}"], out[f"r_{t}"], out[f"f1_{t}"] = round(p, 4), round(rc, 4), round(2 * p * rc / max(p + rc, 1e-9), 4)
    return out
