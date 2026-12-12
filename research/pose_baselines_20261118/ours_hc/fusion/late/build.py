"""Pass 1 (needs the cached Hydra maps): per-candidate features for both sources, one table per split.

usage: build.py SPLIT            (SPLIT = train1000 | val)
ours  = stage-1 WIDE dump (stock published tracer, every tip peak >= 0.1, before rescoring)
yolo  = YOLO26s-pose base, single view, raw conf >= 0.05 (yolo_dump.py), before its post-processing
For each source: stage-1 fast features (feats.arm_features_fast: tracer scalars + Hydra maps sampled along the
polyline + within-source context). YOLO polylines are resampled to the tracer's 4-px vertex spacing for the
sampling only; their identity vector is the mean Hydra embedding along the polyline; tracer-only scalars are NaN.
Also: stage-1 rescorer arm score and pair-duplicate matrix (final models; on train1000 these are in-sample and are
replaced by out-of-fold scores in fuse.py) and the scorer cost matrix vs GT for every candidate.
"""
import sys, pickle, time
from pathlib import Path
import numpy as np, torch
from threadpoolctl import threadpool_limits
HERE = Path(__file__).resolve().parent
S1 = Path("$CAMPAIGN/ours_hc/stage1")
sys.path.insert(0, str(S1)); sys.path.insert(0, str(S1.parent))
import hc, ev
from s1dec import feats, rescore

split = sys.argv[1]
torch.set_num_threads(4)
W = pickle.load(open(S1 / f"dumps/{split}_wide.pkl", "rb"))
Y = pickle.load(open(HERE / f"yolo_{split}.pkl", "rb"))
G = ev.gt(split)
R = rescore.Rescorer()

def yolo_arms(kp, raw):
    arms = []
    for p in kp:
        p = np.asarray(p, np.float64)
        q = feats.resample(p, 4.0)
        H, Wd = raw.shape[-2:]
        xi = np.clip(np.rint(q[:, 0]).astype(int), 0, Wd - 1); yi = np.clip(np.rint(q[:, 1]).astype(int), 0, H - 1)
        ident = raw[10:18, yi, xi].mean(1)
        L = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        arms.append(dict(polyline=q.astype(np.float32), tip_score=np.nan, base_score=np.nan, length_px=L, steps=np.nan,
                         state_confidence=np.nan, identity=ident))
    return arms

out = {}; t0 = time.time()
with threadpool_limits(1):
    for k, u in enumerate(W):
        raw = torch.load(hc.SPLITS[split][1] / f"{u}.pt")["raw"].numpy()
        A = W[u]; yd = Y[u]
        rec = dict(n_o=len(A), n_y=len(yd["score"]))
        X, P = feats.arm_features_fast(A, raw) if A else (np.zeros((0, len(feats.FAST_NAMES)), np.float32), {})
        rec["X_o"] = X
        if A:
            sc, Dm = R.score_batch([A], [raw]); rec["s1"] = sc[0]; rec["D1"] = Dm[0]
            ij, PF = rescore.pair_features(A, P) if len(A) > 1 else (np.zeros((0, 2), int), np.zeros((0, 13)))
            rec["pij_o"], rec["pF_o"] = ij, PF
        else:
            rec["s1"] = np.zeros(0); rec["D1"] = np.zeros((0, 0)); rec["pij_o"] = np.zeros((0, 2), int); rec["pF_o"] = np.zeros((0, 13))
        ya = yolo_arms(yd["kpts"], raw)
        rec["X_y"] = feats.arm_features_fast(ya, raw)[0] if ya else np.zeros((0, len(feats.FAST_NAMES)), np.float32)
        rec["poly_o"] = [np.asarray(a["polyline"], np.float64) for a in A]
        rec["poly_y"] = [np.asarray(p, np.float64) for p in yd["kpts"]]
        rec["id_o"] = np.array([a["identity"] for a in A], np.float64).reshape(-1, 8)
        rec["id_y"] = np.array([a["identity"] for a in ya], np.float64).reshape(-1, 8)
        rec["arms_o"] = A
        for k2 in ("score", "kconf", "box", "base_keep"): rec["y_" + k2] = yd[k2]
        rec["C"] = ev.cost(rec["poly_o"] + rec["poly_y"], G[u])
        out[u] = rec
        if k % 100 == 0: print(split, k, round(time.time() - t0, 1), flush=True)
pickle.dump(dict(names=feats.FAST_NAMES, crops=out), open(HERE / f"tab_{split}.pkl", "wb"))
print(split, "done", round(time.time() - t0, 1), "s")
