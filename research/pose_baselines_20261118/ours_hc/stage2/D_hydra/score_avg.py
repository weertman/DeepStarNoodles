"""H33: chain ensemble = average the learned arm scores across configurations. Main pool = WIDE candidates of run A;
each candidate's score is averaged with the score of the closest candidate (chamfer < tau) in each run B_k's pool
(own score if none). Selection = A's greedy NMS with A's dup matrix (thr, dup). No EndFix (compare with A's chain_no_endfix).
    score_avg.py tau thr dup A B1 [B2 ...]"""
import sys, pickle, numpy as np
sys.path[:0] = ["$CAMPAIGN/ours_hc",
                "$CAMPAIGN/ours_hc/stage2"]
from s1fit import ev
tau, thr, dup = map(float, sys.argv[1:4])
A = pickle.load(open(f"runs/{sys.argv[4]}/val_cands.pkl", "rb")); Bs = [pickle.load(open(f"runs/{b}/val_cands.pkl", "rb")) for b in sys.argv[5:]]
def select(s, Dm):
    keep = np.zeros(len(s), bool)
    for i in np.argsort(-s):
        if s[i] < thr: break
        k = np.nonzero(keep)[0]
        if len(k) and Dm[i, k].max() > dup: continue
        keep[i] = True
    return keep
own, avg = {}, {}
for u, r in A.items():
    pa = [np.asarray(a["polyline"], float) for a in r["arms"]]
    if not pa: own[u] = avg[u] = []; continue
    S = [r["score"].copy()]
    for B in Bs:
        rb = B[u]; pb = [np.asarray(a["polyline"], float) for a in rb["arms"]]
        s = r["score"].copy()
        if pb:
            C = ev.cost(pb, pa); i = C.argmin(0); ok = C[i, np.arange(len(pa))] < tau
            s[ok] = rb["score"][i[ok]]
        S.append(s)
    sm = np.mean(S, 0)
    own[u] = [p for p, k in zip(pa, select(r["score"], r["dup"])) if k]
    avg[u] = [p for p, k in zip(pa, select(sm, r["dup"])) if k]
for n, d in (("own", own), ("avg", avg)):
    s = ev.score_polys(d, tols=(2, 4, 8))
    print(f"{n} tau {tau} thr {thr} dup {dup} B={len(Bs)}: F1@8 {s['f1_8']:.4f} F1@4 {s['f1_4']:.4f} P8 {s['p_8']:.4f} R8 {s['r_8']:.4f}")
