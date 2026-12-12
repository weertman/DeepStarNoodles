"""Detection from run A, geometry from run B: each final arm of A is replaced by the closest final arm of B (paper
chamfer cost) when that cost < tau; otherwise A's polyline is kept.   fuse_geom.py A_preds B_preds OUT tau"""
import sys, json, numpy as np
sys.path[:0] = ["$CAMPAIGN/ours_hc",
                "$CAMPAIGN/ours_hc/stage2"]
from s1fit import ev
A, B = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])); tau = float(sys.argv[4]); out = {}; nrep = 0; ntot = 0
for u in A:
    pa = [np.asarray(p, float).reshape(-1, 2) for p in A[u]]; pb = [np.asarray(p, float).reshape(-1, 2) for p in B[u]]
    pa = [p for p in pa if len(p) >= 2]; pb = [p for p in pb if len(p) >= 2]
    res = [p.tolist() for p in pa]; ntot += len(pa)
    if pa and pb:
        C = ev.cost(pb, [p for p in pa])   # rows: B preds, cols: A preds (A used as the "GT" side)
        for j in range(len(pa)):
            i = int(np.argmin(C[:, j]))
            if C[i, j] < tau: res[j] = pb[i].tolist(); nrep += 1
    out[u] = res
json.dump(out, open(sys.argv[3], "w"))
s = ev.score_polys(out, tols=(2, 4, 8))
print(f"tau {tau}: replaced {nrep}/{ntot}  F1@8 {s['f1_8']:.4f} F1@4 {s['f1_4']:.4f} F1@2 {s['f1_2']:.4f} P8 {s['p_8']:.4f} R8 {s['r_8']:.4f}")
