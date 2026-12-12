"""H28: detection from run A, geometry = pointwise mean (by normalised arclength, base->tip) of A's arm and the closest
final arm of each run B_k (paper chamfer cost < tau).   fuse_avg.py OUT tau wA A_preds B1_preds [B2 ...]"""
import sys, json, numpy as np
sys.path[:0] = ["$CAMPAIGN/ours_hc",
                "$CAMPAIGN/ours_hc/stage2"]
from s1fit import ev

def rs(p, n=64):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1); c = np.r_[0, np.cumsum(seg)]
    if c[-1] <= 0: return np.repeat(p[:1], n, 0)
    s = np.linspace(0, c[-1], n); return np.stack([np.interp(s, c, p[:, 0]), np.interp(s, c, p[:, 1])], 1)

def fuse(A, Bs, tau, wA=1.0):
    out = {}; nf = 0; nt = 0
    for u in A:
        pa = [np.asarray(p, float).reshape(-1, 2) for p in A[u]]; pa = [p for p in pa if len(p) >= 2]
        res = [p.tolist() for p in pa]; nt += len(pa)
        if pa:
            stacks = [[wA * rs(p)] for p in pa]; ws = [[wA] for _ in pa]
            for B in Bs:
                pb = [np.asarray(p, float).reshape(-1, 2) for p in B.get(u, [])]; pb = [p for p in pb if len(p) >= 2]
                if not pb: continue
                C = ev.cost(pb, pa)
                for j in range(len(pa)):
                    i = int(np.argmin(C[:, j]))
                    if C[i, j] < tau: stacks[j].append(rs(pb[i])); ws[j].append(1.0)
            for j in range(len(pa)):
                if len(ws[j]) > 1: res[j] = (np.sum(stacks[j], 0) / np.sum(ws[j])).tolist(); nf += 1
        out[u] = res
    return out, nf, nt

if __name__ == "__main__":
    out_p, tau, wA = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    A = json.load(open(sys.argv[4])); Bs = [json.load(open(p)) for p in sys.argv[5:]]
    out, nf, nt = fuse(A, Bs, tau, wA)
    json.dump(out, open(out_p, "w"))
    s = ev.score_polys(out, tols=(2, 4, 8))
    print(f"tau {tau} wA {wA} B={len(Bs)}: fused {nf}/{nt}  F1@8 {s['f1_8']:.4f} F1@4 {s['f1_4']:.4f} F1@2 {s['f1_2']:.4f} P8 {s['p_8']:.4f} R8 {s['r_8']:.4f}")
