"""Per-family P/R at 4/8 px, pred counts, and global offset GT-pred (x,y) on matched pairs, ours final vs YOLO; val + train1000 offsets."""
import json, numpy as np
import lib, ev, hc
from scipy.spatial.distance import cdist
def offs(P, split):
    G = ev.gt(split); rows = hc.rows(split); out = {}
    for r in rows:
        u = r["uid"]; ps = [np.asarray(p, float).reshape(-1, 2) for p in P.get(u, [])]; ps = [p for p in ps if len(p) >= 2]
        f = r["source_family"]; d = out.setdefault(f, dict(c=np.zeros((2, 3)), off=[], n=0))
        C = ev.cost(ps, G[u]); d["c"] += ev.match_counts(C, (4, 8)); d["n"] += len(ps)
        for i, p in enumerate(ps):
            if not len(G[u]): break
            j = int(np.argmin(C[i]))
            if C[i, j] > 8: continue
            g = G[u][j]; k = cdist(p, g).argmin(1); d["off"].append((g[k] - p).mean(0))
    for f, d in out.items():
        o = np.array(d["off"]); (tp4, fp4, fn4), (tp8, fp8, fn8) = d["c"]
        print(f"{split:9s} {f:13s} npred {d['n']:5d} P4 {tp4/(tp4+fp4):.3f} R4 {tp4/(tp4+fn4):.3f} P8 {tp8/(tp8+fp8):.3f} R8 {tp8/(tp8+fn8):.3f} mean off GT-pred x {o[:,0].mean():+.3f} y {o[:,1].mean():+.3f}")
Y = json.load(open(lib.B / "methods/yolo_pose/final/val_preds_base.json"))
print("ours final"); offs(json.load(open(lib.ST / "val_preds.json")), "val")
print("yolo"); offs(Y, "val")
print("published on train1000"); b = lib.load_dump("train1000", "base"); offs({u: [a["polyline"] for a in A] for u, A in b.items()}, "train1000")
