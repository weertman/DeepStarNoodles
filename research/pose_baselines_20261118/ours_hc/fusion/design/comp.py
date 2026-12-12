"""Val complementarity by arm property (ours stage-1 final vs YOLO26s-pose base), 8 px one-to-one matcher."""
import json, sys, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from scipy.spatial.distance import cdist
B = hc.B
ours = json.load(open(B / "ours_hc/stage1/val_preds.json"))
yolo = json.load(open(B / "methods/yolo_pose/final/val_preds_base.json"))
def matched(dec, gt, tol=8):
    dec = [np.asarray(d, float).reshape(-1, 2) for d in dec]; dec = [d for d in dec if len(d) >= 2]
    pairs = []
    for i, d in enumerate(dec):
        dd = hc._resample_polyline(d, spacing=2.0)
        for j, g in enumerate(gt):
            D = cdist(dd, g); pairs.append((0.5 * (D.min(1).mean() + D.min(0).mean()), i, j))
    pairs.sort(); ud, ug = set(), {}
    for c, i, j in pairs:
        if c > tol: break
        if i in ud or j in ug: continue
        ud.add(i); ug[j] = c
    return ug
rec = []
for r in hc.ROWS:
    gt = [np.asarray(g, float) for g in r["arms_gt"]]
    mo, my = matched(ours[r["uid"]], gt), matched(yolo[r["uid"]], gt)
    mo4, my4 = matched(ours[r["uid"]], gt, 4), matched(yolo[r["uid"]], gt, 4)
    for j, g in enumerate(gt):
        L = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
        others = [h for k, h in enumerate(gt) if k != j]
        gs = hc._resample_polyline(g, spacing=2.0)
        far = gs[np.cumsum(np.r_[0, np.linalg.norm(np.diff(gs, axis=0), axis=1)]) > 15]
        touch = min([cdist(far, h[15:] if len(h) > 15 else h).min() for h in others], default=99) if len(far) else 99
        rec.append(dict(L=L, touch=touch, n=len(gt), fam=r["source_family"], o=j in mo, y=j in my, o4=j in mo4, y4=j in my4))
import collections
def tab(name, key):
    groups = collections.defaultdict(list)
    for a in rec: groups[key(a)].append(a)
    print(f"\n{name}: group n | R_ours R_yolo R_union | ours-only yolo-only | @4: R_ours R_yolo R_union")
    for k in sorted(groups):
        g = groups[k]; n = len(g)
        o = sum(a["o"] for a in g); y = sum(a["y"] for a in g); u = sum(a["o"] or a["y"] for a in g)
        oo = sum(a["o"] and not a["y"] for a in g); yy = sum(a["y"] and not a["o"] for a in g)
        o4 = sum(a["o4"] for a in g); y4 = sum(a["y4"] for a in g); u4 = sum(a["o4"] or a["y4"] for a in g)
        print(f"  {k:>12} {n:5d} | {o/n:.3f} {y/n:.3f} {u/n:.3f} | {oo:4d} {yy:4d} | {o4/n:.3f} {y4/n:.3f} {u4/n:.3f}")
tab("all", lambda a: "all")
tab("arm length px", lambda a: ["a<40", "b40-80", "c80-140", "d>=140"][np.searchsorted([40, 80, 140], a["L"], side="right")])
tab("touching (another arm within 4 px beyond 15 px)", lambda a: "touch" if a["touch"] < 4 else "free")
tab("arms in crop", lambda a: ["3-7", "8-12", "13+"][np.searchsorted([8, 13], a["n"], side="right")])
tab("family", lambda a: a["fam"])
