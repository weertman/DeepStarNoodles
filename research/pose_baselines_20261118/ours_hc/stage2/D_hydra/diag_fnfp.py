"""FN/FP decomposition of a run: FN = unmatched GT at 8 px, classified by the best cost of ANY tracer candidate
(val_cands.pkl): <=8 selection loss, 8-16 geometry near miss, >16 / none = tracer never traced it. FP = unmatched final
pred, by its min cost to any GT.   diag_fnfp.py RUN_DIR"""
import sys, json, pickle, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from hc import _resample_polyline
from scipy.spatial.distance import cdist
R = sys.argv[1]; P = json.load(open(f"{R}/val_preds.json")); V = pickle.load(open(f"{R}/val_cands.pkl", "rb"))
def cost(d, g):
    dd = _resample_polyline(np.asarray(d, float).reshape(-1, 2), spacing=2.0); D = cdist(dd, g)
    return 0.5 * (D.min(1).mean() + D.min(0).mean())
fn_cls, fp_c, fn_len, all_len = [], [], [], []
for r in hc.rows("val"):
    u = r["uid"]; gt = [np.asarray(g, float) for g in r["arms_gt"]]
    dec = [np.asarray(d, float).reshape(-1, 2) for d in P[u]]; dec = [d for d in dec if len(d) >= 2]
    C = np.array([[cost(d, g) for g in gt] for d in dec]) if dec and gt else np.zeros((len(dec), len(gt)))
    pairs = sorted((C[i, j], i, j) for i in range(len(dec)) for j in range(len(gt)))
    ud, ug = set(), set()
    for c, i, j in pairs:
        if c > 8: break
        if i in ud or j in ug: continue
        ud.add(i); ug.add(j)
    cands = [a["polyline"] for a in V[u]["arms"] if len(np.asarray(a["polyline"]).reshape(-1, 2)) >= 2]
    for j, g in enumerate(gt):
        L = np.sum(np.linalg.norm(np.diff(g, axis=0), axis=1)); all_len.append(L)
        if j in ug: continue
        bc = min([cost(c, g) for c in cands], default=99)
        bf = min([C[i, j] for i in range(len(dec))], default=99)
        fn_cls.append((bc, bf, L)); fn_len.append(L)
    for i in range(len(dec)):
        if i in ud: continue
        fp_c.append(C[i].min() if len(gt) else 99)
fn = np.array(fn_cls); fp = np.array(fp_c)
print(f"FN {len(fn)}: best-candidate cost <=8 (selection) {np.mean(fn[:,0]<=8):.3f}, 8-12 {np.mean((fn[:,0]>8)&(fn[:,0]<=12)):.3f}, 12-16 {np.mean((fn[:,0]>12)&(fn[:,0]<=16)):.3f}, >16/none {np.mean(fn[:,0]>16):.3f}")
print(f"   FN whose best FINAL pred is 8-16 px (near miss also counted as FP): {np.mean((fn[:,1]>8)&(fn[:,1]<=16)):.3f}")
sel = fn[:,0] <= 8
print(f"   of selection-loss FN: final pred 8-16 px exists (wrong duplicate kept / EndFix moved it) {np.mean(fn[sel,1]<=16):.3f}, none within 16 px (rejected) {np.mean(fn[sel,1]>16):.3f}")
print(f"   GT length median all {np.median(all_len):.0f}, FN {np.median(fn_len):.0f}; FN with length<40px {np.mean(fn[:,2]<40):.3f} (all {np.mean(np.array(all_len)<40):.3f})")
print(f"FP {len(fp)}: min cost to a GT <=12 {np.mean(fp<=12):.3f}, 12-16 {np.mean((fp>12)&(fp<=16)):.3f}, 16-30 {np.mean((fp>16)&(fp<=30)):.3f}, >30 {np.mean(fp>30):.3f}")
