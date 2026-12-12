"""Failure analysis of a stage-2 run on val: FN/FP categories relevant to mutual awareness.
usage: fail.py RUN_DIR"""
import sys, json, pickle
import numpy as np
from scipy.spatial.distance import cdist
S2 = "$CAMPAIGN/ours_hc/stage2"
sys.path.insert(0, S2)
from s1fit import ev
run = sys.argv[1]
P = json.load(open(f"{run}/val_preds.json")); Cd = pickle.load(open(f"{run}/val_cands.pkl", "rb"))
G = ev.gt("val")
def res(p): return ev._resample_polyline(np.asarray(p, float), spacing=2.0) if len(p) >= 2 else np.asarray(p, float)
def greedy(C, tol):
    if C.size == 0: return {}
    order = np.argsort(C, axis=None, kind="stable"); m = {}; ug = set()
    for f in order:
        i, j = divmod(int(f), C.shape[1])
        if C[i, j] > tol: break
        if i in m or j in ug: continue
        m[i] = j; ug.add(j)
    return m
st = dict(gt=0, fn=0, fn_touch=0, gt_touch=0, fn_pool8=0, fn_pool12=0, fn_poolnone=0, fn_nearmiss=0,
          fp=0, fp_dup=0, fp_merge=0, fp_far=0, fp_near=0, fp_partial=0, tp_touch=0)
fn_near_list = []
for u, g in G.items():
    preds = [np.asarray(p, float) for p in P.get(u, []) if len(p) >= 2]
    C = ev.cost(preds, g); m = greedy(C, 8.0); mg = {j: i for i, j in m.items()}
    cand = [np.asarray(a["polyline"], float) for a in Cd[u]["arms"]]
    Cc = ev.cost(cand, g) if cand else np.zeros((0, len(g)))
    # touching: GT arm within 6 px of another GT arm over its distal 70% (excluding base region)
    touch = []
    for j, gj in enumerate(g):
        dist = gj[int(0.3 * len(gj)):]
        others = [gk for k, gk in enumerate(g) if k != j]
        t = bool(others) and min(cdist(dist, o).min() for o in others) < 6.0
        touch.append(t)
    st["gt"] += len(g); st["gt_touch"] += sum(touch)
    for j in range(len(g)):
        if j in mg:
            st["tp_touch"] += touch[j]; continue
        st["fn"] += 1; st["fn_touch"] += touch[j]
        best = Cc[:, j].min() if len(cand) else np.inf
        if best <= 8: st["fn_pool8"] += 1
        elif best <= 12: st["fn_pool12"] += 1
        else: st["fn_poolnone"] += 1
        bp = C[:, j].min() if len(preds) else np.inf
        if bp <= 16: st["fn_nearmiss"] += 1
    Rg = [res(x) for x in g]
    for i, p in enumerate(preds):
        if i in m: continue
        st["fp"] += 1
        cmin = C[i].min() if len(g) else np.inf
        j = int(C[i].argmin()) if len(g) else -1
        if cmin > 30: st["fp_far"] += 1; continue
        if j in mg and C[i, j] < 20: st["fp_dup"] += 1; continue
        # merged: substantial fraction of the pred near two different GT arms
        rp = res(p)
        near = np.array([cdist(rp, x).min(1) < 5 for x in Rg])   # (ngt, npts)
        frac = near.mean(1)
        top = np.sort(frac)[::-1]
        if len(top) > 1 and top[1] > 0.2 and top[0] > 0.2: st["fp_merge"] += 1
        elif cmin <= 16: st["fp_near"] += 1
        else: st["fp_partial"] += 1
print(json.dumps({k: int(v) for k, v in st.items()}))
