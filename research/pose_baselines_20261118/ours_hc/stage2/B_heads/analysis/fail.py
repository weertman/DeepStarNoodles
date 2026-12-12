"""Val failure analysis of the stage-1 chain (published_refit): where do 4-px and 8-px errors come from,
and what would perfect end refinement / perfect selection buy?"""
import sys, json, pickle, numpy as np
S2 = "$CAMPAIGN/ours_hc/stage2"
sys.path.insert(0, S2)
from s1fit import ev
run = sys.argv[1] if len(sys.argv) > 1 else "published_refit"
G = ev.gt("val")
P = {u: [np.asarray(p, float) for p in v] for u, v in json.load(open(f"{S2}/runs/{run}/val_preds.json")).items()}
Cd = pickle.load(open(f"{S2}/runs/{run}/val_cands.pkl", "rb"))

def greedy(C, tol):
    out = []
    if C.size == 0: return out
    order = np.argsort(C, axis=None, kind="stable"); ud, ug = set(), set()
    for f in order:
        i, j = divmod(int(f), C.shape[1])
        if C[i, j] > tol: break
        if i in ud or j in ug: continue
        ud.add(i); ug.add(j); out.append((i, j, C[i, j]))
    return out

base_e, tip_e, costs = [], [], []
n8 = n4 = 0; tot_gt = sum(len(g) for g in G.values()); tot_pred = sum(len(P.get(u, [])) for u in G)
oracle_end = {}
for u, g in G.items():
    ps = P.get(u, [])
    C = ev.cost(ps, g)
    m8 = greedy(C, 8.0)
    new = [p.copy() for p in ps]
    for i, j, c in m8:
        base_e.append(np.linalg.norm(ps[i][0] - g[j][0])); tip_e.append(np.linalg.norm(ps[i][-1] - g[j][-1])); costs.append(c)
    oracle_end[u] = new
base_e, tip_e, costs = map(np.array, (base_e, tip_e, costs))
print(f"chain: {tot_pred} preds, {tot_gt} GT; matched@8 {len(costs)}; cost<=4 among them {np.mean(costs<=4):.3f}")
for nm, e in (("base", base_e), ("tip", tip_e)):
    print(f"  {nm} end error of 8px matches: median {np.median(e):.1f}, p75 {np.percentile(e,75):.1f}, p90 {np.percentile(e,90):.1f}, >8px {np.mean(e>8):.3f}, >15px {np.mean(e>15):.3f}")
# 4-8 px band: which end is off
band = (costs > 4) & (costs <= 8)
print(f"  matched in (4,8] band: {band.sum()}; base err median {np.median(base_e[band]):.1f} tip err median {np.median(tip_e[band]):.1f};"
      f" base>tip {np.mean(base_e[band]>tip_e[band]):.2f}")
# Oracle: move base/tip endpoints of each 8-px-matched pred to GT ends (extend/trim along GT)
def snap(p, g, which):
    """replace pred end segment by the GT end: crop the pred to its projection range on GT then take GT's end part."""
    from scipy.spatial.distance import cdist
    q = p.copy()
    if which in ("base", "both"):
        # prepend GT points from GT base up to the GT point nearest pred base; drop pred points nearer GT base than that
        d = cdist(q[:1], g)[0]; k = int(np.argmin(d)); q = np.vstack([g[:k + 1], q[1:]]) if k > 0 else np.vstack([g[:1], q[1:]])
    if which in ("tip", "both"):
        d = cdist(q[-1:], g)[0]; k = int(np.argmin(d)); q = np.vstack([q[:-1], g[k:]]) if k < len(g) - 1 else np.vstack([q[:-1], g[-1:]])
    return q
for which in ("base", "tip", "both"):
    preds = {}
    for u, g in G.items():
        ps = P.get(u, []); C = ev.cost(ps, g); m = {i: j for i, j, _ in greedy(C, 12.0)}
        preds[u] = [snap(p, g[m[i]], which) if i in m else p for i, p in enumerate(ps)]
    s = ev.score_polys(preds, tols=(4, 8))
    print(f"oracle end snap ({which}, matches<=12px): F1@8 {s['f1_8']:.4f} F1@4 {s['f1_4']:.4f}")
# Oracle selection among WIDE candidates (no EndFix): best achievable
sel_or = {}; ncand = 0; cov8 = cov4 = 0
for u, g in G.items():
    arms = Cd[u]["arms"]; ps = [np.asarray(a["polyline"], float) for a in arms]; ncand += len(ps)
    C = ev.cost(ps, g)
    m = greedy(C, 8.0); sel_or[u] = [ps[i] for i, _, _ in m]
    if C.size: cov8 += (C.min(0) <= 8).sum(); cov4 += (C.min(0) <= 4).sum()
s = ev.score_polys(sel_or, tols=(4, 8))
print(f"WIDE cands {ncand}; GT covered by some cand: @8 {cov8/tot_gt:.4f} @4 {cov4/tot_gt:.4f}; oracle selection (8px greedy) F1@8 {s['f1_8']:.4f} F1@4 {s['f1_4']:.4f}")
# FP analysis of the chain
fp_far = fp_dup = fp_near = 0
for u, g in G.items():
    ps = P.get(u, []); C = ev.cost(ps, g); m = {i for i, _, _ in greedy(C, 8.0)}
    for i in range(len(ps)):
        if i in m: continue
        mc = C[i].min() if C.size else 99
        if mc <= 8: fp_dup += 1
        elif mc <= 20: fp_near += 1
        else: fp_far += 1
print(f"chain FP@8: dup-of-matched-GT {fp_dup}, near-miss 8-20px {fp_near}, far >20px {fp_far}")
fn_cov = fn_none = fn_near = 0
for u, g in G.items():
    ps = P.get(u, []); C = ev.cost(ps, g); mg = {j for _, j, _ in greedy(C, 8.0)}
    arms = Cd[u]["arms"]; Cw = ev.cost([np.asarray(a["polyline"], float) for a in arms], g)
    for j in range(len(g)):
        if j in mg: continue
        if C.size and C[:, j].min() <= 20: fn_near += 1
        elif Cw.size and Cw[:, j].min() <= 8: fn_cov += 1
        else: fn_none += 1
print(f"chain FN@8: near-miss pred within 20px {fn_near}, a WIDE cand within 8 (selection miss) {fn_cov}, no cand (tracer/seed miss) {fn_none}")
