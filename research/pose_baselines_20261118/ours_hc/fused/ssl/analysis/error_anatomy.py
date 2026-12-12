"""Where does the 4-px error of matched arms come from? (CPU, val only.) For each GT arm matched at 8 px (greedy closest
Chamfer, the paper matcher), split the symmetric Chamfer into: GT points near the base / middle / tip (distance to the
predicted curve, binned by GT arc fraction), plus endpoint errors (pred end nearest each GT end). Also: how many 4-px
misses (matched at 8, Chamfer > 4) are driven by the ends (end error > 6 px) vs a whole-curve offset.
    python error_anatomy.py <preds.json> <out.json>"""
import sys, json, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from scipy.spatial.distance import cdist
pr = json.load(open(sys.argv[1])); pr = pr["predictions"] if isinstance(pr, dict) and "predictions" in pr else pr
if isinstance(pr, list): pr = {p["uid"]: p["arms"] for p in pr}
def rs(p, s=1.0):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.arange(0, d[-1] + 1e-6, s); return np.stack([np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])], 1), d[-1]
bins = np.linspace(0, 1, 11); prof = [[] for _ in range(10)]; rows = []
for r in hc.ROWS:
    gt = [np.asarray(g, float) for g in r["arms_gt"]]; dec = [np.asarray(d, float).reshape(-1, 2) for d in pr[r["uid"]]]
    dec = [d for d in dec if len(d) >= 2]
    if not gt or not dec: continue
    G = [rs(g)[0] for g in gt]; Dd = [rs(d, 2.0)[0] for d in dec]
    pairs = sorted((0.5 * (cdist(d, g).min(1).mean() + cdist(d, g).min(0).mean()), i, j) for i, d in enumerate(Dd) for j, g in enumerate(G))
    ud, ug = set(), set()
    for c, i, j in pairs:
        if c > 8: break
        if i in ud or j in ug: continue
        ud.add(i); ug.add(j)
        g, d = G[j], rs(dec[i], 0.5)[0]; L = len(g)
        dg = cdist(g, d).min(1); fr = np.arange(L) / max(L - 1, 1)
        for k in range(10):
            m = (fr >= bins[k]) & (fr < bins[k + 1] if k < 9 else fr <= 1)
            if m.any(): prof[k].append(dg[m].mean())
        # GT is stored base -> tip? measure both ends; endpoint error = dist from GT end to nearest pred END
        e0 = min(np.linalg.norm(g[0] - d[0]), np.linalg.norm(g[0] - d[-1])); e1 = min(np.linalg.norm(g[-1] - d[0]), np.linalg.norm(g[-1] - d[-1]))
        mid = dg[(fr > 0.2) & (fr < 0.8)].mean() if L > 5 else dg.mean()
        rows.append((c, e0, e1, mid, L))
A = np.array(rows); c, e0, e1, mid, L = A.T
miss4 = c > 4
out = {"n_matched8": int(len(A)), "n_chamfer_gt4": int(miss4.sum()),
       "profile_gt_to_pred_px_by_arc_decile(start->end of GT polyline)": [round(float(np.median(p)), 3) for p in prof],
       "profile_mean": [round(float(np.mean(p)), 3) for p in prof],
       "end0_err_median": round(float(np.median(e0)), 2), "end1_err_median": round(float(np.median(e1)), 2),
       "mid_offset_median": round(float(np.median(mid)), 2),
       "among_chamfer_gt4": {"end0_gt6": round(float((e0[miss4] > 6).mean()), 3), "end1_gt6": round(float((e1[miss4] > 6).mean()), 3),
                             "either_end_gt6": round(float(((e0 > 6) | (e1 > 6))[miss4].mean()), 3),
                             "mid_offset_gt3": round(float((mid[miss4] > 3).mean()), 3),
                             "mid_offset_median": round(float(np.median(mid[miss4])), 2), "len_median": round(float(np.median(L[miss4])), 1)},
       "among_chamfer_le4": {"mid_offset_median": round(float(np.median(mid[~miss4])), 2), "len_median": round(float(np.median(L[~miss4])), 1)}}
print(json.dumps(out, indent=1)); json.dump(out, open(sys.argv[2], "w"), indent=1)
