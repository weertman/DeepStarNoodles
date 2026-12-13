"""Gross end errors (> 8 px) on arms matched at 16 px (stage 1 and fused E22): truncated vs overshooting (projection of
the predicted end on the GT arm and vice versa), and whether the map has a peak at the GT end (map miss vs decoding miss)
and whether that peak is already used as the end of another predicted arm. Output ../results/gross_ends.json"""
import json, pickle, sys, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc/keypoints/code")
import kp
G = kp.gt(); PK = pickle.load(open(kp.KP / "cache/peaks.pkl", "rb")); R = {}
def proj(poly, p):
    q = kp.densify(poly, 0.5); d = np.linalg.norm(q - p, axis=1); k = int(np.argmin(d)); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return s[k], s[-1], d[k]
for m, src in (("stage1", "hydra"), ("fused_E22", "fused")):
    C = kp.load_curves(m); pairs = kp.arm_pairs(C, 16.0)
    for end, ch, cfg, thr in (("tip", 9, (3, "cent"), 0.2), ("base", 8, (2, "none"), 0.25)):
        cnt = dict(n_matched16=0, gross=0, gross_cost_gt8=0, truncated=0, overshoot=0, lateral_other=0, map_peak_at_gt4=0, peak_used_by_other_arm_end=0)
        for u in kp.UIDS:
            pk = PK[(src, ch) + cfg][u]; pk = pk[pk[:, 2] >= thr][:, :2]
            ends = np.array([a[0] if end == "base" else a[-1] for a in C[u]]).reshape(-1, 2)
            for i, j, c in pairs[u]:
                cnt["n_matched16"] += 1; a = C[u][i]; e = a[0] if end == "base" else a[-1]; g = G[u][end][j]
                if np.linalg.norm(e - g) <= 8: continue
                cnt["gross"] += 1; cnt["gross_cost_gt8"] += int(c > 8)
                garm = np.asarray(kp.ROWS[kp.UIDS.index(u)]["arms_raw"][j]); garm_o = garm if end == "tip" else garm[::-1]   # oriented so the end is last
                s, L, d = proj(garm_o, e)                     # predicted end on the GT arm: interior -> truncated
                ap = a if end == "tip" else a[::-1]; s2, L2, d2 = proj(ap, g)   # GT end on the predicted arm: interior -> overshoot
                if L - s > 6 and d < 6: cnt["truncated"] += 1
                elif L2 - s2 > 6 and d2 < 6: cnt["overshoot"] += 1
                else: cnt["lateral_other"] += 1
                if len(pk):
                    dd = np.linalg.norm(pk - g, axis=1); k = int(np.argmin(dd))
                    if dd[k] <= 4:
                        cnt["map_peak_at_gt4"] += 1
                        other = np.delete(ends, i, axis=0)
                        if len(other) and np.linalg.norm(other - pk[k], axis=1).min() <= 4: cnt["peak_used_by_other_arm_end"] += 1
        R[f"{m}|{end}"] = cnt; print(m, end, cnt)
json.dump(R, open(kp.KP / "results/gross_ends.json", "w"), indent=1)
