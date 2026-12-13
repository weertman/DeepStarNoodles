"""Map peak vs curve end on the same arms (stage 1 / fused E22 arms matched at 8 px): for each end, the curve end's
error; the error of the map peak nearest to the curve end (within 6 px; deployable snap); the error of the map peak
nearest to the GT point (GT-informed, optimistic for the map). Output ../results/paired_peaks.json"""
import json, pickle, sys, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc/keypoints/code")
import kp
G = kp.gt(); PK = pickle.load(open(kp.KP / "cache/peaks.pkl", "rb")); P = json.load(open(kp.KP / "results/points.json")); R = {}
for m, src in (("stage1", "hydra"), ("fused_E22", "fused")):
    C = kp.load_curves(m); pairs = kp.arm_pairs(C, 8.0)
    for end, ch, cfg in (("base", 8, (2, "none")), ("tip", 9, (3, "cent"))):
        thr = P[end][f"{src}_map_peaks"]["thr"]; dc, ds, dg, has = [], [], [], []
        for u in kp.UIDS:
            pk = PK[(src, ch) + cfg][u]; pk = pk[pk[:, 2] >= thr][:, :2]
            for i, j, c in pairs[u]:
                e = C[u][i][0 if end == "base" else -1]; g = G[u][end][j]; dc.append(np.linalg.norm(e - g))
                if len(pk):
                    d = np.linalg.norm(pk - e, axis=1); k = int(np.argmin(d)); has.append(d[k] <= 6)
                    ds.append(np.linalg.norm(pk[k] - g) if d[k] <= 6 else dc[-1]); dg.append(np.linalg.norm(pk - g, axis=1).min())
                else:
                    has.append(False); ds.append(dc[-1]); dg.append(np.inf)
        dc, ds, dg, has = map(np.array, (dc, ds, dg, has))
        R[f"{m}|{end}"] = dict(n=int(len(dc)), thr=thr, curve_end_median=round(float(np.median(dc)), 2), snap_median=round(float(np.median(ds)), 2),
                               snap_has_peak=round(float(has.mean()), 3), snap_better_frac=round(float((ds[has] < dc[has]).mean()), 3),
                               snap_median_where_peak=round(float(np.median(ds[has])), 2), curve_median_where_peak=round(float(np.median(dc[has])), 2),
                               nearest_peak_to_gt_median=round(float(np.median(dg)), 2), within4_curve=round(float((dc <= 4).mean()), 3), within4_nearest_peak_to_gt=round(float((dg <= 4).mean()), 3))
        print(m, end, R[f"{m}|{end}"])
json.dump(R, open(kp.KP / "results/paired_peaks.json", "w"), indent=1)
