"""(1) Missed arms (stage 1 / fused, FN at 8 px): is there a map tip peak at their GT tip? (tip recall as arm-recall bottleneck)
(2) Anus from geometry: Hydra anus peak vs mean of predicted bases vs blends. Output ../results/misc_checks.json"""
import json, pickle, sys, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc/keypoints/code")
import kp
G = kp.gt(); PK = pickle.load(open(kp.KP / "cache/peaks.pkl", "rb")); R = {}
for m, src in (("stage1", "hydra"), ("published", "hydra"), ("fused_E22", "fused")):
    C = kp.load_curves(m); pairs = kp.arm_pairs(C, 8.0); out = {}
    for thr in (0.1, 0.2):
        nm = nfn = has4 = has8 = 0; mh4 = 0
        for u in kp.UIDS:
            pk = PK[(src, 9, 3, "cent")][u]; pk = pk[pk[:, 2] >= thr][:, :2]; matched = {j for _, j, _ in pairs[u]}
            for j, g in enumerate(G[u]["tip"]):
                d = np.linalg.norm(pk - g, axis=1).min() if len(pk) else np.inf
                if j in matched: nm += 1; mh4 += d <= 4
                else: nfn += 1; has4 += d <= 4; has8 += d <= 8
        out[f"thr{thr}"] = dict(n_missed=nfn, missed_with_tip_peak4=round(has4 / nfn, 3), missed_with_tip_peak8=round(has8 / nfn, 3), matched_with_tip_peak4=round(mh4 / nm, 3))
    R[f"missed_arm_tip_peaks|{m}"] = out; print(m, out)
bs, _ = kp.curve_ends(kp.load_curves("stage1")); A = {}
for w in (0.0, 0.25, 0.5, 0.75, 1.0):
    e = []
    for u in kp.UIDS:
        g = G[u]["lm"]["butthole"]
        if not len(g): continue
        b = kp.drop_ignored(bs[u], G[u]["ign"]); p = PK[("hydra", 7, 6, "none")][u]
        pk = p[0, :2] if len(p) else (b.mean(0) if len(b) else np.array([256., 256.]))
        c = b.mean(0) if len(b) >= 3 else pk
        e.append(np.linalg.norm((1 - w) * pk + w * c - g[0]))
    e = np.array(e); A[f"w_basemean{w}"] = dict(median=round(float(np.median(e)), 2), within4=round(float((e <= 4).mean()), 3), within8=round(float((e <= 8).mean()), 3))
eg = np.array([np.linalg.norm(G[u]["base"].mean(0) - G[u]["lm"]["butthole"][0]) for u in kp.UIDS if len(G[u]["lm"]["butthole"]) and len(G[u]["base"]) >= 3])
A["gt_base_mean_oracle"] = dict(median=round(float(np.median(eg)), 2), within4=round(float((eg <= 4).mean()), 3), within8=round(float((eg <= 8).mean()), 3))
R["anus_from_bases"] = A; print(A)
json.dump(R, open(kp.KP / "results/misc_checks.json", "w"), indent=1)
