"""How end-point error propagates to arm F1 (paper matcher, hc.score) on val.
For each curve method: arms matched to a GT arm at 8 px get their base / tip / both ends replaced by the GT point
(cut + join, kp.set_end), or by GT + isotropic Gaussian noise, and the whole prediction set is re-scored.
Also: realistic snapping of ends to map peaks, inter-method base agreement, and fate of the 8-not-4 pairs.
Output ../results/propagate.json"""
import json, pickle, sys, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, "$CAMPAIGN/ours_hc/keypoints/code")
import kp
sys.path.insert(0, str(kp.B / "ours_hc")); import hc
G = kp.gt()
METHODS = ["published", "stage1", "fused_E22", "yolo_pose", "keypoint_rcnn", "sleap", "dlc"]
SC = lambda P: hc.score({u: [np.asarray(a).tolist() for a in v] for u, v in P.items()}, tols=(2, 4, 8))

def variant(C, pairs, which, noise=0.0, seed=0):
    rng = np.random.default_rng(seed); out = {}
    for u, arms in C.items():
        arms = [a.copy() for a in arms]; g = G[u]
        for i, j, c in pairs[u]:
            if which in ("base", "both"):
                arms[i] = kp.set_end(arms[i], g["base"][j] + rng.normal(0, noise, 2), "base")
            if which in ("tip", "both"):
                arms[i] = kp.set_end(arms[i], g["tip"][j] + rng.normal(0, noise, 2), "tip")
        out[u] = arms
    return out

def job(args):
    m, kind = args; C = kp.load_curves(m); res = {}
    if kind == "oracle":
        res["none"] = SC(C)
        for tol in (8.0, 16.0):
            pairs = kp.arm_pairs(C, tol)
            for w in ("base", "tip", "both"):
                res[f"{w}_gt_match{int(tol)}"] = SC(variant(C, pairs, w))
    elif kind == "noise":
        pairs = kp.arm_pairs(C, 8.0)
        for s in (1.0, 2.0, 3.0, 4.0, 6.0):
            for w in ("base", "both"):
                res[f"{w}_gt_noise{s:g}"] = SC(variant(C, pairs, w, noise=s / np.sqrt(2)))   # s = RMS radial error
    elif kind == "fate":
        p8 = kp.arm_pairs(C, 8.0); p4 = kp.arm_pairs(C, 4.0); from scipy.spatial.distance import cdist
        cnt = dict(n8not4=0, base=0, tip=0, both=0, cost_med=None); costs = []
        for u in kp.UIDS:
            m4 = {(i, j) for i, j, _ in p4[u]}; gts = [np.asarray(g, float) for g in kp.ROWS[kp.UIDS.index(u)]["arms_gt"]]
            for i, j, c in p8[u]:
                if (i, j) in m4: continue
                cnt["n8not4"] += 1; costs.append(c)
                for w in ("base", "tip", "both"):
                    a = C[u][i]
                    if w in ("base", "both"): a = kp.set_end(a, G[u]["base"][j], "base")
                    if w in ("tip", "both"): a = kp.set_end(a, G[u]["tip"][j], "tip")
                    dd = hc._resample_polyline(np.asarray(a, float), spacing=2.0); D = cdist(dd, gts[j])
                    cnt[w] += int(0.5 * (D.min(1).mean() + D.min(0).mean()) <= 4)
        cnt["cost_med"] = round(float(np.median(costs)), 2); res = cnt
    return m, kind, res

def snap(C, pk, which, R, thr):
    out = {}
    for u, arms in C.items():
        P = pk[u]; P = P[P[:, 2] >= thr][:, :2]; new = []
        for a in arms:
            e = a[0] if which == "base" else a[-1]
            if len(P):
                d = np.linalg.norm(P - e, axis=1); k = int(np.argmin(d))
                if d[k] <= R: a = kp.set_end(a, P[k], which)
            new.append(a)
        out[u] = new
    return out

if __name__ == "__main__":
    t0 = time.time(); R = {"oracle": {}, "noise": {}, "fate": {}}
    jobs = [(m, "oracle") for m in METHODS] + [(m, "noise") for m in ("stage1", "fused_E22", "published")] + [(m, "fate") for m in METHODS]
    with Pool(len(jobs)) as p:
        for m, kind, res in p.imap_unordered(job, jobs):
            R[kind][m] = res; print(kind, m, json.dumps(res)[:400], f"{time.time()-t0:.0f}s", flush=True)
    # realistic snapping (no GT): ends -> nearest map peak within R
    PK = pickle.load(open(kp.KP / "cache/peaks.pkl", "rb")); R["snap"] = {}
    for m, src in (("stage1", "hydra"), ("published", "hydra"), ("fused_E22", "fused")):
        C = kp.load_curves(m)
        for which, ch, cfg, thr in (("tip", 9, (3, "cent"), 0.3), ("base", 8, (2, "none"), 0.3)):
            for Rr in (2.0, 4.0):
                R["snap"][f"{m}|{which}|{src}|R{Rr:g}"] = SC(snap(C, PK[(src, ch) + cfg], which, Rr, thr))
                print("snap", m, which, Rr, R["snap"][f"{m}|{which}|{src}|R{Rr:g}"], flush=True)
    # inter-method agreement at the base / tip on GT arms matched (8 px) by all of these methods
    MM = ["stage1", "yolo_pose", "keypoint_rcnn", "dlc", "sleap"]; Cs = {m: kp.load_curves(m) for m in MM}; Ps = {m: kp.arm_pairs(Cs[m], 8.0) for m in MM}
    agree = {}
    for end in ("base", "tip"):
        ge, me, pair_d, ens = {m: [] for m in MM}, None, [], []
        for u in kp.UIDS:
            maps = {m: {j: i for i, j, _ in Ps[m][u]} for m in MM}
            common = set.intersection(*[set(v) for v in maps.values()])
            for j in common:
                pts = np.array([Cs[m][u][maps[m][j]][0 if end == "base" else -1] for m in MM]); g = G[u][end][j]
                for k, m in enumerate(MM): ge[m].append(np.linalg.norm(pts[k] - g))
                pair_d += [np.linalg.norm(pts[a] - pts[b]) for a in range(len(MM)) for b in range(a + 1, len(MM))]
                ens.append(np.linalg.norm(pts.mean(0) - g))
        agree[end] = dict(n_arms=len(ens), median_err_to_gt={m: round(float(np.median(v)), 2) for m, v in ge.items()},
                          median_pairwise_between_methods=round(float(np.median(pair_d)), 2), median_err_ensemble_mean=round(float(np.median(ens)), 2),
                          mean_err_ensemble_mean=round(float(np.mean(ens)), 2), mean_err_to_gt={m: round(float(np.mean(v)), 2) for m, v in ge.items()},
                          mean_pairwise_between_methods=round(float(np.mean(pair_d)), 2))
        print("agree", end, agree[end], flush=True)
    R["agreement"] = agree
    json.dump(R, open(kp.KP / "results/propagate.json", "w"), indent=1)
    print("done", f"{time.time()-t0:.0f}s")
