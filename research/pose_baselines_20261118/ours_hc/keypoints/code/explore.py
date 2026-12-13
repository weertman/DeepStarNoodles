import pickle, sys, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc/keypoints/code")
import kp
G = kp.gt(); P = pickle.load(open(kp.KP / "cache/peaks.pkl", "rb"))
THR = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
for src in ("hydra", "fused"):
    for kind, ch in (("base", 8), ("tip", 9)):
        for (s, c, n, sp), d in sorted(P.items(), key=lambda t: (t[0][2], t[0][3])):
            if s != src or c != ch: continue
            best = None
            for t in THR:
                pr = {u: v[v[:, 2] >= t] for u, v in d.items()}
                e = kp.evaluate_points(pr, G, kind, radii=(2, 4, 8))
                f = (e["prf"][2]["f1"], e["prf"][4]["f1"], e["prf"][8]["f1"])
                if best is None or f[1] > best[1][1]: best = (t, f, e["prf"][4]["p"], e["prf"][4]["r"])
            print(src, kind, "nms", n, sp, "thr", best[0], "F1@2/4/8", best[1], "P/R@4", best[2], best[3], flush=True)
# curve orientation
for m in kp.CURVE_METHODS:
    try: C = kp.load_curves(m)
    except Exception as ex: print(m, ex); continue
    pairs = kp.arm_pairs(C, 8.0); ok = n = 0
    for u, pp in pairs.items():
        g = G[u]
        for i, j, c in pp:
            a = C[u][i]; d0 = np.linalg.norm(a[0] - g["base"][j]) + np.linalg.norm(a[-1] - g["tip"][j])
            d1 = np.linalg.norm(a[-1] - g["base"][j]) + np.linalg.norm(a[0] - g["tip"][j]); ok += d0 <= d1; n += 1
    print("orient", m, n, round(ok / max(n, 1), 4), "npred", sum(len(v) for v in C.values()), flush=True)
