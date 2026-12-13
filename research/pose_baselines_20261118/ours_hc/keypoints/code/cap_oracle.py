"""Capped end oracle: on 8-px matched arms, pull each end towards its GT point so that its error is at most X px
(ends already within X are untouched): what if no base / tip were more than X px off? Output ../results/cap_oracle.json"""
import json, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, "$CAMPAIGN/ours_hc/keypoints/code")
import kp
sys.path.insert(0, str(kp.B / "ours_hc")); import hc
G = kp.gt()
def job(a):
    m, which, X = a; C = kp.load_curves(m); pairs = kp.arm_pairs(C, 8.0); out = {}; nmod = 0
    for u, arms in C.items():
        arms = [x.copy() for x in arms]
        for i, j, c in pairs[u]:
            for w in (("base", "tip") if which == "both" else (which,)):
                e = arms[i][0] if w == "base" else arms[i][-1]; g = G[u][w][j]; d = np.linalg.norm(e - g)
                if d > X:
                    arms[i] = kp.set_end(arms[i], g + (e - g) * X / d, w); nmod += 1
        out[u] = [x.tolist() for x in arms]
    s = hc.score(out, tols=(2, 4, 8)); return m, which, X, nmod, {k: float(v) for k, v in s.items()}
if __name__ == "__main__":
    jobs = [(m, w, X) for m in ("stage1", "fused_E22") for w in ("base", "tip", "both") for X in (0.0, 2.0, 4.0, 6.0, 8.0, 12.0)]
    R = {}
    with Pool(24) as p:
        for m, w, X, n, s in p.imap_unordered(job, jobs):
            R[f"{m}|{w}|cap{X:g}"] = dict(n_modified_ends=n, **s); print(m, w, X, n, s["f1_4"], s["f1_8"], flush=True)
    json.dump(R, open(kp.KP / "results/cap_oracle.json", "w"), indent=1, sort_keys=True)
