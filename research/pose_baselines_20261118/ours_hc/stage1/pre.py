"""Stage A: per-candidate scores from every lens model on a dump; cost matrices vs GT.
usage: pre.py SPLIT TAG"""
import sys, time, pickle, numpy as np
from threadpoolctl import threadpool_limits
import lib, ev
import rescore, feats, dedup, fastfilter
split, tag = sys.argv[1], sys.argv[2]
arms = lib.load_dump(split, tag); uids = list(arms)
R = rescore.Rescorer(); SF = fastfilter.ArmFilter.load()
G = ev.gt(split)
out = {}
t0 = time.time()
with threadpool_limits(1):
    for u, raw in lib.iter_raw(split, uids):
        A = arms[u]; rn = raw.numpy(); n = len(A)
        rec = dict(n=n)
        if n:
            sc, Dm = R.score_batch([A], [rn]); rec["s_res"] = sc[0]; rec["D_res"] = Dm[0]
            rec["q_dd"] = dedup._logit(dedup._M["arm"], dedup.arm_features(A, rn))
            # dedup pair matrix
            polys = [np.asarray(a["polyline"], float) for a in A]
            Pd = np.zeros((n, n))
            for i in range(n):
                for k in range(i + 1, n):
                    d = np.sqrt(((polys[i][:, None] - polys[k][None]) ** 2).sum(-1))
                    if d.min() > dedup.CAND_SEP: continue
                    f = dedup.pair_features(A[i], A[k], d)
                    if not (f[0] < 12 or f[1] >= 0.25): continue
                    Pd[i, k] = Pd[k, i] = dedup._logit(dedup._M["pair"], [f])[0]
            rec["D_dd"] = Pd
            rec["p_shape_all"] = SF.clf.predict_proba(fastfilter.crop_features(A, rn[fastfilter.CH]))[:, 1]
        rec["C"] = ev.cost([a["polyline"] for a in A], G[u])
        out[u] = rec
print(split, tag, "sec", round(time.time() - t0, 1))
pickle.dump(out, open(lib.ST / f"dumps/pre_{split}_{tag}.pkl", "wb"))
