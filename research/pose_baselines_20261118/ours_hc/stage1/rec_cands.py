"""Recall-lens scorer (p8, p4) on its own candidates from tip>=0.1 seeds (no step-0 rejection), matched to the wide pool."""
import sys, pickle, numpy as np, torch
import lib
sys.path.insert(0, str(lib.L / "recall"))
import recall_decode as rd, hc
split = sys.argv[1]
cap = {}
class Cap(rd.RecallDecoder):
    def post_batch(self, items):
        cand = []
        for walkers, (hf, act, emb) in items:
            arms = rd.arms_from_walkers(walkers, hf, invalid_thr=None, emit_lost=True, dedup=False)
            if arms:
                F = rd.arm_features(arms, act, emb)[0]
                p8 = self.f8.predict_proba1(F[:, self.cols8]); p4 = self.f4.predict_proba1(F[:, self.cols4])
                for a, x, y in zip(arms, p8, p4): a["p8"], a["p4"] = float(x), float(y)
            cand.append([dict(polyline=np.asarray(a["polyline"], np.float32), p8=a.get("p8", 0), p4=a.get("p4", 0)) for a in arms])
        return cand
torch.set_num_threads(8)
cache = hc.load_cache(split)
tracer, params = hc.load_tracer("cuda")
dec = Cap(tip_thr=0.1)
out = dec.decode(cache, tracer, params)
del cache
wide = lib.load_dump(split, "wide")
res, nmiss = {}, 0
for u, A in wide.items():
    C = out[u]; p8 = np.full(len(A), np.nan); p4 = np.full(len(A), np.nan)
    key = {}
    for c in C:
        q = np.round(c["polyline"], 2); key.setdefault((len(q), tuple(q[0]), tuple(q[-1])), c)
    for i, a in enumerate(A):
        q = np.round(np.asarray(a["polyline"]), 2); c = key.get((len(q), tuple(q[0]), tuple(q[-1])))
        if c is None: nmiss += 1; continue
        p8[i], p4[i] = c["p8"], c["p4"]
    res[u] = dict(p8=p8, p4=p4)
print(split, "wide arms without a recall candidate:", nmiss, "of", sum(len(a) for a in wide.values()))
pickle.dump(res, open(lib.ST / f"dumps/rec_{split}.pkl", "wb"))
