"""Round 5: candidate-level ensemble across pipelines. Each val dump (same crops, different maps) is scored by its own
trace classifier; the pools are concatenated and the usual greedy NMS selects from the union.
python xens.py OUT_PREFIX DUMP1:CLF1 DUMP2:CLF2 [...] [--nms FRAC,R]   (prints local P R F1 gF1 per threshold; writes OUT_PREFIX_thr.json)"""
import json, pickle, sys
import numpy as np
sys.path.insert(0, '.')
import bag  # noqa: F401  (unpickles bag.Bag)
from trace_ctx import evaluate, select
pref = sys.argv[1]
args = sys.argv[2:]
NF, NR = 0.3, 3
if "--nms" in args:
    k = args.index("--nms"); NF, NR = float(args[k + 1].split(",")[0]), int(args[k + 1].split(",")[1]); args = args[:k] + args[k + 2:]
Ds, Ss = [], []
for spec in args:
    dp, cp = spec.split(":")
    V = pickle.load(open(dp, "rb")); clf = pickle.load(open(cp, "rb"))["clf"]
    Ds.append(V); Ss.append([clf.predict_proba(d["F"])[:, 1] if len(d["F"]) else np.zeros(0) for d in V])
U, SU = [], []
for i in range(len(Ds[0])):
    assert all(D[i]["uid"] == Ds[0][i]["uid"] for D in Ds)
    U.append(dict(Ds[0][i], polys=sum([list(D[i]["polys"]) for D in Ds], [])))
    SU.append(np.concatenate([S[i] for S in Ss]))
best = None
for thr in (0.25, 0.3, 0.35, 0.4):
    r = evaluate(U, SU, thr, NF, NR); print("union thr", thr, "P R F1 gF1 %.4f %.4f %.4f %.4f" % r, flush=True)
    if best is None or r[2] > best[1][2]:
        best = (thr, r)
thr = best[0]
out = {d["uid"]: [np.round(np.asarray(q, np.float64), 2).tolist() for q in select(d, s, thr, NF, NR) if len(q) >= 2] for d, s in zip(U, SU)}
json.dump(out, open(f"{pref}_{thr}.json", "w")); print("wrote", f"{pref}_{thr}.json")
