"""Round 6 diagnostic (val GT, analysis only): loss decomposition of a dump + classifier.
python diag6.py VAL_DUMP CLF THR [OUT.pkl]"""
import pickle, sys, json
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
import bag  # noqa
from trace_ctx import select
from scoring import resample, chamfer, match_arms
V = pickle.load(open(sys.argv[1], "rb")); clf = pickle.load(open(sys.argv[2], "rb"))["clf"]; thr = float(sys.argv[3])
rows = {json.loads(l)["uid"]: json.loads(l) for l in open("$CAMPAIGN/data/val.jsonl")}
def one(d):
    s = clf.predict_proba(d["F"])[:, 1] if len(d["F"]) else np.zeros(0)
    sel = select(d, s, thr)
    P = [resample(q) for q in d["polys"]]
    C = np.array([[chamfer(p, g) for g in d["gt"]] for p in P]) if len(P) else np.full((0, len(d["gt"])), 99.)
    best = C.min(0) if len(P) else np.full(len(d["gt"]), 99.)
    bests = np.array([s[C[:, j].argmin()] if len(P) else 0 for j in range(len(d["gt"]))])
    m = match_arms(sel, d["gt"])
    gtc = np.mean([g[0] for g in d["gt"]], 0)
    r = rows[d["uid"]]; mo = r["landmarks"].get("mouth")
    return dict(uid=d["uid"], fam=r["source_family"], n=len(d["gt"]), tp=m["tp"], fp=m["fp"], fn=m["fn"], pool8=int((best <= 8).sum()),
                cerr=float(np.linalg.norm(d["c"] - gtc)), rd=d["rd"], ncand=len(P), bests=bests, best=best, s=s, nsel=len(sel))
with Pool(4) as p:
    R = p.map(one, V, chunksize=4)
n = sum(r["n"] for r in R); tp = sum(r["tp"] for r in R); pool = sum(r["pool8"] for r in R)
print("GT", n, "tp", tp, "pool8", pool, "recall %.3f pool %.3f" % (tp / n, pool / n))
ce = np.array([r["cerr"] for r in R])
for lo, hi in ((0, 15), (15, 30), (30, 1e9)):
    S = [r for r in R if lo <= r["cerr"] < hi]
    nn = sum(r["n"] for r in S)
    print("cerr %d-%g crops %d GT %d pool %.3f rec %.3f prec %.3f" % (lo, hi, len(S), nn, sum(r["pool8"] for r in S) / nn, sum(r["tp"] for r in S) / nn,
          sum(r["tp"] for r in S) / max(1, sum(r["tp"] + r["fp"] for r in S))))
# in-pool but missed: score of best candidate
b = np.concatenate([r["bests"][r["best"] <= 8] for r in R])
print("in-pool GT arms best-candidate score quantiles", np.round(np.quantile(b, [.1, .25, .5, .75, .9]), 3), "frac<thr %.3f" % (b < thr).mean())
for f in sorted(set(r["fam"] for r in R)):
    S = [r for r in R if r["fam"] == f]; nn = sum(r["n"] for r in S)
    print(f, len(S), "pool %.3f rec %.3f cerr>30 %.2f" % (sum(r["pool8"] for r in S) / nn, sum(r["tp"] for r in S) / nn, np.mean([r["cerr"] > 30 for r in S])))
if len(sys.argv) > 4:
    pickle.dump(R, open(sys.argv[4], "wb"))
