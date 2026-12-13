"""Final readout, base version: score every single member of a bagged trace classifier alone on a cached val dump
over a thr x NMS grid (local scorer, same rule as harness/score.py). python base_select.py VAL_DUMP BAG_PKL TAG"""
import pickle, sys, json
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
import bag  # noqa
from trace_ctx import evaluate
V = pickle.load(open(sys.argv[1], "rb")); B = pickle.load(open(sys.argv[2], "rb"))["clf"]; tag = sys.argv[3]
TH = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]; NF = [0.2, 0.25, 0.3]
S = {}
for k, m in enumerate(B.models):
    S[k] = [m.predict_proba(d["F"])[:, 1] if len(d["F"]) else np.zeros(0) for d in V]
def ev(a):
    k, t, n = a
    return a, evaluate(V, S[k], t, n, 3)
out = []
with Pool(14) as p:
    for a, r in p.imap(ev, [(k, t, n) for k in S for n in NF for t in TH]):
        print("%s m%d thr %.2f nms %.2f  P R F1 gF1 %.4f %.4f %.4f %.4f" % ((tag,) + a + tuple(r)), flush=True)
        out.append(dict(tag=tag, member=a[0], thr=a[1], nms=a[2], P=r[0], R=r[1], F1=r[2], gF1=r[3]))
json.dump(out, open("../final/base_select/grid_%s.json" % tag, "w"), indent=0)
