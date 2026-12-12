"""Round 6: local val score of a candidate dump under one or more trace classifiers (scores averaged) over a grid.
python evalclf.py VAL_DUMP CLF[,CLF2] [thr,thr,...] [nms,nms]"""
import pickle, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
import bag  # noqa
from trace_ctx import evaluate
V = pickle.load(open(sys.argv[1], "rb")); C = [pickle.load(open(p, "rb"))["clf"] for p in sys.argv[2].split(",")]
TH = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0.25,0.3,0.35,0.4").split(",")]
NF = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0.3,0.2").split(",")]
S = [np.mean([c.predict_proba(d["F"])[:, 1] for c in C], 0) if len(d["F"]) else np.zeros(0) for d in V]
def ev(a):
    return a, evaluate(V, S, a[0], a[1], 3)
with Pool(8) as p:
    for a, r in p.imap(ev, [(t, n) for n in NF for t in TH]):
        print("thr %.2f nms %.1f  P R F1 gF1 %.4f %.4f %.4f %.4f" % (a + r), flush=True)
