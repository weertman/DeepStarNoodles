"""Evaluate union_multi on cached val maps: all hypotheses decoded once, then criteria compared offline."""
import sys, json, pickle, os
import numpy as np
sys.path.insert(0, '.')
from multiprocessing import Pool
from scoring import match_arms
from multidisc import union_multi
DATA = "$CAMPAIGN/data/"
PROBS, CFG, OUT = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3]
CRIT = sys.argv[4] if len(sys.argv) > 4 else "margin"
Z = None; ROWS = None
def init():
    global Z, ROWS
    z = np.load(PROBS); Z = (z["uids"], z["tube"], z["disc"])
    rows = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA + "val.jsonl")}
    ROWS = [rows[u] for u in Z[0]]
def run(i):
    cfg = {k: v for k, v in CFG.items() if k not in ("method", "model", "threads", "stride")}
    res = union_multi(Z[1][i].astype(np.float32), Z[2][i].astype(np.float32), return_all=True, crit=CRIT, **cfg)
    gt = [np.asarray(g, np.float32) for g in ROWS[i]["arms_gt"]]
    out = []
    for polys, sc in res:
        m = match_arms(polys, gt, 8.0)
        out.append((sc, m["tp"], m["fp"], m["fn"], len(polys)))
    return out
if __name__ == "__main__":
    with Pool(int(os.environ.get("PROCS", 4)), initializer=init) as p:
        R = p.map(run, range(478), chunksize=2)
    pickle.dump(R, open(OUT, "wb"))
    f = lambda t: 2 * t[0] / (2 * t[0] + t[1] + t[2])
    d = np.array([r[0][1:4] for r in R]).sum(0); print("default", d, "F1 %.4f" % f(d))
    for bonus in (0, 0.5, 1, 2, 3):
        s = np.array([max(r, key=lambda x: x[0] + (bonus if r.index(x) == 0 else 0))[1:4] for r in R]).sum(0)
        print("crit", CRIT, "bonus", bonus, s, "F1 %.4f" % f(s))
    o = np.array([max(r, key=lambda x: f(x[1:4]) if sum(x[1:4]) else 0)[1:4] for r in R]).sum(0); print("oracle pick", o, "F1 %.4f" % f(o))
