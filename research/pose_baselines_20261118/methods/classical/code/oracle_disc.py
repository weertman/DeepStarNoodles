"""Diagnostic only (uses GT on val): how much would a correct disc location help the c22 decoder?
python oracle_disc.py MODE probs.npz cfg.json   MODE in none|replace|restrict"""
import sys, json, numpy as np
sys.path.insert(0, '.')
from multiprocessing import Pool
from scoring import match_arms
from trace_clf import union_clf
DATA = "$CAMPAIGN/data/"
MODE, PROBS, CFG = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))
Z = None; ROWS = None
def init():
    global Z, ROWS
    z = np.load(PROBS); Z = (z["uids"], z["tube"], z["disc"])
    rows = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA + "val.jsonl")}
    ROWS = [rows[u] for u in Z[0]]
def run(i):
    pt = Z[1][i].astype(np.float32); pd = Z[2][i].astype(np.float32)
    gt = [np.asarray(g, np.float32) for g in ROWS[i]["arms_gt"]]
    b = np.array([np.asarray(a[0], np.float32) for a in ROWS[i]["arms_raw"]]); gc = b.mean(0); r = max(np.linalg.norm(b - gc, axis=1).mean(), 8)
    yy, xx = np.mgrid[0:512, 0:512]
    disk = (((xx - gc[0]) ** 2 + (yy - gc[1]) ** 2) <= r * r).astype(np.float32)
    if MODE == "replace":
        pd = disk
    elif MODE == "restrict":
        near = (((xx - gc[0]) ** 2 + (yy - gc[1]) ** 2) <= (2.5 * r) ** 2)
        pd = np.where(near, np.maximum(pd, 0.6 * disk), 0).astype(np.float32)
    cfg = {k: v for k, v in CFG.items() if k not in ("method", "model", "threads", "stride")}
    polys = union_clf(pt, pd, **cfg)
    m = match_arms([p for p in polys if len(p) >= 2], gt, 8.0)
    return m["tp"], m["fp"], m["fn"]
if __name__ == "__main__":
    import os
    with Pool(int(os.environ.get("PROCS", 16)), initializer=init) as p:
        r = np.array(p.map(run, range(478), chunksize=4)).sum(0)
    tp, fp, fn = r; print(MODE, "P %.4f R %.4f F1 %.4f" % (tp/(tp+fp), tp/(tp+fn), 2*tp/(2*tp+fp+fn)))
