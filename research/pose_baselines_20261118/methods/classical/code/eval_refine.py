import sys, json, os, numpy as np, cv2
sys.path.insert(0, '.')
from multiprocessing import Pool
from scoring import match_arms
from refine import refine
DATA = "$CAMPAIGN/data/"
PRED = json.load(open(sys.argv[2])); PROBS = sys.argv[1]
GRID = [dict(), dict(alpha=0.01, beta=1.0), dict(alpha=0.01, beta=5.0), dict(alpha=0.05, beta=1.0, gamma=0.05),
        dict(alpha=0.01, beta=1.0, fix_base=True), dict(alpha=0.01, beta=10.0, fix_base=True)]
Z = None; ROWS = None
def init():
    global Z, ROWS
    z = np.load(PROBS); Z = (z["uids"], z["tube"])
    rows = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA + "val.jsonl")}
    ROWS = [rows[u] for u in Z[0]]
def run(i):
    R = cv2.GaussianBlur(Z[1][i].astype(np.float32), (0, 0), float(os.environ.get("SIG", 2)))
    gt = [np.asarray(g, np.float32) for g in ROWS[i]["arms_gt"]]
    polys = [np.asarray(p, np.float32) for p in PRED[str(Z[0][i])]]
    out = []
    for g in GRID:
        ps = polys if not g else [refine(p, R, **g) for p in polys]
        m = match_arms(ps, gt, 8.0); out.append((m["tp"], m["fp"], m["fn"]))
    return out
if __name__ == "__main__":
    with Pool(int(os.environ.get("PROCS", 4)), initializer=init) as p:
        R = np.array(p.map(run, range(478), chunksize=4)).sum(0)
    for g, (tp, fp, fn) in zip(GRID, R):
        print(g, tp, fp, fn, "F1 %.4f" % (2 * tp / (2 * tp + fp + fn)))
