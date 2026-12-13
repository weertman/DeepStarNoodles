"""Run decomposition on cached probability maps with a param grid; score with the paper's match_arms.
python tune.py --probs runs/X/val_probs.npz --grid '{"t_tube":[0.4,0.5]}' [--base '{...}'] [--write preds.json]"""
import argparse, itertools, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "$CAMPAIGN/core_snapshot")
from decompose import decompose as _skel
from track import track as _track
def decompose(pt, pd, method='skel', **cfg):
    if method == 'unionclf':
        from trace_clf import union_clf
        return union_clf(pt, pd, **cfg)
    if method == 'trackclf':
        from trace_clf import track_clf
        return track_clf(pt, pd, **cfg)
    return (_track if method == 'track' else _skel)(pt, pd, **cfg)
from scoring import match_arms
DATA = Path("$CAMPAIGN/data")
Z = None; GT = None

def init(path, split="val"):
    global Z, GT
    z = np.load(path); Z = (z["uids"], z["tube"], z["disc"])
    rows = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA / f"{split}.jsonl")}
    GT = [rows[u] for u in Z[0]]

def run_one(args):
    i, cfg = args
    polys = decompose(Z[1][i].astype(np.float32), Z[2][i].astype(np.float32), **cfg)
    gt = [np.asarray(g, np.float32) for g in GT[i]["arms_gt"]]
    m = match_arms([p for p in polys if len(p) >= 2], gt, 8.0)
    return m["tp"], m["fp"], m["fn"], GT[i]["split_group_id"], polys

def prf(tp, fp, fn):
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); return p, r, 2 * p * r / max(p + r, 1e-9)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--probs"); ap.add_argument("--grid", default="{}")
    ap.add_argument("--base", default="{}"); ap.add_argument("--write"); ap.add_argument("--procs", type=int, default=16); ap.add_argument("--split", default="val")
    a = ap.parse_args()
    grid = json.loads(a.grid); base = json.loads(a.base)
    keys = list(grid)
    init(a.probs, a.split); n = len(Z[0])
    with Pool(a.procs, initializer=init, initargs=(a.probs, a.split)) as pool:
        for vals in itertools.product(*[grid[k] for k in keys]):
            cfg = {**base, **dict(zip(keys, vals))}
            t = time.time()
            res = pool.map(run_one, [(i, cfg) for i in range(n)], chunksize=4)
            tot = np.array([r[:3] for r in res]).sum(0)
            groups = {}
            for r in res:
                groups.setdefault(r[3], np.zeros(3)); groups[r[3]] += r[:3]
            p, rc, f = prf(*tot)
            gm = np.mean([prf(*g)[2] for g in groups.values()])
            print(json.dumps({k: cfg[k] for k in keys}), f"P {p:.4f} R {rc:.4f} F1 {f:.4f} gF1 {gm:.4f} tp {int(tot[0])} fp {int(tot[1])} fn {int(tot[2])} {time.time()-t:.0f}s", flush=True)
            if a.write:
                Path(a.write).write_text(json.dumps({u: [np.asarray(q, float).round(2).tolist() for q in r[4]] for u, r in zip(Z[0], res)}))
