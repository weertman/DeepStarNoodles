"""Failure analysis of the union pipeline on cached val maps.
For each GT arm: pool hit (any candidate <= 8 px), and whether the selected set matched it.
python analyze.py --probs runs/px07/val_probs.npz --cfg '{...union_clf cfg...}'"""
import argparse, json, pickle, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace_clf import candidates, trace_features, union_clf, _CLF_CACHE
from scoring import resample, chamfer, match_arms

DATA = Path("$CAMPAIGN/data")
Z = None; ROWS = None; CFG = None


def init(path, cfg):
    global Z, ROWS, CFG
    z = np.load(path); Z = (z["uids"], z["tube"], z["disc"])
    rows = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA / "val.jsonl")}
    ROWS = [rows[u] for u in Z[0]]; CFG = cfg


def work(i):
    pt = Z[1][i].astype(np.float32); pd = Z[2][i].astype(np.float32)
    d = pickle.load(open(CFG["trace_clf"], "rb")) if CFG["trace_clf"] not in _CLF_CACHE else _CLF_CACHE[CFG["trace_clf"]]
    _CLF_CACHE[CFG["trace_clf"]] = d
    ccfg = {**d["cfg"], **{k: v for k, v in CFG.items() if k not in ("method",)}}
    polys, meta = candidates(pt, pd, ccfg)
    gt = [np.asarray(g, np.float32) for g in ROWS[i]["arms_gt"]]
    C = np.full((len(polys), len(gt)), 99.0)
    for a, q in enumerate(polys):
        qq = resample(q)
        for j, g in enumerate(gt):
            C[a, j] = chamfer(qq, g)
    pr = d["clf"].predict_proba(trace_features(polys, meta))[:, 1] if polys else np.zeros(0)
    sel = union_clf(pt, pd, **{k: v for k, v in CFG.items() if k != "method"})
    m = match_arms(sel, gt)
    matched = {j for _, j, _ in m["matches"]}
    out = []
    for j in range(len(gt)):
        hit = C[:, j] <= 8.0 if len(polys) else np.zeros(0, bool)
        best_pr = float(pr[hit].max()) if hit.any() else -1.0
        out.append((j in matched, bool(hit.any()), best_pr))
    return ROWS[i]["source_family"], ROWS[i]["split_group_id"], out, m["tp"], m["fp"], m["fn"], len(gt), len(polys)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--probs"); ap.add_argument("--cfg")
    a = ap.parse_args(); cfg = json.loads(a.cfg)
    n = len(np.load(a.probs)["uids"])
    with Pool(16, initializer=init, initargs=(a.probs, cfg)) as pool:
        res = pool.map(work, range(n), chunksize=4)
    fam = {}
    for f, g, out, tp, fp, fn, ng, nc in res:
        s = fam.setdefault(f, np.zeros(8))
        s += [tp, fp, fn, ng, sum(o[1] for o in out), sum((not o[0]) and o[1] and o[2] >= cfg["clf_thr"] for o in out),
              sum((not o[0]) and o[1] and o[2] < cfg["clf_thr"] for o in out), 1]
    print("family: crops tp fp fn ngt | pool_recall | fn: in-pool above thr (lost in NMS) / in-pool below thr / not in pool")
    tot = np.zeros(8)
    for f, s in sorted(fam.items(), key=lambda kv: -kv[1][3]):
        tot += s
        print(f"{f:28s} {int(s[7]):4d} {int(s[0]):5d} {int(s[1]):5d} {int(s[2]):5d} {int(s[3]):5d} | {s[4]/s[3]:.3f} | {int(s[5])} / {int(s[6])} / {int(s[2]-s[5]-s[6])}  F1 {2*s[0]/(2*s[0]+s[1]+s[2]):.3f}")
    s = tot
    print(f"{'ALL':28s} {int(s[7]):4d} {int(s[0]):5d} {int(s[1]):5d} {int(s[2]):5d} {int(s[3]):5d} | {s[4]/s[3]:.3f} | {int(s[5])} / {int(s[6])} / {int(s[2]-s[5]-s[6])}  F1 {2*s[0]/(2*s[0]+s[1]+s[2]):.3f}")
