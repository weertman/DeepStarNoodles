"""Round 4: evaluate disc-centre voting from the px27 centre-distance map on val.
loc mode: centre error (vs the arm-base centroid of arms_raw; diagnostic only) for a grid of voting settings.
dec mode: decode with the disc restricted around the voted centre (gated) and score with the local scorer.
python cdisc_eval.py loc  --probs P.npz --cdist C.npz --grid '[{...}, ...]'
python cdisc_eval.py dec  --probs P.npz --cdist C.npz --cfg cfg.json --vote '{...}' --gate '{...}' [--out preds.json]
"""
import argparse, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cvote import vote_centre
from track import _disc
DATA = Path("$CAMPAIGN/data")
Z = None; ROWS = None; A = None


def init(probs, cdist, split):
    global Z, ROWS
    z = np.load(probs); c = np.load(cdist)
    assert (z["uids"] == c["uids"]).all()
    Z = (z["uids"], z["tube"], z["disc"], c["dist"])
    rows = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA / f"{split}.jsonl")}
    ROWS = [rows[u] for u in Z[0]]


def gt_centre(row):
    return np.array([np.asarray(a[0], np.float32) for a in row["arms_raw"]]).mean(0)


def loc(args):
    i, grid = args
    pt = Z[1][i].astype(np.float32); pd = Z[2][i].astype(np.float32); dm = Z[3][i].astype(np.float32)
    g = gt_centre(ROWS[i])
    _, c0, _ = _disc(cv2.GaussianBlur(pd, (0, 0), 1.0), 0.5)
    out = [float(np.linalg.norm(c0 - g))]
    for kw in grid:
        c, s, _ = vote_centre(pt, pd, dm, **kw)
        out.append(float(np.linalg.norm(c - g)))
    return out


def restrict(p_disc, c, r):
    H, W = p_disc.shape
    yy, xx = np.mgrid[0:H, 0:W]
    d2 = (xx - c[0]) ** 2 + (yy - c[1]) ** 2
    disk = (d2 <= r * r).astype(np.float32)
    near = d2 <= (2.5 * r) ** 2
    return np.where(near, np.maximum(p_disc, 0.6 * disk), 0).astype(np.float32)


def new_disc(pt, pd, dm, vote, gate):
    """Return the (possibly) modified disc map: restricted around the voted centre when the gate allows."""
    pdb = cv2.GaussianBlur(pd, (0, 0), 1.0)
    disc0, c0, rd0 = _disc(pdb, 0.5)
    c, s, _ = vote_centre(pt, pd, dm, **vote)
    dist = float(np.linalg.norm(c - c0))
    mode = gate.get("mode", "always")
    if dist < gate.get("min_shift", 0.0):
        return pd if mode != "always_restrict" else restrict(pd, c0, max(rd0, 8.0)), c, dist
    # disc radius at the voted centre: predicted distance ~ 0 inside the disc; use the radius where the median
    # predicted distance along rings exceeds the ring radius by less than margin (fallback: rd0 or default)
    if gate.get("r_mode", "rd0") == "rd0":
        r = max(rd0, 8.0) if dist < 2 * max(rd0, 8.0) else gate.get("r_default", 18.0)
    else:
        r = gate.get("r_default", 18.0)
    r = r * gate.get("r_scale", 1.0)
    return restrict(pd, c, r), c, dist


def dec(i):
    from trace_clf import union_clf
    from scoring import match_arms
    pt = Z[1][i].astype(np.float32); pd = Z[2][i].astype(np.float32); dm = Z[3][i].astype(np.float32)
    pd2, c, sh = new_disc(pt, pd, dm, A["vote"], A["gate"])
    polys = union_clf(pt, pd2, **A["cfg"])
    polys = [p for p in polys if len(p) >= 2]
    gt = [np.asarray(g, np.float32) for g in ROWS[i]["arms_gt"]]
    m = match_arms(polys, gt, 8.0)
    return m["tp"], m["fp"], m["fn"], [p.tolist() for p in polys], sh


def init_dec(probs, cdist, split, a):
    global A
    init(probs, cdist, split); A = a


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode"); ap.add_argument("--probs"); ap.add_argument("--cdist"); ap.add_argument("--split", default="val")
    ap.add_argument("--grid", default="[]"); ap.add_argument("--cfg"); ap.add_argument("--vote", default="{}")
    ap.add_argument("--gate", default="{}"); ap.add_argument("--out", default=""); ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    n = len(np.load(a.cdist)["uids"])
    idx = list(range(0, n, a.every))
    if a.mode == "loc":
        grid = json.loads(a.grid)
        with Pool(a.procs, initializer=init, initargs=(a.probs, a.cdist, a.split)) as p:
            E = np.array(p.map(loc, [(i, grid) for i in idx], chunksize=4))
        names = ["heuristic"] + [json.dumps(g) for g in grid]
        for k, nm in enumerate(names):
            e = E[:, k]
            print(f"med {np.median(e):6.1f}  >15 {np.mean(e > 15):.3f}  >30 {np.mean(e > 30):.3f}  >60 {np.mean(e > 60):.3f}  {nm}")
        oracle = E[:, 1:].min(1) if E.shape[1] > 1 else E[:, 0]
        print("best-of-grid oracle >30", np.mean(np.minimum(E[:, 0], oracle) > 30))
    else:
        cfg = json.load(open(a.cfg))
        cfg = {k: v for k, v in cfg.items() if k not in ("method", "model", "threads", "stride", "dist_model", "dmax", "comb")}
        aa = {"cfg": cfg, "vote": json.loads(a.vote), "gate": json.loads(a.gate)}
        with Pool(a.procs, initializer=init_dec, initargs=(a.probs, a.cdist, a.split, aa)) as p:
            res = p.map(dec, idx, chunksize=2)
        tp, fp, fn = np.array([r[:3] for r in res]).sum(0)
        sh = np.array([r[4] for r in res])
        print(f"P {tp/(tp+fp):.4f} R {tp/(tp+fn):.4f} F1 {2*tp/(2*tp+fp+fn):.4f}  shifted>15: {np.mean(sh > 15):.3f}  vote={a.vote} gate={a.gate}")
        if a.out:
            uids = np.load(a.cdist)["uids"]
            json.dump({str(uids[i]): r[3] for i, r in zip(idx, res)}, open(a.out, "w"))
