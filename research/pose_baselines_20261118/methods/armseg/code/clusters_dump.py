#!/usr/bin/env python3
"""Dump every vote-fusion cluster (no conf cut) of an ensemble with its features and centreline, for rescoring.

    ARMSEG_MEMFRAC=0.05 venv/bin/python code/clusters_dump.py --members-cfg code/cfg_X1.json --out runs/rescore/X1.pkl

Uses the cached raw member outputs of ens_sweep.py (runs/ens/cache). Per crop: list of dicts with
  s (fused vote score, as in vote_fuse), ms (per-member best score, 0 if absent), n (cluster size),
  area (fused mask px), miou (mean IoU of the members' best masks with the fused mask), poly (centreline, 2 px).
Clustering is identical to vote_fuse (greedy in descending score, IoU > mask_nms, floor = mconf).
"""
import argparse, json, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictor as P

ROOT = Path("/workspace/pb/methods/armseg"); PB = Path("/workspace/pb")
G = {}


def unpack(b):
    return np.unpackbits(b)[:512 * 512].reshape(512, 512).astype(bool)


def work(i):
    masks, scores, mid, iou = G["data"][i]
    cfg = G["cfg"]; M = G["M"]
    if masks is None:
        return []
    used = np.zeros(len(scores), bool)
    out = []
    for j in range(len(scores)):
        if used[j]:
            continue
        mem = np.nonzero((~used) & (iou[j].toarray().ravel() > cfg["mask_nms"]))[0]
        mem = np.union1d(mem, [j]); used[mem] = True
        best = {}
        for k in mem:
            best.setdefault(int(mid[k]), int(k))
        ms = np.zeros(M, np.float32)
        for m, k in best.items():
            ms[m] = scores[k]
        s = float(ms.sum() / M)
        bm = [unpack(masks[k]) for k in best.values()]
        fm = (np.mean(bm, 0) >= 0.5) if len(bm) > 1 else bm[0]
        a = fm.sum()
        miou = float(np.mean([(b & fm).sum() / max((b | fm).sum(), 1) for b in bm]))
        p = P.centreline(fm, cfg)
        if p is None:
            continue
        out.append(dict(s=s, ms=ms, n=len(mem), area=int(a), miou=miou, poly=p.astype(np.float32)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members-cfg", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=3); ap.add_argument("--min-conf", type=float, default=0.05)
    ap.add_argument("--extra-members", default="[]", help="JSON list of extra members appended to the cfg's")
    a = ap.parse_args()
    import os
    if os.environ.get("ARMSEG_MEMFRAC") and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(os.environ["ARMSEG_MEMFRAC"]))
    cfg = {**P.DEFAULTS, **json.load(open(a.members_cfg))}
    members = cfg["members"] + json.loads(a.extra_members)
    floor = cfg["mconf"]
    rows = [json.loads(l) for l in open(PB / "data/val.jsonl")]
    per = [[] for _ in rows]
    cdir = ROOT / "runs" / "ens" / "cache"
    t = time.time()
    for mi, mem in enumerate(members):
        w = mem["weights"].replace(str(ROOT) + "/", "")
        key = f'{w.replace("/", "_")}_{mem["imgsz"]}_{mem.get("flip", "none")}_{a.min_conf}_{cfg["iou"]}_{cfg["max_det"]}.pkl'
        for k, (pk, s) in enumerate(pickle.load(open(cdir / key, "rb"))):
            if pk is not None:
                keep = s >= floor
                if keep.any():
                    per[k].append((pk[keep], s[keep], np.full(int(keep.sum()), mi)))
        print("loaded", key, flush=True)
    data = []
    for i in range(len(per)):
        lst, per[i] = per[i], None
        if not lst:
            data.append((None, None, None, None)); continue
        pk = np.concatenate([x[0] for x in lst]); s = np.concatenate([x[1] for x in lst]); mid = np.concatenate([x[2] for x in lst])
        o = np.argsort(-s, kind="stable"); pk, s, mid = pk[o], s[o], mid[o]
        A = csr_matrix(np.unpackbits(pk, axis=1)[:, :512 * 512].astype(np.float32))   # exact sparse IoU on the host
        inter = (A @ A.T).toarray(); ar = np.asarray(A.sum(1)).ravel()
        iou = inter / np.maximum(ar[:, None] + ar[None] - inter, 1)
        iou[iou < 0.1] = 0
        iou = csr_matrix(iou); del A, inter
        data.append((pk, s, mid, iou))
    G["data"] = data; G["cfg"] = cfg; G["M"] = len(members)
    print("fusion data", round(time.time() - t, 1), flush=True)
    with Pool(a.procs) as pool:
        res = pool.map(work, range(len(rows)), chunksize=4)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pickle.dump({"uids": [r["uid"] for r in rows], "members": members, "clusters": res}, open(a.out, "wb"))
    print("done", round(time.time() - t, 1), sum(len(r) for r in res), "clusters")


if __name__ == "__main__":
    main()
