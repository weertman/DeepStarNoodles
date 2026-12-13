#!/usr/bin/env python3
"""Grid over CTD-only and CTD/DEKR fusion rules on a ctd_dump.py both.pkl (val), run locally.

    PB_ROOT=<B> python ctd_fuse.py <dir with both.pkl> [--pool 12]
Rules (per condition arm i with DEKR pose c_i and CTD pose t_i; CTD keypoint scores = mean cond score x CTD score):
  cond   : DEKR arms only (sanity: reproduces the DEKR post-processing)
  ctd    : CTD poses only, arm kept if CTD score >= s
  switch : t_i if its own CTD score (t / mean cond score) >= s and mean |t_i - c_i| <= dmax, else c_i
  blend  : s * t_i + (1 - s) * c_i keypoint-wise
  union  : all c_i, plus t_i that lie >= dd px (sym. Chamfer) from every kept arm and have CTD score >= s
Writes best preds_val.json + fuse.json; score the preds with harness/score.py.
"""
import argparse, itertools, json, os, pickle, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import f1_of  # noqa: E402
from predictor import chaikin, resample, sym_chamfer  # noqa: E402

PB = Path(os.environ.get("PB_ROOT", "/workspace/pb"))
_G = None


def arms_for(cond, ctd, rule, s=0.0, dmax=1e9, dd=8.0, smooth=2, cthr=0.0):
    out = []
    if len(cond) == 0:
        return out
    cm = np.clip(cond[..., 2].mean(1), 1e-6, None)
    own = ctd[..., 2].mean(1) / cm          # CTD's own arm score (DLC multiplies by the mean condition score)
    disp = np.linalg.norm(ctd[..., :2] - cond[..., :2], axis=-1).mean(1)
    sm = lambda p: chaikin(p[:, :2].astype(float), smooth) if smooth else p[:, :2].astype(float)
    if rule == "cond":
        return [sm(c) for c in cond]
    if rule == "ctd":
        return [sm(t) for t, o in zip(ctd, own) if o >= s]
    if rule == "blend":   # keypoint-wise weighted mean of the CTD and DEKR poses (w = CTD weight)
        return [sm(s * t + (1 - s) * c) for c, t in zip(cond, ctd)]
    if rule == "switch":
        return [sm(t) if (o >= s and d <= dmax) else sm(c) for c, t, o, d in zip(cond, ctd, own, disp)]
    if rule == "union":
        keep = [sm(c) for c, m in zip(cond, cm) if m >= cthr]   # cthr > 0: loose conditions, strict DEKR arms kept
        rs = [resample(k) for k in keep]
        for t, o in sorted(zip(ctd, own), key=lambda x: -x[1]):
            if o < s:
                continue
            a = sm(t); ra = resample(a)
            if all(sym_chamfer(ra, r) >= dd for r in rs):
                keep.append(a); rs.append(ra)
        return keep
    raise ValueError(rule)


def one(d):
    rows, both = _G
    f, p, r = f1_of(rows, [arms_for(c, t, **d) for c, t in both])
    return f, p, r, d


def main():
    global _G
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--pool", type=int, default=12)
    a = ap.parse_args()
    both = pickle.load(open(Path(a.dir) / "both.pkl", "rb"))
    rows = [json.loads(l) for l in open(PB / "data/val.jsonl")]
    for r in rows:
        r["_gt"] = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    _G = (rows, both)
    grid = [dict(rule="cond")]
    grid += [dict(rule="ctd", s=s) for s in (0.0, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)]
    grid += [dict(rule="switch", s=s, dmax=dm) for s in (0.0, 0.8, 0.85, 0.9, 0.95) for dm in (4, 8, 12, 20, 1e9)]
    grid += [dict(rule="union", s=s, dd=dd) for s in (0.8, 0.9, 0.95) for dd in (6, 10, 16)]
    grid += [dict(rule="blend", s=w) for w in (0.2, 0.35, 0.5, 0.65, 0.8)]
    if os.environ.get("LOOSE"):   # conditions = every DEKR candidate; DEKR arms with mean score >= cthr kept as is
        grid += [dict(rule="union", s=s, dd=dd, cthr=ct) for s in (0.85, 0.9, 0.95) for dd in (6, 10) for ct in (0.1, 0.15, 0.2)]
    with Pool(a.pool) as pool:
        res = pool.map(one, grid)
    for f, p, r, d in res:
        print(f"F1 {f:.4f} P {p:.4f} R {r:.4f} {d}")
    best = max(res, key=lambda x: x[0])
    print("BEST", best)
    preds = {r["uid"]: [np.round(x, 3).tolist() for x in arms_for(c, t, **best[3])] for r, (c, t) in zip(rows, both)}
    (Path(a.dir) / "preds_val.json").write_text(json.dumps(preds))
    bc = max([x for x in res if x[3]["rule"] == "ctd"], key=lambda x: x[0])   # best CTD-only rule
    print("BEST_CTD", bc)
    preds = {r["uid"]: [np.round(x, 3).tolist() for x in arms_for(c, t, **bc[3])] for r, (c, t) in zip(rows, both)}
    (Path(a.dir) / "preds_val_ctdonly.json").write_text(json.dumps(preds))
    (Path(a.dir) / "fuse.json").write_text(json.dumps([[f, p, r, d] for f, p, r, d in res], indent=0))


if __name__ == "__main__":
    main()
