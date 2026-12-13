#!/usr/bin/env python3
"""Failure analysis on val: why are GT arms missed and what are the false positives?

    python analyze.py --cfg runs/e001/cfg_final_nms0.7.json --out runs/e001/analysis.json
"""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from postproc import postprocess, resample  # noqa: E402
from predictor import Predictor  # noqa: E402

PB = Path("/workspace/pb")
spec = importlib.util.spec_from_file_location("score", PB / "harness/score.py")
score = importlib.util.module_from_spec(spec); spec.loader.exec_module(score)

ap = argparse.ArgumentParser(); ap.add_argument("--cfg", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
cfg = json.loads(Path(a.cfg).read_text())
rows = [json.loads(l) for l in open(PB / "data/val.jsonl")]
pred = Predictor("cuda", **{**cfg, "raw_conf": 0.01})
def cham(a_, b_):
    d = np.linalg.norm(a_[:, None] - b_[None], axis=2); return 0.5 * (d.min(1).mean() + d.min(0).mean())
recs = []
for i in range(0, len(rows), 16):
    rs = rows[i:i + 16]
    ims = [np.asarray(Image.open(PB / "data" / r["image"]).convert("RGB")) for r in rs]
    for r, (sc, xy, kc) in zip(rs, pred.raw(ims)):
        gt = [np.asarray(g, np.float64) for g in r["arms_gt"]]
        fin = [np.asarray(p) for p in postprocess(sc, xy, kc, **{k: v for k, v in cfg.items() if k in ("conf", "dedup_px", "smooth", "max_det", "kpt_conf")})]
        m = score.match_arms([p.astype(np.float32) for p in fin], [g.astype(np.float32) for g in gt], score.TOL)
        finr = [resample(p) for p in fin]; rawr = [resample(p) for p in xy]
        C = np.array([[cham(f, g) for g in gt] for f in finr]) if fin else np.zeros((0, len(gt)))
        R = np.array([[cham(f, g) for g in gt] for f in rawr]) if len(xy) else np.zeros((0, len(gt)))
        # greedy matching on final preds to label TP/FN
        pairs = sorted([(C[p, g], p, g) for p in range(C.shape[0]) for g in range(C.shape[1])])
        up, ug, matched = set(), set(), {}
        for d, p, g in pairs:
            if d > 8: break
            if p in up or g in ug: continue
            up.add(p); ug.add(g); matched[g] = p
        arms = []
        for g in range(len(gt)):
            L = float(np.linalg.norm(np.diff(gt[g], axis=0), axis=1).sum())
            best_raw = int(np.argmin(R[:, g])) if len(xy) else -1
            arms.append(dict(len=L, tp=g in matched, fin_best=float(C[:, g].min()) if len(fin) else None,
                             raw_best=float(R[best_raw, g]) if best_raw >= 0 else None,
                             raw_best_score=float(sc[best_raw]) if best_raw >= 0 else None))
        fps = [dict(near=float(C[p].min()) if len(gt) else None, score=None) for p in range(len(fin)) if p not in up]
        recs.append(dict(uid=r["uid"], n=len(gt), fam=r["source_family"], n_ign=len(r.get("ignore") or []),
                         tp=m["tp"], fp=m["fp"], fn=m["fn"], arms=arms, fps=fps))
Path(a.out).write_text(json.dumps(recs))
A = [x for r in recs for x in r["arms"]]; F = [x for r in recs for x in r["fps"]]
fn = [x for x in A if not x["tp"]]
print("GT", len(A), "FN", len(fn), "FP", len(F))
def h(v, bins): return np.histogram([x for x in v if x is not None], bins)[0].tolist()
b = [0, 8, 10, 12, 16, 24, 1e9]
print("FN: closest final pred chamfer hist", b, h([x["fin_best"] for x in fn], b))
print("FN: closest raw pred chamfer hist", b, h([x["raw_best"] for x in fn], b))
ok = [x for x in fn if x["raw_best"] is not None and x["raw_best"] <= 8]
print("FN with a raw pred <=8px:", len(ok), "score hist", h([x["raw_best_score"] for x in ok], [0, .05, .1, .15, .3, .5, 1.01]))
print("FP: nearest GT chamfer hist", b, h([x["near"] for x in F], b))
lb = [0, 40, 80, 120, 200, 1e9]
print("len bins", lb, "GT", h([x["len"] for x in A], lb), "FN", h([x["len"] for x in fn], lb))
for fam in sorted(set(r["fam"] for r in recs)):
    rr = [r for r in recs if r["fam"] == fam]; t = sum(r["tp"] for r in rr); p_ = sum(r["fp"] for r in rr); n_ = sum(r["fn"] for r in rr)
    print(fam, len(rr), "tp fp fn", t, p_, n_, "F1 %.3f" % (2 * t / max(2 * t + p_ + n_, 1)))
ig = [r for r in recs if r["n_ign"]]; t = sum(r["tp"] for r in ig); p_ = sum(r["fp"] for r in ig); n_ = sum(r["fn"] for r in ig)
print("crops with ignore", len(ig), "tp fp fn", t, p_, n_)
