"""Candidate-pool oracle: fraction of val GT arms with ANY tracer candidate (val_cands.pkl) within 4 / 8 / 12 px
(chamfer), and number of candidates per crop.   diag_oracle.py RUN_DIR [RUN_DIR ...]"""
import sys, pickle, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from hc import _resample_polyline
from scipy.spatial.distance import cdist
rows = hc.rows("val")
for R in sys.argv[1:]:
    V = pickle.load(open(f"{R}/val_cands.pkl", "rb")); best = []; nc = 0
    for r in rows:
        cs = [_resample_polyline(np.asarray(a["polyline"], float).reshape(-1, 2), spacing=2.0) for a in V[r["uid"]]["arms"] if len(np.asarray(a["polyline"]).reshape(-1, 2)) >= 2]
        nc += len(cs)
        for g in r["arms_gt"]:
            g = np.asarray(g, float); m = 99
            for dd in cs:
                D = cdist(dd, g); m = min(m, 0.5 * (D.min(1).mean() + D.min(0).mean()))
            best.append(m)
    b = np.array(best)
    print(f"{R.split('/')[-1]:40s} GT {len(b)} oracle<=4 {np.mean(b<=4):.4f} <=8 {np.mean(b<=8):.4f} <=12 {np.mean(b<=12):.4f}  cands/crop {nc/len(rows):.1f}")
