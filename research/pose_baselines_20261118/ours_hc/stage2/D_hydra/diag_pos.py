"""Val WIDE-candidate positive rate (min chamfer to a GT <= 8 / 4 px), comparable to the fit's train1000 pos8/pos4."""
import sys, pickle, json, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from hc import _resample_polyline
from scipy.spatial.distance import cdist
rows = hc.rows("val")
for R in sys.argv[1:]:
    V = pickle.load(open(f"{R}/val_cands.pkl", "rb")); m = []
    for r in rows:
        G = [np.asarray(g, float) for g in r["arms_gt"]]
        for a in V[r["uid"]]["arms"]:
            p = np.asarray(a["polyline"], float).reshape(-1, 2)
            if len(p) < 2: continue
            dd = _resample_polyline(p, spacing=2.0)
            m.append(min([0.5 * (cdist(dd, g).min(1).mean() + cdist(dd, g).min(0).mean()) for g in G], default=99))
    m = np.array(m); fit = json.load(open(f"{R}/result.json"))["fit"]
    fi = fit.get("rescore", fit) if isinstance(fit, dict) else {}
    print(f"{R.split('/')[-1]:36s} val pos8 {np.mean(m<=8):.3f} pos4 {np.mean(m<=4):.3f} | fit {json.dumps(fi)[:160]}")
