import sys, pickle
from feats import *
import os; POOL = (float(os.environ.get("TIP", 0.05)), int(os.environ.get("NMS", 4)))
tag = sys.argv[1]; pv = np.load(f"{SCR}/pv_{tag}.npy")
d = load("val_t02")
EXW = pickle.load(open(f"{SCR}/extra_val.pkl", "rb")) if os.environ.get("EXTRA") else None
CAND = {}; k = 0
for u in d["W"]:
    arms, _ = candidates(d, u, POOL[0], POOL[1], extra=(lambda d_, u_: EXW[u_]) if EXW else None, gate=float(os.environ['GATE']) if os.environ.get('GATE') else None)
    for a in arms: a["p"] = float(pv[k]); k += 1
    CAND[u] = arms
assert k == len(pv)
EP = EmbedDecodeParams()
from sup import dedup_ordered, _suppress_duplicates_and_fragments
def dedup_by(arms, key):
    if key == "orig": return _suppress_duplicates_and_fragments(arms, EP) if len(arms) > 1 else arms
    return dedup_ordered(arms, lambda a: a["p"])
from sup import geo_nms
def run(tau, key, nms_r=0):
    preds = {}
    for u, arms in CAND.items():
        sel = [a for a in arms if a["p"] >= tau]
        kept = dedup_by(sel, key)
        if nms_r: kept = geo_nms(kept, lambda a: a["p"], nms_r)
        preds[u] = [a["polyline"] for a in kept]
    s = hc.score(preds); n = sum(len(v) for v in preds.values())
    print(tag, key, tau, nms_r, n, {k: float(v) for k, v in s.items()}, flush=True)
    return s
import sys as _s
exec(open(_s.argv[2]).read()) if len(_s.argv) > 2 else None
