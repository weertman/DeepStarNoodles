exec(open("exp_scripts/s3.py").read().split("run2(0.9")[0])
import pickle
from pairs import pair_feats, prep, onesided
import os; PC = pickle.load(open(os.environ.get("PAIR", "pairclf_v1.pkl"), "rb"))
for v in CAND.values(): prep(v)
def nms_pair(arms, okey, th=0.5, pre_r=12.0):
    order = sorted(arms, key=okey, reverse=True); kept = []
    for b in order:
        rows = [pair_feats(a, b) for a in kept if 0.5 * sum(onesided(b["_rs"], a["_rs"])[:2]) < pre_r]
        if rows and PC.predict_proba(np.array(rows, np.float32))[:, 1].max() > th: continue
        kept.append(b)
    return kept
for tau in (0.8, 0.85, 0.9, 0.93):
    for th in (0.4, 0.6):
        run2(tau, lambda a: a["p4"], f"pairnms th{th}", lambda k, o: nms_pair(k, o, th))
