import sys, pickle
from feats import *
from scipy.spatial.distance import cdist
tag, split = sys.argv[1], sys.argv[2]
tip_thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
nms = int(sys.argv[4]) if len(sys.argv) > 4 else 4
d = load(tag)
EX = pickle.load(open(f"{SCR}/extra_{sys.argv[5]}.pkl", "rb"))
import pickle as _p
rows = {r["uid"]: r for r in hc.rows(split)}
cdir = hc.SPLITS[split][1]
def cost(dec, g):
    dd = hc._resample_polyline(np.asarray(dec, float), spacing=2.0)
    D = cdist(dd, g); return 0.5 * (D.min(1).mean() + D.min(0).mean())
X, Y, U, names = [], [], [], None
for i, u in enumerate(d["W"]):
    arms, _ = candidates(d, u, tip_thr, nms, extra=lambda d_, u_: EX[u_])
    if not arms: continue
    raw = torch.load(cdir / f"{u}.pt")["raw"]
    act, emb = act_emb(raw)
    F, names = arm_features(arms, act, emb)
    gt = [np.asarray(g, float) for g in rows[u]["arms_gt"]]
    C = np.array([[cost(a["polyline"], g) for g in gt] for a in arms]) if gt else np.full((len(arms), 1), 99.)
    X.append(F); Y.append(C.min(1)); U += [u] * len(arms)
X = np.concatenate(X); Y = np.concatenate(Y)
np.savez(f"{SCR}/ds6_{tag}_{tip_thr}_{nms}.npz", X=X, Y=Y, U=np.array(U), names=np.array(names))
print(X.shape, (Y <= 8).mean(), (Y <= 4).mean())
