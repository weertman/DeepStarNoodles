"""Diagnostic: signed lateral offset GT - pred (pred normal = CCW rotation of the base->tip tangent) on 8-px matched arms."""
import pickle, numpy as np, json, sys
import lib, ev, sel, hc
from scipy.spatial.distance import cdist
split = sys.argv[1] if len(sys.argv) > 1 else "val"
arms = lib.load_dump(split, "wide" if split == "val" else "base")
if split == "val":
    pre = pickle.load(open(lib.ST/'dumps/pre_val_wide.pkl','rb'))
    S = sel.run(pre, lambda r: r['s_res'], lambda r: r['D_res'], 0.65, 0.4)
    arms = {u: [a for a, k in zip(arms[u], S[u]) if k] for u in arms}
G = ev.gt(split); fam = {r["uid"]: r["source_family"] for r in hc.rows(split)}
per = []
for u, A in arms.items():
    if not A or not G[u]: continue
    C = ev.cost([a["polyline"] for a in A], G[u])
    for i, a in enumerate(A):
        j = int(np.argmin(C[i]))
        if C[i, j] > 8: continue
        p = np.asarray(a["polyline"], float); g = G[u][j]
        if len(p) < 5: continue
        t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; n = np.c_[-t[:, 1], t[:, 0]]
        D = cdist(p, g); k = D.argmin(1); off = ((g[k] - p) * n).sum(1)
        m = slice(len(p) // 4, 3 * len(p) // 4 + 1)
        # curvature sign: CCW turn positive
        tt = np.arctan2(t[:, 1], t[:, 0]); turn = np.angle(np.exp(1j * (tt[-2] - tt[1])))
        per.append((off[m].mean(), C[i, j], turn, fam[u]))
per = np.array([x[:3] for x in per]); fams = np.array([x[3] for x in [*[None]*0]]) if False else None
o = per[:, 0]
print(split, "n", len(o), "mean signed", o.mean().round(3), "median", np.median(o).round(3), "mean |.|", np.abs(o).mean().round(3), "frac>0", (o > 0).mean().round(3))
c = np.corrcoef(o, per[:, 2])[0, 1]; print("corr(offset, turn)", round(c, 3))
