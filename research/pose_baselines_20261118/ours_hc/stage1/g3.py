import pickle, numpy as np, json
import sel, lib, ev
pre = pickle.load(open(lib.ST/'dumps/pre_val_wide.pkl','rb')); rec = pickle.load(open(lib.ST/'dumps/rec_val.pkl','rb'))
for u in pre: pre[u].update(rec[u])
res = []
def go(name, sf, thr, dup, df=lambda r: r["D_res"]):
    s = ev.short(sel.score(pre, sel.run(pre, sf, df, thr, dup)))
    row = dict(exp=name, thr=thr, dup=dup, **{k: float(v) for k, v in s.items()}); res.append(row)
for thr in (0.85, 0.88, 0.9, 0.92): go("recall p8 only (D_res)", lambda r: r["p8"], thr, 0.4)
for w in (0.25, 0.5):
    for thr in np.arange(0.6, 0.86, 0.025):
        go(f"res*(1-w)+w*mean(p8,p4) w{w}", lambda r, w=w: (1 - w) * r["s_res"] + w * 0.5 * (r["p8"] + r["p4"]), round(thr, 3), 0.4)
        go(f"res*(1-w)+w*p8 w{w}", lambda r, w=w: (1 - w) * r["s_res"] + w * r["p8"], round(thr, 3), 0.4)
# rank-average (calibration-free)
from scipy.stats import rankdata
allres = np.concatenate([pre[u]["s_res"] for u in pre if pre[u]["n"]]); allp = np.concatenate([pre[u]["p8"] for u in pre if pre[u]["n"]])
sr, sp = np.sort(allres), np.sort(allp)
for u in pre:
    if pre[u]["n"]: pre[u]["rk"] = 0.5 * (np.searchsorted(sr, pre[u]["s_res"]) / len(sr) + np.searchsorted(sp, pre[u]["p8"]) / len(sp))
for thr in np.arange(0.25, 0.5, 0.02): go("rank-avg res,p8", lambda r: r["rk"], round(thr, 3), 0.4)
for row in sorted(res, key=lambda r: -(r["f1_8"] + r["f1_4"]))[:15]: print(json.dumps(row))
json.dump(res, open(lib.ST / "g3.json", "w"))
