"""D3b: val grouped 5-fold CV of the E4 recipe with a wider threshold grid (DIAGNOSTIC ONLY, never selectable)."""
import pickle, json, numpy as np
from threadpoolctl import threadpool_limits
from sklearn.model_selection import GroupKFold
import fl, ev
from fl import HERE
VA = fl.load("val"); va = fl.build_all(VA, "s1")
M = pickle.load(open(HERE / "exp1_models.pkl", "rb"))["models"]["E4_pool_cross_s1"]
U = list(va); grp = np.array([VA["crops"][u]["group"] for u in U])
for k_tr, k_te in GroupKFold(5).split(U, groups=grp):
    with threadpool_limits(6): Mk = fl.fit_models({U[i]: va[U[i]] for i in k_tr}, M["cols"], M["srcs"])
    fl.apply_models({U[i]: va[U[i]] for i in k_te}, Mk)
curve = []
for th in np.arange(0.15, 0.551, 0.025):
    for dp in (0.3, 0.4, 0.5, 0.6):
        s = fl.score_sel(va, fl.select(va, th, dp)); s.update(thr=round(th, 3), dup=dp); curve.append(s)
b8 = max(curve, key=lambda r: r["f1_8"]); bs = max(curve, key=lambda r: r["f1_8"] + r["f1_4"])
print("D3b best8", ev.short(b8), b8["thr"], b8["dup"]); print("D3b bestsum", ev.short(bs), bs["thr"], bs["dup"])
fl.log(dict(exp="D3b_valCV_E4_DIAGNOSTIC", best8=b8, bestsum=bs, curve=curve))
