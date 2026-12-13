"""Diagnostics + per-source thresholds + same-arm resolution (selection on val; models fitted on train1000).
D1 train->val shift by source; D2 calibration by source; E5 per-source thresholds; E6 merge modes (no EndFix);
D3 grouped 5-fold CV on val (DIAGNOSTIC ONLY: fitted on val folds, never selectable)."""
import sys, pickle, time, json
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.model_selection import GroupKFold
import fl, ev
from fl import HERE

TR, VA = fl.load("train1000"), fl.load("val")
with threadpool_limits(12): fl.oof_s1(TR)
tr = fl.build_all(TR, "s1_oof"); va = fl.build_all(VA, "s1")
MM = pickle.load(open(HERE / "exp1_models.pkl", "rb")); names = MM["names"]
R = {}

# D1: candidate positive rates (8 px, non-unique) by source, train1000 vs val
for nm, tabs in (("train1000", tr), ("val", va)):
    for s, sn in ((0, "ours"), (1, "yolo")):
        mc = np.concatenate([t["C"].min(1)[t["src"] == s] for t in tabs.values() if t["n"] and t["ngt"]])
        R[f"D1_pos8_{sn}_{nm}"] = round(float((mc <= 8).mean()), 4)
for nm, T, tabs in (("train1000", TR, tr), ("val", VA, va)):
    mc = np.concatenate([t["C"][t["no"]:].min(1)[T["crops"][u]["y_base_keep"]] for u, t in tabs.items() if t["ny"] and t["ngt"]])
    R[f"D1_yolo_basekept_pos8_{nm}"] = round(float((mc <= 8).mean()), 4)
    mc = np.concatenate([t["C"][:t["no"]].min(1)[T["crops"][u]["s1" if nm == "val" else "s1_oof"] >= 0.65] for u, t in tabs.items() if t["no"] and t["ngt"]])
    R[f"D1_ours_s1ge065_pos8_{nm}"] = round(float((mc <= 8).mean()), 4)
print({k: v for k, v in R.items() if k.startswith("D1")}, flush=True)

M = MM["models"]["E4_pool_cross_s1"]
fl.apply_models(va, M); fl.apply_models(tr, M)
# D2 calibration by source (val, and train1000 in-sample)
bins = np.array([0, .3, .5, .6, .7, .8, .9, 1.01])
for nm, tabs in (("val", va), ("train1000", tr)):
    for s, sn in ((0, "ours"), (1, "yolo")):
        sc = np.concatenate([t["s"][t["src"] == s] for t in tabs.values() if t["n"] and t["ngt"]])
        mc = np.concatenate([t["C"].min(1)[t["src"] == s] for t in tabs.values() if t["n"] and t["ngt"]])
        b = np.digitize(sc, bins) - 1
        R[f"D2_calib_{sn}_{nm}"] = {f"{bins[k]:.1f}-{bins[k+1]:.1f}": [int((b == k).sum()), round(float((mc[b == k] <= 8).mean()), 3) if (b == k).any() else None] for k in range(len(bins) - 1)}
print(json.dumps({k: v for k, v in R.items() if k.startswith("D2")}), flush=True)

# E5 per-source thresholds (two val choices + dup)
def sel_ps(tabs, to, ty, dup):
    return {u: _g(t, to, ty, dup) if t["n"] else np.zeros(0, bool) for u, t in tabs.items()}
def _g(t, to, ty, dup):
    thr = np.where(t["src"] == 0, to, ty); keep = np.zeros(t["n"], bool)
    for i in np.argsort(-t["s"], kind="stable"):
        if t["s"][i] < thr[i]: continue
        k = np.nonzero(keep)[0]
        if len(k) and t["D"][i, k].max() > dup: continue
        keep[i] = True
    return keep
curve = []
for to in np.arange(0.45, 0.801, 0.05):
    for ty in np.arange(0.45, 0.851, 0.05):
        for dp in (0.3, 0.4):
            s = fl.score_sel(va, sel_ps(va, to, ty, dp)); s.update(to=round(to, 3), ty=round(ty, 3), dup=dp); curve.append(s)
b8 = max(curve, key=lambda r: r["f1_8"]); bs = max(curve, key=lambda r: r["f1_8"] + r["f1_4"])
R["E5_per_source_thr"] = dict(best8=b8, bestsum=bs); print("E5 best8", ev.short(b8), b8["to"], b8["ty"], b8["dup"]); print("E5 bestsum", ev.short(bs), bs["to"], bs["ty"], bs["dup"], flush=True)
fl.log(dict(exp="E5_per_source_thr", best8=b8, bestsum=bs, curve=curve))

# E6 same-arm resolution at the E4 operating point (thr 0.575, dup 0.3) and the best-sum point (0.7, 0.3)
for th, dp in ((0.575, 0.3), (0.7, 0.3)):
    sel = fl.select(va, th, dp)
    ks = np.concatenate([t["src"][sel[u]] for u, t in va.items() if t["n"]]); R[f"E6_kept_by_source_{th}"] = dict(ours=int((ks == 0).sum()), yolo=int((ks == 1).sum()))
    for mode in ("score", "ours", "yolo", "frac", "snap"):
        for dm in ((dp, 0.2, 0.1) if mode != "score" else (dp,)):
            s = fl.score_outputs(fl.outputs(va, sel, mode, dm)); R[f"E6_{mode}_dm{dm}_{th}"] = s
            print("E6", th, mode, dm, ev.short(s), "f1_2", s["f1_2"], flush=True)
            fl.log(dict(exp=f"E6_{mode}_dm{dm}", thr=th, dup=dp, res=s))
    # oriented? fraction of cross-source dup pairs whose bases agree better than base-vs-tip
    dd = []
    for u, t in va.items():
        for i in np.nonzero(sel[u])[0]:
            O = np.nonzero(t["src"] != t["src"][i])[0]
            if not len(O): continue
            j = O[np.argmax(t["D"][i, O])]
            if t["D"][i, j] > dp:
                a, b = t["polys"][i], t["polys"][j]
                dd.append(np.linalg.norm(a[0] - b[0]) < np.linalg.norm(a[0] - b[-1]))
    R[f"E6_orientation_agree_{th}"] = round(float(np.mean(dd)), 4); print("orientation agree", np.mean(dd), len(dd))

# D3 val grouped 5-fold CV of the E4 recipe (diagnostic ceiling of late fusion without the train->val shift)
cols, srcs = M["cols"], M["srcs"]
U = list(va); grp = np.array([VA["crops"][u]["group"] for u in U])
for k_tr, k_te in GroupKFold(5).split(U, groups=grp):
    sub = {U[i]: va[U[i]] for i in k_tr}
    with threadpool_limits(12): Mk = fl.fit_models(sub, cols, srcs)
    fl.apply_models({U[i]: va[U[i]] for i in k_te}, Mk)
curve = []
for th in np.arange(0.40, 0.851, 0.025):
    for dp in (0.3, 0.4, 0.5):
        s = fl.score_sel(va, fl.select(va, th, dp)); s.update(thr=round(th, 3), dup=dp); curve.append(s)
b8 = max(curve, key=lambda r: r["f1_8"]); bs = max(curve, key=lambda r: r["f1_8"] + r["f1_4"])
R["D3_valCV_E4_DIAGNOSTIC"] = dict(best8=b8, bestsum=bs); print("D3 val-CV best8", ev.short(b8), b8["thr"], b8["dup"]); print("D3 bestsum", ev.short(bs), flush=True)
fl.log(dict(exp="D3_valCV_E4_DIAGNOSTIC", best8=b8, bestsum=bs))
json.dump(R, open(HERE / "exp2.json", "w"), indent=1, default=float)
