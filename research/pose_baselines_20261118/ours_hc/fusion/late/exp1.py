"""Experiments E0-E5: references, oracles, and the learned late-fusion variants (selection only, no EndFix).
Fit on train1000 only; thr/dup chosen on val."""
import sys, pickle, time, json
import numpy as np
from threadpoolctl import threadpool_limits
import fl, ev
from fl import HERE

t0 = time.time()
TR, VA = fl.load("train1000"), fl.load("val")
with threadpool_limits(12):
    fl.oof_s1(TR)
tr = fl.build_all(TR, "s1_oof"); va = fl.build_all(VA, "s1")
names = fl.arm_names(TR)
print("tables", round(time.time() - t0, 1), "s", flush=True)
R = {}

# ---- E0 references on val
s1sel = {u: fl.greedy(np.r_[VA["crops"][u]["s1"], np.full(t["ny"], -1.)], np.pad(VA["crops"][u]["D1"], (0, t["ny"])), 0.65, 0.4)
         if t["n"] else np.zeros(0, bool) for u, t in va.items()}
R["E0_stage1_replay"] = fl.score_sel(va, s1sel)
ysel = {u: np.r_[np.zeros(t["no"], bool), VA["crops"][u]["y_base_keep"]] for u, t in va.items()}
R["E0_yolo_base"] = fl.score_sel(va, ysel)
# oracles: union of the two final outputs (each one-to-one separately), pooled candidate ceiling
def union_recall(selA, selB, tols=(2, 3, 4, 5, 6, 8)):
    out = {}
    for tol in tols:
        hit = tot = 0
        for u, t in va.items():
            if not t["ngt"]: continue
            h = np.zeros(t["ngt"], bool)
            for sel in (selA, selB):
                idx = np.nonzero(sel[u])[0]
                m = ev_match(t["C"][idx], tol); h[m[m >= 0]] = True
            hit += h.sum(); tot += t["ngt"]
        out[f"r_{tol}"] = round(hit / tot, 4)
    return out
from s1dec.feats import greedy_match as ev_match
R["E0_union_recall_final_outputs"] = union_recall(s1sel, ysel)
R["E0_oracle_pool_all"] = fl.oracle_recall(va)
R["E0_oracle_pool_ours"] = fl.oracle_recall(va, lambda t: t["src"] == 0)
R["E0_oracle_pool_yolo"] = fl.oracle_recall(va, lambda t: t["src"] == 1)
# naive union: stage-1 output + YOLO base arms farther than d px (chamfer) from every stage-1 arm
for d in (6, 8, 10, 12):
    nsel = {}
    for u, t in va.items():
        k = s1sel[u].copy(); ko = np.nonzero(k)[0]
        for j in np.nonzero(ysel[u])[0]:
            if not len(ko) or t["ch"][j, ko].min() >= d: k[j] = True
        nsel[u] = k
    R[f"E0_naive_union_d{d}"] = fl.score_sel(va, nsel)
for k, v in R.items(): print(k, v, flush=True)

# ---- learned fusion variants
base = [names.index(c) for c in fl.COLS38]
ysrc = [names.index(c) for c in ["src", "y_conf", "y_rel", "y_rank", "y_keep", "kc_mean", "kc_min", "kc_base", "kc_tip"]]
cross = [names.index(c) for c in fl.CROSS]; s1c = [names.index("s1")]
VARS = {"E1_ours_only_refit": (base, (0,)), "E2_pool_noCross": (base + ysrc, (0, 1)),
        "E3_pool_cross": (base + ysrc + cross, (0, 1)), "E4_pool_cross_s1": (base + ysrc + cross + s1c, (0, 1))}
grid = [(round(th, 3), dp) for th in np.arange(0.40, 0.851, 0.025) for dp in (0.3, 0.4, 0.5)]
best_models = {}
for name, (cols, srcs) in VARS.items():
    t1 = time.time()
    with threadpool_limits(12):
        M = fl.fit_models(tr, cols, srcs)
    fl.apply_models(va, M)
    curve = []
    for th, dp in grid:
        s = fl.score_sel(va, fl.select(va, th, dp)); s.update(thr=th, dup=dp); curve.append(s)
    b8 = max(curve, key=lambda r: r["f1_8"]); bs = max(curve, key=lambda r: r["f1_8"] + r["f1_4"])
    print(name, "n_arm", M["n_arm"], "pos8", round(M["pos8"], 3), "n_pair", M["n_pair"], "fit+eval", round(time.time() - t1, 1), "s")
    print("  best F1@8:", ev.short(b8), b8["thr"], b8["dup"]); print("  best sum :", ev.short(bs), bs["thr"], bs["dup"], flush=True)
    R[name] = dict(best8=b8, bestsum=bs); best_models[name] = M
    fl.log(dict(exp=name, cols=[names[i] for i in cols], best8=b8, bestsum=bs, curve=curve))
json.dump(R, open(HERE / "exp1.json", "w"), indent=1)
pickle.dump(dict(models=best_models, names=names), open(HERE / "exp1_models.pkl", "wb"))
print("total", round(time.time() - t0, 1), "s")
