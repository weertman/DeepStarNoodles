import pickle, numpy as np, itertools, json
import sel, lib, ev
pre = pickle.load(open(lib.ST/'dumps/pre_val_wide.pkl','rb'))
res = []
def go(name, sf, df, thr, dup):
    s = ev.short(sel.score(pre, sel.run(pre, sf, df, thr, dup)))
    row = dict(exp=name, thr=thr, dup=dup, **{k: float(v) for k, v in s.items()}); res.append(row); return row
# 1) dup matrix variants with rescore score
for nm, df in [("Dres", lambda r: r["D_res"]), ("Ddd", lambda r: r["D_dd"]), ("Dmax", lambda r: np.maximum(r["D_res"], r["D_dd"])),
               ("Dmean", lambda r: 0.5 * (r["D_res"] + r["D_dd"]))]:
    for thr in (0.6, 0.65, 0.7):
        for dup in (0.3, 0.4, 0.5):
            go("s_res+" + nm, lambda r: r["s_res"], df, thr, dup)
# 2) score ensembles with D_res
for w in (0.15, 0.3, 0.5):
    for nm, sf in [("res+dd", lambda r, w=w: (1 - w) * r["s_res"] + w * r["q_dd"]),
                   ("res+shape", lambda r, w=w: (1 - w) * r["s_res"] + w * r["p_shape_all"])]:
        for thr in (0.55, 0.6, 0.65, 0.7, 0.75):
            go(f"{nm} w{w}+Dres", sf, lambda r: r["D_res"], thr, 0.4)
for row in sorted(res, key=lambda r: -(r["f1_8"] + r["f1_4"]))[:25]: print(json.dumps(row))
json.dump(res, open(lib.ST / "g1.json", "w"))
