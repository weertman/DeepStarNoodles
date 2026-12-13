import pickle, numpy as np, json
import lib, ev, stageb, endfix
arms = lib.load_dump("val", "wide"); pre = pickle.load(open(lib.ST/'dumps/pre_val_wide.pkl','rb'))
S = stageb.selected(arms, pre, lambda r: r["s_res"], lambda r: r["D_res"], 0.65, 0.4)
fix = endfix.EndFix.load()
F, ps = stageb.apply_chain("val", S, fix=fix, shape=True)
pickle.dump(dict(ps=ps), open(lib.ST/"dumps/g2_ps.pkl", "wb"))
res = {}
res["rescore"] = ev.score_polys(stageb.polys(S))
res["rescore+endfix"] = ev.score_polys(stageb.polys(F))
for q in (0.02, 0.04, 0.06, 0.08):
    allp = np.concatenate([p for p in ps.values() if len(p)]); tau = np.quantile(allp, q)
    m = {u: ps[u] >= tau for u in ps}
    res[f"rescore+shape2 q{q} (tau {tau:.3f})"] = ev.score_polys(stageb.polys(S, m))
    res[f"rescore+shape2 q{q}+endfix"] = ev.score_polys(stageb.polys(F, m))
for k, v in res.items(): print(k, json.dumps(v)); ev.log(dict(exp="g2 " + k, **v))
