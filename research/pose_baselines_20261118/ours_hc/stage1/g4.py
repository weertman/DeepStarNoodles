"""Smoothing window of the output polylines (selection still on the published sw5 polylines), +/- EndFix."""
import pickle, numpy as np, json
import lib, ev, sel, stageb, endfix
arms = lib.load_dump("val", "wide"); pre = pickle.load(open(lib.ST/'dumps/pre_val_wide.pkl','rb'))
S = sel.run(pre, lambda r: r['s_res'], lambda r: r['D_res'], 0.65, 0.4)
fix = endfix.EndFix.load()
for tag in ("wide_sw1", "wide_sw3"):
    alt = lib.load_dump("val", tag)
    d = max(np.abs(np.asarray(a["polyline"])[-1] - np.asarray(b["polyline"])[-1]).max() for u in arms for a, b in zip(arms[u], alt[u]))
    sets = {u: [b for b, k in zip(alt[u], S[u]) if k] for u in arms}
    r0 = ev.score_polys(stageb.polys(sets))
    F, _ = stageb.apply_chain("val", sets, fix=fix, shape=False)
    r1 = ev.score_polys(stageb.polys(F))
    print(tag, "max tip diff", round(float(d), 2)); print(" sel+", tag, json.dumps(ev.short(r0)), "f1_2", r0["f1_2"]); print(" sel+", tag, "+endfix", json.dumps(ev.short(r1)), "f1_2", r1["f1_2"])
    ev.log(dict(exp=f"g4 rescore sel, output {tag}", **r0)); ev.log(dict(exp=f"g4 rescore sel, output {tag} + endfix", **r1))
