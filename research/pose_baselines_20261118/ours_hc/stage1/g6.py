"""Re-tune rescore thr/dup with EndFix applied last (EndFix on the union of candidates once, then select:
EndFix features depend on the crop's arm set (count, end centroid), so it is recomputed on each selected set)."""
import pickle, numpy as np, json
import lib, ev, sel, stageb, endfix
arms = lib.load_dump("val", "wide"); pre = pickle.load(open(lib.ST/'dumps/pre_val_wide.pkl','rb'))
fix = endfix.EndFix.load()
raws = {}
res = []
for thr in (0.6, 0.625, 0.65, 0.675, 0.7):
    for dup in (0.3, 0.4, 0.5):
        S = sel.run(pre, lambda r: r['s_res'], lambda r: r['D_res'], thr, dup)
        sets = {u: [b for b, k in zip(arms[u], S[u]) if k] for u in arms}
        F, _ = stageb.apply_chain("val", sets, fix=fix, shape=False)
        r = ev.score_polys(stageb.polys(F)); row = dict(exp="g6 rescore+endfix", thr=thr, dup=dup, **r); res.append(row); ev.log(row)
        print(thr, dup, json.dumps(ev.short(r)), flush=True)
