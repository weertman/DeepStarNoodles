"""Ablation: remove one component at a time from the final chain (val)."""
import pickle, numpy as np, json
import lib, ev, sel, stageb, endfix, dedup
fix = endfix.EndFix.load()
W = lib.load_dump("val", "wide"); Pw = pickle.load(open(lib.ST/'dumps/pre_val_wide.pkl','rb'))
N = lib.load_dump("val", "nodup"); Pn = pickle.load(open(lib.ST/'dumps/pre_val_nodup.pkl','rb'))
Bs = lib.load_dump("val", "base")
def pick(arms, pre, thr=0.65, dup=0.4, nms=True):
    S = sel.run(pre, lambda r: r['s_res'], (lambda r: r['D_res']) if nms else (lambda r: np.zeros_like(r['D_res'])), thr, dup)
    return {u: [a for a, k in zip(arms[u], S[u]) if k] for u in arms}
def ef(sets): return stageb.apply_chain("val", sets, fix=fix, shape=False)[0]
rows = {}
def rec(name, sets):
    r = ev.score_polys(stageb.polys(sets)); rows[name] = r; ev.log(dict(exp="abl " + name, **r))
    print(f"{name:55s} P8 {r['p_8']:.4f} R8 {r['r_8']:.4f} F1@8 {r['f1_8']:.4f} | P4 {r['p_4']:.4f} R4 {r['r_4']:.4f} F1@4 {r['f1_4']:.4f} | F1@2 {r['f1_2']:.4f} @3 {r['f1_3']:.4f} @5 {r['f1_5']:.4f} @6 {r['f1_6']:.4f}", flush=True)
full = pick(W, Pw)
rec("FULL: wide + rescore + EndFix", ef(full))
rec("- EndFix", full)
rec("- wide seeds (default seeds, suppress off) + rescore + EndFix", ef(pick(N, Pn)))
for t in (0.55, 0.6):
    rec(f"- wide seeds, thr {t} + EndFix", ef(pick(N, Pn, thr=t)))
rec("- learned pair NMS (no NMS) + EndFix", ef(pick(W, Pw, nms=False)))
simple = {u: dedup.dedup_simple(A) for u, A in pick(W, Pw, nms=False).items()}
rec("- learned pair NMS -> dedup_simple rule + EndFix", ef(simple))
rec("- rescore (published decode) + EndFix", ef(Bs))
rec("published decode", Bs)
rec("swap: default seeds + dedup lens (learned q + pair NMS) + EndFix",
    ef({u: dedup.dedup_arms(A, r) for u, r in lib.iter_raw("val", list(N)) for A in [N[u]]}))
json.dump(rows, open(lib.ST / "ablation_val.json", "w"), indent=1)
