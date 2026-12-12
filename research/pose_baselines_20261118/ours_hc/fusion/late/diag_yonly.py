"""D4: why are YOLO-only GT arms (found by YOLO base, not by stage 1, 8 px) rarely recovered by the fusion?"""
import pickle, json, numpy as np
import fl, ev, hc
from fl import HERE
from s1dec.feats import greedy_match
VA = fl.load("val"); va = fl.build_all(VA, "s1")
M = pickle.load(open(HERE / "exp1_models.pkl", "rb"))["models"]["E4_pool_cross_s1"]; fl.apply_models(va, M)
sel = fl.select_ps(va, 0.8, 0.45, 0.3)
S = json.load(open(HERE.parents[1] / "stage1/val_preds.json")); G = ev.gt("val")
cnt = dict(below_thr=0, suppressed_by_ours_kept=0, suppressed_by_yolo_kept=0, kept_but_unmatched=0, kept_matched=0)
sc = []; sup_tp = []
for u, t in va.items():
    if not t["ngt"]: continue
    Cs = ev.cost([np.asarray(p, float) for p in S[u] if len(p) >= 2], G[u]); ms = greedy_match(Cs, 8) if Cs.size else np.zeros(0, int)
    s1hit = set(ms[ms >= 0].tolist())
    yk = np.nonzero(np.r_[np.zeros(t["no"], bool), VA["crops"][u]["y_base_keep"]])[0]
    my = greedy_match(t["C"][yk], 8)
    fsel = np.nonzero(sel[u])[0]; mf = greedy_match(t["C"][fsel], 8)
    for i, g in zip(yk, my):
        if g < 0 or g in s1hit: continue
        sc.append(t["s"][i])
        if sel[u][i]:
            cnt["kept_matched" if g in set(mf[mf >= 0].tolist()) else "kept_but_unmatched"] += 1
        elif t["s"][i] < 0.45: cnt["below_thr"] += 1
        else:
            k = fsel[t["D"][i, fsel] > 0.3]; j = k[np.argmax(t["s"][k])] if len(k) else -1
            src = t["src"][j] if j >= 0 else -1
            cnt["suppressed_by_ours_kept" if src == 0 else "suppressed_by_yolo_kept"] += 1
            if j >= 0: sup_tp.append(float(t["C"][j].min()))
print(cnt, "n", len(sc)); print("fused score of these YOLO arms: pct 10/25/50/75/90", np.round(np.percentile(sc, [10, 25, 50, 75, 90]), 3))
print("suppressor's chamfer to nearest GT: median", np.median(sup_tp) if sup_tp else None, "frac <= 8", np.mean(np.array(sup_tp) <= 8) if sup_tp else None)
