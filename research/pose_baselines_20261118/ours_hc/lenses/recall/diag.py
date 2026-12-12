from emu import *
from deepstarnoodles.decode import _smooth_resample
from collections import Counter
d = load("val_t02")
ROWS = {r["uid"]: r for r in hc.rows("val")}
def cost(dec, g):
    dd = hc._resample_polyline(np.asarray(dec, float), spacing=2.0)
    D = cdist(dd, g); return 0.5 * (D.min(1).mean() + D.min(0).mean())
from scipy.spatial.distance import cdist
preds, arms, _ = decode(d)
cat = Counter(); recs = []
for u, r in ROWS.items():
    gt = [np.asarray(g, float) for g in r["arms_gt"]]
    dec = [np.asarray(p, float) for p in preds[u] if len(p) >= 2]
    # replicate matching to find unmatched gt
    pairs = sorted((cost(p, g), i, j) for i, p in enumerate(dec) for j, g in enumerate(gt))
    ud, ug = set(), set()
    for c, i, j in pairs:
        if c > 8: break
        if i in ud or j in ug: continue
        ud.add(i); ug.add(j)
    hf = d["HF"][u]
    sel_keys = {(int(x), int(y)) for x, y, s in find_peaks(hf[3], 0.2, 4)}
    for j, g in enumerate(gt):
        if j in ug: continue
        L = float(np.linalg.norm(np.diff(g, axis=0), axis=1).sum())
        tip = g[-1]
        # any pred within 8 of this gt but taken by another?
        best_pred = min([cost(p, g) for p in dec], default=99)
        # superset walkers
        best = (99, None, None)
        for w in d["W"][u]:
            r_ = emulate_walker(w, invalid_thr=None, max_steps=128)
            if r_ is None: continue
            path = r_[0][::-1]
            if len(path) < 2: continue
            c = cost(_smooth_resample(path, 5, 4.0), g)
            if c < best[0]: best = (c, w, r_[1])
        near_tip = [w for w in d["W"][u] if np.linalg.norm(w["seed"][:2] - tip) <= 8]
        maxtip = max([w["seed"][2] for w in near_tip], default=0)
        # also tip heat max near gt tip
        x, y = int(round(tip[0])), int(round(tip[1]))
        hv = hf[3][max(0,y-6):y+7, max(0,x-6):x+7].max() if 0 <= x < 512 and 0 <= y < 512 else 0
        c, w, reason = best
        if best_pred <= 8: k = "pred_taken_by_other_gt"
        elif w is None or c > 8:
            k = "no_walker_matches" + ("_noTipPeak" if maxtip < 0.2 else "_tipPeak")
        else:
            key = (int(w["seed"][0]), int(w["seed"][1]))
            if w["seed"][2] < 0.2: k = "walker_ok_but_tip<0.2"
            elif key not in sel_keys: k = "walker_ok_but_nms"
            elif w["probs"][0, 0] >= 0.6: k = "walker_ok_but_invalid"
            elif reason == "lost": k = "walker_ok_but_lost"
            else: k = "walker_ok_but_dedup/other"
        cat[k] += 1
        recs.append(dict(uid=u, j=j, L=L, cat=k, best_cost=round(c, 2), best_pred=round(best_pred, 2), maxtip=float(maxtip), heat_near_tip=float(hv),
                         p_inv=float(w["probs"][0, 0]) if w is not None else None, reason=reason, src=r["source_family"],
                         tip_score=float(w["seed"][2]) if w is not None else None))
print(sum(cat.values()), cat.most_common())
json.dump(recs, open("diag_missed_val.json", "w"))
import pandas as pd
df = pd.DataFrame(recs)
print(df.groupby("cat").agg(n=("L", "size"), L=("L", "median"), heat=("heat_near_tip", "median"), pinv=("p_inv", "median")))
print(df.groupby("src").cat.value_counts().unstack(fill_value=0))
