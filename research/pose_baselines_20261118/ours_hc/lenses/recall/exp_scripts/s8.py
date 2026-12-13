exec(open("exp_scripts/s5.py").read().split("for tau in")[0])
import pandas as pd
ROWS = {r["uid"]: r for r in hc.rows("val")}
recs = []
for u, arms in CAND.items():
    sel = [a for a in arms if a["p"] >= 0.85]
    kept = nms_pair(dedup_ordered(sel, lambda a: a["p4"]), lambda a: a["p4"], 0.5)
    gt = [np.asarray(g, float) for g in ROWS[u]["arms_gt"]]
    for a in kept:
        if not gt: continue
        cs = [onesided(a["_rs"], g) for g in gt]; c = [0.5*(x[0]+x[1]) for x in cs]; j = int(np.argmin(c))
        if 8 < c[j] <= 12:
            g = gt[j]; pl = a["polyline"]
            Lg = float(np.linalg.norm(np.diff(g, axis=0), axis=1).sum())
            recs.append(dict(c=c[j], p2g=cs[j][0], g2p=cs[j][1], base_gap=float(np.linalg.norm(pl[0]-g[0])), tip_gap=float(np.linalg.norm(pl[-1]-g[-1])),
                             Lp=a["length_px"], Lg=Lg, stop=a["stop_reason"], src=ROWS[u]["source_family"]))
df = pd.DataFrame(recs); pd.set_option("display.width", 200)
print(df.describe().to_string()); print(df.stop.value_counts()); print(df.src.value_counts())
print("base_gap>tip_gap", (df.base_gap > df.tip_gap).mean(), "g2p>p2g", (df.g2p > df.p2g).mean())
