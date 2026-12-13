from feats import *
import pandas as pd
recs = json.load(open("diag_missed_val.json"))
rows = {r["uid"]: r for r in hc.rows("val")}
out = []
for rc in recs:
    if not rc["cat"].startswith("no_walker"): continue
    g = np.asarray(rows[rc["uid"]]["arms_gt"][rc["j"]], float)
    raw = torch.load(hc.SPLITS["val"][1] / f"{rc['uid']}.pt")["raw"].float().numpy()
    sup = sig(samp(raw[0], g)); tip = sig(raw[9]); 
    x, y = g[-1]; xi, yi = int(round(x)), int(round(y))
    pr = sig(samp(raw[4], g))
    out.append(dict(cat=rc["cat"], L=rc["L"], sup=float(sup.mean()), sup_tip=float(sup[-5:].mean()), prog_tip=float(pr[-1]), prog_base=float(pr[0]),
                    best_cost=rc["best_cost"], src=rc["src"], tipmax=float(tip[max(0,yi-6):yi+7, max(0,xi-6):xi+7].max())))
df = pd.DataFrame(out)
pd.set_option("display.width", 200)
print(df.groupby("cat").describe().T.to_string())
