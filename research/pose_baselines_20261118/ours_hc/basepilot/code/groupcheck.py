"""Does the group-consistent ring radius agree with the image? For each crop: d_h = human ring radius r0 minus the
group-predicted radius (leave-one-out group median of r0/Rt, times this crop's Rt). Correlate d_h with Hydra's per-crop
median base-peak offset along the arms (s_peak; < 0 = Hydra's peak inward of the human base). If the human ring is too
large (d_h > 0) where Hydra puts the bases further in (s_peak < 0), the group norm tracks the image.
On val (held-out, Hydra not fit there) and on train (Hydra fit there)."""
import json, sys, numpy as np, collections
from geom import B, crop_geometry
res = {}
for split in ("val", "train"):
    rows = [json.loads(l) for l in open(B / "data" / f"{split}.jsonl")]
    z = np.load(f"../results/hydra_profile_{split}_human.npz")
    off = collections.defaultdict(list)
    for c, s in zip(z["crop"], z["s_peak"]):
        if not np.isnan(s): off[int(c)].append(s)
    rec = {}; G = collections.defaultdict(list)
    for i, r in enumerate(rows):
        if len(r["arms_raw"]) < 4: continue
        g = crop_geometry(r)
        if g["coef"][0] <= 2: continue
        Rt = np.median(np.linalg.norm(np.array([a[-1] for a in g["arms"]]) - g["c"], axis=1))
        rec[i] = dict(r0=g["coef"][0], Rt=Rt, grp=r["split_group_id"]); G[r["split_group_id"]].append(i)
    dh, ho, dh_raw = [], [], []
    for k, ii in G.items():
        if len(ii) < 3: continue
        q = np.array([rec[i]["r0"] / rec[i]["Rt"] for i in ii]); q0 = np.array([rec[i]["r0"] for i in ii])
        for j, i in enumerate(ii):
            if len(off[i]) < 3: continue
            dh.append(rec[i]["r0"] - np.median(np.delete(q, j)) * rec[i]["Rt"])
            dh_raw.append(rec[i]["r0"] - np.median(np.delete(q0, j)))
            ho.append(np.median(off[i]))
    dh, ho, dh_raw = map(np.array, (dh, ho, dh_raw))
    from scipy.stats import spearmanr, linregress
    from scipy.stats import theilslopes
    m = np.abs(dh) <= 10; lr = linregress(dh[m], ho[m]); m2 = np.abs(dh_raw) <= 10; lr2 = linregress(dh_raw[m2], ho[m2])
    ts = theilslopes(ho[m], dh[m])[0]
    res[split] = dict(n=len(dh), spearman_scaled=float(spearmanr(dh, ho)[0]), slope_scaled=float(lr.slope),
                      spearman_raw=float(spearmanr(dh_raw, ho)[0]), slope_raw=float(lr2.slope),
                      sd_dh_scaled=float(dh.std()), sd_dh_raw=float(dh_raw.std()), sd_hydra_off=float(ho.std()), theil_scaled_clip10=float(ts), frac_abs_dh_le10=float(m.mean()), mad_dh=float(1.4826*np.median(np.abs(dh))))
    print(split, {k: round(v, 3) for k, v in res[split].items()})
json.dump(res, open("../results/groupcheck.json", "w"), indent=1)
