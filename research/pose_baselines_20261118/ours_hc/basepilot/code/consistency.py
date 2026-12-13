"""Step 2/3 on TRAIN: how far refined bases move, and whether they are more consistent / closer to the image evidence.
Per labels file (human, ring2): within-crop sd of base radius around the arm-axis centre (circle), robust residual about
the crop's own fitted ring, Hydra base-heat peak offset along the arm (|s_peak|, within-crop MAD) and support-edge offset.
Restricted to crops the ring refinement changed (ring-like, >= 4 arms). Writes ../results/consistency.json"""
import json, numpy as np
from geom import B, crop_geometry, ring_ok
H = [json.loads(l) for l in open(B / "data/train.jsonl")]; R = [json.loads(l) for l in open("../labels/train_ring2.jsonl")]
zh = np.load("../results/hydra_profile_train_human.npz"); zr = np.load("../results/hydra_profile_train_ring2.npz")
changed = [i for i, (h, r) in enumerate(zip(H, R)) if h["arms_raw"] != r["arms_raw"]]
cs = set(changed)
out = {"n_crops_changed": len(changed), "n_crops": len(H)}
mv = []
for i in changed:
    mv += [float(np.linalg.norm(np.array(a[0]) - np.array(b[0]))) for a, b in zip(H[i]["arms_raw"], R[i]["arms_raw"])]
mv = np.array(mv); out["base_move_px_pct_50_75_90_95_99"] = np.percentile(mv, [50, 75, 90, 95, 99]).round(2).tolist()
out["base_move_mean"] = round(float(mv.mean()), 3); out["frac_moved_gt2"] = round(float((mv > 2).mean()), 3); out["frac_moved_gt4"] = round(float((mv > 4).mean()), 3)
for tag, rows, z in (("human", H, zh), ("ring2", R, zr)):
    sd_circ, res = [], []
    for i in changed:
        g = crop_geometry(rows[i]); rr = np.linalg.norm(g["bases"] - g["c"], axis=1)
        sd_circ.append(rr.std()); res += list(np.abs(g["res"]))
    m = np.isin(z["crop"], changed)
    sp = z["s_peak"][m]; cr = z["crop"][m]; ss = z["s_sup"][m]
    med = {c: np.nanmedian(sp[cr == c]) for c in np.unique(cr)}
    dev = sp - np.array([med[c] for c in cr])
    out[tag] = dict(within_crop_radius_sd_median=round(float(np.median(sd_circ)), 3),
                    ring_residual_abs_median=round(float(np.median(res)), 3), ring_residual_abs_p90=round(float(np.percentile(res, 90)), 3),
                    hydra_peak_abs_offset_median=round(float(np.nanmedian(np.abs(sp))), 3),
                    hydra_peak_offset_mean=round(float(np.nanmean(sp)), 3),
                    hydra_peak_within_crop_MAD=round(float(1.4826 * np.nanmedian(np.abs(dev))), 3),
                    hydra_peak_frac_within2=round(float(np.nanmean(np.abs(sp) <= 2)), 3),
                    support_edge_abs_offset_median=round(float(np.nanmedian(np.abs(ss))), 3),
                    support_edge_offset_mean=round(float(np.nanmean(ss)), 3))
print(json.dumps(out, indent=1)); json.dump(out, open("../results/consistency.json", "w"), indent=1)
