"""Landmarks (mouth, madreporite, anus = 'butthole' in the labels) on val from the Hydra and fused-network maps.
At most one GT point per crop. Point P/R/F1 at radii 2-16 px (threshold chosen on val, max F1@8); top-1 peak error in
crops with a GT point; false-alarm rate (top peak >= thr) in crops without one. Output ../results/landmarks.json"""
import json, pickle, sys, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc/keypoints/code")
import kp
G = kp.gt(); PK = pickle.load(open(kp.KP / "cache/peaks.pkl", "rb")); out = {}; errs = {}
THR = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]
RAD = (2, 4, 6, 8, 12, 16)
for name, ch in (("mouth", 5), ("madreporite", 6), ("butthole", 7)):
    for src in ("hydra", "fused"):
        for cfg in ((6, "none"), (6, "cent")):
            d = PK[(src, ch) + cfg]; best = None
            for t in THR:
                e = kp.evaluate_points({u: v[v[:, 2] >= t] for u, v in d.items()}, G, name, radii=(8,))
                if best is None or e["prf"][8]["f1"] > best[1]: best = (t, e["prf"][8]["f1"])
            t = best[0]; e = kp.evaluate_points({u: v[v[:, 2] >= t] for u, v in d.items()}, G, name, radii=RAD)
            top_err, fa, top_score_pos, top_score_neg = [], [], [], []
            for u in kp.UIDS:
                g = G[u]["lm"][name]; v = kp.drop_ignored(d[u][:, :2], G[u]["ign"]) if len(d[u]) else np.zeros((0, 2))
                sc = d[u][:, 2][[i for i in range(len(d[u])) if not any(p.contains_points(d[u][i:i + 1, :2])[0] for p in G[u]["ign"])]] if len(d[u]) else np.zeros(0)
                if len(g):
                    top_err.append(np.linalg.norm(v[0] - g[0]) if len(v) else np.inf); top_score_pos.append(sc[0] if len(sc) else 0)
                else:
                    fa.append(len(sc) > 0 and sc[0] >= t); top_score_neg.append(sc[0] if len(sc) else 0)
            te = np.array(top_err); fin = te[np.isfinite(te)]
            key = f"{src}|{cfg[0]}|{cfg[1]}"
            out.setdefault(name, {})[key] = dict(thr=t, n_gt=int(len(te)), prf={r: e["prf"][r] for r in RAD},
                err_matched16=dict(median=round(float(np.median(e["err16"])), 2) if len(e["err16"]) else None, mean=round(float(e["err16"].mean()), 2) if len(e["err16"]) else None),
                top1=dict(within4=round(float((te <= 4).mean()), 4), within8=round(float((te <= 8).mean()), 4), within16=round(float((te <= 16).mean()), 4),
                          median_err=round(float(np.median(fin)), 2) if len(fin) else None, p90_err=round(float(np.percentile(fin, 90)), 2) if len(fin) else None),
                false_alarm_rate_no_gt=round(float(np.mean(fa)), 4) if fa else None, n_no_gt=len(fa),
                top_score_median_pos=round(float(np.median(top_score_pos)), 3), top_score_median_neg=round(float(np.median(top_score_neg)), 3) if top_score_neg else None)
            errs[f"{name}|{key}|top1"] = te; errs[f"{name}|{key}|m16"] = e["err16"]
            o = out[name][key]; print(name, key, "thr", t, " ".join(f"@{r}:{o['prf'][r]['p']:.3f}/{o['prf'][r]['r']:.3f}/{o['prf'][r]['f1']:.3f}" for r in (4, 8, 16)), "top1", o["top1"], "FA", o["false_alarm_rate_no_gt"], flush=True)
json.dump(out, open(kp.KP / "results/landmarks.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
np.savez(kp.KP / "results/landmark_errors.npz", **errs)
