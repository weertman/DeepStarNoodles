"""Tips and bases as point detection on val: every method, radii 2/4/6/8, localisation errors, strata.
Output ../results/points.json (+ ../results/points_errors.npz for figures)."""
import json, pickle, sys, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc/keypoints/code")
import kp
G = kp.gt(); PK = pickle.load(open(kp.KP / "cache/peaks.pkl", "rb"))
THR = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8]
PEAK_CFG = {"base": (2, "none"), "tip": (3, "cent")}     # best NMS / sub-pixel per kind in explore.py (both sources)
ST = {k: kp.strata(G, k) for k in ("base", "tip")}
out, errs = {"_note": "val only; peak thresholds and NMS chosen on val (max F1@4); predicted points inside ignore polygons dropped"}, {}

def summarize(name, kind, pred, extra=None):
    e = kp.evaluate_points(pred, G, kind); e0 = kp.evaluate_points(pred, G, kind, radii=(4, 8), use_ignore=False)
    d8, d16 = e["err8"], e["err16"]
    rec = dict(prf=e["prf"], prf_no_ignore={r: e0["prf"][r] for r in (4, 8)},
               err_matched8=dict(n=int(len(d8)), median=round(float(np.median(d8)), 2), mean=round(float(d8.mean()), 2), p90=round(float(np.percentile(d8, 90)), 2)),
               err_matched16=dict(n=int(len(d16)), median=round(float(np.median(d16)), 2), mean=round(float(d16.mean()), 2), p90=round(float(np.percentile(d16, 90)), 2)))
    st = {}
    for sname, lab in (("len", kp.LEN_LAB), ("crowd", kp.CROWD_LABS[kind]), ("narms", kp.NARM_LAB)):
        st[sname] = {}
        for b, l in enumerate(lab):
            m = ST[kind][sname] == b
            st[sname][l] = dict(n=int(m.sum()), r4=round(float(e["matched"][4][m].mean()), 4) if m.any() else None,
                                r8=round(float(e["matched"][8][m].mean()), 4) if m.any() else None)
    fam = {}
    for f in sorted(set(ST[kind]["fam"])):
        m = ST[kind]["fam"] == f; fam[f] = dict(n=int(m.sum()), r4=round(float(e["matched"][4][m].mean()), 4), r8=round(float(e["matched"][8][m].mean()), 4))
    st["fam"] = fam; rec["strata_recall"] = st
    if extra: rec.update(extra)
    out.setdefault(kind, {})[name] = rec; errs[f"{kind}|{name}|16"] = d16; errs[f"{kind}|{name}|8"] = d8
    p = rec["prf"]; print(kind, name, " ".join(f"@{r}:{p[r]['p']:.3f}/{p[r]['r']:.3f}/{p[r]['f1']:.3f}" for r in (2, 4, 6, 8)), "med8", rec["err_matched8"]["median"], flush=True)

for kind, ch in (("base", 8), ("tip", 9)):
    n, sp = PEAK_CFG[kind]
    for src in ("hydra", "fused"):
        d = PK[(src, ch, n, sp)]; best = None; sweep = []
        for t in THR:
            pr = {u: v[v[:, 2] >= t] for u, v in d.items()}
            e = kp.evaluate_points(pr, G, kind, radii=(4, 8)); sweep.append(dict(thr=t, **{f"{k}{r}": e["prf"][r][k] for r in (4, 8) for k in ("p", "r", "f1")}))
            if best is None or e["prf"][4]["f1"] > best[1]: best = (t, e["prf"][4]["f1"])
        t = best[0]
        summarize(f"{src}_map_peaks", kind, {u: v[v[:, 2] >= t] for u, v in d.items()}, dict(thr=t, nms=n, subpix=sp, sweep=sweep))
        # peaks at the tracer's own operating point (tip thr 0.2 NMS 4; base thr 0.25 NMS 3)
        if src == "hydra":
            tn, tt = (3, 0.25) if kind == "base" else (4, 0.2)
            d2 = PK[(src, ch, tn, "none")]
            summarize(f"hydra_map_peaks_tracer_op", kind, {u: v[v[:, 2] >= tt] for u, v in d2.items()}, dict(thr=tt, nms=tn, subpix="none"))
    for m in kp.CURVE_METHODS:
        bs, ts = kp.curve_ends(kp.load_curves(m))
        summarize(f"{m}_curve_end", kind, bs if kind == "base" else ts)

# paired endpoint error on arms matched by the paper matcher at 8 px (isolates localisation from detection)
paired = {}
for m in kp.CURVE_METHODS:
    C = kp.load_curves(m); pairs = kp.arm_pairs(C, 8.0); rb, rt, along_b, along_t, lens, nb_, nt_ = [], [], [], [], [], [], []
    for u, pp in pairs.items():
        g = G[u]
        for i, j, c in pp:
            a = C[u][i]; rb.append(np.linalg.norm(a[0] - g["base"][j])); rt.append(np.linalg.norm(a[-1] - g["tip"][j])); lens.append(g["len"][j])
            nb_.append(g["nn_base"][j]); nt_.append(g["nn_tip"][j])
    rb, rt, lens, nb_, nt_ = np.array(rb), np.array(rt), np.array(lens), np.array(nb_), np.array(nt_)
    paired[m] = dict(n=int(len(rb)), base=dict(median=round(float(np.median(rb)), 2), mean=round(float(rb.mean()), 2), p90=round(float(np.percentile(rb, 90)), 2), gt4=round(float((rb > 4).mean()), 4), gt8=round(float((rb > 8).mean()), 4)),
                     tip=dict(median=round(float(np.median(rt)), 2), mean=round(float(rt.mean()), 2), p90=round(float(np.percentile(rt, 90)), 2), gt4=round(float((rt > 4).mean()), 4), gt8=round(float((rt > 8).mean()), 4)))
    lb = np.digitize(lens, [40, 80, 160]); cb = np.digitize(nb_, kp.CROWD_BINS["base"]); ct = np.digitize(nt_, kp.CROWD_BINS["tip"])
    med = lambda v, msk: round(float(np.median(v[msk])), 2) if msk.any() else None
    paired[m]["by_len_median"] = {l: dict(n=int((lb == b).sum()), base=med(rb, lb == b), tip=med(rt, lb == b)) for b, l in enumerate(kp.LEN_LAB)}
    paired[m]["by_crowd_median"] = dict(base={l: dict(n=int((cb == b).sum()), err=med(rb, cb == b)) for b, l in enumerate(kp.CROWD_LABS["base"])},
                                        tip={l: dict(n=int((ct == b).sum()), err=med(rt, ct == b)) for b, l in enumerate(kp.CROWD_LABS["tip"])})
    errs[f"paired|{m}|base"] = rb; errs[f"paired|{m}|tip"] = rt; errs[f"paired|{m}|len"] = lens
    print("paired", m, paired[m], flush=True)
out["paired_endpoint_error_8px_matched_arms"] = paired
# GT geometry
nb = np.concatenate([G[u]["nn_base"] for u in kp.UIDS]); nt = np.concatenate([G[u]["nn_tip"] for u in kp.UIDS]); L = np.concatenate([G[u]["len"] for u in kp.UIDS])
out["gt"] = dict(n_arms=int(len(L)), nn_base_pct=np.percentile(nb[np.isfinite(nb)], [10, 25, 50, 75, 90]).round(2).tolist(),
                 nn_tip_pct=np.percentile(nt[np.isfinite(nt)], [10, 25, 50, 75, 90]).round(2).tolist(), len_pct=np.percentile(L, [10, 25, 50, 75, 90]).round(1).tolist(),
                 base_nn_lt8=round(float((nb < 8).mean()), 4), base_nn_lt4=round(float((nb < 4).mean()), 4), tip_nn_lt8=round(float((nt < 8).mean()), 4))
print(out["gt"])
(kp.KP / "results").mkdir(exist_ok=True)
json.dump(out, open(kp.KP / "results/points.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
np.savez(kp.KP / "results/points_errors.npz", **errs)
