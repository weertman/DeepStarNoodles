#!/usr/bin/env python3
"""Val failure analysis of a stage-2 eval run (default: published_refit). Val is only scored, nothing fitted.
usage: fail.py [RUN_NAME]"""
import sys, json, pickle
from pathlib import Path
import numpy as np, torch
S2 = Path("$CAMPAIGN/ours_hc/stage2")
sys.path[:0] = [str(S2.parent), str(S2), "$CAMPAIGN/core_snapshot"]
import hc
from s1fit import ev
from deepstarnoodles.decode import find_peaks
from hc import _resample_polyline

run = sys.argv[1] if len(sys.argv) > 1 else "published_refit"
R = S2 / "runs" / run
cands = pickle.load(open(R / "val_cands.pkl", "rb"))
final = json.load(open(R / "val_preds.json"))
G = ev.gt("val")

def greedy(C, tol):
    m = {}
    if C.size == 0: return m
    order = np.argsort(C, axis=None, kind="stable"); ud = set()
    for f in order:
        i, j = divmod(int(f), C.shape[1])
        if C[i, j] > tol: break
        if i in ud or j in m: continue
        ud.add(i); m[j] = (i, float(C[i, j]))
    return m

def ends(p, g):
    p = np.asarray(p, float); g = np.asarray(g, float)
    return np.linalg.norm(p[0] - g[0]), np.linalg.norm(p[-1] - g[-1])

def lateral(p, g):
    # mean distance of GT points (excluding 12 px at each end) to the pred polyline
    pr = _resample_polyline(np.asarray(p, float), spacing=1.0); gr = _resample_polyline(np.asarray(g, float), spacing=2.0)
    if len(gr) > 14: gr = gr[6:-6]
    from scipy.spatial.distance import cdist
    return cdist(gr, pr).min(1).mean()

cat = dict(n=0, m8=0, m4=0, miss8_oracle8=0, miss8_oracle_none=0, miss8_peak=0, miss8_nopeak=0, m8not4=0, m8not4_oracle4=0)
E = []    # per 8-not-4 match: base err, tip err, lateral, cost
E4 = []   # per 4-px match
fp_kind = dict(fp=0, fp_dup=0, fp_near=0, fp_far=0)
for u in G:
    g = G[u]; fp_ = [np.asarray(p, float) for p in final.get(u, []) if len(p) >= 2]
    C = ev.cost(fp_, g); m8 = greedy(C, 8); m4 = greedy(C, 4)
    ca = cands[u]["arms"]; Cw = ev.cost([a["polyline"] for a in ca], g) if ca else np.zeros((0, len(g)))
    raw = torch.load(hc.SPLITS["val"][1] / f"{u}.pt")["raw"]
    tip = torch.sigmoid(raw[9].float()).numpy()
    pk = find_peaks(tip, 0.1, 4)
    for j, gg in enumerate(g):
        cat["n"] += 1
        orc = Cw[:, j].min() if len(Cw) else 99
        if j in m8:
            cat["m8"] += 1
            if j in m4: cat["m4"] += 1; i = m4[j][0]; b, t = ends(fp_[i], gg); E4.append((b, t, lateral(fp_[i], gg), m4[j][1]))
            else:
                cat["m8not4"] += 1; cat["m8not4_oracle4"] += orc <= 4
                i = m8[j][0]; b, t = ends(fp_[i], gg); E.append((b, t, lateral(fp_[i], gg), m8[j][1]))
        else:
            if orc <= 8: cat["miss8_oracle8"] += 1
            else:
                cat["miss8_oracle_none"] += 1
                d = np.linalg.norm(pk[:, :2] - gg[-1], axis=1).min() if len(pk) else 99
                cat["miss8_peak" if d <= 12 else "miss8_nopeak"] += 1
    matched = {i for i, _ in m8.values()}
    for i, p in enumerate(fp_):
        if i in matched: continue
        fp_kind["fp"] += 1
        c = C[i].min() if C.shape[1] else 99
        # duplicate: the GT it is nearest to is matched by another pred
        j = int(C[i].argmin()) if C.shape[1] else -1
        if j >= 0 and c <= 12 and j in m8: fp_kind["fp_dup"] += 1
        elif c <= 16: fp_kind["fp_near"] += 1
        else: fp_kind["fp_far"] += 1
E = np.array(E); E4 = np.array(E4)
out = dict(run=run, cats=cat, fp=fp_kind,
           m8not4=dict(n=len(E), base_med=float(np.median(E[:, 0])), tip_med=float(np.median(E[:, 1])), lat_med=float(np.median(E[:, 2])),
                       base_gt8=float((E[:, 0] > 8).mean()), tip_gt8=float((E[:, 1] > 8).mean()), lat_gt3=float((E[:, 2] > 3).mean())),
           m4=dict(n=len(E4), base_med=float(np.median(E4[:, 0])), tip_med=float(np.median(E4[:, 1])), lat_med=float(np.median(E4[:, 2]))))
print(json.dumps(out, indent=1, default=float))
np.save(R / "fail_E.npy", E)
