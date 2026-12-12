#!/usr/bin/env python3
"""Why do GT arms with a nearby tip peak get no WIDE candidate within 8 px? And why are 8-px candidates not selected?
usage: recall.py RUN"""
import sys, json, pickle, collections
from pathlib import Path
import numpy as np, torch
S2 = Path("$CAMPAIGN/ours_hc/stage2")
sys.path[:0] = [str(S2.parent), str(S2), "$CAMPAIGN/core_snapshot"]
import hc
from s1fit import ev
from deepstarnoodles.decode import find_peaks

run = sys.argv[1] if len(sys.argv) > 1 else "published_refit"
R = S2 / "runs" / run
cands = pickle.load(open(R / "val_cands.pkl", "rb")); final = json.load(open(R / "val_preds.json")); G = ev.gt("val")
cnt = collections.Counter(); lens_ratio = []; sel_reason = collections.Counter(); stop_all = collections.Counter()
for u, g in G.items():
    c = cands[u]; ca = c["arms"]
    for a in ca: stop_all[a["stop_reason"]] += 1
    fp_ = [np.asarray(p, float) for p in final.get(u, []) if len(p) >= 2]
    Cf = ev.cost(fp_, g) if fp_ else np.zeros((0, len(g)))
    Cw = ev.cost([a["polyline"] for a in ca], g) if ca else np.zeros((0, len(g)))
    raw = torch.load(hc.SPLITS["val"][1] / f"{u}.pt")["raw"]; pk = find_peaks(torch.sigmoid(raw[9].float()).numpy(), 0.1, 4)
    for j, gg in enumerate(g):
        if len(Cf) and Cf[:, j].min() <= 8: continue
        orc = Cw[:, j].min() if len(Cw) else 99
        if orc <= 8:
            i = int(Cw[:, j].argmin()); s = c["score"][i]
            if s < 0.65: sel_reason["score<thr"] += 1
            elif not c["keep"][i]: sel_reason["dup-suppressed"] += 1
            else: sel_reason["kept-but-matched-elsewhere"] += 1
            continue
        d = np.linalg.norm(pk[:, :2] - gg[-1], axis=1).min() if len(pk) else 99
        if d > 12: continue
        cnt["peak_no_cand8"] += 1
        # candidate whose tip is nearest the GT tip
        if not ca: cnt["no_cands"] += 1; continue
        tips = np.array([np.asarray(a["polyline"])[-1] for a in ca]); dt = np.linalg.norm(tips - gg[-1], axis=1); i = int(dt.argmin())
        if dt[i] > 12: cnt["walk_from_peak_dropped(lost/short)"] += 1; continue
        a = ca[i]; cnt["walk:" + a["stop_reason"]] += 1
        gl = np.linalg.norm(np.diff(gg, axis=0), axis=1).sum(); lens_ratio.append(a["length_px"] / max(gl, 1))
        cnt["cost<12" if Cw[i, j] <= 12 else ("cost<20" if Cw[i, j] <= 20 else "cost>20")] += 1
lr = np.array(lens_ratio)
print(json.dumps(dict(run=run, selection_misses=sel_reason, peak_misses=cnt, stop_all=stop_all,
                      len_ratio=dict(n=len(lr), short_lt0_7=float((lr < 0.7).mean()), long_gt1_3=float((lr > 1.3).mean()), med=float(np.median(lr)))), default=int))
