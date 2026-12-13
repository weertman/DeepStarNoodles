"""Fast filter (tau 0.4613) combined with the best geometry tweaks from E03/E04."""
import sys, json
sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/shape")
import numpy as np
from common import load_arms, score_all, HERE, _smooth_resample
import refine as RF
arms = load_arms("val"); va = np.load(HERE / "dsfast_val.npz"); p = np.load(HERE / "pval_fast_y4.npy")
keep = {}
for u, k, pp in zip(va["uid"], va["k"], p):
    if pp >= 0.4613: keep.setdefault(u, []).append(int(k))
for tag, g in [("published geometry", lambda a: a["polyline"]),
               ("smooth_window=1 (raw walker path, 4 px)", lambda a: _smooth_resample(a["raw"], 1, 4.0)),
               ("tip_ext=-2", lambda a: RF.adjust_ends(a["polyline"], 0, -2)),
               ("smooth_window=1 + tip_ext=-2", lambda a: RF.adjust_ends(_smooth_resample(a["raw"], 1, 4.0), 0, -2))]:
    sc = score_all({u: [g(arms[u][k]) for k in keep.get(u, [])] for u in arms})
    print(f"E15 filter + {tag}: F1@8 {sc['f1_8']:.4f} (P {sc['p_8']:.4f} R {sc['r_8']:.4f}) F1@4 {sc['f1_4']:.4f} @2 {sc['f1_2']:.4f} @3 {sc['f1_3']:.4f} @6 {sc['f1_6']:.4f}", flush=True)
    with open(HERE / "results.jsonl", "a") as f:
        f.write(json.dumps(dict(name=f"E15 fast filter tau=0.4613 + {tag}", split="val", **{k: float(v) for k, v in sc.items()})) + "\n")
