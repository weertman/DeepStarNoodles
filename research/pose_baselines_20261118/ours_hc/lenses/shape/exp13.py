"""Grid: dedup distance d x filter drop quantile q (fast y4 filter); objective min margin over YOLO-base (0.7993@8, 0.596@4)."""
import sys, json
sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/shape")
import numpy as np
from common import load_arms, score_all, HERE
va = np.load(HERE / "dsfast_val.npz"); arms = load_arms("val")
N = list(va["names"]); j1 = N.index("nn_one_longer"); p4 = np.load(HERE / "pval_fast_y4.npy")
for d in (0.0, 4.0, 5.0, 6.0):
    dup = va["X"][:, j1] < d
    for q in (0.05, 0.07, 0.09, 0.11):
        tau = float(np.quantile(p4[~dup], q)); s = np.where(dup, -1, p4)
        keep = {}
        for u, k, pp in zip(va["uid"], va["k"], s):
            if pp >= tau: keep.setdefault(u, []).append(int(k))
        sc = score_all({u: [arms[u][k]["polyline"] for k in keep.get(u, [])] for u in arms})
        m = min(sc["f1_8"] - 0.7993, sc["f1_4"] - 0.596)
        print(f"d={d} q={q} tau={tau:.4f} F1@8 {sc['f1_8']:.4f} (P {sc['p_8']:.4f} R {sc['r_8']:.4f}) F1@4 {sc['f1_4']:.4f} minmargin {m:+.4f}", flush=True)
        with open(HERE / "results.jsonl", "a") as f:
            f.write(json.dumps(dict(name=f"E13 dedup<{d} + fast y4 filter q{q} tau={tau:.4f}", split="val", **{k: float(v) for k, v in sc.items()})) + "\n")
