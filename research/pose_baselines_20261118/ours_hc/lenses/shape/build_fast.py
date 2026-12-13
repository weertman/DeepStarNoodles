"""Fast-filter feature tables for train1000 / val (labels = matched to GT at 8 and 4 px by the paper matcher)."""
import sys, time, torch
sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/shape")
import numpy as np
from common import load_arms, matched_pairs, hc, HERE
from fastfilter import crop_features, CH, NAMES
for split in sys.argv[1:]:
    arms = load_arms(split)
    preds = {u: [a["polyline"] for a in v] for u, v in arms.items()}
    m8 = {(u, i) for u, i, j, c in matched_pairs(preds, split, 8)}
    m4 = {(u, i) for u, i, j, c in matched_pairs(preds, split, 4)}
    X, y8, y4, uid, k, t = [], [], [], [], [], 0.0
    for u, v in arms.items():
        raw = torch.load(hc.SPLITS[split][1] / f"{u}.pt")["raw"][CH].numpy()
        t0 = time.perf_counter(); F = crop_features(v, raw); t += time.perf_counter() - t0
        X.append(F)
        for i in range(len(v)):
            y8.append((u, i) in m8); y4.append((u, i) in m4); uid.append(u); k.append(i)
    print(split, "fast feature ms/crop (CPU, 1 thread-ish)", round(t * 1000 / len(arms), 2))
    np.savez(HERE / f"dsfast_{split}.npz", X=np.concatenate(X), y8=np.array(y8), y4=np.array(y4), uid=np.array(uid), k=np.array(k), names=np.array(NAMES))
