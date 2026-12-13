"""Build per-arm feature/label tables for train1000 and val (labels: matched to GT at 8 / 4 px)."""
import sys, time
sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/shape")
import numpy as np
from run import maps, HERE
from common import load_arms, matched_pairs
from features import crop_features, FEATURE_NAMES

for split in sys.argv[1:]:
    arms = load_arms(split)
    idx, M = maps(split)
    preds = {u: [a["polyline"] for a in v] for u, v in arms.items()}
    m8 = {(u, i) for u, i, j, c in matched_pairs(preds, split, 8)}
    m4 = {(u, i) for u, i, j, c in matched_pairs(preds, split, 4)}
    X, y8, y4, uid, k = [], [], [], [], []
    t = time.perf_counter()
    for u, v in arms.items():
        if not v:
            continue
        X.append(crop_features(v, np.asarray(M[idx[u]], np.float32)))
        for i in range(len(v)):
            y8.append((u, i) in m8); y4.append((u, i) in m4); uid.append(u); k.append(i)
    print(split, "feature ms/crop", (time.perf_counter() - t) * 1000 / len(arms))
    X = np.concatenate(X)
    np.savez(HERE / f"ds_{split}.npz", X=X, y8=np.array(y8), y4=np.array(y4), uid=np.array(uid), k=np.array(k),
             names=np.array(FEATURE_NAMES))
    print(split, X.shape, "pos8", np.mean(y8), "pos4", np.mean(y4))
