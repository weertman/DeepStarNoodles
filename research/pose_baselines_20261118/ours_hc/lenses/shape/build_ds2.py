"""Extra per-arm features from the full Hydra cache (embedding consistency, endpoint heat, mouth)."""
import sys, time, torch
sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/shape")
import numpy as np
from common import hc
from common import load_arms, HERE
from features import extra_features, EXTRA_NAMES
for split in sys.argv[1:]:
    arms = load_arms(split); X = []; t = 0.0
    for u, v in arms.items():
        if not v: continue
        raw = torch.load(hc.SPLITS[split][1] / f"{u}.pt")["raw"].numpy()
        t0 = time.perf_counter(); X.append(extra_features(v, raw)); t += time.perf_counter() - t0
    X = np.concatenate(X); print(split, X.shape, "extra feature ms/crop", t * 1000 / len(arms))
    np.savez(HERE / f"ds2_{split}.npz", X=X, names=np.array(EXTRA_NAMES))
