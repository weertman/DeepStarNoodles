"""CPU timing of the filter: features and HGB predict separately, batches of 16 crops."""
import sys, time, torch, os
sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/shape")
import numpy as np
from common import load_arms, hc
from fastfilter import ArmFilter, crop_features, CH
arms = load_arms("val"); uids = list(arms)[:160]
raws = {u: torch.load(hc.SPLITS["val"][1] / f"{u}.pt")["raw"][CH].numpy() for u in uids}
f = ArmFilter.load()
for rep in range(2):
    tf = tp = 0.0
    for i in range(0, len(uids), 16):
        b = uids[i:i + 16]
        t0 = time.perf_counter(); X = np.concatenate([crop_features(arms[u], raws[u]) for u in b])
        t1 = time.perf_counter(); p = f.clf.predict_proba(X); t2 = time.perf_counter()
        tf += t1 - t0; tp += t2 - t1
    print(f"OMP={os.environ.get('OMP_NUM_THREADS')} features {1000*tf/len(uids):.2f} ms/crop, predict {1000*tp/len(uids):.2f} ms/crop")
