import sys, pickle, time; sys.path.insert(0, ".")
import numpy as np
from fastgb import FastGB
SCR = "$SCRATCH"
va = np.load(f"{SCR}/ds_val_t02_0.05_4.npz")
for f in ("clf_v1.pkl", "clf_v1_4px.pkl"):
    c, cols, _ = pickle.load(open(f, "rb")); X = va["X"][:, cols]
    fg = FastGB(c)
    t = time.perf_counter(); a = c.predict_proba(X[:250])[:, 1]; t1 = time.perf_counter(); b = fg.predict_proba1(X[:250]); t2 = time.perf_counter()
    print(f, "maxdiff", np.abs(c.predict_proba(X)[:, 1] - fg.predict_proba1(X)).max(), "sk ms", 1000*(t1-t), "fast ms", 1000*(t2-t1))
pc = pickle.load(open("pairclf_v1.pkl", "rb")); P = np.load(f"{SCR}/pairs_v1.npz")["X"]
fg = FastGB(pc); print("pair maxdiff", np.abs(pc.predict_proba(P)[:, 1] - fg.predict_proba1(P)).max())
