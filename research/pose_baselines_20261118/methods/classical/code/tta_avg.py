"""Round 6: average several map caches of the same crops (flip TTA copies or different pixel models).
python tta_avg.py OUT.npz A.npz B.npz [...]   (tube and disc averaged; float16 like the other caches)"""
import sys
import numpy as np
Z = [np.load(p) for p in sys.argv[2:]]
u = Z[0]["uids"]
for z in Z[1:]:
    assert (z["uids"] == u).all()
t = np.mean([z["tube"].astype(np.float32) for z in Z], 0).astype(np.float16)
d = np.mean([z["disc"].astype(np.float32) for z in Z], 0).astype(np.float16)
np.savez(sys.argv[1], uids=u, tube=t, disc=d)
print("ok", t.shape, len(Z))
