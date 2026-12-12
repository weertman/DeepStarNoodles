import sys; sys.path.insert(0, "."); sys.path.insert(0, "$CAMPAIGN/core_snapshot")
import numpy as np, time
from deepstarnoodles.dataset import _resample_polyline
from fastres import resample_polyline
rng = np.random.default_rng(0); mx = 0; ta = tb = 0
for k in range(3000):
    n = rng.integers(2, 60); P = np.cumsum(rng.normal(0, 3, (n, 2)), 0).astype(np.float32) + 256
    if k % 7 == 0: P[1] = P[0]
    a0 = time.perf_counter(); A = _resample_polyline(P, 2.0); a1 = time.perf_counter(); B = resample_polyline(P, 2.0); a2 = time.perf_counter()
    ta += a1 - a0; tb += a2 - a1
    assert A.shape == B.shape, (A.shape, B.shape); mx = max(mx, float(np.abs(A - B).max()))
print("maxdiff", mx, "speedup", ta / tb)
