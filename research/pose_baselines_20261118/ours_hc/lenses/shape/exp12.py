"""Rule-based de-dup (drop arm whose one-sided mean distance to a longer arm < d), alone and with the fast filter."""
import sys
sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/shape")
from exp11 import *
N = list(va["names"]); j1 = N.index("nn_one_longer"); jsym = N.index("nn_sym")
p4 = np.load(HERE / "pval_fast_y4.npy")
for d in (3.0, 5.0, 8.0):
    dup = va["X"][:, j1] < d
    print("dup rule d", d, "drops", dup.sum())
    sweep(np.where(dup, -1, 1.0), f"E12 dedup one-sided-to-longer < {d}", [0.0])
    for q in (0.04, 0.08):
        tau = np.quantile(p4[~dup], q)
        sweep(np.where(dup, -1, p4), f"E12 dedup<{d} + fast y4 filter q{q}", [tau])
