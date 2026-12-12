import sys; sys.path.insert(0,'.')
from sup import chamfer, hc
import numpy as np
for split in ("val",):
    n = 0; c8 = 0; c6 = 0; c10 = 0
    for r in hc.rows(split):
        g = [np.asarray(a, float) for a in r["arms_gt"]]; n += len(g)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                c = chamfer(g[i], g[j]); c6 += c < 6; c8 += c < 8; c10 += c < 10
    print(split, n, "gt pairs chamfer<6,8,10:", c6, c8, c10)
L = lambda a: float(np.linalg.norm(np.diff(a, axis=0), axis=1).sum())
out = []
for r in hc.rows("val"):
    g = [np.asarray(a, float) for a in r["arms_gt"]]
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            c = chamfer(g[i], g[j])
            if c < 8:
                out.append((round(c,1), round(L(g[i])), round(L(g[j])), round(float(np.linalg.norm(g[i][0]-g[j][0])),1), round(float(np.linalg.norm(g[i][-1]-g[j][-1])),1), r["source_family"], r["uid"]))
import collections
print(collections.Counter(o[5] for o in out))
for o in out[:40]: print(o)
