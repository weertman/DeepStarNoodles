import json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from postproc import VIEWS, fuse_views
from fasteval import FastEval
R = Path("/workspace/pb/methods/yolo_pose/runs/e001")
pv = pickle.loads(next(R.glob("rawviews_best_640_0.7_0.01.pkl")).read_bytes())
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
FE = FastEval(rows); idx = {v: i for i, v in enumerate(VIEWS[8])}
fused = [fuse_views([p[idx[v]] for v in VIEWS[4]], 4.0, 0.01)[:2] for p in pv]
P = FE.prep(fused, 0.1)
for dd in (0, 4, 6, 8, 10):
    print("dedup", dd, {k: round(v, 4) for k, v in FE.evaluate(P, 0.1, dd).items()})
# oracle on duplicates: drop only FPs that are within 8 px of a kept higher-score arm -> upper bound of a perfect dedup
feat = []
for (s, CG, CC, Pl) in P:
    for j in range(len(s)):
        if j == 0: continue
        i = int(np.argmin(CC[j, :j]))
        if CC[j, i] >= 10: continue
        gi = int(np.argmin(CG[i])) if CG.shape[1] and CG[i].min() <= 8 else -1
        gj = int(np.argmin(CG[j])) if CG.shape[1] and CG[j].min() <= 8 else -1
        real = gj >= 0 and gj != gi
        a, b = Pl[i], Pl[j]
        tip = np.linalg.norm(a[-1] - b[-1]); base = np.linalg.norm(a[0] - b[0])
        mid = np.linalg.norm(a[len(a) // 2] - b[len(b) // 2])
        la = np.linalg.norm(np.diff(a, axis=0), axis=1).sum(); lb = np.linalg.norm(np.diff(b, axis=0), axis=1).sum()
        feat.append((real, CC[j, i], tip, base, mid, s[j], s[j] / s[i], lb / max(la, 1)))
F = np.array(feat, float); print("pairs", len(F), "real", int(F[:, 0].sum()))
names = ["cham", "tip", "base", "mid", "score_j", "score_ratio", "len_ratio"]
for k, n in enumerate(names, 1):
    print(n, "real med %.2f" % np.median(F[F[:, 0] == 1, k]), "dup med %.2f" % np.median(F[F[:, 0] == 0, k]),
          "real q25/q75", np.percentile(F[F[:, 0] == 1, k], [25, 75]).round(2), "dup q25/q75", np.percentile(F[F[:, 0] == 0, k], [25, 75]).round(2))
