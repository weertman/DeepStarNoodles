"""Val GT tips that the published tip map misses (no published find_peaks seed >= 0.1 within 8 px, one-to-one): how many
does a head's seed set recover (any seed >= t within 8 px of the missed tip, not already used by a published match),
and at what cost in extra seeds.  $PY missed_tips.py ../seeds/NAME [...]"""
import pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kp  # noqa: E402
G = kp.gt(); PUB = pickle.load(open(Path(__file__).resolve().parent.parent / "seeds/published/val.pkl", "rb"))
for d in sys.argv[1:]:
    S = pickle.load(open(Path(d) / "val.pkl", "rb"))
    for t in (0.05, 0.1, 0.2, 0.3):
        nm = rec = extra = 0; nm_short = rec_short = 0
        for u in kp.UIDS:
            g = G[u]["tip"]; L = G[u]["len"]; P = PUB[u][PUB[u][:, 2] >= 0.1]
            pi, gi, _ = kp.match(P, g, 8.0); miss = np.setdiff1d(np.arange(len(g)), gi)
            Q = S[u][S[u][:, 2] >= t]
            if len(P) and len(Q):
                far = np.sqrt(((Q[:, None, :2] - P[None, :, :2]) ** 2).sum(2)).min(1) > 4.0
            else:
                far = np.ones(len(Q), bool)
            Qf = Q[far]; extra += len(Qf)
            nm += len(miss); nm_short += int((L[miss] < 80).sum())
            if len(miss) and len(Qf):
                a, b, _ = kp.match(Qf, g[miss], 8.0); rec += len(b); rec_short += int((L[miss][b] < 80).sum())
        print(f"{Path(d).name} t>={t}: published misses {nm} (short {nm_short}); recovered {rec} ({rec / nm:.3f}), short {rec_short} ({rec_short / max(nm_short, 1):.3f}); new seeds > 4 px from published: {extra}")
