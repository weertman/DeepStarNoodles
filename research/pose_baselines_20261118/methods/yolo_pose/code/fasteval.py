"""Fast val evaluation for post-processing sweeps.

Per crop, the candidate arms (scores + keypoint polylines) are prepared once: Chamfer to every GT arm (exactly
the scorer's resampling and Chamfer) and between candidates (for the de-dup step of postproc.postprocess).
A (conf, dedup_px, max_det) config is then scored by re-running only the greedy steps on the cached matrices.
Must agree with harness/score.py; sweeps re-score their winner with the official scorer.
"""
import importlib.util
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from postproc import is_dup  # noqa: E402

PB = Path("/workspace/pb")
spec = importlib.util.spec_from_file_location("score", PB / "harness/score.py")
score = importlib.util.module_from_spec(spec); spec.loader.exec_module(score)
from deepstarnoodles.evaluate_decode import chamfer as _ch, _resample_polyline  # noqa: E402  (path set by score.py)


def _res2(p):
    return _resample_polyline(np.asarray(p, np.float32), spacing=2.0)


class FastEval:
    def __init__(self, rows):
        self.rows = rows
        self.gts = [[np.asarray(g, np.float32) for g in r["arms_gt"]] for r in rows]
        self.groups = [r["split_group_id"] for r in rows]

    def prep(self, cands, min_conf=0.05):
        """cands: per crop (scores, kpts (N,K,2)). Returns cached structure for evaluate()."""
        out = []
        for (sc, kp), g in zip(cands, self.gts):
            o = np.argsort(-np.asarray(sc), kind="stable")
            o = [i for i in o if sc[i] >= min_conf]
            s = np.asarray(sc)[o]; P = [np.asarray(kp[i], np.float32) for i in o]
            D = [_res2(p) for p in P]
            CG = np.array([[_ch(d, gg) for gg in g] for d in D]).reshape(len(D), len(g))
            CC = np.zeros((len(D), len(D)))
            TT = np.array([[np.linalg.norm(a[-1] - b[-1]) for b in P] for a in P]).reshape(len(P), len(P))
            for i in range(len(D)):
                for j in range(i):
                    CC[i, j] = CC[j, i] = _ch(D[i], D[j])
            out.append((s, CG, CC, P, TT))
        return out

    @staticmethod
    def select(s, CC, conf, dedup_px, max_det=60, TT=None, dedup_hard=0.0, dedup_tip=0.0):
        keep = []
        for i in range(len(s)):
            if s[i] < conf or len(keep) >= max_det:
                break
            if dedup_px > 0 and any(is_dup(CC[i, j], TT[i, j] if TT is not None else 0.0, dedup_px, dedup_hard, dedup_tip)
                                    for j in keep):
                continue
            keep.append(i)
        return keep

    def evaluate(self, prepped, conf, dedup_px, max_det=60, dedup_hard=0.0, dedup_tip=0.0):
        tot = np.zeros(3); groups = {}
        for (s, CG, CC, _, TT), gid, g in zip(prepped, self.groups, self.gts):
            keep = self.select(s, CC, conf, dedup_px, max_det, TT, dedup_hard, dedup_tip)
            sub = CG[keep]
            pairs = sorted((sub[a, b], a, b) for a in range(sub.shape[0]) for b in range(sub.shape[1]) if sub[a, b] <= score.TOL)
            ua, ub, tp = set(), set(), 0
            for _, a, b in pairs:
                if a in ua or b in ub:
                    continue
                ua.add(a); ub.add(b); tp += 1
            v = np.array([tp, len(keep) - tp, len(g) - tp], float)
            tot += v; groups.setdefault(gid, np.zeros(3)); groups[gid] += v
        p, r, f = score.prf(*tot)
        return dict(precision=p, recall=r, f1=f, group_macro_f1=float(np.mean([score.prf(*x)[2] for x in groups.values()])))

    def polylines(self, prepped, conf, dedup_px, max_det=60, dedup_hard=0.0, dedup_tip=0.0):
        return [[P[i] for i in self.select(s, CC, conf, dedup_px, max_det, TT, dedup_hard, dedup_tip)] for s, _, CC, P, TT in prepped]
