"""Post-hoc de-duplication rules applied to the tracer's raw arm dicts (built-in suppression OFF).

builtin(arms)   reproduces _suppress_duplicates_and_fragments(EmbedDecodeParams()) exactly.
"""
import sys
import numpy as np
sys.path.insert(0, "$CAMPAIGN/core_snapshot")
from deepstarnoodles.decode_embed import _suppress_duplicates_and_fragments, EmbedDecodeParams
from deepstarnoodles.dataset import _resample_polyline


def builtin(arms, **kw):
    return _suppress_duplicates_and_fragments(arms, EmbedDecodeParams(**kw))


def chamfer(a, b):
    """symmetric mean-of-min Chamfer between two (already 4 px resampled) polylines."""
    d = np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))
    return 0.5 * (d.min(1).mean() + d.min(0).mean()), d


def pair_feats(a, b):
    pa, pb = np.asarray(a["polyline"], float), np.asarray(b["polyline"], float)
    c, d = chamfer(pa, pb)
    na, nb = d.min(1), d.min(0)
    return dict(
        chamfer=c,
        ov_a=(na <= 4).mean(), ov_b=(nb <= 4).mean(),          # fraction of each on the other
        ov_short=(na <= 4).mean() if len(pa) <= len(pb) else (nb <= 4).mean(),
        tipdist=float(np.linalg.norm(pa[-1] - pb[-1])),
        basedist=float(np.linalg.norm(pa[0] - pb[0])),
        idd=float(np.linalg.norm(a["identity"] - b["identity"])),
        minsep=float(d.min()),
        mean_dir_a=na.mean(), mean_dir_b=nb.mean(),           # directed mean distances
    )


def default_order(arms):
    return sorted(range(len(arms)), key=lambda i: (arms[i]["base_score"] > 0, arms[i]["length_px"], arms[i]["tip_score"]), reverse=True)


def greedy(arms, drop_fn, order=None):
    """generic greedy NMS: visit in `order`, drop arm i if drop_fn(arm_i, arm_kept) for any kept arm."""
    if len(arms) <= 1:
        return list(arms)
    order = default_order(arms) if order is None else order
    kept = []
    for i in order:
        if not any(drop_fn(arms[i], arms[j]) for j in kept):
            kept.append(i)
    return [arms[i] for i in kept]
