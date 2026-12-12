import sys, pickle, json, numpy as np
D = "$CAMPAIGN/ours_hc"
sys.path.insert(0, D); sys.path.insert(0, D + "/lenses/rescore")
import hc, feats
from deepstarnoodles.decode_embed import _suppress_duplicates_and_fragments, EmbedDecodeParams
L = D + "/lenses/rescore"

def load(split, tag):
    T = pickle.load(open(f"{L}/tables/{split}_{tag}.pkl", "rb"))
    A = pickle.load(open(f"{L}/dumps/{split}_{tag.replace('_fast', '')}.pkl", "rb"))
    for c in T["crops"]: c["arms"] = A[c["uid"]]
    return T

def builtin_keep(arms):
    """mask of arms the tracer's built-in identity-aware suppression keeps."""
    if not arms: return np.zeros(0, bool)
    for i, a in enumerate(arms): a["_i"] = i
    kept = _suppress_duplicates_and_fragments(arms, EmbedDecodeParams())
    m = np.zeros(len(arms), bool); m[[a["_i"] for a in kept]] = True
    return m

def score_masks(crops, masks, tols=(8, 4)):
    out = {}
    for t in tols:
        tp = fp = fn = 0
        for c, m in zip(crops, masks):
            idx = np.nonzero(m)[0]
            mm = feats.greedy_match(c["C"][idx], t) if c["ngt"] else -np.ones(len(idx), int)
            k = int((mm >= 0).sum()); tp += k; fp += len(idx) - k; fn += c["ngt"] - k
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        out[f"p{t}"], out[f"r{t}"], out[f"f{t}"] = round(p, 4), round(r, 4), round(2 * p * r / max(p + r, 1e-9), 4)
    return out

def labels(crops, masks, tol=8):
    ys = []
    for c, m in zip(crops, masks):
        y = np.zeros(len(m), int); idx = np.nonzero(m)[0]
        if c["ngt"] and len(idx): y[idx] = feats.greedy_match(c["C"][idx], tol) >= 0
        ys.append(y)
    return ys

def log(rec):
    open(f"{L}/results.jsonl", "a").write(json.dumps(rec) + "\n")
