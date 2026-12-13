"""Paired group bootstrap (val split_group_id, 2000 draws) of final rescoring vs published decode. Also P at fixed recall."""
import numpy as np, torch
from common import *
import rescore
def counts(crops, masks, t):
    out = []
    for c, m in zip(crops, masks):
        idx = np.nonzero(m)[0]; mm = feats.greedy_match(c["C"][idx], t) if c["ngt"] else -np.ones(len(idx), int)
        k = int((mm >= 0).sum()); out.append((k, len(idx) - k, c["ngt"] - k))
    return np.array(out, float)
B = load("val", "nodup2_fast")["crops"]; W = load("val", "wide_fast")["crops"]
assert [c["uid"] for c in B] == [c["uid"] for c in W]
R = rescore.Rescorer(thr=0.65, dup=0.4)
raws = [torch.load(f"{hc.SPLITS['val'][1]}/{c['uid']}.pt")["raw"].numpy() for c in W]
S, Dm = [], []
for i in range(0, len(W), 16):
    s, d = R.score_batch([c["arms"] for c in W[i:i + 16]], raws[i:i + 16]); S += s; Dm += d
mb = [builtin_keep(c["arms"]) for c in B]; mw = [R.select(s, d) for s, d in zip(S, Dm)]
groups = np.array([c["group"] for c in B]); ug = np.unique(groups); gi = [np.nonzero(groups == g)[0] for g in ug]
rng = np.random.default_rng(20261120)
f1 = lambda x: 2 * x[0] / max(2 * x[0] + x[1] + x[2], 1)
for t in (8, 4):
    cb, cw = counts(B, mb, t), counts(W, mw, t)
    d0 = f1(cw.sum(0)) - f1(cb.sum(0)); ds = []
    for _ in range(2000):
        idx = np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))])
        ds.append(f1(cw[idx].sum(0)) - f1(cb[idx].sum(0)))
    print(f"F1@{t}: base {f1(cb.sum(0)):.4f} final {f1(cw.sum(0)):.4f} delta {d0:+.4f} 95% CI [{np.percentile(ds, 2.5):+.4f}, {np.percentile(ds, 97.5):+.4f}]")
# precision at fixed recall: sweep thr with dup 0.5
cb = counts(B, mb, 8).sum(0); rb = cb[0] / (cb[0] + cb[2]); best = None
for thr in np.arange(0.2, 0.6, 0.005):
    c = counts(W, [R.select(s, d, thr=thr) for s, d in zip(S, Dm)], 8).sum(0); r = c[0] / (c[0] + c[2]); p = c[0] / (c[0] + c[1])
    if r >= rb and (best is None or p > best[1]): best = (thr, p, r)
print(f"baseline P8 {cb[0]/(cb[0]+cb[1]):.4f} at R8 {rb:.4f}; rescored P8 {best[1]:.4f} at R8 {best[2]:.4f} (thr {best[0]:.3f})")
