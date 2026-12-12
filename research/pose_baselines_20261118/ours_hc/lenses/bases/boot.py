"""Paired group bootstrap (split_group_id, 2000 draws) of F1 delta: EndFix vs baseline on val."""
import numpy as np, lib, hc, torch, endfix, json, pickle
torch.set_num_threads(4)
A = lib.load_trace('val', 'base'); cache = hc.load_cache('val'); fix = endfix.EndFix.load()
R = hc.rows('val')
def counts(P):
    out = {}
    for r in R:
        gt = [np.asarray(g, float) for g in r['arms_gt']]; dec = [np.asarray(d, float).reshape(-1, 2) for d in P[r['uid']]]
        dec = [d for d in dec if len(d) >= 2]; out[r['uid']] = np.array(hc._match(dec, gt, (4, 8)))
    return out
P0 = {u: [a['polyline'] for a in v] for u, v in A.items()}
P1 = {u: [a['polyline'] for a in fix(cache[u]['raw'][:10], v)] for u, v in A.items()}
C0, C1 = counts(P0), counts(P1)
groups = {}
for r in R: groups.setdefault(r['split_group_id'], []).append(r['uid'])
G = list(groups); g0 = np.array([sum(C0[u] for u in groups[g]) for g in G]); g1 = np.array([sum(C1[u] for u in groups[g]) for g in G])
def f1(c): tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]; return 2 * tp / (2 * tp + fp + fn)
rng = np.random.default_rng(20261120); D = []
for _ in range(2000):
    idx = rng.integers(0, len(G), len(G)); D.append(f1(g1[idx].sum(0)) - f1(g0[idx].sum(0)))
D = np.array(D); full = f1(g1.sum(0)) - f1(g0.sum(0))
for k, t in enumerate((4, 8)):
    print(f'F1@{t}: delta {full[k]:+.4f}  95% CI [{np.percentile(D[:, k], 2.5):+.4f}, {np.percentile(D[:, k], 97.5):+.4f}]  P(delta<=0) {np.mean(D[:, k] <= 0):.3f}')
