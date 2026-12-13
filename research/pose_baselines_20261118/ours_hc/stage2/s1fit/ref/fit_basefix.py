import lib, numpy as np, hc, pickle, sys, time
import basefix as bf
def build(split, end='base'):
    A = lib.load_trace(split, 'base'); R = lib.rows_by_uid(split); cache = hc.load_cache(split)
    Xs, Ys, M = [], [], []
    for u, r in R.items():
        raw = cache[u]['raw'][:10].numpy()
        X, F = bf.arm_features(raw, A[u], end)
        if not len(X): continue
        gt = [np.asarray(g, float) for g in r['arms_gt']]
        dec = [np.asarray(a['polyline'], float) for a in A[u]]
        for i, j, c in lib.match_pairs(dec, gt):
            t, n = F[i]; dd, gg = (dec[i], gt[j]) if end == 'base' else (dec[i][::-1], gt[j][::-1]); Xs.append(X[i]); Ys.append(bf.targets(dd, gg, t, n)); M.append((u, i, j, c))
    return np.array(Xs), np.array(Ys), M
if __name__ == '__main__':
    t0 = time.time()
    end = sys.argv[1] if len(sys.argv) > 1 else 'base'
    out = {s: build(s, end) for s in ['train1000', 'val']}
    pickle.dump(out, open(f'traces/{end}fix_data.pkl', 'wb'))
    for s, (X, Y, M) in out.items(): print(s, X.shape, 'mean s', Y[:, 0].mean().round(2), 'mean n', Y[:, 1].mean().round(2), 'sd', Y.std(0).round(2))
    print('sec', time.time() - t0)
