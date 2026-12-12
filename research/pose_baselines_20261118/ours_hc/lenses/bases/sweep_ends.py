import numpy as np, pickle, lib, hc, time, json, sys, os
T0 = time.time()
import basefix as bf
from sklearn.ensemble import HistGradientBoostingRegressor as H
fp = 'traces/val_endfeats.pkl'
A = lib.load_trace('val', 'raw')
if not os.path.exists(fp):
    cache = hc.load_cache('val'); VF = {}
    for u, arms in A.items():
        raw = cache[u]['raw'][:10].numpy(); VF[u] = {e: bf.arm_features(raw, arms, e)[0] for e in ['base', 'tip']}
    pickle.dump(VF, open(fp, 'wb'))
VF = pickle.load(open(fp, 'rb'))
TR = {e: pickle.load(open(f'traces/{e}fix_data.pkl', 'rb'))['train1000'] for e in ['base', 'tip']}
NF = 10 * len(bf.SS) * len(bf.NN)
def colmask(chs, sc=True, sstep=1):
    m = np.zeros(NF + 12, bool)
    grid = np.zeros((10, len(bf.SS), len(bf.NN)), bool)
    for c in chs: grid[c, ::sstep, ::sstep] = True
    m[:NF] = grid.ravel(); m[NF:] = sc; return m
def run(nm, chs=range(10), sc=True, sstep=1, loss='absolute_error', it=200, ml=50, lr=0.05, wb=(1, 1), wt=(1, 1), blend=12.0, clip=20):
    cm = colmask(chs, sc, sstep); pr = {}
    for e in ['base', 'tip']:
        Xt, Yt, _ = TR[e]
        for k in [0, 1]:
            m = H(loss=loss, learning_rate=lr, max_iter=it, min_samples_leaf=ml, l2_regularization=1.0, random_state=0).fit(Xt[:, cm], np.clip(Yt[:, k], -clip, clip))
            us = [u for u in A if len(VF[u][e])]; allp = m.predict(np.concatenate([VF[u][e][:, cm] for u in us]))
            pr[(e, k)] = {u: [] for u in A}; o = 0
            for u in us: pr[(e, k)][u] = allp[o:o + len(VF[u][e])]; o += len(VF[u][e])
    P = {}
    for u, arms in A.items():
        out = []
        for i, a in enumerate(arms):
            d = bf.move_base(a['polyline'], wb[0] * pr[('base', 0)][u][i], wb[1] * pr[('base', 1)][u][i], blend)
            d = bf.move_base(d[::-1], wt[0] * pr[('tip', 0)][u][i], wt[1] * pr[('tip', 1)][u][i], blend)[::-1]
            out.append(d)
        P[u] = out
    r = lib.summarize(P); r['exp'] = 'sweep_' + nm; r['cfg'] = dict(chs=list(chs), sc=sc, sstep=sstep, loss=loss, it=it, ml=ml, lr=lr, wb=wb, wt=wt, blend=blend, clip=clip)
    lib.log_result(r)
    print(nm, round(time.time() - T0), json.dumps({k: r[k] for k in ['p_8', 'r_8', 'f1_8', 'f1_2', 'p_4', 'r_4', 'f1_4', 'base_dist', 'len_ratio']}), flush=True)
    return r
if __name__ == '__main__':
    SQ = dict(loss='squared_error', blend=20.0)
    exps = {
      'sq_b20': SQ, 'sq_b30': {**SQ, 'blend': 30.0}, 'sq_b50': {**SQ, 'blend': 50.0},
      'sq_b20_sstep2': {**SQ, 'sstep': 2}, 'sq_b20_ch6': {**SQ, 'chs': [0, 1, 2, 3, 8, 9]},
      'sq_b20_it400': {**SQ, 'it': 400}, 'sq_b20_ml200': {**SQ, 'ml': 200}, 'sq_b20_clip10': {**SQ, 'clip': 10},
      'sq_b20_w1.3': {**SQ, 'wb': (1.3, 1.3), 'wt': (1.3, 1.3)}, 'sq_b20_s_only': {**SQ, 'wb': (1, 0), 'wt': (1, 0)},
      'ref': {},
      'blend6': dict(blend=6.0), 'blend20': dict(blend=20.0),
      'sq': dict(loss='squared_error'),
      'it500': dict(it=500, lr=0.03),
      'ml200': dict(ml=200),
      'ch_sup_cen_dir_base_tip': dict(chs=[0, 1, 2, 3, 8, 9]),
      'ch_nolm': dict(chs=[0, 1, 2, 3, 4, 8, 9]),
      'sstep2': dict(sstep=2),
      'clip10': dict(clip=10),
    }
    sel = sys.argv[1:] or list(exps)
    for k in sel: run(k, **exps[k])
