#!/usr/bin/env python3
"""Mechanism check on the approved clips: does fusion lower the threshold-crossing rate of persistent candidates?
Candidates of consecutive frames are paired by Hungarian on 32-pt Chamfer in SOURCE px (<= 3 px * side/512).
Per config: candidates within 0.5 z of theta per frame, median |dz| of paired candidates, crossings of theta per
transition (= the 'score crosses the threshold' event class), and the z correlation of H9 and D4 on matched pairs.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cand  # noqa: E402
import api  # noqa: E402

CFGS = [dict(name='raw_h9', w=1.0, theta=0.0, z_miss=-2.0, add_d4=False, m=6.0),
        dict(name='d4_alone', w=0.0, theta=0.0, z_miss=-50.0, add_d4=True, m=6.0)]
CFGS += [dict(name=f'w{w}_zm{zm}', w=w, theta=0.0, z_miss=zm, add_d4=True, m=8.0) for w in (0.5, 0.65, 0.8) for zm in (-2.0, -4.0)]


def main(clips=('sleepy_t04A', 'flip_i2')):
    out = {}
    for name, ctx, fr in api.iter_units('h9', ('clips',), True, clips=list(clips)):
        cand.attach_d4(fr, ctx)
        pres = {m: [cand.frame_pre(f, m) for f in fr] for m in (6.0, 8.0)}
        # H9/D4 z correlation on matched pairs (m=8)
        zh, zd = [], []
        for p in pres[8.0]:
            for a, b in enumerate(p['mh']):
                if b >= 0:
                    zh.append(p['zh'][a]); zd.append(p['zd'][b])
        rec = {'corr_zh_zd_matched': round(float(np.corrcoef(zh, zd)[0, 1]), 3)}
        for c in CFGS:
            P = pres[c['m']]
            Z, CV = [], []
            for f, p in zip(fr, P):
                zf = cand.fuse(p, c['w'], c['z_miss'], c['add_d4'])
                ok = np.where(np.isfinite(zf))[0]
                cv = np.stack([cand.cand_ctrl(p, u) for u in ok]) if len(ok) else np.zeros((0, 10, 2))
                s = f['crop']['side'] / 512.0
                CV.append(cand._curves(cv, 32) * s + np.array([f['crop']['left'], f['crop']['top']]))
                Z.append(zf[ok] - c['theta'])
            dz, cross, near, ntr = [], 0, [], 0
            for t in range(len(fr) - 1):
                if abs(fr[t + 1]['time_s'] - fr[t]['time_s'] - ctx['dt']) > 1e-6:
                    continue
                ntr += 1
                near.append(int((np.abs(Z[t]) < 0.5).sum()))
                C = cand.chamfer_mat(CV[t], CV[t + 1])
                if C.size == 0:
                    continue
                gate = 3.0 * fr[t]['crop']['side'] / 512.0
                r, k = linear_sum_assignment(np.where(C <= gate, C, 1e6))
                for a, b in zip(r, k):
                    if C[a, b] <= gate and max(Z[t][a], Z[t + 1][b]) > -1.5:       # pairs that matter (near or above)
                        dz.append(abs(Z[t + 1][b] - Z[t][a]))
                        cross += int((Z[t][a] >= 0) != (Z[t + 1][b] >= 0))
            rec[c['name']] = dict(near_per_frame=round(float(np.mean(near)), 2), med_abs_dz=round(float(np.median(dz)), 3),
                                  crossings_per_trans=round(cross / ntr, 3), pairs=len(dz))
        out[name] = rec
        print(name, json.dumps(rec))
    json.dump(out, open(HERE / 'diag_noise.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
