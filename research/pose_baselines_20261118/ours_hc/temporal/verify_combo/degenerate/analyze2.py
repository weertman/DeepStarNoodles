#!/usr/bin/env python3
"""GT-free harm checks with H9's own dense arm mask ('support', sigmoid, 80x80, stride 6.4 crop px):
  - ghosts: is a low-score arm not lying on any H9 arm on arm tissue at all?
  - smoother: does moving an arm take it off the arm tissue (support along the curve falls)?
  - late onsets: what are the H9 arms the combination accepts late (score, duplicate of another H9 arm?)
Writes analysis2.json and adds moments to moments2.json.
"""
import json, pickle, sys
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import CLIPS, ch, min_ch, resample, resample_n, sample_map, warp, MATCH  # noqa: E402


def sup(f, p, part=None):
    q = resample_n(p, 100)
    if part == 'tip':
        q = q[50:]
    return float(sample_map(f['support'].astype(np.float64), np.clip(q, 0, 511)).mean())


def main():
    out, mom = {}, []
    for name in CLIPS:
        rec = pickle.load(open(HERE / 'runs' / f'{name}.pkl', 'rb'))
        F = rec['frames']; n = len(F); contig = rec['contig']
        h9s = []; gh = []; disp = []
        for t, f in enumerate(F):
            kept = set(int(k) for k in f['h9_k'])
            for p in f['h9']:
                h9s.append(sup(f, p))
            for i, (p, j) in enumerate(zip(f['combo'], f['combo_j'])):
                m = f['byte_meta'][j]
                ob = resample_n(f['byte_oriented'][j], 100)
                q = p if np.linalg.norm(p[0] - ob[0]) <= np.linalg.norm(p[0] - ob[-1]) else p[::-1]
                dmax = float(np.linalg.norm(q - ob, axis=1).max())
                s_b, s_c = sup(f, ob, 'tip'), sup(f, q, 'tip')
                disp.append((t, dmax, s_b, s_c, i))
                if m['k'] not in kept:
                    d = min_ch(p, f['h9'])
                    if d > MATCH:
                        gh.append((t, sup(f, p), m['s'], d, min_ch(p, [x for ii, x in enumerate(f['combo']) if ii != i])))
        h9s = np.array(h9s); thr = 0.5
        g = np.array([x[1] for x in gh]) if gh else np.zeros(0)
        D = np.array([[x[1], x[2], x[3]] for x in disp])
        big = D[:, 0] > 4
        off = big & (D[:, 1] - D[:, 2] > 0.2) & (D[:, 2] < 0.5)
        r = dict(
            h9_support_median=round(float(np.median(h9s)), 3), h9_frac_support_lt05=round(float((h9s < thr).mean()), 3),
            ghost_n=len(gh), ghost_support_median=round(float(np.median(g)), 3) if len(g) else None,
            ghost_frac_support_lt05=round(float((g < thr).mean()), 3) if len(g) else None,
            ghost_offbody_n=int((g < thr).sum()),
            ghost_offbody_frames=len(set(x[0] for x in gh if x[1] < thr)),
            disp_gt4_n=int(big.sum()),
            disp_gt4_tip_support_byte_median=round(float(np.median(D[big, 1])), 3) if big.any() else None,
            disp_gt4_tip_support_combo_median=round(float(np.median(D[big, 2])), 3) if big.any() else None,
            disp_gt4_support_fell_gt01=int((big & (D[:, 1] - D[:, 2] > 0.1)).sum()),
            disp_gt4_support_rose_gt01=int((big & (D[:, 2] - D[:, 1] > 0.1)).sum()),
            disp_moved_off_body_n=int(off.sum()),
            all_tip_support_change_mean=round(float((D[:, 2] - D[:, 1]).mean()), 4))
        for k, x in enumerate(disp):
            if off[k]:
                mom.append(dict(clip=name, t=x[0], time_s=F[x[0]]['time_s'], kind='smoother_offbody',
                                sev=x[1] / 2 + 10 * (x[2] - x[3]), detail=dict(dmax=round(x[1], 2), sup_byte=round(x[2], 3), sup_combo=round(x[3], 3), i=x[4])))
        for x in gh:
            if x[1] < thr:
                mom.append(dict(clip=name, t=x[0], time_s=F[x[0]]['time_s'], kind='ghost_offbody', sev=3 + 5 * (thr - x[1]),
                                detail=dict(support=round(x[1], 3), s=x[2], d_h9=round(x[3], 2))))
        # late onsets, described
        late = []
        for t in range(2, n):
            if not (contig[t - 1] and contig[t - 2]):
                continue
            f = F[t]
            b1 = [warp(rec, q, t - 1, t) for q in F[t - 1]['h9']]; b2 = [warp(rec, q, t - 2, t) for q in F[t - 2]['h9']]
            for a, p in enumerate(f['h9']):
                if min_ch(p, b1) <= MATCH or min_ch(p, b2) <= MATCH:
                    continue
                if not (t + 1 < n and contig[t] and min_ch(warp(rec, p, t, t + 1), F[t + 1]['h9']) <= MATCH):
                    continue
                if min_ch(p, f['combo']) <= MATCH:
                    continue
                # score of this H9 arm: proposal among kept with the closest curve
                dup = min_ch(p, [q for aa, q in enumerate(f['h9']) if aa != a])
                # nearest combo arm and its byte score / EMA
                late.append(dict(t=t, time_s=f['time_s'], dup_of_h9_arm_px=round(dup, 1), support=round(sup(f, p), 3),
                                 nearest_combo_px=round(min_ch(p, f['combo']), 1)))
        r['late_onsets'] = dict(n=len(late), dup_lt12=sum(x['dup_of_h9_arm_px'] < 12 for x in late),
                                support_lt05=sum(x['support'] < 0.5 for x in late),
                                nearest_combo_lt16=sum(x['nearest_combo_px'] < 16 for x in late))
        for x in late:
            mom.append(dict(clip=name, t=x['t'], time_s=x['time_s'], kind='late_accept_desc', sev=0, detail=x))
        out[name] = r
        print(name, r, flush=True)
    json.dump(out, open(HERE / 'analysis2.json', 'w'), indent=1, default=int)
    json.dump(mom, open(HERE / 'moments2.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
