"""Verifier-only, approved clips only (flip_i2, sleepy_t04A).
 a) real-clip lag proxy: for raw H9 arms linked t-1 -> t -> t+1 (cand.prep links), deviation of the method's tip at t
    from the raw tip at t, signed along the raw tip motion (tip_{t+1} - tip_{t-1}), binned by raw tip speed (src px/step).
    Negative = method sits behind the motion (lag). Also the magnitude of the deviation.
 b) renders H9 | G2 | OE side-by-side frames for chosen stretches into viz/.
usage: clip_lag_render.py"""
import json, pickle, sys
from pathlib import Path
import numpy as np, cv2
T = Path('$CAMPAIGN/ours_hc/temporal')
sys.path.insert(0, str(T / 'harness')); sys.path.insert(0, str(T / 'cand_smooth_gap'))
import api, cand  # noqa
from common import resample, chamfer  # noqa
OUT = T / 'verify_smooth_gap'
R = pickle.load(open(OUT / 'clip_regen.pkl', 'rb'))
units = {n: (c, f) for n, c, f in api.iter_units('h9', ('clips',), internals=True, clips=['flip_i2', 'sleepy_t04A'])}
res = {}
for clip in ('flip_i2', 'sleepy_t04A'):
    ctx, frames = units[clip]
    P = cand.prep(frames, ctx, break_jump=False, K=8, use_cache=False)
    src = P['src']
    nxt = {(t, i): j for t, L in enumerate(P['links']) for i, j in L}
    prv = {(t + 1, j): i for t, L in enumerate(P['links']) for i, j in L}
    out = {}
    for meth in ('W3', 'G2', 'OE', 'spec'):
        rows = []
        for t in range(1, P['T'] - 1):
            M = [cand.to_src(np.asarray(a), frames[t]['crop']) for a in R[clip][meth][t]]
            if not M:
                continue
            M2 = [resample(m, 2.0) for m in M]
            for j, p in enumerate(src[t]):
                if (t, j) not in prv or (t, j) not in nxt:
                    continue
                pa = src[t - 1][prv[(t, j)]]; pn = src[t + 1][nxt[(t, j)]]
                tipa = pa[-1] if np.linalg.norm(pa[-1] - p[-1]) < np.linalg.norm(pa[0] - p[-1]) else pa[0]
                tipn = pn[-1] if np.linalg.norm(pn[-1] - p[-1]) < np.linalg.norm(pn[0] - p[-1]) else pn[0]
                p2 = resample(p, 2.0)
                d = [chamfer(p2, m) for m in M2]; k = int(np.argmin(d))
                if d[k] > 16:
                    continue
                m = M[k]
                tip = m[-1] if np.linalg.norm(m[-1] - p[-1]) < np.linalg.norm(m[0] - p[-1]) else m[0]
                v = tipn - tipa; sp = 0.5 * np.linalg.norm(v)
                dev = tip - p[-1]
                rows.append((sp, float(dev @ (v / (np.linalg.norm(v) + 1e-9))), float(np.linalg.norm(dev))))
        rows = np.array(rows)
        bins = [0, 2, 5, 10, 20, 1e9]
        o = {}
        for a, b in zip(bins[:-1], bins[1:]):
            s = rows[(rows[:, 0] >= a) & (rows[:, 0] < b)]
            if len(s):
                o[f'{a}-{b}'] = dict(n=len(s), signed=round(float(s[:, 1].mean()), 2), absdev=round(float(np.median(s[:, 2])), 2),
                                     absdev_p90=round(float(np.percentile(s[:, 2], 90)), 2))
        out[meth] = o
    res[clip] = out
    print(clip, json.dumps(out))
json.dump(res, open(OUT / 'clip_lag.json', 'w'), indent=1)

# ---------------- render
COL = [(255, 80, 80), (80, 200, 80), (80, 140, 255), (255, 200, 0), (220, 80, 220), (0, 220, 220), (255, 140, 0),
       (160, 255, 120), (140, 120, 255), (255, 120, 180), (200, 200, 200), (120, 60, 200)]


def draw(img, arms, filled=None, label=''):
    im = img.copy()
    for k, a in enumerate(arms):
        a = np.asarray(a)
        th = 1 if (filled and filled[k]) else 2
        c = (255, 255, 255) if (filled and filled[k]) else COL[k % len(COL)]
        cv2.polylines(im, [np.round(a).astype(np.int32)], False, c, th, cv2.LINE_AA)
        cv2.circle(im, tuple(np.round(a[-1]).astype(int)), 3, c, -1)
    cv2.putText(im, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return im


(OUT / 'viz').mkdir(exist_ok=True)
sel = {'flip_i2': json.loads(sys.argv[1]) if len(sys.argv) > 1 else None, 'sleepy_t04A': json.loads(sys.argv[2]) if len(sys.argv) > 2 else None}
for clip, ts in sel.items():
    if not ts:
        continue
    ctx, frames = units[clip]
    rows = []
    for t in ts:
        img = cv2.imread(frames[t]['image'])[:, :, ::-1]
        r = R[clip]
        pan = [draw(img, r['h9'][t], label=f"{clip} t{t} H9 n={len(r['h9'][t])}"),
               draw(img, r['G2'][t], r['G2_filled'][t], label=f"G2 n={len(r['G2'][t])}"),
               draw(img, r['OE'][t], label=f"OneEuro n={len(r['OE'][t])}")]
        rows.append(np.concatenate(pan, 1))
    cv2.imwrite(str(OUT / 'viz' / f'{clip}_{ts[0]}-{ts[-1]}.jpg'), np.concatenate(rows, 0)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
