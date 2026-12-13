"""Verifier-only: H9 | W3 | spec render for approved clips, plus per-frame count of method arms (non-filled) with
symmetric Chamfer > 8 crop px to every raw H9 arm of the same frame ('displaced'), approved clips only."""
import json, pickle, sys
from pathlib import Path
import numpy as np, cv2
T = Path('$CAMPAIGN/ours_hc/temporal')
sys.path.insert(0, str(T / 'harness')); sys.path.insert(0, str(T / 'verify_smooth_gap'))
from common import resample, chamfer
import api
R = pickle.load(open(T / 'verify_smooth_gap' / 'clip_regen.pkl', 'rb'))
units = {n: f for n, c, f in api.iter_units('h9', ('clips',), internals=False, clips=['flip_i2', 'sleepy_t04A'])}
out = {}
for clip in ('flip_i2', 'sleepy_t04A'):
    r = R[clip]
    for m in ('G2', 'W3', 'OE', 'spec'):
        per = []
        for t in range(len(r['uids'])):
            H = [resample(np.asarray(a), 2.0) for a in r['h9'][t]]
            fl = r[m + '_filled'][t]
            n = 0; worst = []
            for k, a in enumerate(r[m][t]):
                if fl[k] or not H: continue
                d = min(chamfer(resample(np.asarray(a), 2.0), h) for h in H)
                n += d > 8; worst.append(d)
            per.append((n, max(worst) if worst else 0))
        per = np.array(per)
        out[f'{m}|{clip}'] = dict(frames_with_displaced=int((per[:, 0] > 0).sum()), displaced_arms=int(per[:, 0].sum()),
                                  n_frames=len(per), worst_frames=[int(i) for i in np.argsort(-per[:, 1])[:8]],
                                  worst_d=[round(float(x), 1) for x in np.sort(per[:, 1])[::-1][:8]])
        print(m, clip, out[f'{m}|{clip}'])
json.dump(out, open(T / 'verify_smooth_gap' / 'displaced.json', 'w'), indent=1)

COL = [(255, 80, 80), (80, 200, 80), (80, 140, 255), (255, 200, 0), (220, 80, 220), (0, 220, 220), (255, 140, 0),
       (160, 255, 120), (140, 120, 255), (255, 120, 180), (200, 200, 200), (120, 60, 200)]
def draw(img, arms, filled=None, label=''):
    im = img.copy()
    for k, a in enumerate(arms):
        a = np.asarray(a); f = filled and filled[k]
        c = (255, 255, 255) if f else COL[k % len(COL)]
        cv2.polylines(im, [np.round(a).astype(np.int32)], False, c, 1 if f else 2, cv2.LINE_AA)
        cv2.circle(im, tuple(np.round(a[-1]).astype(int)), 3, c, -1)
    cv2.putText(im, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return im
for clip, ts in (('flip_i2', json.loads(sys.argv[1])),):
    fr = units[clip]; r = R[clip]; rows = []
    for t in ts:
        img = cv2.imread(fr[t]['image'])[:, :, ::-1]
        rows.append(np.concatenate([draw(img, r['h9'][t], label=f'{clip} t{t} H9'), draw(img, r['W3'][t], label='W3 (chosen, no gap)'),
                                    draw(img, r['spec'][t], label='spec raw-ICP W6')], 1))
    cv2.imwrite(str(T / 'verify_smooth_gap' / 'viz' / f'{clip}_W3spec_{ts[0]}-{ts[-1]}.jpg'), np.concatenate(rows, 0)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
