"""Smoother displacement with a one-to-one (Hungarian, symmetric Chamfer) match of combo arms to byte arms per frame."""
import json, sys
import numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment
sys.dont_write_bytecode = True
T = Path('$CAMPAIGN/ours_hc/temporal')
sys.path.insert(0, str(T / 'harness'))
from common import available_clips, load_arms, resample, chamfer, clip_frames
HERE = Path(__file__).resolve().parent
out = {}; tot = gt8 = 0
for c in available_clips():
    A = json.load(open(HERE / 'runs/combo/preds_clips' / f'{c}.json')); B = json.load(open(HERE / 'runs/byteonly/preds_clips' / f'{c}.json'))
    d, worst, order_same = [], (0, None), 0
    for f in clip_frames(c):
        a = [resample(np.asarray(x), 2.0) for x in load_arms(A[f['uid']])]; b = [resample(np.asarray(x), 2.0) for x in load_arms(B[f['uid']])]
        if not a: continue
        C = np.array([[chamfer(x, y) for y in b] for x in a]); r, k = linear_sum_assignment(C)
        order_same += int((k == np.arange(len(k))).all())
        for i, j in zip(r, k):
            d.append(C[i, j])
            if C[i, j] > worst[0]: worst = (C[i, j], f['time_s'])
    d = np.array(d); tot += len(d); gt8 += int((d > 8).sum())
    out[c] = dict(n=len(d), median=round(float(np.median(d)), 3), p99=round(float(np.percentile(d, 99)), 2), max=round(float(d.max()), 2),
                  worst_t=worst[1], gt8=int((d > 8).sum()), gt4=int((d > 4).sum()), frames_order_preserved=order_same)
    print(c, out[c])
print('total', tot, 'gt8', gt8)
json.dump(out, open(HERE / 'disp_hung.json', 'w'), indent=1)
