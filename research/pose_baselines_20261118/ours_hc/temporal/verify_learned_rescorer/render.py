#!/usr/bin/env python3
"""Render H9 (left, orange) vs rescorer (right, cyan) for a stretch of an APPROVED clip (flip_i2 / sleepy_t04A only).
python render.py CLIP T0 N STEP PRED_DIR OUT.jpg   (frames are indices into the detected-frame list)"""
import json, sys
from pathlib import Path
import numpy as np, cv2
H = Path('$CAMPAIGN/ours_hc/temporal/harness')
sys.path.insert(0, str(H))
from common import clip_frames, load_arms, APPROVED  # noqa
clip, t0, n, step, pd, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]), sys.argv[6]
assert clip in APPROVED
fr = clip_frames(clip)
h9 = json.load(open(H / 'cache/h9/clips' / f'{clip}.json')); rs = json.load(open(pd / 'preds_clips' / f'{clip}.json'))
tiles = []
for t in range(t0, min(len(fr), t0 + n * step), step):
    f = fr[t]; img = cv2.imread(f['image_abs'])
    row = []
    for P, col, lab in ((h9, (0, 140, 255), 'H9'), (rs, (255, 200, 0), 'rescorer')):
        im = img.copy(); A = load_arms(P[f['uid']])
        for a in A:
            cv2.polylines(im, [np.round(a).astype(np.int32)], False, col, 2, cv2.LINE_AA)
            cv2.circle(im, tuple(np.round(a[-1]).astype(int)), 4, col, -1)
        cv2.rectangle(im, (0, 0), (512, 22), (0, 0, 0), -1)
        cv2.putText(im, f'{lab} t={f["time_s"]:.1f}s idx={t} n={len(A)}', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        row.append(im)
    tiles.append(np.concatenate(row, 1))
cv2.imwrite(out, np.concatenate(tiles, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(out, len(tiles))
