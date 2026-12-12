"""Counterfactual for cause (f) detector crop jump: re-cut the SAME flip_i2 frames (680-839 of the approved source video,
viz/clips/flip_i2/source.json, internal only) with a temporally smoothed crop box, rerun H9 through DiagPredictor.

Crop cutting replicates deepstarnoodles.crop._centered_square_crop (zero pad outside the frame, BGR->RGB) + PIL bilinear
resize to 512, exactly as viz/extract_clip_crops.py; variant 'orig' (the detector's own boxes) must reproduce the clip
images bit for bit (checked and reported).
Variants: orig; smooth_s2 / smooth_s5 = Gaussian smoothing over frames (sigma 2 / 5 frames = 1 / 2.5 s) of the box
centre and side (side rounded up), detection gaps skipped (the undetected frame stays undetected).
-> cache/recrop_flip_i2_<variant>.npz (+ _polys.json, _frames.jsonl), results/recrop_check.json
"""
import json
from pathlib import Path
import cv2, numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from diag_predictor import DiagPredictor, H9_DIR

ROOT = Path('$CAMPAIGN')
OUT = ROOT / 'ours_hc/temporal/diagnose'
base = ROOT / 'viz/clips/flip_i2'
src = json.load(open(base / 'source.json'))['video']
fr = [json.loads(l) for l in open(base / 'frames.jsonl')]
det = [f for f in fr if f['detected']]


def cut(frame, left, top, side):
    h, w = frame.shape[:2]
    sl, st = max(0, left), max(0, top); sr, sb = min(w, left + side), min(h, top + side)
    c = frame[st:sb, sl:sr]
    pl, pt, pr, pb = sl - left, st - top, left + side - sr, top + side - sb
    if any(v > 0 for v in (pl, pt, pr, pb)):
        c = cv2.copyMakeBorder(c, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return np.asarray(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)).resize((512, 512), Image.Resampling.BILINEAR))


cap = cv2.VideoCapture(src); cap.set(cv2.CAP_PROP_POS_FRAMES, fr[0]['frame'])
raw = {}
for f in fr:
    ok, im = cap.read(); assert ok
    if f['detected']:
        raw[f['frame']] = im
L = np.array([d['crop']['left'] for d in det]); T = np.array([d['crop']['top'] for d in det]); S = np.array([d['crop']['side'] for d in det])
cx, cy = L + S / 2, T + S / 2
boxes = {'orig': (L, T, S)}
for sig in (2, 5):
    s = np.ceil(gaussian_filter1d(S, sig, mode='nearest'))
    x = gaussian_filter1d(cx, sig, mode='nearest'); y = gaussian_filter1d(cy, sig, mode='nearest')
    boxes[f'smooth_s{sig}'] = (np.round(x - s / 2), np.round(y - s / 2), s)
P = DiagPredictor(H9_DIR, device='cuda')
check = {}
for name, (l, t, s) in boxes.items():
    ims = [cut(raw[d['frame']], int(l[i]), int(t[i]), int(s[i])) for i, d in enumerate(det)]
    if name == 'orig':
        diff = [int(np.abs(im.astype(int) - np.asarray(Image.open(base / d['image']).convert('RGB')).astype(int)).max()) for im, d in zip(ims, det)]
        check['orig_vs_clip_images_max_abs'] = max(diff)
    polys, ints = {}, []
    for i in range(0, len(ims), 8):
        pl, inn = P.predict_full(ims[i:i + 8]); ints += inn
        for d, x in zip(det[i:i + 8], pl):
            polys[d['uid']] = [np.asarray(q).round(3).tolist() for q in x]
    np.savez_compressed(OUT / 'cache' / f'recrop_flip_i2_{name}.npz', uids=np.array([d['uid'] for d in det]),
                        **{k: np.stack([x[k] for x in ints]) for k in ints[0]}, tau=P.base.tau, nms=P.base.nms)
    json.dump(polys, open(OUT / 'cache' / f'recrop_flip_i2_{name}_polys.json', 'w'))
    rows = [dict(f) for f in fr]
    j = 0
    for r in rows:
        if r['detected']:
            r['crop'] = {'left': float(l[j]), 'top': float(t[j]), 'side': float(s[j])}; j += 1
    (OUT / 'cache' / f'recrop_flip_i2_{name}_frames.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    cj = np.max(np.abs(np.diff(np.stack([l, t, s], 1), axis=0)), 1) / s[:-1]
    check[name] = {'crop_change_frac_gt5pct': int((cj > 0.05).sum()), 'crop_change_p90': round(float(np.percentile(cj, 90)), 4),
                   'side_min_max': [float(s.min()), float(s.max())]}
    print(name, check[name], flush=True)
json.dump(check, open(OUT / 'results' / 'recrop_check.json', 'w'), indent=1)
print(check)
