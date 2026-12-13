"""Render H9 | combination (base) | combination (variant) on a stretch of an APPROVED clip only (flip_i2, sleepy_t04A).
Arms come from the harness preds (smoother on); per-arm own score s_t from clip_diag.pkl (byte stage, same order/count).
Colour: cyan = H9 arm; in method panels yellow = emitted with own score < 0.31, magenta = no H9 arm within 8 px, else white;
red in H9 panel = H9 arm with no method arm within 8 px.
usage: render.py clip t0 n variant [S]"""
import json, pickle, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
HERE = Path(__file__).resolve().parent
T = Path('$CAMPAIGN/ours_hc/temporal')
sys.path.insert(0, str(T / 'harness'))
import api  # noqa
from common import chamfer, load_arms  # noqa
clip, t0, n, var = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
assert clip in ('flip_i2', 'sleepy_t04A')
S = int(sys.argv[5]) if len(sys.argv) > 5 else 360
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
frames = [f for nm, c, fr in api.iter_units('h9', ('clips',), False, 'pseudo', [clip]) for f in fr]
D = pickle.load(open(HERE / 'clip_diag.pkl', 'rb'))[clip]
P = {m: json.load(open(HERE / 'results' / m / 'preds_clips' / f'{clip}.json')) for m in ('base', var)}
rows = []
for t in range(t0, min(t0 + n, len(frames))):
    f = frames[t]; img = Image.open(f['image']).convert('RGB').resize((S, S)); k = S / 512
    h9 = [np.asarray(p) for p in f['polys']]
    tiles = []
    for m in ('h9', 'base', var):
        im = img.copy(); d = ImageDraw.Draw(im)
        if m == 'h9':
            other = [np.asarray(a) for a in load_arms(P[var][f['uid']])]
            arms = [(a, (255, 40, 40) if not any(chamfer(a, b) <= 8 for b in other) else (51, 204, 255)) for a in h9]
            lab = f"H9 t={f['time_s']:.1f}s n={len(h9)}"
        else:
            A = [np.asarray(a) for a in load_arms(P[m][f['uid']])]; s = D[m]['per'][t]['s']
            assert len(A) == len(s)
            arms = [(a, (255, 0, 255) if not any(chamfer(a, b) <= 8 for b in h9) else (255, 255, 0) if st < 0.31 else (255, 255, 255))
                    for a, st in zip(A, s)]
            lab = f"{m} n={len(A)} low={sum(x < 0.31 for x in s)}"
        for a, col in arms:
            pts = [(x * k, y * k) for x, y in a]
            d.line(pts, fill=col, width=2)
            d.ellipse([pts[-1][0] - 3, pts[-1][1] - 3, pts[-1][0] + 3, pts[-1][1] + 3], fill=col)
        d.rectangle([0, 0, S, 18], fill=(0, 0, 0)); d.text((4, 1), lab, fill=(255, 255, 255), font=FONT)
        tiles.append(im)
    rows.append(tiles)
W = Image.new('RGB', (3 * S + 12, len(rows) * (S + 6)), (30, 30, 30))
for r, ts in enumerate(rows):
    for c, im in enumerate(ts):
        W.paste(im, (c * (S + 6), r * (S + 6)))
(HERE / 'viz').mkdir(exist_ok=True)
p = HERE / 'viz' / f'{clip}_{t0}_{var}.jpg'; W.save(p, quality=88); print(p)
