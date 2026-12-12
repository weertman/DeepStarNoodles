#!/usr/bin/env python3
"""Render chosen moments (APPROVED clips flip_i2 and sleepy_t04A ONLY) as still images: for each frame shown,
three panels raw H9 | byte_hyst (before smoothing) | combination. Colours encode only:
  cyan    = arm that is an H9-kept proposal
  magenta = arm from a proposal H9 did not keep (score < 0.31 continuation)
  in the combination panel, yellow thin = the same arm before smoothing, when the smoother moved it > 4 px (max pointwise)
python render.py  -> renders/<clip>_t<frame>_<kind>.jpg
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import resample_n  # noqa: E402

APPROVED = ('flip_i2', 'sleepy_t04A')
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 16)
CY, MG, YE, INK = (51, 204, 255), (255, 60, 200), (255, 230, 0), (240, 240, 236)

MOMENTS = [  # (clip, frame index, kind, frames to show)
    ('flip_i2', 38, 'ghosts_flip', [37, 38, 39]),
    ('flip_i2', 45, 'smoother_tip_offbody', [44, 45]),
    ('flip_i2', 37, 'smoother_offbody', [36, 37]),
    ('flip_i2', 108, 'smoother_offbody', [107, 108]),
    ('flip_i2', 131, 'smoother_offbody', [130, 131]),
    ('flip_i2', 13, 'smoother_track_start', [13, 14]),
    ('flip_i2', 155, 'ghosts', [154, 155]),
    ('flip_i2', 124, 'late_remove', [124, 125, 126]),
    ('sleepy_t04A', 89, 'late_accept', [89, 90, 91, 92]),
    ('sleepy_t04A', 330, 'late_accept', [330, 331, 332]),
    ('sleepy_t04A', 202, 'smoother_disp', [201, 202]),
    ('sleepy_t04A', 343, 'ghosts', [342, 343]),
]


def draw(img, arms, cols, title, extra=()):
    c = img.copy(); d = ImageDraw.Draw(c)
    for p, ob in extra:
        d.line([tuple(x) for x in ob], fill=YE, width=1)
    for p, col in zip(arms, cols):
        pts = [tuple(x) for x in np.asarray(p)]
        d.line(pts, fill=col, width=2)
        d.ellipse([pts[-1][0] - 3, pts[-1][1] - 3, pts[-1][0] + 3, pts[-1][1] + 3], fill=col)
    d.rectangle([0, 0, 511, 22], fill=(24, 24, 23)); d.text((6, 3), title, font=FONT, fill=INK)
    return c


def frame_row(f, kept_h9):
    img = Image.open(f['image']).convert('RGB').resize((512, 512))
    kept = set(int(k) for k in f['h9_k'])
    bcol = [CY if m['k'] in kept else MG for m in f['byte_meta']]
    ccol = [bcol[j] for j in f['combo_j']]
    extra = []
    for p, j in zip(f['combo'], f['combo_j']):
        ob = resample_n(f['byte_oriented'][j], 100)
        q = p if np.linalg.norm(p[0] - ob[0]) <= np.linalg.norm(p[0] - ob[-1]) else p[::-1]
        if np.linalg.norm(q - ob, axis=1).max() > 4:
            extra.append((p, ob))
    ts = f"t={f['time_s']:.1f}s"
    A = draw(img, f['h9'], [CY] * len(f['h9']), f"raw H9  {len(f['h9'])} arms  {ts}")
    B = draw(img, f['byte'], bcol, f"byte_hyst  {len(f['byte'])}")
    C = draw(img, f['combo'], ccol, f"combination  {len(f['combo'])}", extra)
    row = Image.new('RGB', (3 * 512 + 8, 512), (24, 24, 23))
    for k, x in enumerate((A, B, C)):
        row.paste(x, (k * 516, 0))
    return row


def main():
    out = HERE / 'renders'; out.mkdir(exist_ok=True)
    for clip, t, kind, show in MOMENTS:
        assert clip in APPROVED
        rec = pickle.load(open(HERE / 'runs' / f'{clip}.pkl', 'rb'))
        rows = [frame_row(rec['frames'][s], None) for s in show]
        im = Image.new('RGB', (rows[0].width, 516 * len(rows) - 4), (24, 24, 23))
        for k, r in enumerate(rows):
            im.paste(r, (0, k * 516))
        p = out / f'{clip}_t{t:03d}_{kind}.jpg'
        im.save(p, quality=88); print(p)


if __name__ == '__main__':
    main()
