"""Internal contact sheet, approved clips only: rows = frames, cols = raw H9 | byte_hyst | combination.
python sheet.py CLIP i0,i1,... OUT.jpg"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
T = Path('$CAMPAIGN/ours_hc/temporal')
sys.path.insert(0, str(T / 'harness')); sys.path.insert(0, str(T / 'combo'))
from common import clip_frames, load_arms, CACHE
from render_final import panel
c, idx, out = sys.argv[1], [int(x) for x in sys.argv[2].split(',')], sys.argv[3]
assert c in ('flip_i2', 'sleepy_t04A')
fr = clip_frames(c)
S = {'raw H9': json.load(open(CACHE / 'h9' / 'clips' / f'{c}.json')),
     'byte_hyst': json.load(open(T / 'combo/results/byte_only_check/preds_clips' / f'{c}.json')),
     'combination': json.load(open(T / 'combo/results/combo_byte_smooth/preds_clips' / f'{c}.json'))}
tiles = []
for i in idx:
    f = fr[i]; img = Image.open(f['image_abs']).convert('RGB')
    row = [panel(img, load_arms(v[f['uid']]), f'{k}  t={f["time_s"]:.1f}') for k, v in S.items()]
    tiles.append(row)
w, h = tiles[0][0].size
sh = Image.new('RGB', (3 * w, len(tiles) * h), (24, 24, 23))
for r, row in enumerate(tiles):
    for k, t in enumerate(row):
        sh.paste(t, (k * w, r * h))
sh = sh.resize((sh.width // 2, sh.height // 2), Image.Resampling.BILINEAR)
sh.save(out, quality=88)
