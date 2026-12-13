#!/usr/bin/env python3
"""Final side-by-side videos (approved clips only: flip_i2, sleepy_t04A): raw H9 | chosen method, every frame of the clip.
Labels only (method name, arm count, time). Both panels drawn the same way, so only the traces differ.

python render_final.py --preds DIR_WITH_<clip>.json --label NAME
-> ../final_compare_<clip>.mp4
"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

T = Path('$CAMPAIGN/ours_hc/temporal')
sys.path.insert(0, str(T / 'harness'))
from common import clip_frames, load_arms, CACHE  # noqa: E402

FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
BG, INK, MUTED, ARM = (24, 24, 23), (240, 240, 236), (170, 169, 160), (51, 204, 255)
P, TOP, BOT = 512, 36, 30
APPROVED = ('flip_i2', 'sleepy_t04A')


def panel(img, arms, title):
    c = Image.new('RGB', (P, P + TOP), BG); c.paste(img.resize((P, P), Image.Resampling.BILINEAR), (0, TOP))
    d = ImageDraw.Draw(c)
    for arm in arms:
        pts = [(x, TOP + y) for x, y in np.asarray(arm)]
        d.line(pts, fill=ARM, width=3, joint='curve')
        d.ellipse([pts[-1][0] - 3, pts[-1][1] - 3, pts[-1][0] + 3, pts[-1][1] + 3], fill=ARM)
    d.text((10, 8), title, font=FONT, fill=INK)
    s = f'{len(arms)} arms'; d.text((P - d.textlength(s, font=FONT) - 10, 8), s, font=FONT, fill=MUTED)
    return c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--preds', required=True); ap.add_argument('--label', required=True)
    a = ap.parse_args()
    for c in APPROVED:
        fr = clip_frames(c)
        ref = json.load(open(CACHE / 'h9' / 'clips' / f'{c}.json'))
        mine = json.load(open(Path(a.preds) / f'{c}.json'))
        tmp = Path(tempfile.mkdtemp(prefix=f'final_{c}_', dir='$SCRATCH'))
        for i, f in enumerate(fr):
            img = Image.open(f['image_abs']).convert('RGB')
            L = panel(img, load_arms(ref[f['uid']]), 'raw H9')
            R = panel(img, load_arms(mine[f['uid']]), a.label)
            fc = Image.new('RGB', (2 * P + 8, P + TOP + BOT), BG); fc.paste(L, (0, 0)); fc.paste(R, (P + 8, 0))
            ImageDraw.Draw(fc).text((10, P + TOP + 4), f"{c}   t = {f['time_s']:.1f} s", font=FONT, fill=MUTED)
            fc.save(tmp / f'{i:05d}.png')
        fps = 6 if c.startswith('sleepy') else 4
        mp4 = T / f'final_compare_{c}.mp4'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', str(tmp / '%05d.png'),
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(mp4)], check=True)
        for p in tmp.glob('*.png'):
            p.unlink()
        tmp.rmdir()
        print(c, len(fr), 'frames ->', mp4, flush=True)


if __name__ == '__main__':
    main()
