#!/usr/bin/env python3
"""Internal side-by-side video + contact sheet: raw H9 vs byte_hyst on the 30 worst H9 seconds of the two approved
clips (flip_i2, sleepy_t04A only). Worst = the contiguous 30-s window with the most H9 link events + |dn|.

python render.py --name NAME   -> viz/<clip>_worst30s.mp4, viz/<clip>_worst30s_sheet.jpg, viz/windows.json
Left: raw H9 (one colour). Right: byte_hyst, colour = own track id; dashed = arm emitted on a low-score
continuation (its proposal scored < 0.31 in this frame).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse, json, subprocess, sys, tempfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
H = HERE.parent / 'harness'
sys.path.insert(0, str(H))
import evaluate as ev  # noqa: E402
from common import clip_frames, clip_cfg, load_arms, load_ids, CACHE, APPROVED  # noqa: E402

FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
BG, INK, MUTED, H9C = (24, 24, 23), (240, 240, 236), (170, 169, 160), (51, 204, 255)
PAL = [(230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66), (0, 114, 178), (213, 94, 0), (204, 121, 167),
       (255, 255, 255), (148, 103, 189), (140, 86, 75), (188, 189, 34), (23, 190, 207), (255, 152, 150), (174, 199, 232)]
P, T = 448, 34


def dashed(d, pts, col, w):
    for k in range(0, len(pts) - 1, 4):
        d.line(pts[k:k + 3], fill=col, width=w)


def panel(img, arms, title, info, ids=None, lows=None):
    im = img.resize((P, P), Image.Resampling.BILINEAR)
    c = Image.new('RGB', (P, P + T), BG); c.paste(im, (0, T)); d = ImageDraw.Draw(c); k = P / 512
    for a_i, arm in enumerate(arms):
        pts = [(x * k, T + y * k) for x, y in np.asarray(arm)]
        col = H9C if ids is None else PAL[ids[a_i] % len(PAL)]
        if lows is not None and lows[a_i]:
            dashed(d, pts, col, 3)
        else:
            d.line(pts, fill=col, width=3, joint='curve')
        d.ellipse([pts[-1][0] - 3, pts[-1][1] - 3, pts[-1][0] + 3, pts[-1][1] + 3], fill=col)
    d.text((8, 7), title, font=FONT, fill=INK)
    tw = d.textlength(info, font=FONT); d.text((P - tw - 8, 7), info, font=FONT, fill=MUTED)
    return c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--name', required=True); ap.add_argument('--label', default='byte_hyst')
    a = ap.parse_args()
    rd = HERE / 'runs' / a.name; out = HERE / 'viz'; out.mkdir(exist_ok=True)
    meta = json.load(open(rd / 'meta.json'))
    wins = {}
    with Pool(16) as pool:
        for c in APPROVED:
            fr = clip_frames(c); cfg = clip_cfg(c)
            ref = json.load(open(CACHE / 'h9' / 'clips' / f'{c}.json'))
            mine = json.load(open(rd / 'preds_clips' / f'{c}.json'))
            U = ev.clip_units(ref, c, pool)
            bad = np.zeros(len(fr)); bad[U['trans']] = U['ev_all'] + U['dn']
            W = int(round(30 / cfg['dt']))
            s = int(np.argmax(np.convolve(bad, np.ones(W), 'valid')))
            wins[c] = dict(start_index=s, frames=W, start_time_s=fr[s]['time_s'], h9_events_plus_dn=float(bad[s:s + W].sum()))
            tmp = Path(tempfile.mkdtemp(prefix=f'r_{c}_', dir=str(out)))
            tiles = []
            for i in range(s, s + W):
                f = fr[i]; img = Image.open(f['image_abs']).convert('RGB')
                ra = load_arms(ref[f['uid']]); ma = load_arms(mine[f['uid']]); ids = load_ids(mine[f['uid']])
                lows = [m['s'] < 0.31 for m in meta[f['uid']]]
                L = panel(img, ra, 'raw H9', f"{len(ra)} arms")
                R = panel(img, ma, a.label, f"{len(ma)} arms ({sum(lows)} low)", ids, lows)
                fc = Image.new('RGB', (2 * P + 8, P + T + 26), BG); fc.paste(L, (0, 0)); fc.paste(R, (P + 8, 0))
                ImageDraw.Draw(fc).text((8, P + T + 3), f"{c}  t = {f['time_s']:.1f} s", font=FONT, fill=MUTED)
                fc.save(tmp / f'{i - s:05d}.png'); tiles.append(fc)
            fps = 4 if c.startswith('sleepy') else 8
            mp4 = out / f'{c}_worst30s.mp4'
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', str(tmp / '%05d.png'),
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(mp4)], check=True)
            for p in tmp.glob('*.png'):
                p.unlink()
            tmp.rmdir()
            sel = tiles[::max(1, W // 10)][:10]
            tw, th = sel[0].width // 2, sel[0].height // 2
            sheet = Image.new('RGB', (2 * tw, 5 * th), BG)
            for j, t in enumerate(sel):
                sheet.paste(t.resize((tw, th), Image.Resampling.BILINEAR), ((j % 2) * tw, (j // 2) * th))
            sheet.save(out / f'{c}_worst30s_sheet.jpg', quality=88)
            print(c, wins[c], flush=True)
    json.dump(wins, open(out / 'windows.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
