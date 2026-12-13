#!/usr/bin/env python3
"""Side-by-side (raw H9 | tube_hmm) of the 30 worst H9 seconds of the two APPROVED clips only (flip_i2, sleepy_t04A).
Worst = the contiguous 30-s window with the most H9 link events (harness linker, evaluate.clip_units).
Arms: H9 in one colour; tube_hmm coloured by tube id; interpolated gap arms dashed; sub-threshold arms the method kept
are drawn thinner. A red frame border marks an arm-count change from the previous frame.
python viz.py NAME  -> viz/<clip>_worst30s.mp4, viz/<clip>_contact.jpg  (internal use)"""
import json, pickle, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
H = HERE.parent / 'harness'
sys.path.insert(0, str(H)); sys.path.insert(0, str(HERE))
from common import clip_frames, clip_cfg, load_arms, load_ids, CACHE, APPROVED  # noqa: E402

PAL = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240),
       (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200),
       (128, 0, 0), (170, 255, 195), (128, 128, 0), (255, 215, 180), (0, 0, 128), (255, 255, 255)]


def draw(img, arms, colors, thick, dashed=None, n_lbl='', border=False):
    im = img.copy()
    for k, a in enumerate(arms):
        p = np.round(np.asarray(a) * 4).astype(np.int32)   # shift 2 -> subpixel
        col = colors[k][::-1]
        if dashed is not None and dashed[k]:
            for s in range(0, len(p) - 1, 8):
                cv2.polylines(im, [p[s:s + 5]], False, col, thick[k], cv2.LINE_AA, shift=2)
        else:
            cv2.polylines(im, [p], False, col, thick[k], cv2.LINE_AA, shift=2)
        cv2.circle(im, tuple(p[-1]), 3 * 4, col, -1, cv2.LINE_AA, shift=2)
    cv2.putText(im, n_lbl, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    if border:
        cv2.rectangle(im, (1, 1), (510, 510), (0, 0, 255), 4)
    return im


def main(name):
    od = HERE / 'viz'; od.mkdir(exist_ok=True)
    for clip in APPROVED:
        fr = clip_frames(clip); dt = clip_cfg(clip)['dt']
        ref = pickle.load(open(HERE / 'cache' / f'ref_clip_{clip}.pkl', 'rb'))
        ev = ref['ev_all'] + ref['dn']; trans = ref['trans']
        W = int(round(30 / dt))
        best = max(range(0, len(trans) - W + 1), key=lambda s: ev[s:s + W].sum())
        t0, t1 = int(trans[best]), int(trans[best + W - 1]) + 1
        h9 = json.load(open(CACHE / 'h9' / 'clips' / f'{clip}.json'))
        me = json.load(open(HERE / 'results' / name / 'preds_clips' / f'{clip}.json'))
        meta = json.load(open(HERE / 'results' / name / 'meta_clips' / f'{clip}.json'))
        tiles, prev = [], None
        tmp = Path(tempfile.mkdtemp(prefix=f'viz_{clip}_', dir='$SCRATCH'))
        for t in range(t0, t1 + 1):
            f = fr[t]; img = cv2.imread(f['image_abs'])
            A = load_arms(h9[f['uid']]); B = load_arms(me[f['uid']]); ids = load_ids(me[f['uid']])
            mk = meta[f['uid']]
            nA, nB = len(A), len(B)
            chA = prev is not None and nA != prev[0]; chB = prev is not None and nB != prev[1]
            L = draw(img, A, [(255, 255, 255)] * nA, [2] * nA, None, f'H9 raw  n={nA}', chA)
            R = draw(img, B, [PAL[i % len(PAL)] for i in ids], [1 if m[0] == 'o' and m[2] < 0.31 else 2 for m in mk],
                     [m[0] == 'i' for m in mk], f'tube_hmm  n={nB}', chB)
            fr_im = np.concatenate([L, np.zeros((512, 8, 3), np.uint8), R], 1)
            cv2.putText(fr_im, f"{clip}  t={f['time_s']:.1f}s", (530 - 250, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(tmp / f'{t - t0:04d}.png'), fr_im)
            tiles.append((L, R)); prev = (nA, nB)
        fps = 3 if clip.startswith('sleepy') else 6
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', str(tmp / '%04d.png'),
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(od / f'{clip}_worst30s.mp4')], check=True)
        pick = np.linspace(0, len(tiles) - 1, 10).round().astype(int)
        cols = [np.concatenate([cv2.resize(tiles[k][0], (256, 256), interpolation=cv2.INTER_AREA),
                                cv2.resize(tiles[k][1], (256, 256), interpolation=cv2.INTER_AREA)], 0) for k in pick]
        sheet = np.concatenate(cols, 1)
        cv2.imwrite(str(od / f'{clip}_contact.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(clip, f'window frames {t0}-{t1} ({fr[t0]["time_s"]:.1f}-{fr[t1]["time_s"]:.1f} s), H9 events in window {ev[best:best + W].sum():.0f}')


if __name__ == '__main__':
    main(sys.argv[1])
