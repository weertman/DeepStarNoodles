#!/usr/bin/env python3
"""Internal side-by-side (raw H9 | rescorer) of the 30 worst H9 seconds of the two APPROVED clips.

python viz.py --method_dir results/<tag> [--label NAME]
Worst window = the 30-s window (60 transitions on flip_i2, 30 on sleepy_t04A) with the most H9 link events + |dn|
(harness linker: ICP + Hungarian, gate 16 crop px). Writes viz/<clip>_worst30s.mp4 and viz/<clip>_contact.jpg.
Only flip_i2 and sleepy_t04A are ever rendered (common.APPROVED).
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np, cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'harness'))
from common import APPROVED, CACHE, clip_cfg, clip_frames, load_arms, resample, transition, KINDS  # noqa: E402


def to_src(a, c):
    return a * (c['side'] / 512.0) + np.array([c['left'], c['top']])


def per_transition_events(preds, fr, dt):
    times = np.array([f['time_s'] for f in fr]); ev = np.zeros(len(fr))
    sa = [[resample(to_src(a, f['crop']), 2.0) for a in load_arms(preds[f['uid']])] for f in fr]
    for t in range(len(fr) - 1):
        if abs(times[t + 1] - times[t] - dt) > 1e-6:
            continue
        r = transition(sa[t], sa[t + 1], fr[t]['crop']['side'] / 512.0, align='icp')
        ev[t] = len(r['events']) + abs(len(sa[t + 1]) - len(sa[t]))
    return ev


def draw(img, arms, col, title):
    im = img.copy()
    for a in arms:
        p = np.round(np.asarray(a)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(im, [p], False, col, 2, cv2.LINE_AA)
        cv2.circle(im, tuple(int(v) for v in np.round(a[-1])), 3, col, -1, cv2.LINE_AA)
    cv2.rectangle(im, (0, 0), (512, 26), (0, 0, 0), -1)
    cv2.putText(im, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method_dir', required=True); ap.add_argument('--label', default='rescorer')
    a = ap.parse_args()
    md = Path(a.method_dir) if Path(a.method_dir).is_absolute() else HERE / a.method_dir
    out = HERE / 'viz'; out.mkdir(exist_ok=True)
    for clip in APPROVED:
        cfg = clip_cfg(clip); fr = clip_frames(clip)
        h9 = json.load(open(CACHE / 'h9' / 'clips' / f'{clip}.json')); me = json.load(open(md / 'preds_clips' / f'{clip}.json'))
        ev = per_transition_events(h9, fr, cfg['dt']); evm = per_transition_events(me, fr, cfg['dt'])
        w = int(round(30 / cfg['dt']))
        cs = np.convolve(ev, np.ones(w), 'valid'); s0 = int(np.argmax(cs)); sel = list(range(s0, min(len(fr), s0 + w + 1)))
        fps = 4 if clip.startswith('sleepy') else 8
        tiles = []; mp4 = out / f'{clip}_worst30s.mp4'
        vw = cv2.VideoWriter(str(out / '_tmp.avi'), cv2.VideoWriter_fourcc(*'MJPG'), fps, (1024, 512))
        for t in sel:
            img = cv2.imread(fr[t]['image_abs'])
            A = load_arms(h9[fr[t]['uid']]); B = load_arms(me[fr[t]['uid']])
            L = draw(img, A, (0, 140, 255), f"raw H9  n={len(A)}  t={fr[t]['time_s']:.1f}s  ev={int(ev[t])}")
            R = draw(img, B, (255, 200, 0), f"{a.label}  n={len(B)}  ev={int(evm[t])}")
            fr2 = np.concatenate([L, R], 1); vw.write(fr2); tiles.append(fr2)
        vw.release()
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(out / '_tmp.avi'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                        '-crf', '23', str(mp4)], check=True)
        (out / '_tmp.avi').unlink()
        pick = tiles[::max(1, len(tiles) // 12)][:12]
        small = [cv2.resize(t, (512, 256), interpolation=cv2.INTER_AREA) for t in pick]
        while len(small) % 3:
            small.append(np.zeros_like(small[0]))
        rows = [np.concatenate(small[i:i + 3], 1) for i in range(0, len(small), 3)]
        cv2.imwrite(str(out / f'{clip}_contact.jpg'), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f'{clip}: window t={fr[sel[0]]["time_s"]:.1f}-{fr[sel[-1]]["time_s"]:.1f}s, H9 events {int(ev[sel[:-1]].sum())} '
              f'-> {a.label} {int(evm[sel[:-1]].sum())}; {mp4.name}')


if __name__ == '__main__':
    main()
