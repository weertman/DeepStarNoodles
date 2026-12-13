#!/usr/bin/env python3
"""Side-by-side visual (INTERNAL USE): raw H9 (left) vs a method (right) on the 30 worst H9 seconds of the two APPROVED
clips only (flip_i2, sleepy_t04A). Worst = the contiguous 30-s window with the most H9 link events + |dn| (harness
linker: ICP + Hungarian, gate 16 px). Arms: cyan = linked to the previous frame, magenta = involved in an event
(appear / split / merge / jump) at the transition into this frame. Writes viz/<clip>_<method>.mp4 and
viz/<clip>_<method>_sheet.jpg.
python render.py --method NAME --preds_dir results_dir/preds_clips
"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
H = Path('$CAMPAIGN/ours_hc/temporal/harness')
sys.path.insert(0, str(H))
from common import APPROVED, CACHE, clip_cfg, clip_frames, load_arms, resample, transition  # noqa: E402

S = 400


def to_src(a, c):
    return a * (c['side'] / 512.0) + np.array([c['left'], c['top']])


def links_events(preds, fr, dt):
    sa = [[resample(to_src(a, f['crop']), 2.0) for a in load_arms(preds[f['uid']])] for f in fr]
    ev_b, nev = {}, np.zeros(len(fr))
    for t in range(len(fr) - 1):
        if abs(fr[t + 1]['time_s'] - fr[t]['time_s'] - dt) > 1e-6:
            continue
        r = transition(sa[t], sa[t + 1], fr[t]['crop']['side'] / 512.0, align='icp')
        bad = {e['b'] for e in r['events'] if e.get('b') is not None}
        linked = {j for _, j in r['links']}
        bad |= {j for j in range(len(sa[t + 1])) if j not in linked}
        ev_b[t + 1] = bad
        nev[t + 1] = len(r['events']) + abs(len(sa[t + 1]) - len(sa[t]))
    return ev_b, nev


def panel(img, arms, bad, title, n):
    im = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
    for k, a in enumerate(arms):
        q = np.int32(np.round(np.asarray(a) * S / 512))
        col = (255, 0, 255) if k in bad else (255, 255, 0)
        cv2.polylines(im, [q], False, col, 2 if k in bad else 1, cv2.LINE_AA)
        cv2.circle(im, tuple(q[-1]), 3, col, -1)
    cv2.rectangle(im, (0, 0), (S, 22), (0, 0, 0), -1)
    cv2.putText(im, f'{title}  n={n}', (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--method', required=True); ap.add_argument('--preds_dir', required=True)
    a = ap.parse_args()
    out = HERE / 'viz'; out.mkdir(exist_ok=True)
    info = {}
    for clip in APPROVED:
        fr = clip_frames(clip); dt = clip_cfg(clip)['dt']
        P0 = json.load(open(CACHE / 'h9' / 'clips' / f'{clip}.json'))
        P1 = json.load(open(Path(a.preds_dir) / f'{clip}.json'))
        b0, n0 = links_events(P0, fr, dt); b1, n1 = links_events(P1, fr, dt)
        W = int(round(30 / dt))
        cs = np.convolve(n0, np.ones(W), 'valid')
        s = int(np.argmax(cs)); idx = list(range(s, s + W))
        info[clip] = dict(start_frame=s, frames=W, h9_events_plus_dn=float(n0[idx].sum()), method_events_plus_dn=float(n1[idx].sum()),
                          t0=fr[s]['time_s'], t1=fr[s + W - 1]['time_s'])
        tiles = []
        with tempfile.TemporaryDirectory() as td:
            for k, t in enumerate(idx):
                img = cv2.imread(fr[t]['image_abs'])
                A0, A1 = load_arms(P0[fr[t]['uid']]), load_arms(P1[fr[t]['uid']])
                L = panel(img, A0, b0.get(t, set()), f'raw H9  t={fr[t]["time_s"]:.1f}s', len(A0))
                R = panel(img, A1, b1.get(t, set()), a.method, len(A1))
                tile = np.concatenate([L, np.full((S, 6, 3), 40, np.uint8), R], 1)
                cv2.imwrite(f'{td}/{k:04d}.png', tile); tiles.append(tile)
            mp4 = out / f'{clip}_{a.method}.mp4'
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '4', '-i', f'{td}/%04d.png', '-c:v', 'libx264',
                            '-pix_fmt', 'yuv420p', '-crf', '20', str(mp4)], check=True)
        pick = np.linspace(0, W - 1, 10).round().astype(int)
        rows = [np.concatenate([tiles[pick[i]], np.full((S, 12, 3), 255, np.uint8), tiles[pick[i + 1]]], 1) for i in range(0, 10, 2)]
        sheet = np.concatenate([np.concatenate([r, np.full((8, r.shape[1], 3), 255, np.uint8)], 0) for r in rows], 0)
        sheet = cv2.resize(sheet, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f'{clip}_{a.method}_sheet.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    json.dump(info, open(out / f'window_{a.method}.json', 'w'), indent=1)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
